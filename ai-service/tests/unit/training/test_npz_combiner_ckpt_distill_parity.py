"""Regression tests for npz_combiner, checkpoint_manager, and distillation parity bugs.

Covers 16 live correctness, data-integrity, checkpointing, and ML loss bugs across:
- ``app/training/npz_combiner.py``
- ``app/training/checkpoint_manager.py``
- ``app/training/distillation.py``
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.training.checkpoint_manager import (
    finalize_training_checkpoints,
    save_best_model_artifacts,
)
from app.training.distillation import (
    DistillationConfig,
    DistillationTrainer,
    EnsembleTeacher,
    SoftTargetLoss,
    create_distillation_trainer,
    distill_checkpoint_ensemble,
)
from app.training.npz_combiner import (
    NPZCombinerConfig,
    _calculate_freshness_weight,
    combine_npz_files,
    discover_and_combine_for_config,
    extract_npz_metadata,
)

# =============================================================================
# Helpers
# =============================================================================


def _write_npz(
    path: Path,
    *,
    n: int = 4,
    fill: float = 1.0,
    quality: list[float] | None = None,
    game_ids: list[str] | None = None,
    newest_game_time: str | None = None,
    board_type: str | None = None,
    num_players: int | None = None,
    include_features: bool = True,
) -> Path:
    arrays: dict[str, object] = {
        "values": np.full((n,), fill, dtype=np.float32),
        "encoder_version": np.asarray("v3"),
    }
    if include_features:
        arrays["features"] = np.full((n, 4, 8, 8), fill, dtype=np.float32)
    if quality is not None:
        arrays["quality_score"] = np.asarray(quality, dtype=np.float32)
    if game_ids is not None:
        arrays["game_id"] = np.asarray(game_ids)
    if newest_game_time is not None:
        arrays["metadata"] = np.asarray({"newest_game_time": newest_game_time})
    if board_type is not None:
        arrays["board_type"] = np.asarray(board_type)
    if num_players is not None:
        arrays["num_players"] = np.asarray(num_players)
    np.savez_compressed(path, **arrays)
    return path


class _DualHeadNet(nn.Module):
    """Parameterized dual-head network (requires constructor args)."""

    def __init__(self, in_dim: int, num_actions: int):
        super().__init__()
        self.in_dim = in_dim
        self.num_actions = num_actions
        self.trunk = nn.Linear(in_dim, 8)
        self.value_head = nn.Linear(8, 1)
        self.policy_head = nn.Linear(8, num_actions)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.relu(self.trunk(x))
        return self.value_head(h), self.policy_head(h)


class _ValueOnlyNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


# =============================================================================
# npz_combiner.py regression tests
# =============================================================================


def test_combine_single_npz_sets_total_samples_and_respects_max_samples(tmp_path: Path) -> None:
    """Single-file combination must report accurate total_samples and enforce max_samples."""
    src = _write_npz(tmp_path / "hex8_2p_only.npz", n=10, fill=2.0)
    out = tmp_path / "hex8_2p_out.npz"

    res = combine_npz_files(
        [src],
        out,
        config=NPZCombinerConfig(max_samples=4),
    )
    assert res.success is True
    assert res.total_samples == 4
    with np.load(out, allow_pickle=True) as data:
        assert len(data["features"]) == 4
        assert data["metadata"].item()["sample_count"] == 4


def test_combine_npz_all_loads_fail_returns_failure_without_clobbering_output(
    tmp_path: Path,
) -> None:
    """If every NPZ load fails, combine_npz_files must return success=False and not clobber output."""
    f1 = _write_npz(tmp_path / "hex8_2p_a.npz", n=3, fill=1.0)
    out = tmp_path / "hex8_2p_combined.npz"
    out.write_bytes(b"existing-valid-content")

    with patch(
        "app.training.npz_combiner._load_single_npz",
        side_effect=lambda p, w, n: SimpleNamespace(
            path=p,
            arrays={},
            quality_scores=None,
            game_ids=None,
            n_samples=0,
            weight=w,
            error="corrupted zip",
        ),
    ):
        res = combine_npz_files([f1], out)

    assert res.success is False
    assert out.read_bytes() == b"existing-valid-content"


def test_combine_npz_metadata_roundtrip_and_naive_datetime_safety(tmp_path: Path) -> None:
    """Combined NPZ metadata must serialize newest_game_time as ISO string and re-read cleanly."""
    now_iso = datetime.now(tz=timezone.utc).isoformat()
    naive_iso = "2026-12-20T12:00:00"
    f1 = _write_npz(tmp_path / "hex8_2p_a.npz", n=2, newest_game_time=now_iso)
    f2 = _write_npz(tmp_path / "hex8_2p_b.npz", n=2, newest_game_time=naive_iso)
    out = tmp_path / "hex8_2p_combined.npz"

    res = combine_npz_files([f1, f2], out)
    assert res.success is True

    # Must not raise AttributeError on datetime.replace or TypeError on naive/aware subtraction
    meta = extract_npz_metadata(out)
    assert meta.newest_game_time is not None
    assert meta.newest_game_time.tzinfo is not None
    assert meta.age_hours is not None
    assert math.isfinite(meta.age_hours)


def test_combine_npz_prefer_fresh_duplicates_keeps_fresher_sample(tmp_path: Path) -> None:
    """prefer_fresh_duplicates=True must keep fresh file's sample even when historical is listed first."""
    old_iso = (datetime.now(tz=timezone.utc) - timedelta(hours=48)).isoformat()
    fresh_iso = datetime.now(tz=timezone.utc).isoformat()
    f_hist = _write_npz(
        tmp_path / "hex8_2p_hist.npz",
        n=2,
        fill=1.0,
        game_ids=["g1", "g2"],
        newest_game_time=old_iso,
    )
    f_fresh = _write_npz(
        tmp_path / "hex8_2p_fresh.npz",
        n=2,
        fill=9.0,
        game_ids=["g1", "g3"],
        newest_game_time=fresh_iso,
    )
    out = tmp_path / "hex8_2p_dedup.npz"

    res = combine_npz_files(
        [f_hist, f_fresh],
        out,
        config=NPZCombinerConfig(deduplicate=True, prefer_fresh_duplicates=True),
    )
    assert res.success is True
    assert res.total_samples == 3
    with np.load(out, allow_pickle=True) as data:
        gids = [str(g) for g in data["game_id"]]
        vals = data["values"]
        g1_val = float(vals[gids.index("g1")])
        assert g1_val == pytest.approx(9.0)


@pytest.mark.parametrize("key", ["game_id", "game_ids"])
def test_combine_npz_dedup_keeps_every_move_of_a_game(tmp_path: Path, key: str) -> None:
    """Dedup drops games an earlier file supplied, never later moves of the same game."""
    paths = []
    for name, fill, ids in (("a", 1.0, ["g1", "g1", "g1", "g2"]), ("b", 9.0, ["g1", "g1", "g3", "g3"])):
        path = tmp_path / f"hex8_2p_{name}.npz"
        np.savez_compressed(
            path,
            features=np.full((4, 4, 8, 8), fill, dtype=np.float32),
            values=np.full((4,), fill, dtype=np.float32),
            **{key: np.asarray(ids)},
        )
        paths.append(path)
    out = tmp_path / "out.npz"

    res = combine_npz_files(paths, out, config=NPZCombinerConfig(deduplicate=True, freshness_weight=1.0))

    assert res.success is True
    with np.load(out, allow_pickle=True) as data:
        rows = sorted(zip(map(str, data[key]), data["values"].tolist()))
    # g1 comes whole from one file only; g2 and g3 are untouched.
    g1 = {value for gid, value in rows if gid == "g1"}
    assert len(g1) == 1
    assert [gid for gid, _ in rows] == ["g1"] * (3 if g1 == {1.0} else 2) + ["g2", "g3", "g3"]


def test_calculate_freshness_weight_guards_nonpositive_halflife_and_clock_skew() -> None:
    """Freshness weight must never raise ZeroDivisionError, OverflowError, or return NaN."""
    cfg_zero_hl = NPZCombinerConfig(freshness_weight=2.0, freshness_half_life_hours=0.0)
    assert math.isfinite(_calculate_freshness_weight(10.0, cfg_zero_hl))

    cfg_normal = NPZCombinerConfig(freshness_weight=2.0, freshness_half_life_hours=1.0)
    w_future = _calculate_freshness_weight(-10000.0, cfg_normal)
    assert math.isfinite(w_future)
    assert w_future == pytest.approx(2.0)

    w_nan = _calculate_freshness_weight(float("nan"), cfg_normal)
    assert w_nan == 1.0


def test_discover_and_combine_excludes_existing_output_path(tmp_path: Path) -> None:
    """discover_and_combine_for_config must not re-ingest its own existing output_path."""
    _write_npz(tmp_path / "hex8_2p_part1.npz", n=3, fill=1.0)
    out = tmp_path / "hex8_2p_combined.npz"
    # Pre-existing combined file in the same directory
    _write_npz(out, n=100, fill=5.0)

    res = discover_and_combine_for_config("hex8_2p", out, data_dirs=[tmp_path])
    assert res.success is True
    assert res.total_samples == 3


def test_extract_npz_metadata_handles_1d_features_and_embedded_board_keys(tmp_path: Path) -> None:
    """extract_npz_metadata must not crash on 1D features and should read embedded config keys."""
    p = tmp_path / "generic_dataset.npz"
    np.savez_compressed(
        p,
        features=np.zeros((5,), dtype=np.float32),
        board_type=np.asarray("hex8"),
        num_players=np.asarray(3),
    )
    meta = extract_npz_metadata(p)
    assert meta.sample_count == 5
    assert meta.in_channels is None
    assert meta.config_key == "hex8_3p"


# =============================================================================
# checkpoint_manager.py regression tests
# =============================================================================


def test_save_best_model_artifacts_safe_for_pt_extension_and_dot_pth_dir(tmp_path: Path) -> None:
    """Versioned path derivation must handle .pt suffix and parent dirs containing '.pth'."""
    parent_dir = tmp_path / "run.pth.dir"
    parent_dir.mkdir()
    save_path = str(parent_dir / "model.pt")
    model = _ValueOnlyNet(4)
    cfg = SimpleNamespace(board_type="hex8")

    saved_paths: list[str] = []

    def _fake_save(m, path, **_kwargs):
        saved_paths.append(path)

    with patch("app.training.checkpoint_manager.save_model_checkpoint", side_effect=_fake_save):
        save_best_model_artifacts(
            model_to_save=model,
            save_path=save_path,
            config=cfg,
            num_players=2,
            epoch=0,
            train_size=10,
            avg_val_loss=0.5,
            avg_train_loss=0.4,
            checkpoint_averager=None,
        )

    assert len(saved_paths) == 2
    assert saved_paths[0] == save_path
    assert saved_paths[1] != save_path
    assert Path(saved_paths[1]).parent == parent_dir
    assert saved_paths[1].endswith(".pt")


def test_finalize_skip_averaging_keeps_best_model_file(tmp_path: Path) -> None:
    """With skip_averaging, the best model already saved at save_path must not be overwritten."""
    model = _ValueOnlyNet(4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    cfg = SimpleNamespace(board_type="hex8", epochs_per_iter=5)
    save_path = str(tmp_path / "best.pth")

    class _EarlyStopper:
        best_loss = 0.25
        best_epoch = 2
        restored = False

        def restore_best_weights(self, m: nn.Module) -> None:
            self.restored = True

    es = _EarlyStopper()
    saved_calls: list[tuple[str, dict]] = []

    with (
        patch("app.training.checkpoint_manager.save_checkpoint"),
        patch(
            "app.training.checkpoint_manager.save_model_checkpoint",
            side_effect=lambda m, p, **kw: saved_calls.append((p, kw)),
        ),
    ):
        finalize_training_checkpoints(
            model_to_save_final=model,
            optimizer=optimizer,
            config=cfg,
            checkpoint_dir=str(tmp_path),
            save_path=save_path,
            num_players=2,
            avg_val_loss=0.9,
            best_val_loss=0.8,
            best_train_loss_at_best_val=0.2,  # divergence = 3.0 > 0.5 -> overfitting
            overfit_divergence_threshold=0.5,
            prefer_best_on_overfit=True,
            early_stopper=es,
            checkpoint_averager=None,
            async_checkpointer=None,
            epoch_scheduler=None,
        )

    assert es.restored is True
    assert all(p != save_path for p, _ in saved_calls)


def test_finalize_auto_restore_wins_over_averaged_checkpoint(tmp_path: Path) -> None:
    """When the final loss is much worse than the best, the best weights are saved last."""
    model = _ValueOnlyNet(4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    cfg = SimpleNamespace(board_type="hex8", epochs_per_iter=5)
    save_path = str(tmp_path / "model.pt")

    class _Averager:
        num_stored = 3
        cleaned = False

        def get_averaged_state_dict(self):
            return model.state_dict()

        def cleanup(self):
            self.cleaned = True

    class _EarlyStopper:
        best_loss = 0.2
        best_epoch = 2
        restored = False

        def restore_best_weights(self, m: nn.Module) -> None:
            self.restored = True

    avg = _Averager()
    es = _EarlyStopper()
    saved_calls: list[tuple[str, dict]] = []

    with (
        patch("app.training.checkpoint_manager.save_checkpoint"),
        patch(
            "app.training.checkpoint_manager.save_model_checkpoint",
            side_effect=lambda m, p, **kw: saved_calls.append((p, kw)),
        ),
    ):
        finalize_training_checkpoints(
            model_to_save_final=model,
            optimizer=optimizer,
            config=cfg,
            checkpoint_dir=str(tmp_path),
            save_path=save_path,
            num_players=2,
            avg_val_loss=0.5,  # > best_loss * 1.05
            best_val_loss=0.2,
            best_train_loss_at_best_val=0.19,
            overfit_divergence_threshold=0.5,
            prefer_best_on_overfit=True,
            early_stopper=es,
            checkpoint_averager=avg,
            async_checkpointer=None,
            epoch_scheduler=None,
        )

    assert avg.cleaned is True
    assert es.restored is True
    # Averaged file, save_path with the average, then save_path with the restored best weights
    assert len(saved_calls) == 3
    assert saved_calls[2][0] == save_path
    assert saved_calls[2][1]["training_info"].get("auto_restored") is True
    assert saved_calls[0][0] == str(tmp_path / "model_averaged.pt")
    assert saved_calls[1][0] == save_path
    assert saved_calls[1][1]["training_info"].get("checkpoint_averaging") is True


def test_finalize_auto_restore_guards_missing_restore_method_and_negative_loss(tmp_path: Path) -> None:
    """Auto-restore must check hasattr(restore_best_weights) and handle negative/inf best_loss."""
    model = _ValueOnlyNet(4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    cfg = SimpleNamespace(board_type="hex8", epochs_per_iter=5)
    save_path = str(tmp_path / "model.pth")

    # Early stopper lacking restore_best_weights must not raise AttributeError
    es_no_method = SimpleNamespace(best_loss=0.2)
    with (
        patch("app.training.checkpoint_manager.save_checkpoint"),
        patch("app.training.checkpoint_manager.save_model_checkpoint"),
    ):
        finalize_training_checkpoints(
            model_to_save_final=model,
            optimizer=optimizer,
            config=cfg,
            checkpoint_dir=str(tmp_path),
            save_path=save_path,
            num_players=2,
            avg_val_loss=0.5,
            best_val_loss=0.2,
            best_train_loss_at_best_val=0.2,
            overfit_divergence_threshold=0.5,
            prefer_best_on_overfit=False,
            early_stopper=es_no_method,
            checkpoint_averager=None,
            async_checkpointer=None,
            epoch_scheduler=None,
        )

    # Negative best_loss (-1.0) with avg_val_loss=-1.02 (better!) must NOT trigger auto-restore
    class _NegEarlyStopper:
        best_loss = -1.0
        restored = False

        def restore_best_weights(self, m: nn.Module) -> None:
            self.restored = True

    es_neg = _NegEarlyStopper()
    with (
        patch("app.training.checkpoint_manager.save_checkpoint"),
        patch("app.training.checkpoint_manager.save_model_checkpoint"),
    ):
        finalize_training_checkpoints(
            model_to_save_final=model,
            optimizer=optimizer,
            config=cfg,
            checkpoint_dir=str(tmp_path),
            save_path=save_path,
            num_players=2,
            avg_val_loss=-1.02,
            best_val_loss=-1.0,
            best_train_loss_at_best_val=0.0,
            overfit_divergence_threshold=0.5,
            prefer_best_on_overfit=False,
            early_stopper=es_neg,
            checkpoint_averager=None,
            async_checkpointer=None,
            epoch_scheduler=None,
        )
    assert es_neg.restored is False


# =============================================================================
# distillation.py regression tests
# =============================================================================


def test_create_distillation_trainer_works_with_ensemble_teacher_list() -> None:
    """Passing a list of teachers must not crash DistillationTrainer.__init__ with AttributeError."""
    teachers = [_DualHeadNet(4, 5), _DualHeadNet(4, 5)]
    student = _DualHeadNet(4, 5)

    trainer = create_distillation_trainer(teacher=teachers, student=student, temperature=2.0)
    x = torch.randn(3, 4)
    losses = trainer.train_step(x)
    assert math.isfinite(losses["total"])
    assert "policy_distill" in losses


def test_distillation_config_honors_policy_temperature_and_validates_params() -> None:
    """DistillationTrainer must honor policy_temperature and reject invalid temperatures/alpha."""
    cfg = DistillationConfig(temperature=3.0, policy_temperature=5.0)
    trainer = DistillationTrainer(
        teacher_model=_DualHeadNet(4, 5),
        student_model=_DualHeadNet(4, 5),
        config=cfg,
        device=torch.device("cpu"),
    )
    assert trainer.soft_loss.temperature == 5.0

    with pytest.raises(ValueError):
        SoftTargetLoss(temperature=0.0)
    with pytest.raises(ValueError):
        SoftTargetLoss(temperature=-1.0)
    with pytest.raises(ValueError):
        DistillationConfig(value_temperature=0.0)
    with pytest.raises(ValueError):
        DistillationConfig(alpha=1.5)


def test_distillation_train_step_avoids_outer_broadcast_and_applies_alpha_to_value_targets() -> None:
    """train_step must match (N,1) value_targets without (N,N) broadcast and apply alpha consistently."""
    torch.manual_seed(0)
    teacher = _ValueOnlyNet(4)
    student = _ValueOnlyNet(4)
    cfg = DistillationConfig(temperature=2.0, alpha=0.6)
    trainer = DistillationTrainer(
        teacher_model=teacher,
        student_model=student,
        config=cfg,
        device=torch.device("cpu"),
    )

    x = torch.randn(4, 4)
    with torch.no_grad():
        s_val = student(x)  # shape (4, 1)
        t_val = teacher(x)
    # Exact match target of shape (4, 1): MSE MUST be 0.0 (outer-broadcast produces > 0!)
    value_targets = s_val.clone()
    losses = trainer.train_step(x, targets=None, value_targets=value_targets)
    assert losses["value_hard"] == pytest.approx(0.0, abs=1e-6)
    expected_soft = float(torch.nn.functional.mse_loss(s_val, t_val).item())
    # With alpha=0.6 and value_hard=0, total must be 0.6 * soft (not 1.0 * soft!)
    assert losses["total"] == pytest.approx(0.6 * expected_soft, rel=1e-5)
    assert trainer.soft_loss_sum > 0.0


def test_ensemble_teacher_validates_inputs_and_supports_module_interface() -> None:
    """EnsembleTeacher must reject empty models and invalid weights."""
    with pytest.raises(ValueError):
        EnsembleTeacher([])

    m1, m2 = _ValueOnlyNet(4), _ValueOnlyNet(4)
    with pytest.raises(ValueError):
        EnsembleTeacher([m1, m2], weights=[1.0])  # length mismatch
    with pytest.raises(ValueError):
        EnsembleTeacher([m1, m2], weights=[0.0, 0.0])  # zero sum
    with pytest.raises(ValueError):
        EnsembleTeacher([m1, m2], weights=[-1.0, 2.0])  # negative weight


def test_distill_checkpoint_ensemble_works_with_parameterized_model_and_raw_state_dict(
    tmp_path: Path,
) -> None:
    """distill_checkpoint_ensemble must support parameterized models, raw state_dicts, and reject empty paths."""
    with pytest.raises(ValueError):
        distill_checkpoint_ensemble([], _DualHeadNet(4, 5), DataLoader(TensorDataset(torch.randn(2, 4))))

    t1 = _DualHeadNet(4, 5)
    t2 = _DualHeadNet(4, 5)
    p1 = tmp_path / "t1.pth"
    p2 = tmp_path / "t2.pth"
    torch.save({"model_state_dict": t1.state_dict()}, p1)
    torch.save(t2.state_dict(), p2)  # Raw state_dict checkpoint

    student = _DualHeadNet(4, 5)
    dataset = TensorDataset(torch.randn(4, 4), torch.randint(0, 5, (4,)), torch.randn(4, 1))
    loader = DataLoader(dataset, batch_size=2)

    trained = distill_checkpoint_ensemble(
        checkpoint_paths=[p1, p2],
        student_model=student,
        dataloader=loader,
        epochs=1,
        temperature=2.0,
    )
    assert trained is student
