"""Regression tests for export_core and train_loop_executor."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.training.export_core import (
    NPZDatasetWriter,
    compute_multi_player_values,
    encode_state_with_history,
    value_from_final_ranking,
)
from app.training.train_loop_executor import (
    ExecutorConfig,
    TrainLoopExecutor,
)

# ---------------------------------------------------------------------------
# export_core tests (6)
# ---------------------------------------------------------------------------


def test_ranking_and_multiplayer_values_return_zero_for_draw_winner_zero() -> None:
    players = [
        SimpleNamespace(player_number=1, eliminated_rings=5, territory_spaces=10),
        SimpleNamespace(player_number=2, eliminated_rings=2, territory_spaces=4),
    ]
    draw_state = SimpleNamespace(winner=0, players=players)

    assert value_from_final_ranking(draw_state, perspective=1, num_players=2) == 0.0
    assert value_from_final_ranking(draw_state, perspective=2, num_players=2) == 0.0
    assert compute_multi_player_values(draw_state, num_players=2) == [0.0, 0.0, 0.0, 0.0]


def test_ranking_and_multiplayer_values_always_rank_canonical_winner_first() -> None:
    # P2 won via LPS/territory even though P1 eliminated more rings.
    players = [
        SimpleNamespace(player_number=1, eliminated_rings=9, territory_spaces=2),
        SimpleNamespace(player_number=2, eliminated_rings=3, territory_spaces=8),
        SimpleNamespace(player_number=3, eliminated_rings=1, territory_spaces=1),
    ]
    state = SimpleNamespace(winner=2, players=players)

    assert value_from_final_ranking(state, perspective=2, num_players=3) == pytest.approx(1.0)
    assert value_from_final_ranking(state, perspective=1, num_players=3) == pytest.approx(0.0)
    assert value_from_final_ranking(state, perspective=3, num_players=3) == pytest.approx(-1.0)
    assert compute_multi_player_values(state, num_players=3) == pytest.approx(
        [0.0, 1.0, -1.0, 0.0]
    )


def test_tied_losers_share_an_averaged_value_in_both_exporters() -> None:
    from app.training.parallel_encoding import (
        _compute_multi_player_values,
        _value_from_final_ranking,
    )

    players = [
        SimpleNamespace(player_number=1, eliminated_rings=4, territory_spaces=2),
        SimpleNamespace(player_number=2, eliminated_rings=4, territory_spaces=2),
        SimpleNamespace(player_number=3, eliminated_rings=1, territory_spaces=9),
        SimpleNamespace(player_number=4, eliminated_rings=0, territory_spaces=0),
    ]
    state = SimpleNamespace(winner=3, players=players)
    expected = [0.0, 0.0, 1.0, -1.0]

    assert compute_multi_player_values(state, num_players=4) == pytest.approx(expected)
    assert _compute_multi_player_values(state, num_players=4) == pytest.approx(expected)
    for seat, value in enumerate(expected, start=1):
        assert value_from_final_ranking(state, seat, 4) == pytest.approx(value)
        assert _value_from_final_ranking(state, seat, 4) == pytest.approx(value)


def test_encode_state_with_history_rejects_negative_history_length() -> None:
    dummy_encoder = SimpleNamespace(
        _extract_features=lambda _state: (
            np.ones((2, 4, 4), dtype=np.float32),
            np.zeros((3,), dtype=np.float32),
        )
    )
    with pytest.raises(ValueError, match="history_length"):
        encode_state_with_history(dummy_encoder, SimpleNamespace(), [], history_length=-1)


def test_npz_writer_save_rejects_mismatched_sample_counts(tmp_path: Path) -> None:
    out = tmp_path / "mismatch.npz"
    with pytest.raises(ValueError, match="Sample count mismatch"):
        NPZDatasetWriter.save(
            out,
            features=np.zeros((3, 4, 4, 4), dtype=np.float32),
            globals_=np.zeros((2, 5), dtype=np.float32),
            values=np.zeros((3,), dtype=np.float32),
            policy_indices=np.zeros((3, 2), dtype=np.int32),
            policy_values=np.zeros((3, 2), dtype=np.float32),
            board_type="square8",
            board_size=8,
        )


def test_npz_writer_save_same_second_archive_avoids_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.training.export_core.time.strftime", lambda _fmt: "20261222_070000")
    out = tmp_path / "dataset.npz"

    def _save(val: float) -> None:
        NPZDatasetWriter.save(
            out,
            features=np.full((1, 4, 4, 4), val, dtype=np.float32),
            globals_=np.zeros((1, 5), dtype=np.float32),
            values=np.array([val], dtype=np.float32),
            policy_indices=np.zeros((1, 2), dtype=np.int32),
            policy_values=np.zeros((1, 2), dtype=np.float32),
            board_type="square8",
            board_size=8,
            archive_existing=True,
        )

    _save(1.0)
    _save(2.0)
    _save(3.0)

    archives = sorted(tmp_path.glob("dataset.archived_20261222_070000*.npz"))
    assert len(archives) == 2


def test_npz_writer_append_preserves_encoder_metadata_and_in_channels(tmp_path: Path) -> None:
    out = tmp_path / "v3.npz"
    NPZDatasetWriter.save(
        out,
        features=np.zeros((2, 64, 4, 4), dtype=np.float32),
        globals_=np.zeros((2, 5), dtype=np.float32),
        values=np.ones((2,), dtype=np.float32),
        policy_indices=np.zeros((2, 2), dtype=np.int32),
        policy_values=np.zeros((2, 2), dtype=np.float32),
        board_type="hex8",
        board_size=9,
        encoder_version="v3",
        encoding_version="2025.12",
        hex_validity_checked=True,
        in_channels=64,
    )

    total = NPZDatasetWriter.append(
        out,
        features=np.ones((1, 64, 4, 4), dtype=np.float32),
        globals_=np.zeros((1, 5), dtype=np.float32),
        values=np.array([-1.0], dtype=np.float32),
        policy_indices=np.zeros((1, 2), dtype=np.int32),
        policy_values=np.zeros((1, 2), dtype=np.float32),
    )
    assert total == 3
    loaded = NPZDatasetWriter.load(out)
    assert str(loaded["encoder_version"]) == "v3"
    assert int(loaded["in_channels"]) == 64
    assert str(loaded["encoding_version"]) == "2025.12"
    assert bool(loaded["hex_validity_checked"]) is True


# ---------------------------------------------------------------------------
# train_loop_executor tests (6)
# ---------------------------------------------------------------------------


def _make_stub_context(epochs: int = 2) -> SimpleNamespace:
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    progress = SimpleNamespace(
        epoch=0,
        epochs_completed=0,
        epoch_losses=[],
        last_good_checkpoint_path="",
    )
    return SimpleNamespace(
        config=SimpleNamespace(epochs=epochs),
        resolved=SimpleNamespace(checkpoint_dir="/tmp"),
        progress=progress,
        train_sampler=None,
        is_main_process=True,
        model=model,
        optimizer=optimizer,
        train_loader=SimpleNamespace(dataset=[0, 1]),
        val_loader=None,
        device=torch.device("cpu"),
        grad_scaler=None,
        amp_enabled=False,
        amp_dtype=torch.float32,
        distributed=False,
        epoch_scheduler=None,
        plateau_scheduler=None,
        save_path="/tmp/best.pt",
        create_epoch_context=lambda: SimpleNamespace(),
    )


def test_executor_config_validates_positive_intervals() -> None:
    with pytest.raises(ValueError, match="validate_every_n_epochs"):
        ExecutorConfig(validate_every_n_epochs=0)
    with pytest.raises(ValueError, match="log_interval"):
        ExecutorConfig(log_interval=-5)
    with pytest.raises(ValueError, match="checkpoint_interval"):
        ExecutorConfig(checkpoint_interval=0)


def test_executor_run_handles_zero_epochs_without_index_error() -> None:
    ctx = _make_stub_context(epochs=0)
    executor = TrainLoopExecutor(ctx, ExecutorConfig(emit_events=False))
    completed_called = []
    executor._post_epoch_handler = SimpleNamespace(
        handle_epoch_end=lambda **_kw: SimpleNamespace(should_stop=False, stop_reason=""),
        handle_training_complete=lambda **_kw: completed_called.append(True),
    )
    executor._cleanup_handler = SimpleNamespace(
        cleanup=lambda **kw: kw["result"],
    )

    result = executor.run()
    assert result.completed_normally is True
    assert result.epochs_completed == 0
    assert completed_called == []


def test_executor_run_propagates_early_stopped_flag_to_result() -> None:
    ctx = _make_stub_context(epochs=5)
    executor = TrainLoopExecutor(ctx, ExecutorConfig(emit_events=False))
    executor._run_epoch = lambda epoch: {
        "epoch": epoch + 1,
        "train_loss": 0.5,
        "val_loss": 0.4,
        "policy_accuracy": 0.5,
        "policy_loss": 0.3,
        "value_loss": 0.2,
        "lr": 0.01,
        "train_batches": 1,
        "epoch_duration": 0.1,
        "samples_per_second": 10.0,
    }
    executor._post_epoch_handler = SimpleNamespace(
        handle_epoch_end=lambda **_kw: SimpleNamespace(should_stop=True, stop_reason="patience"),
        handle_training_complete=lambda **_kw: None,
    )
    executor._cleanup_handler = SimpleNamespace(
        cleanup=lambda **kw: kw["result"],
    )

    result = executor.run()
    assert result.early_stopped is True
    assert result.epochs_completed == 1


def test_executor_run_passes_unexpected_exception_to_cleanup() -> None:
    ctx = _make_stub_context(epochs=2)
    executor = TrainLoopExecutor(ctx, ExecutorConfig(emit_events=False))

    def boom(_epoch: int) -> dict[str, float]:
        raise TypeError("unexpected tensor type")

    executor._run_epoch = boom
    seen: dict[str, object] = {}
    executor._cleanup_handler = SimpleNamespace(
        cleanup=lambda **kw: seen.update(kw) or kw["result"],
    )

    with pytest.raises(TypeError, match="unexpected tensor type"):
        executor.run()
    assert isinstance(seen.get("exception"), TypeError)
    assert seen.get("completed_normally") is False


def test_executor_ignores_nan_val_loss_in_best_val_loss_and_plateau_scheduler() -> None:
    ctx = _make_stub_context(epochs=2)
    stepped: list[float] = []
    ctx.plateau_scheduler = SimpleNamespace(step=lambda v: stepped.append(v))
    executor = TrainLoopExecutor(ctx, ExecutorConfig(emit_events=False))
    executor._epoch_losses = [
        {"train_loss": 0.8, "val_loss": float("nan")},
        {"train_loss": 0.6, "val_loss": 0.42},
    ]

    result = executor._build_result(completed_normally=True)
    assert result.best_val_loss == pytest.approx(0.42)

    executor._step_schedulers(ctx, float("nan"))
    assert stepped == []
    executor._step_schedulers(ctx, 0.42)
    assert stepped == [0.42]


def test_executor_honors_validate_every_n_epochs_and_clamps_clock_skew(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _make_stub_context(epochs=3)
    executor = TrainLoopExecutor(
        ctx,
        ExecutorConfig(validate_every_n_epochs=2, emit_events=False, log_epoch_summary=False),
    )
    val_calls: list[int] = []
    executor._train_one_epoch = lambda _ec, _ep: {
        "train_loss": 0.5,
        "policy_loss": 0.3,
        "value_loss": 0.2,
        "batches": 1,
    }
    executor._validate_one_epoch = lambda _ec, ep: (
        val_calls.append(ep) or {"val_loss": 0.4, "policy_accuracy": 0.8}
    )

    # Simulate backward wall-clock jump during epoch 0
    times = iter([1000.0, 900.0, 1001.0, 1002.0])
    monkeypatch.setattr("app.training.train_loop_executor.time.time", lambda: next(times))

    res0 = executor._run_epoch(0)  # epoch 1 of 3 -> skip validation
    res1 = executor._run_epoch(1)  # epoch 2 of 3 -> validate!
    assert val_calls == [1]
    assert res0["epoch_duration"] == 0.0
    assert res1["val_loss"] == pytest.approx(0.4)
