"""Regression tests for architecture_tracker.py and distributed_unified.py parity/integrity fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from app.training.architecture_tracker import (
    ArchitectureStats,
    ArchitectureTracker,
)
from app.training.distributed_unified import (
    AsyncSGD,
    GradientCompressor,
    UnifiedDistributedConfig,
    UnifiedDistributedTrainer,
)


class _TinyLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TestArchitectureTrackerParityFixes:
    """Tests covering live bugs in app/training/architecture_tracker.py."""

    def test_first_evaluation_below_1000_updates_best_elo(self) -> None:
        """First evaluation below default 1000.0 must set best_elo to the observed Elo."""
        stats = ArchitectureStats(architecture="v2", board_type="hex8", num_players=2)
        stats.record_evaluation(elo=850.0, training_hours=1.0, games_evaluated=20)

        assert stats.avg_elo == pytest.approx(850.0)
        assert stats.worst_elo == pytest.approx(850.0)
        assert stats.best_elo == pytest.approx(850.0)

    def test_record_evaluation_rejects_non_finite_and_clamps_variance(self) -> None:
        """record_evaluation must reject NaN/Inf Elo or hours and keep variance >= 0."""
        stats = ArchitectureStats(architecture="v5", board_type="hex8", num_players=2)
        stats.record_evaluation(elo=1400.0, training_hours=1.0, games_evaluated=10)

        with pytest.raises(ValueError, match="elo"):
            stats.record_evaluation(elo=float("nan"), training_hours=1.0, games_evaluated=10)
        with pytest.raises(ValueError, match="elo"):
            stats.record_evaluation(elo=float("inf"), training_hours=1.0, games_evaluated=10)
        with pytest.raises(ValueError, match="training_hours"):
            stats.record_evaluation(elo=1450.0, training_hours=float("nan"), games_evaluated=10)

        # Stats must remain uncorrupted
        assert stats.evaluation_count == 1
        assert stats.avg_elo == pytest.approx(1400.0)

        # Repeated large identical values must never produce negative variance from float roundoff
        for _ in range(20):
            stats.record_evaluation(elo=123456.789, training_hours=0.5, games_evaluated=5)
        assert stats.elo_variance >= 0.0

    def test_record_harness_evaluation_guards_zero_negative_and_non_finite(self) -> None:
        """record_harness_evaluation must not divide by zero or poison Elo with NaN/negative games."""
        stats = ArchitectureStats(architecture="v5", board_type="hex8", num_players=2)
        stats.record_harness_evaluation("gumbel_mcts", elo=1500.0, games=10)

        with pytest.raises(ValueError, match="games"):
            stats.record_harness_evaluation("gumbel_mcts", elo=1600.0, games=-10)
        with pytest.raises(ValueError, match="elo"):
            stats.record_harness_evaluation("gumbel_mcts", elo=float("nan"), games=10)

        # Zero games on an already-recorded harness should not divide by zero
        stats.record_harness_evaluation("policy_only", elo=1300.0, games=0)
        assert stats.get_harness_elo("policy_only") == pytest.approx(1300.0)
        assert stats.get_harness_elo("gumbel_mcts") == pytest.approx(1500.0)

    def test_compute_allocation_weights_rejects_non_positive_temperature_and_nan(
        self, tmp_path: Path
    ) -> None:
        """compute_allocation_weights must reject temperature <= 0 or NaN and handle NaN velocities."""
        tracker = ArchitectureTracker(state_path=tmp_path / "stats.json")
        tracker.record_evaluation("v4", "hex8", 2, elo=1400.0, training_hours=2.0, games_evaluated=50)
        tracker.record_evaluation("v5", "hex8", 2, elo=1600.0, training_hours=1.0, games_evaluated=50)

        with pytest.raises(ValueError, match="temperature"):
            tracker.compute_allocation_weights("hex8", 2, temperature=0.0)
        with pytest.raises(ValueError, match="temperature"):
            tracker.compute_allocation_weights("hex8", 2, temperature=-0.5)
        with pytest.raises(ValueError, match="temperature"):
            tracker.compute_allocation_weights("hex8", 2, temperature=float("nan"))

        # Non-finite velocity_weight must not produce NaN weights
        weights = tracker.compute_allocation_weights("hex8", 2, velocity_weight=float("nan"))
        assert all(math.isfinite(w) for w in weights.values())
        assert sum(weights.values()) == pytest.approx(1.0)

    def test_load_state_handles_non_dict_json_and_malformed_history(self, tmp_path: Path) -> None:
        """_load_state must gracefully ignore non-dict JSON files and malformed _elo_history entries."""
        list_json = tmp_path / "list_state.json"
        list_json.write_text("[1, 2, 3]", encoding="utf-8")
        tracker = ArchitectureTracker(state_path=list_json)
        assert tracker.get_all_stats() == []

        bad_hist_stats = ArchitectureStats.from_dict(
            {
                "architecture": "v5",
                "board_type": "hex8",
                "num_players": 2,
                "_elo_history": [[100.0, 1400.0], ["broken_entry"], [5000.0, 1500.0]],
            }
        )
        # Should not crash on malformed history entries
        vel = bad_hist_stats.compute_elo_velocity()
        assert math.isfinite(vel)

    def test_save_state_writes_atomically_via_temp_file(self, tmp_path: Path) -> None:
        """_save_state must write to a temp file and atomically replace state_path."""
        state_path = tmp_path / "arch_stats.json"
        tracker = ArchitectureTracker(state_path=state_path)

        replace_calls: list[tuple[Path, Path]] = []
        real_replace = __import__("os").replace

        def spy_replace(src, dst):
            replace_calls.append((Path(src), Path(dst)))
            return real_replace(src, dst)

        with patch("app.training.architecture_tracker.os.replace", side_effect=spy_replace):
            tracker.record_evaluation("v5", "hex8", 2, elo=1550.0, training_hours=1.5, games_evaluated=40)

        assert len(replace_calls) == 1
        src, dst = replace_calls[0]
        assert dst == state_path
        assert src != state_path
        assert not src.exists()
        data = json.loads(state_path.read_text(encoding="utf-8"))
        assert "v5:hex8_2p" in data["stats"]


class TestDistributedUnifiedParityFixes:
    """Tests covering live bugs in app/training/distributed_unified.py."""

    def test_train_step_accumulates_gradients_across_gradient_sync_every(
        self, tmp_path: Path
    ) -> None:
        """gradient_sync_every=3 must accumulate all 3 microbatch gradients before stepping."""
        torch.manual_seed(0)
        model = _TinyLinear()
        with torch.no_grad():
            model.linear.weight.zero_()

        opt = torch.optim.SGD(model.parameters(), lr=1.0)
        config = UnifiedDistributedConfig(
            world_size=1,
            rank=0,
            backend="gloo",
            gradient_sync_every=3,
            use_amp=False,
            auto_resume=False,
            checkpoint_dir=str(tmp_path / "ckpts"),
        )
        trainer = UnifiedDistributedTrainer(model, config=config, optimizer=opt)
        assert trainer.setup() is True

        # For linear y = x @ W^T and loss = y.sum(), d(loss)/dW = [x; x]
        # With 3 microbatches x0=[1,0,0,0], x1=[0,2,0,0], x2=[0,0,3,0],
        # mean accumulated grad across 3 steps is [1/3, 2/3, 3/3, 0] on each row.
        xs = [
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            torch.tensor([[0.0, 2.0, 0.0, 0.0]]),
            torch.tensor([[0.0, 0.0, 3.0, 0.0]]),
        ]

        # Steps 0 and 1 must NOT step the optimizer yet
        trainer.train_step((xs[0],), lambda out: out.sum())
        assert torch.all(model.linear.weight == 0.0)
        trainer.train_step((xs[1],), lambda out: out.sum())
        assert torch.all(model.linear.weight == 0.0)

        # Step 2 completes the 3-step window and applies the mean gradient of all 3 microbatches
        trainer.train_step((xs[2],), lambda out: out.sum())
        expected = -torch.tensor([[1.0 / 3.0, 2.0 / 3.0, 1.0, 0.0]] * 2)
        assert torch.allclose(model.linear.weight.detach(), expected, atol=1e-5)

    def test_checkpoint_cleanup_and_resume_sort_numerically_not_lexicographically(
        self, tmp_path: Path
    ) -> None:
        """Checkpoints 800, 900, 1000, 1100 must keep 900/1000/1100 and resume from 1100 (not 900)."""
        ckpt_dir = tmp_path / "ckpts"
        model = _TinyLinear()
        config = UnifiedDistributedConfig(
            world_size=1,
            rank=0,
            backend="gloo",
            use_amp=False,
            auto_resume=False,
            checkpoint_dir=str(ckpt_dir),
        )
        trainer = UnifiedDistributedTrainer(model, config=config)
        assert trainer.setup() is True

        for step in (800, 900, 1000, 1100):
            trainer._step = step
            with torch.no_grad():
                model.linear.weight.fill_(float(step))
            trainer.save_checkpoint()

        remaining = sorted(p.name for p in ckpt_dir.glob("checkpoint_*.pt"))
        assert "checkpoint_800.pt" not in remaining
        assert set(remaining) == {"checkpoint_900.pt", "checkpoint_1000.pt", "checkpoint_1100.pt"}

        # Fresh trainer with auto_resume=True must resume from step 1100 (NOT lexicographic 900!)
        resumed_model = _TinyLinear()
        resume_cfg = UnifiedDistributedConfig(
            world_size=1,
            rank=0,
            backend="gloo",
            use_amp=False,
            auto_resume=True,
            checkpoint_dir=str(ckpt_dir),
        )
        resumed = UnifiedDistributedTrainer(resumed_model, config=resume_cfg)
        assert resumed.setup() is True
        assert resumed.step == 1100
        assert torch.allclose(resumed_model.linear.weight, torch.full_like(resumed_model.linear.weight, 1100.0))

    def test_save_checkpoint_writes_atomically(self, tmp_path: Path) -> None:
        """UnifiedDistributedTrainer.save_checkpoint must write via temp file + os.replace."""
        ckpt_dir = tmp_path / "atomic_ckpts"
        model = _TinyLinear()
        config = UnifiedDistributedConfig(
            world_size=1,
            rank=0,
            backend="gloo",
            use_amp=False,
            auto_resume=False,
            checkpoint_dir=str(ckpt_dir),
        )
        trainer = UnifiedDistributedTrainer(model, config=config)
        assert trainer.setup() is True
        trainer._step = 42

        replace_calls: list[tuple[Path, Path]] = []
        real_replace = __import__("os").replace

        def spy_replace(src, dst):
            replace_calls.append((Path(src), Path(dst)))
            return real_replace(src, dst)

        with patch("app.training.distributed_unified.os.replace", side_effect=spy_replace):
            trainer.save_checkpoint()

        assert len(replace_calls) == 1
        src, dst = replace_calls[0]
        assert dst == ckpt_dir / "checkpoint_42.pt"
        assert src != dst
        assert not src.exists()

    def test_gradient_compressor_handles_empty_tensor_and_validates_ratio(self) -> None:
        """GradientCompressor must validate compression_ratio and handle 0-element tensors cleanly."""
        with pytest.raises(ValueError, match="compression_ratio"):
            GradientCompressor(compression_ratio=1.5)
        with pytest.raises(ValueError, match="compression_ratio"):
            GradientCompressor(compression_ratio=0.0)
        with pytest.raises(ValueError, match="compression_ratio"):
            GradientCompressor(compression_ratio=float("nan"))

        comp = GradientCompressor(compression_ratio=0.5, warmup_steps=0)
        grads = {
            "empty": torch.zeros(0),
            "w": torch.tensor([0.1, -5.0, 2.0, -0.5]),
        }
        compressed = comp.compress(grads)
        decompressed = comp.decompress(compressed, {"empty": (0,), "w": (4,)})
        assert decompressed["empty"].shape == (0,)
        assert decompressed["w"].shape == (4,)
        assert decompressed["w"][1].item() == pytest.approx(-5.0)
        assert decompressed["w"][2].item() == pytest.approx(2.0)

    def test_gradient_compressor_exact_warmup_step_count(self) -> None:
        """warmup_steps=1 must keep step 1 uncompressed and start compressing on step 2."""
        comp = GradientCompressor(compression_ratio=0.25, warmup_steps=1)
        g = {"w": torch.tensor([1.0, 2.0, 3.0, 4.0])}

        step1 = comp.compress(g)
        assert len(step1["w"][0]) == 4  # Warmup step 1: full tensor

        step2 = comp.compress(g)
        assert len(step2["w"][0]) == 1  # Post-warmup step 2: top-25% = 1 element

    def test_async_sgd_handles_negative_staleness_zero_decay_and_partial_params(self) -> None:
        """AsyncSGD must clamp negative staleness, guard zero total_weight, and weight partial params accurately."""
        # Negative staleness (future step) must not get weight > 1.0
        sgd = AsyncSGD(max_staleness=3, learning_rate_decay=0.5)
        sgd.push_gradients({"w": torch.tensor([10.0])}, step=5)  # future step -> staleness clamped to 0
        sgd.push_gradients({"w": torch.tensor([0.0])}, step=0)   # staleness 0
        upd = sgd.get_update()
        assert upd is not None
        # Both have staleness 0 -> equal weight -> average is 5.0 (NOT > 5.0 from 0.5**-5 = 32!)
        assert upd["w"].item() == pytest.approx(5.0)

        # Partial parameters across workers must be averaged by per-param weight sum
        sgd2 = AsyncSGD(max_staleness=3, learning_rate_decay=0.9)
        sgd2.push_gradients({"a": torch.tensor([2.0]), "b": torch.tensor([6.0])}, step=0)
        sgd2.push_gradients({"a": torch.tensor([4.0])}, step=0)  # no 'b' in second worker
        upd2 = sgd2.get_update()
        assert upd2 is not None
        assert upd2["a"].item() == pytest.approx(3.0)
        assert upd2["b"].item() == pytest.approx(6.0)

        # lr_decay == 0.0 with only stale updates must not raise ZeroDivisionError
        sgd3 = AsyncSGD(max_staleness=3, learning_rate_decay=0.0)
        sgd3._current_step = 2
        sgd3.push_gradients({"w": torch.tensor([1.0])}, step=1)
        assert sgd3.get_update() is None

    def test_config_rejects_invalid_sync_and_checkpoint_intervals(self) -> None:
        """UnifiedDistributedConfig must validate gradient_sync_every >= 1, checkpoint_interval >= 1, and rank bounds."""
        with pytest.raises(ValueError, match="gradient_sync_every"):
            UnifiedDistributedConfig(gradient_sync_every=0)
        with pytest.raises(ValueError, match="checkpoint_interval"):
            UnifiedDistributedConfig(checkpoint_interval=0)
        with pytest.raises(ValueError, match="world_size"):
            UnifiedDistributedConfig(world_size=0)
        with pytest.raises(ValueError, match="rank"):
            UnifiedDistributedConfig(world_size=2, rank=2)

    def test_setup_gloo_on_cuda_host_uses_cpu_ddp_and_disables_cuda_amp(
        self, tmp_path: Path
    ) -> None:
        """When backend='gloo' on a CUDA-capable host, DDP must NOT pass CUDA device_ids and AMP must stay off."""
        model = _TinyLinear()
        config = UnifiedDistributedConfig(
            world_size=2,
            rank=0,
            local_rank=0,
            backend="gloo",
            use_amp=True,
            use_sync_batchnorm=False,
            auto_resume=False,
            checkpoint_dir=str(tmp_path / "gloo_ckpts"),
        )
        trainer = UnifiedDistributedTrainer(model, config=config)

        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        mock_torch.device.side_effect = torch.device

        mock_dist = MagicMock()
        mock_dist.is_initialized.return_value = False

        captured_ddp_kwargs: dict = {}

        def fake_ddp(mod, **kwargs):
            captured_ddp_kwargs.update(kwargs)
            return mod

        with patch(
            "app.training.distributed_unified._get_torch_distributed",
            return_value=(mock_torch, mock_dist, fake_ddp),
        ):
            assert trainer.setup() is True

        assert captured_ddp_kwargs["device_ids"] is None
        assert captured_ddp_kwargs["output_device"] is None
        assert trainer._scaler is None

    def test_setup_skips_init_process_group_if_already_initialized(self, tmp_path: Path) -> None:
        """setup() must not re-call dist.init_process_group when process group is already initialized."""
        model = _TinyLinear()
        config = UnifiedDistributedConfig(
            world_size=2,
            rank=0,
            backend="gloo",
            use_amp=False,
            use_sync_batchnorm=False,
            auto_resume=False,
            checkpoint_dir=str(tmp_path / "reinit_ckpts"),
        )
        trainer = UnifiedDistributedTrainer(model, config=config)

        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = False
        mock_torch.device.side_effect = torch.device

        mock_dist = MagicMock()
        mock_dist.is_initialized.return_value = True

        with patch(
            "app.training.distributed_unified._get_torch_distributed",
            return_value=(mock_torch, mock_dist, lambda mod, **_kw: mod),
        ):
            assert trainer.setup() is True

        mock_dist.init_process_group.assert_not_called()
