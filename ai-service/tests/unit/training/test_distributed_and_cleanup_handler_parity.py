"""Regression tests for distributed.py and train_cleanup_handler.py parity/correctness."""

from __future__ import annotations

import math
import os
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from app.training.train_cleanup_handler import (
    CleanupConfig,
    TrainCleanupHandler,
    TrainingResult,
    build_training_result,
    create_cleanup_handler,
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from app.training.distributed import (
        DistributedConfig,
        DistributedMetrics,
        DistributedTrainer,
        get_local_rank,
        reduce_tensor,
        scale_learning_rate,
        setup_distributed,
        wrap_model_ddp,
    )


def _make_context(
    *,
    is_main_process: bool = True,
    board_type: object = "hex8",
    num_players: int = 2,
    distributed: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        is_main_process=is_main_process,
        config=SimpleNamespace(board_type=board_type),
        resolved=SimpleNamespace(num_players=num_players),
        save_path="/tmp/model.pth",
        progress=SimpleNamespace(
            best_val_loss=0.4,
            current_train_loss=0.3,
            current_val_loss=0.45,
            epochs_completed=3,
            epoch_losses=[{"epoch": 1, "loss": 0.5}],
            start_time=0.0,
            last_good_checkpoint_path="/tmp/ckpt.pth",
        ),
        enhancements_manager=None,
        async_checkpointer=None,
        heartbeat_monitor=None,
        shutdown_handler=None,
        distributed=distributed,
    )


# =============================================================================
# distributed.py Regression Tests
# =============================================================================


class TestDistributedParity:
    """Parity and correctness regressions for app.training.distributed."""

    def test_distributed_config_validates_bounds(self) -> None:
        """DistributedConfig must reject invalid rank/world_size/port/interval bounds."""
        with pytest.raises(ValueError, match="world_size"):
            DistributedConfig(world_size=0)

        with pytest.raises(ValueError, match="rank"):
            DistributedConfig(world_size=2, rank=2)

        with pytest.raises(ValueError, match="rank"):
            DistributedConfig(world_size=2, rank=-1)

        with pytest.raises(ValueError, match="local_rank"):
            DistributedConfig(local_rank=-1)

        with pytest.raises(ValueError, match="master_port"):
            DistributedConfig(master_port=0)

        with pytest.raises(ValueError, match="gradient_sync_every"):
            DistributedConfig(gradient_sync_every=0)

        with pytest.raises(ValueError, match="checkpoint_interval"):
            DistributedConfig(checkpoint_interval=-1)

        with pytest.raises(ValueError, match="bucket_cap_mb"):
            DistributedConfig(bucket_cap_mb=0)

    def test_distributed_trainer_gradient_accumulation_preserves_gradients(
        self, tmp_path: Path
    ) -> None:
        """train_step must accumulate gradients across gradient_sync_every steps without wiping them."""
        model = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.0)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

        cfg = DistributedConfig(
            world_size=1,
            rank=0,
            gradient_sync_every=2,
            checkpoint_dir=str(tmp_path),
            checkpoint_interval=0,  # 0 disables periodic checkpointing (no ZeroDivisionError)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            trainer = DistributedTrainer(model, cfg, optimizer=optimizer)

        # Simulate initialized trainer without spawning real process group
        trainer.ddp_model = model
        trainer.is_initialized = True

        # Microbatch 1: d(w*x1)/dw = [2, 0]; must NOT step yet!
        x1 = torch.tensor([[2.0, 0.0]])
        trainer.train_step((x1,), loss_fn=lambda out: out.sum())
        assert torch.allclose(model.weight.data, torch.tensor([[1.0, 1.0]]))

        # Microbatch 2: d(w*x2)/dw = [0, 4]; average grad = [1, 2]; NOW step!
        x2 = torch.tensor([[0.0, 4.0]])
        trainer.train_step((x2,), loss_fn=lambda out: out.sum())
        # w_new = [1, 1] - lr * ([2, 0] + [0, 4]) / 2 = [0, -1]
        assert torch.allclose(model.weight.data, torch.tensor([[0.0, -1.0]]))

    def test_distributed_trainer_resume_sorts_numerically_and_saves_atomically(
        self, tmp_path: Path
    ) -> None:
        """_try_resume must pick checkpoint_10000 over checkpoint_9000; save_checkpoint is atomic."""
        model = nn.Linear(2, 1, bias=False)
        cfg = DistributedConfig(
            world_size=1,
            rank=0,
            checkpoint_dir=str(tmp_path),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            trainer = DistributedTrainer(model, cfg)

        # Save step 9000 then step 10000
        with torch.no_grad():
            model.weight.fill_(9.0)
        trainer.step_count = 9000
        trainer.save_checkpoint()

        with torch.no_grad():
            model.weight.fill_(10.0)
        trainer.step_count = 10000
        trainer.save_checkpoint()

        # Verify atomic save did not corrupt existing checkpoint on mid-save failure
        target_path = tmp_path / "checkpoint_10000.pt"
        with (
            patch("app.training.distributed.torch.save", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            trainer.save_checkpoint(target_path)
        assert target_path.exists()
        assert not list(tmp_path.glob("*.tmp*"))

        # Reset weights and resume -> must load step 10000, NOT step 9000!
        with torch.no_grad():
            model.weight.fill_(0.0)
        trainer.step_count = 0
        trainer._try_resume()
        assert trainer.step_count == 10000
        assert torch.allclose(model.weight.data, torch.tensor([[10.0, 10.0]]))

    def test_distributed_trainer_setup_cleans_up_on_partial_failure_and_gloo_device_parity(
        self, tmp_path: Path
    ) -> None:
        """setup() destroys leaked process group on DDP failure and avoids CUDA ids on gloo."""
        model = nn.Linear(2, 1)
        cfg = DistributedConfig(
            world_size=2,
            rank=0,
            local_rank=0,
            backend="gloo",
            checkpoint_dir=str(tmp_path),
            auto_resume=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            trainer = DistributedTrainer(model, cfg)

        # Case 1: gloo with CUDA available -> model is on CPU, DDP must get device_ids=None
        with (
            patch("app.training.distributed.dist") as mock_dist,
            patch("app.training.distributed.DDP") as mock_ddp,
            patch.object(torch.cuda, "is_available", return_value=True),
        ):
            mock_dist.is_initialized.return_value = True
            ok = trainer.setup()
            assert ok is True
            ddp_kwargs = mock_ddp.call_args.kwargs
            assert ddp_kwargs["device_ids"] is None
            assert ddp_kwargs["output_device"] is None
            assert trainer.nodes[0].device == "cpu"

        # Case 2: DDP raises after init_process_group -> must destroy leaked process group
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            trainer2 = DistributedTrainer(nn.Linear(2, 1), cfg)
        with (
            patch("app.training.distributed.dist") as mock_dist,
            patch("app.training.distributed.DDP", side_effect=RuntimeError("ddp failed")),
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            mock_dist.is_initialized.side_effect = [False, True]
            ok = trainer2.setup()
            assert ok is False
            assert trainer2.is_initialized is False
            mock_dist.destroy_process_group.assert_called_once()

    def test_wrap_model_ddp_accepts_str_device_and_cuda_without_index(self) -> None:
        """wrap_model_ddp must normalize str devices and resolve index for bare torch.device('cuda')."""
        model = nn.Linear(2, 1)

        with (
            patch("app.training.distributed.dist") as mock_dist,
            patch("app.training.distributed.DDP") as mock_ddp,
        ):
            mock_dist.is_initialized.return_value = True
            wrap_model_ddp(model, "cpu")
            mock_ddp.assert_called_once_with(
                model,
                device_ids=None,
                output_device=None,
                find_unused_parameters=False,
                broadcast_buffers=True,
            )

        with (
            patch("app.training.distributed.dist") as mock_dist,
            patch("app.training.distributed.DDP") as mock_ddp,
            patch.object(nn.Module, "to", return_value=model),
            patch.object(torch.cuda, "current_device", return_value=3),
        ):
            mock_dist.is_initialized.return_value = True
            wrap_model_ddp(model, torch.device("cuda"))
            mock_ddp.assert_called_once_with(
                model,
                device_ids=[3],
                output_device=3,
                find_unused_parameters=False,
                broadcast_buffers=True,
            )

    def test_reduce_tensor_and_scale_lr_and_setup_validation(self) -> None:
        """reduce_tensor, scale_learning_rate, setup_distributed, get_local_rank validate inputs."""
        with patch("app.training.distributed.dist") as mock_dist:
            mock_dist.is_available.return_value = True
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 2
            mock_dist.ReduceOp.SUM = "SUM"

            with pytest.raises(ValueError, match="Unknown reduce op"):
                reduce_tensor(torch.tensor([1.0]), op="avg")

            int_tensor = torch.tensor([2, 4], dtype=torch.int64)
            mean_tensor = reduce_tensor(int_tensor, op="mean")
            assert mean_tensor.is_floating_point()
            assert torch.allclose(mean_tensor, torch.tensor([1.0, 2.0]))

        # scale_learning_rate validates scale_type even when world_size == 1, plus bounds
        with pytest.raises(ValueError, match="Unknown scale_type"):
            scale_learning_rate(0.001, world_size=1, scale_type="bogus")

        with pytest.raises(ValueError, match="world_size"):
            scale_learning_rate(0.001, world_size=0, scale_type="linear")

        with pytest.raises(ValueError, match="base_lr"):
            scale_learning_rate(float("nan"), world_size=2, scale_type="linear")

        # setup_distributed validates rank/world_size
        with patch("app.training.distributed.dist") as mock_dist:
            mock_dist.is_initialized.return_value = False
            with pytest.raises(ValueError, match="world_size"):
                setup_distributed(rank=0, world_size=0)
            with pytest.raises(ValueError, match="rank"):
                setup_distributed(rank=2, world_size=2)

        # get_local_rank handles empty env string cleanly
        with patch.dict(os.environ, {"LOCAL_RANK": "   "}):
            assert get_local_rank() == 0

    def test_distributed_metrics_guards_and_deterministic_distributed_reduction(self) -> None:
        """DistributedMetrics rejects count < 0, keeps NaN visible, sorts keys, and uses reduce_tensor."""
        metrics = DistributedMetrics()
        with pytest.raises(ValueError, match="count"):
            metrics.update("loss", 1.0, count=-1)

        metrics.update("loss", 2.0, count=0)
        assert metrics.get("loss") == 0.0  # key must exist on every rank

        metrics.update("loss", 2.0, count=1)
        assert metrics.get("loss") == pytest.approx(2.0)

        nan_metrics = DistributedMetrics()
        nan_metrics.update("loss", float("nan"), count=1)
        assert math.isnan(nan_metrics.get("loss"))

        # Add keys in unsorted order and verify deterministic sorted reduction via reduce_tensor
        metrics.update("b_metric", 4.0, count=2)
        metrics.update("a_metric", 1.0, count=1)

        reduced_values: list[float] = []

        def fake_reduce(t: torch.Tensor, op: str = "sum") -> torch.Tensor:
            reduced_values.append(float(t.item()))
            t.mul_(2.0)
            return t

        with (
            patch("app.training.distributed.is_distributed", return_value=True),
            patch("app.training.distributed.reduce_tensor", side_effect=fake_reduce) as mock_red,
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            out = metrics.reduce_all()

        assert mock_red.call_count == 6  # 3 metrics * (value + count)
        # Keys reduced in sorted order: a_metric (1,1), b_metric (8,2), loss (2,1)
        assert reduced_values == [1.0, 1.0, 8.0, 2.0, 2.0, 1.0]
        assert list(out.keys()) == ["a_metric", "b_metric", "loss"]
        assert out["a_metric"] == pytest.approx(1.0)
        assert out["b_metric"] == pytest.approx(4.0)
        assert out["loss"] == pytest.approx(2.0)


# =============================================================================
# train_cleanup_handler.py Regression Tests
# =============================================================================


class TestTrainCleanupHandlerParity:
    """Parity and correctness regressions for app.training.train_cleanup_handler."""

    def test_cleanup_honors_emit_events_false(self) -> None:
        """CleanupConfig(emit_events=False) must suppress hardened and curriculum events."""
        ctx = _make_context(is_main_process=True, board_type=SimpleNamespace(value="hex8"))
        handler = TrainCleanupHandler(CleanupConfig(emit_events=False, emit_hardened_events=True))
        mock_router = MagicMock()

        with patch("app.training.train_cleanup_handler.get_router", return_value=mock_router):
            handler.cleanup(ctx, completed_normally=True)

        mock_router.publish_sync.assert_not_called()

    def test_cleanup_distributed_calls_canonical_cleanup_distributed(self) -> None:
        """_cleanup_distributed must invoke app.training.distributed.cleanup_distributed."""
        ctx = _make_context(distributed=True)
        handler = TrainCleanupHandler(CleanupConfig(emit_events=False))

        with patch("app.training.distributed.cleanup_distributed") as mock_cleanup:
            handler.cleanup(ctx, completed_normally=True)

        mock_cleanup.assert_called_once()

    def test_emit_hardened_events_sanitizes_non_finite_and_str_board_type(self) -> None:
        """Hardened events must accept str board_type and sanitize inf/NaN losses to None."""
        ctx = _make_context(board_type="hex8", num_players=3)
        handler = TrainCleanupHandler(CleanupConfig(emit_events=True, emit_hardened_events=True))
        published: list[object] = []
        mock_router = MagicMock()
        mock_router.publish_sync.side_effect = published.append

        res_ok = TrainingResult(
            best_val_loss=float("inf"),
            final_train_loss=float("nan"),
            final_val_loss=float("-inf"),
            epochs_completed=1,
            final_policy_accuracy=0.5,
        )
        res_fail = TrainingResult(
            best_val_loss=float("nan"),
            epochs_completed=0,
        )

        with patch("app.training.train_cleanup_handler.get_router", return_value=mock_router):
            handler.cleanup(ctx, completed_normally=True, result=res_ok)
            handler.cleanup(ctx, completed_normally=False, exception=RuntimeError("boom"), result=res_fail)

        assert len(published) == 2
        ok_payload = published[0].payload
        assert ok_payload["config"] == "hex8_3p"
        assert ok_payload["board_type"] == "hex8"
        assert ok_payload["best_val_loss"] is None
        assert ok_payload["final_train_loss"] is None
        assert ok_payload["final_val_loss"] is None

        fail_payload = published[1].payload
        assert fail_payload["config"] == "hex8_3p"
        assert fail_payload["best_val_loss"] is None

    def test_emit_curriculum_update_guards_nan_and_out_of_range_accuracy(self) -> None:
        """Curriculum update must skip NaN/Inf/out-of-range accuracy and sanitize inf value_loss."""
        ctx = _make_context()
        handler = TrainCleanupHandler(CleanupConfig(emit_events=True))

        with patch("app.coordination.event_emission_helpers.safe_emit_event") as mock_emit:
            handler._emit_curriculum_update(
                ctx,
                TrainingResult(final_policy_accuracy=float("inf"), final_val_loss=0.3),
                "hex8_2p",
            )
            handler._emit_curriculum_update(
                ctx,
                TrainingResult(final_policy_accuracy=1.5, final_val_loss=0.3),
                "hex8_2p",
            )
            mock_emit.assert_not_called()

            handler._emit_curriculum_update(
                ctx,
                TrainingResult(final_policy_accuracy=0.85, final_val_loss=float("inf")),
                "hex8_2p",
            )
            mock_emit.assert_called_once()
            payload = mock_emit.call_args.args[1]
            assert math.isfinite(payload["new_weight"])
            assert payload["value_loss"] is None

    def test_cleanup_isolates_step_failures_so_all_teardown_steps_run(self) -> None:
        """An exception in an early cleanup step must never abort later teardown steps."""
        ctx = _make_context(distributed=True)
        ctx.enhancements_manager = MagicMock()
        ctx.enhancements_manager.get_reanalysis_stats.side_effect = RuntimeError("stats boom")
        ctx.async_checkpointer = MagicMock()
        ctx.async_checkpointer.shutdown.side_effect = TimeoutError("flush timeout")
        ctx.heartbeat_monitor = MagicMock()
        ctx.heartbeat_monitor.stop.side_effect = OSError("pipe closed")
        ctx.shutdown_handler = MagicMock()

        handler = TrainCleanupHandler(CleanupConfig(emit_events=False))
        with patch("app.training.distributed.cleanup_distributed") as mock_cleanup:
            result = handler.cleanup(ctx, completed_normally=True)

        assert result.completed_normally is True
        ctx.shutdown_handler.teardown.assert_called_once()
        ctx.enhancements_manager.stop_background_services.assert_called_once()
        mock_cleanup.assert_called_once()

    def test_enhancement_summaries_handle_none_and_missing_keys_independently(self) -> None:
        """Broken reanalysis stats must not crash or prevent distillation stats processing."""
        ctx = _make_context()
        ctx.enhancements_manager = MagicMock()
        ctx.enhancements_manager.get_reanalysis_stats.return_value = {
            "enabled": True,
            "positions_reanalyzed": 5,
            "blend_ratio": None,  # Missing games_reanalyzed, None blend_ratio
        }
        ctx.enhancements_manager.get_distillation_stats.return_value = {
            "enabled": True,
            "last_distillation_epoch": 2,
            "available_teachers": 3,
            "temperature": 2.0,
        }

        handler = TrainCleanupHandler(CleanupConfig(emit_events=False))
        with patch("app.training.train_cleanup_handler.logger") as mock_logger:
            handler._log_enhancement_summaries(ctx)
            assert any(
                "Distillation Summary" in str(call)
                for call in mock_logger.info.call_args_list
            )

        ctx.enhancements_manager.get_reanalysis_stats.return_value = None
        payload: dict[str, object] = {}
        handler._add_enhancement_stats_to_payload(ctx, payload)
        assert "distillation" in payload
        assert "reanalysis" not in payload

    def test_result_duration_clamping_defensive_copies_and_factory_helpers(self) -> None:
        """Durations clamp >= 0 (0.0 if start_time==0), epoch_losses copied, factory safe."""
        ctx = _make_context()
        handler = create_cleanup_handler(
            emit_events=False,
            stop_heartbeat=False,
            __doc__="should_be_ignored",
        )
        assert handler.config.emit_events is False
        assert handler.config.stop_heartbeat is False

        built = handler.build_result(ctx)
        assert built.duration_seconds == 0.0
        built.epoch_losses.append({"epoch": 99, "loss": 9.9})
        assert len(ctx.progress.epoch_losses) == 1  # Defensive copy!

        res_dict = built.to_dict()
        res_dict["epoch_losses"].clear()
        assert len(built.epoch_losses) == 2  # Defensive copy!

        # Future start_time (clock skew) clamps to 0.0
        skewed = handler.cleanup(ctx, completed_normally=True, start_time=time.time() + 60.0)
        assert skewed.duration_seconds == 0.0

        # build_training_result forwards exception and copies epoch_losses
        src_losses = [{"epoch": 1, "loss": 0.4}]
        err = ValueError("bad batch")
        built2 = build_training_result(
            best_val_loss=0.4,
            final_train_loss=0.3,
            final_val_loss=0.4,
            epochs_completed=1,
            epoch_losses=src_losses,
            exception=err,
        )
        assert built2.exception is err
        src_losses.clear()
        assert len(built2.epoch_losses) == 1
