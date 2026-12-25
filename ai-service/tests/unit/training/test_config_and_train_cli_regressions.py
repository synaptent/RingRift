"""Regression tests for app.training.config and app.training.train_cli."""

from __future__ import annotations

import asyncio
import math
import os
import warnings
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import numpy as np
import pytest

from app.models import BoardType
from app.training.config import (
    GpuScalingConfig,
    TrainConfig,
    TrainingPipelineConfig,
    _scale_batch_size_for_gpu,
    get_model_version_for_board,
)
from app.training.train_cli import (
    _preflight_cluster_check,
    main as train_cli_main,
)


class TestConfigRegressions:
    def test_gpu_scaling_from_env_rejects_nan_non_positive_and_float_for_int(self):
        env = {
            "RINGRIFT_GPU_TARGET_MEMORY_FRACTION": "nan",
            "RINGRIFT_GPU_SAFE_MODE_MEMORY_FRACTION": "1.5",
            "RINGRIFT_GPU_MAX_BATCH_SIZE": "1024.5",
            "RINGRIFT_GPU_GH200_BATCH_MULTIPLIER": "0",
            "RINGRIFT_GPU_RESERVED_MEMORY_GB": "-4.0",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = GpuScalingConfig.from_env()
        assert cfg.target_memory_fraction == 0.50
        assert cfg.safe_mode_memory_fraction == 0.35
        assert cfg.max_batch_size == 16384
        assert cfg.gh200_batch_multiplier == 40
        assert cfg.reserved_memory_gb == 8.0

        # Scientific notation float without decimal point must parse cleanly
        with patch.dict(os.environ, {"RINGRIFT_GPU_TARGET_MEMORY_FRACTION": "5e-1"}, clear=False):
            cfg2 = GpuScalingConfig.from_env()
        assert cfg2.target_memory_fraction == pytest.approx(0.5)

    def test_scale_batch_size_for_gpu_never_returns_zero_or_divides_by_zero(self):
        cfg = GpuScalingConfig(reserved_memory_gb=8.0)
        with patch("app.training.config._get_gpu_memory_gb", return_value=8.0):
            scaled = _scale_batch_size_for_gpu(64, config=cfg)
        assert scaled >= 1

        bad_cfg = GpuScalingConfig(mem_per_sample_small_policy_mb=0.0)
        with patch("app.training.config._get_gpu_memory_gb", return_value=24.0):
            scaled2 = _scale_batch_size_for_gpu(64, policy_size=5000, config=bad_cfg)
        assert scaled2 >= 1

    def test_train_config_preserves_custom_directories_and_rejects_bool_num_players(self, tmp_path):
        d_dir = str(tmp_path / "custom_data")
        m_dir = str(tmp_path / "custom_models")
        l_dir = str(tmp_path / "custom_logs")
        cfg = TrainConfig(data_dir=d_dir, model_dir=m_dir, log_dir=l_dir)
        assert cfg.data_dir == d_dir
        assert cfg.model_dir == m_dir
        assert cfg.log_dir == l_dir

        with pytest.raises(ValueError, match="num_players"):
            TrainConfig(num_players=cast(Any, True))

    def test_get_model_version_for_board_passes_board_value_not_enum_repr(self, tmp_path):
        npz_path = tmp_path / "hex8.npz"
        np.savez(npz_path, features=np.zeros((4, 40, 9, 9), dtype=np.float32))
        seen: list[str] = []

        def fake_detect(in_ch, board_str, **kw):
            seen.append(board_str)
            return "v2"

        with patch(
            "app.training.encoder_registry.detect_model_version_from_channels",
            side_effect=fake_detect,
        ):
            ver = get_model_version_for_board(BoardType.HEX8, data_path=str(npz_path))
        assert ver == "v2"
        assert seen == ["hex8"]

    def test_pipeline_config_for_board_type_propagates_num_players(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            cfg = TrainingPipelineConfig.for_board_type(BoardType.HEX8, num_players=4)
        assert cfg.train.num_players == 4
        assert cfg.experiment_name == "hex8_4p"

    def test_pipeline_config_from_env_honors_num_players_and_guards_invalid_values(self):
        env = {
            "RINGRIFT_BOARD_TYPE": "  hex8  ",
            "RINGRIFT_NUM_PLAYERS": "3",
            "RINGRIFT_LEARNING_RATE": "nan",
            "RINGRIFT_BATCH_SIZE": "-16",
            "RINGRIFT_EPOCHS": "0",
        }
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            with patch.dict(os.environ, env, clear=False):
                cfg = TrainingPipelineConfig.from_env()
        assert cfg.train.board_type == BoardType.HEX8
        assert cfg.train.num_players == 3
        assert math.isfinite(cfg.train.learning_rate) and cfg.train.learning_rate > 0
        assert cfg.train.batch_size > 0
        assert cfg.train.epochs_per_iter > 0

    def test_pipeline_config_from_dict_no_mutation_unknown_keys_enum_and_empty_yaml(self, tmp_path):
        payload = {
            "train": {"board_type": BoardType.HEX8, "epochs_per_iter": 15},
            "gpu": {"max_batch_size": 2048, "unknown_future_field": 123},
            "data": {"val_split": 0.2, "extra_key": True},
        }
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            cfg = TrainingPipelineConfig._from_dict(payload)
        assert cfg.train.board_type == BoardType.HEX8
        assert cfg.gpu.max_batch_size == 2048
        assert cfg.data.val_split == 0.2

        # Must not mutate caller dict when board_type is a string
        payload_str = {"train": {"board_type": "hex8"}}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            cfg2 = TrainingPipelineConfig._from_dict(payload_str)
        assert cfg2.train.board_type == BoardType.HEX8
        assert payload_str["train"]["board_type"] == "hex8"

        empty_yaml = tmp_path / "empty.yaml"
        empty_yaml.write_text("# empty\n", encoding="utf-8")
        with pytest.raises(ValueError, match=r"mapping|dictionary|empty"):
            TrainingPipelineConfig.load(str(empty_yaml))

    def test_pipeline_config_validate_catches_non_finite_lr_and_bad_batch_or_split(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            cfg = TrainingPipelineConfig()
        cfg.train.learning_rate = float("nan")
        cfg.train.batch_size = 0
        cfg.data.val_split = 1.5
        issues = cfg.validate()
        assert any("learning_rate" in msg for msg in issues)
        assert any("batch_size" in msg for msg in issues)
        assert any("val_split" in msg for msg in issues)


class TestTrainCliRegressions:
    def test_main_propagates_num_players_and_guards_adaptive_intensity_zero_epochs(self, tmp_path):
        captured: dict = {}

        def fake_train_model(**kwargs):
            captured.update(kwargs)

        fake_accel = MagicMock()
        fake_accel.get_training_intensity.return_value = {
            "intensity": "reduced",
            "epochs_multiplier": 0.1,  # 1 * 0.1 -> int(0.1) == 0 without clamp!
            "learning_rate_multiplier": float("nan"),  # NaN must be ignored!
        }

        data_file = tmp_path / "d.npz"
        data_file.write_bytes(b"x")
        cli_argv = [
            "--board-type", "hex8",
            "--num-players", "4",
            "--epochs", "1",
            "--learning-rate", "0.001",
            "--data-path", str(data_file),
            "--save-path", str(tmp_path / "m.pth"),
            "--model-version", "v2",
        ]
        ending = MagicMock()
        with (
            patch("app.training.train_cli.parse_args", return_value=__import__("app.training.train_cli", fromlist=["parse_args"]).parse_args(cli_argv)),
            patch("app.training.train.train_model", side_effect=fake_train_model),
            patch("app.training.feedback_accelerator.get_feedback_accelerator", return_value=fake_accel),
            patch("app.coordination.event_router.send_only", ending.stop_reading_events),
            patch("os._exit", ending.exit),
        ):
            train_cli_main()

        # The exit skips all exit hooks, so the run has to stop reading before it
        assert ending.mock_calls == [call.stop_reading_events(), call.exit(0)]
        cfg = captured["config"]
        assert cfg.num_players == 4
        assert cfg.epochs_per_iter >= 1
        assert math.isfinite(cfg.learning_rate) and cfg.learning_rate == pytest.approx(0.001)

    def test_main_hyperparameter_event_accepts_config_key_rejects_bool_nan_and_unsubscribes(
        self, tmp_path
    ):
        captured: dict = {}
        unsubscribed: list[tuple[str, object]] = []

        class FakeBus:
            def subscribe(self, event_name, callback):
                # Immediately deliver both a valid config_key update and an invalid bool/NaN update
                callback({"config_key": "hex8_2p", "parameter": "learning_rate", "new_value": 0.002})
                callback({"config_key": "hex8_2p", "parameter": "batch_size", "new_value": True})
                callback({"config_key": "hex8_2p", "parameter": "epoch_multiplier", "new_value": float("nan")})

            def unsubscribe(self, event_name, callback):
                unsubscribed.append((event_name, callback))

        accelerator = MagicMock()
        accelerator.get_training_intensity.return_value = {}
        data_file = tmp_path / "d.npz"
        data_file.write_bytes(b"x")
        cli_argv = [
            "--board-type", "hex8",
            "--num-players", "2",
            "--epochs", "5",
            "--batch-size", "64",
            "--learning-rate", "0.001",
            "--data-path", str(data_file),
            "--save-path", str(tmp_path / "m.pth"),
            "--model-version", "v2",
        ]
        with (
            patch("app.training.train_cli.parse_args", return_value=__import__("app.training.train_cli", fromlist=["parse_args"]).parse_args(cli_argv)),
            patch("app.training.train.train_model", side_effect=lambda **kw: captured.update(kw)),
            patch("app.coordination.event_router.get_event_bus", return_value=FakeBus()),
            # Saved training state on this machine must not change the expected epochs.
            patch("app.training.feedback_accelerator.get_feedback_accelerator", return_value=accelerator),
            patch("os._exit"),
        ):
            train_cli_main()

        cfg = captured["config"]
        assert cfg.learning_rate == pytest.approx(0.002)
        assert cfg.batch_size == 64  # bool True must NOT overwrite batch_size!
        assert cfg.epochs_per_iter == 5  # NaN epoch_multiplier must NOT crash/corrupt!
        assert len(unsubscribed) == 1
        assert unsubscribed[0][0] == "HYPERPARAMETER_UPDATED"

    def test_preflight_cluster_check_works_inside_running_event_loop_and_normalizes_board(self):
        mock_registry = MagicMock()
        mock_registry.get_cluster_status.side_effect = [
            {"hex8_2p": {"local": 100, "cluster": 5000, "owc": 0, "s3": 0, "total": 5100}},
            {"hex8_2p": {"local": 5100, "cluster": 5000, "owc": 0, "s3": 0, "total": 5100}},
        ]
        mock_facade = MagicMock()
        mock_facade.trigger_priority_sync = AsyncMock(return_value=SimpleNamespace(success=True))

        async def _call_inside_loop():
            with (
                patch("app.distributed.data_catalog.get_data_registry", return_value=mock_registry),
                patch("app.coordination.sync_facade.get_sync_facade", return_value=mock_facade),
            ):
                return _preflight_cluster_check(
                    board_type="  HEX8 ",
                    num_players=2,
                    sync_threshold=5000,
                    sync_timeout=-5.0,
                )

        result = asyncio.run(_call_inside_loop())
        assert result["sync_triggered"] is True
        assert result["sync_completed"] is True
        assert result["local"] == 5100
