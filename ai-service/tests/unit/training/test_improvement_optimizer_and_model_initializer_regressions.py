"""Regression tests for improvement_optimizer.py and model_initializer.py."""

from __future__ import annotations

import json
import math
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from app.coordination.types import BoardType
from app.training.improvement_optimizer import (
    ImprovementOptimizer,
    ImprovementSignal,
)
from app.training.model_initializer import (
    ModelConfig,
    ModelInitializer,
    create_model_initializer,
)


class TestImprovementOptimizerRegressions:
    def test_consecutive_failures_tracked_across_failures_regressions_and_reset_on_success(
        self, tmp_path
    ):
        opt = ImprovementOptimizer(state_path=tmp_path / "state.json")
        opt.record_promotion_failure("hex8_2p", reason="failed gate")
        assert opt._state.consecutive_failures == 1
        opt.record_promotion_failure("hex8_2p", reason="failed gate")
        assert opt._state.consecutive_failures == 2
        opt.record_regression("hex8_2p", regression_type="elo_drop", severity="SEVERE")
        assert opt._state.consecutive_failures == 3
        # Case-insensitive "SEVERE" must apply 1.50x slowdown (not 1.25x moderate)
        assert opt._state.threshold_multiplier == pytest.approx(1.5, rel=0.01)

        opt.record_promotion_success("hex8_2p", elo_gain=20.0)
        assert opt._state.consecutive_failures == 0

    def test_opportunity_available_is_a_real_enum_member(self):
        assert isinstance(ImprovementSignal.OPPORTUNITY_AVAILABLE, ImprovementSignal)
        assert ImprovementSignal.OPPORTUNITY_AVAILABLE.name == "OPPORTUNITY_AVAILABLE"
        assert ImprovementSignal.OPPORTUNITY_AVAILABLE.value == "opportunity_available"

    def test_non_finite_metrics_do_not_poison_state_or_json_persistence(self, tmp_path):
        state_path = tmp_path / "state.json"
        opt = ImprovementOptimizer(state_path=state_path)
        opt.record_promotion_success("hex8_2p", elo_gain=float("nan"))
        opt.record_training_complete(
            "hex8_2p",
            duration_seconds=float("nan"),
            val_loss=float("nan"),
            calibration_ece=float("nan"),
        )
        opt.record_data_quality(parity_success_rate=float("nan"), data_quality_score=float("inf"))
        opt.record_cluster_utilization(cpu_utilization=float("nan"), gpu_utilization=float("-inf"))

        assert math.isfinite(opt._state.threshold_multiplier)
        assert math.isfinite(opt._state.avg_elo_gain_per_promotion)
        assert math.isfinite(opt._state.avg_training_duration_seconds)
        assert math.isfinite(opt._state.parity_success_rate)
        assert math.isfinite(opt._state.data_quality_score)
        assert math.isfinite(opt._state.calibration_ece)
        # Saved JSON must parse strictly without NaN/Infinity tokens
        raw = state_path.read_text(encoding="utf-8")
        assert "NaN" not in raw and "Infinity" not in raw
        parsed = json.loads(raw)
        assert isinstance(parsed, dict)

    def test_load_state_ignores_non_dict_json_and_dunder_keys(self, tmp_path):
        bad_list_path = tmp_path / "list.json"
        bad_list_path.write_text("[1, 2, 3]", encoding="utf-8")
        opt = ImprovementOptimizer(state_path=bad_list_path)
        assert opt._state.consecutive_promotions == 0

        dunder_path = tmp_path / "dunder.json"
        dunder_path.write_text(
            json.dumps({"__doc__": "injected", "consecutive_promotions": 4}),
            encoding="utf-8",
        )
        opt2 = ImprovementOptimizer(state_path=dunder_path)
        assert opt2._state.consecutive_promotions == 4
        assert opt2._state.__doc__ != "injected"

    def test_dynamic_threshold_normalizes_board_case_and_eval_interval_guards_non_positive(
        self, tmp_path
    ):
        opt = ImprovementOptimizer(state_path=tmp_path / "state.json")
        assert opt.get_dynamic_threshold("HEX8_2p") == opt.get_dynamic_threshold("hex8_2p")
        assert opt.get_evaluation_interval(0) == 0
        assert opt.get_evaluation_interval(-100) == 0


class TestModelInitializerRegressions:
    def test_create_square_v2_and_v3_models_succeed_without_module_not_found(self):
        device = torch.device("cpu")
        for ver in ("v2", "v3", "v3-flat"):
            cfg = ModelConfig(
                board_type=BoardType.SQUARE8,
                num_players=2,
                model_version=ver,
                num_res_blocks=1,
                num_filters=16,
                policy_size=7000,
            )
            res = ModelInitializer(cfg, device).create_model()
            assert isinstance(res.model, nn.Module)
            assert res.model_version == ver

    def test_create_hex_v2_and_v3_models_succeed_and_hex_v2_uses_40_channels(self):
        device = torch.device("cpu")
        cfg_v2 = ModelConfig(
            board_type=BoardType.HEX8,
            num_players=2,
            model_version="v2",
            num_res_blocks=1,
            num_filters=16,
            history_length=3,
        )
        res_v2 = ModelInitializer(cfg_v2, device).create_model()
        assert isinstance(res_v2.model, nn.Module)
        # Canonical hex v2 uses 10 base channels * (history_length + 1) = 40
        assert res_v2.model.conv1.in_channels == 40

        for ver in ("v3", "v3-flat"):
            cfg_v3 = ModelConfig(
                board_type=BoardType.HEX8,
                num_players=2,
                model_version=ver,
                num_res_blocks=1,
                num_filters=16,
                history_length=3,
            )
            res_v3 = ModelInitializer(cfg_v3, device).create_model()
            assert isinstance(res_v3.model, nn.Module)
            assert res_v3.model.conv1.in_channels == 64

    def test_create_hex_v5_heavy_large_dispatches_to_v5_heavy_large_not_v2(self):
        device = torch.device("cpu")
        cfg = ModelConfig(
            board_type=BoardType.HEX8,
            num_players=2,
            model_version="v5-heavy-large",
            detected_num_heuristics=49,
        )
        fake_model = nn.Linear(4, 2)
        fake_model.num_players = 2
        with patch(
            "app.ai.neural_net.v5_heavy_large.create_v5_heavy_large",
            return_value=fake_model,
        ) as mock_factory:
            res = ModelInitializer(cfg, device).create_model()
        assert res.model is fake_model
        mock_factory.assert_called_once()
        assert mock_factory.call_args.kwargs["board_type"] == "hex8"
        assert mock_factory.call_args.kwargs["variant"] == "large"

    def test_square_multiplayer_3p_uses_requested_player_count_and_passes_validation(self):
        device = torch.device("cpu")
        cfg = ModelConfig(
            board_type=BoardType.SQUARE8,
            num_players=3,
            multi_player=True,
            model_version="v2",
            num_res_blocks=1,
            num_filters=16,
            policy_size=7000,
        )
        res = ModelInitializer(cfg, device).create_model()
        assert res.model.num_players == 3

    def test_square_v5_gnn_enables_use_gnn_flag(self):
        device = torch.device("cpu")
        cfg = ModelConfig(
            board_type=BoardType.SQUARE8,
            num_players=2,
            model_version="v5-gnn",
            num_filters=32,
            policy_size=7000,
        )
        fake_model = nn.Linear(4, 2)
        fake_model.num_players = 2
        with patch(
            "app.ai.neural_net.v5_heavy.RingRiftCNN_v5_Heavy",
            return_value=fake_model,
        ) as mock_cls:
            res = ModelInitializer(cfg, device).create_model()
        assert res.model is fake_model
        assert mock_cls.call_args.kwargs["use_gnn"] is True

    def test_load_checkpoint_weights_supports_state_dict_key(self, tmp_path):
        device = torch.device("cpu")
        model = nn.Linear(4, 2)
        with torch.no_grad():
            model.weight.fill_(2.5)
            model.bias.fill_(1.25)

        ckpt_path = tmp_path / "ckpt_state_dict.pth"
        torch.save({"state_dict": model.state_dict(), "epoch": 3}, ckpt_path)

        fresh = nn.Linear(4, 2)
        with torch.no_grad():
            fresh.weight.zero_()
            fresh.bias.zero_()

        cfg = ModelConfig(board_type=BoardType.SQUARE8, num_players=2)
        init = ModelInitializer(cfg, device)
        init.load_checkpoint_weights(fresh, str(ckpt_path))
        assert torch.allclose(fresh.weight, torch.full_like(fresh.weight, 2.5))
        assert torch.allclose(fresh.bias, torch.full_like(fresh.bias, 1.25))

    def test_create_model_initializer_ignores_dunder_and_unknown_kwargs(self):
        init = create_model_initializer(
            board_type=BoardType.HEX8,
            num_players=2,
            device=torch.device("cpu"),
            __doc__="injected",
            unknown_param=123,
            num_res_blocks=4,
        )
        assert init.config.num_res_blocks == 4
        assert init.config.__doc__ != "injected"
