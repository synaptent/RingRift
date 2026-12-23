"""Regression tests for model_versioning.py and unified_signals.py."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from app.training.model_versioning import (
    CheckpointConfigError,
    ModelMetadata,
    ModelVersioningError,
    ModelVersionManager,
    check_checkpoint_compatibility,
    compute_state_dict_checksum,
    get_checkpoint_info,
    validate_checkpoint_for_evaluation,
)
from app.training.unified_signals import (
    TrainingUrgency,
    UnifiedSignalComputer,
)


class _DummyHex8Model(nn.Module):
    ARCHITECTURE_VERSION = "v3.1.0"

    def __init__(self):
        super().__init__()
        self.board_size = 9
        self.hex_radius = 4
        self.num_players = 2
        self.policy_size = 4500
        self.num_filters = 128
        self.num_blocks = 13
        self.linear = nn.Linear(4, 2)


class TestModelVersioningRegressions:
    def test_compute_state_dict_checksum_handles_requires_grad_and_bfloat16(self):
        """Checksum must not crash on requires_grad=True or bfloat16 tensors."""
        state_dict = {
            "w_grad": torch.ones(4, 4, dtype=torch.float32, requires_grad=True),
            "w_bf16": torch.ones(4, 4, dtype=torch.bfloat16),
        }
        checksum = compute_state_dict_checksum(state_dict)
        assert isinstance(checksum, str) and len(checksum) == 64
        # Must remain deterministic
        assert checksum == compute_state_dict_checksum(state_dict)

    def test_create_metadata_populates_top_level_board_and_tier_fields(self):
        """create_metadata must populate board_type, board_size, num_players, policy_size, memory_tier."""
        mgr = ModelVersionManager()
        model = _DummyHex8Model()
        meta = mgr.create_metadata(model)
        assert meta.board_type == "hex8"
        assert meta.board_size == 9
        assert meta.num_players == 2
        assert meta.policy_size == 4500
        assert meta.memory_tier == "v4"

    def test_load_and_inspect_handle_non_dict_or_corrupt_checkpoint_cleanly(self, tmp_path):
        """Non-dict checkpoints must raise ModelVersioningError / return clean error, not raw TypeError."""
        bad_path = tmp_path / "list_ckpt.pth"
        torch.save([1, 2, 3], bad_path)

        mgr = ModelVersionManager()
        with pytest.raises(ModelVersioningError):
            mgr.load_checkpoint(str(bad_path), strict=True)
        with pytest.raises(ModelVersioningError):
            mgr.get_metadata(str(bad_path))

        ok, reason = check_checkpoint_compatibility(str(bad_path), "SimpleModel")
        assert ok is False and "dict" in reason.lower()

        info = get_checkpoint_info(str(bad_path))
        assert info["error"] is not None

    def test_load_checkpoint_rejects_missing_state_dict_with_versioning_error(self, tmp_path):
        """Versioned checkpoint missing model_state_dict must raise ModelVersioningError, not raw KeyError."""
        bad_path = tmp_path / "missing_sd.pth"
        torch.save(
            {
                ModelVersionManager.METADATA_KEY: ModelMetadata(
                    architecture_version="v2.0.0",
                    model_class="SimpleModel",
                ).to_dict(),
            },
            bad_path,
        )
        mgr = ModelVersionManager()
        with pytest.raises(ModelVersioningError):
            mgr.load_checkpoint(str(bad_path), strict=True)

    def test_validate_checkpoint_for_evaluation_checks_metadata_fields_when_config_omits_them(
        self, tmp_path
    ):
        """Validation must catch board_type/num_players mismatch stored on ModelMetadata top-level fields."""
        ckpt_path = tmp_path / "meta_only.pth"
        meta = ModelMetadata(
            architecture_version="v3.0.0",
            model_class="HexNeuralNet_v3",
            config={},
            board_type="hex8",
            num_players=4,
        )
        torch.save(
            {
                ModelVersionManager.METADATA_KEY: meta.to_dict(),
                ModelVersionManager.STATE_DICT_KEY: {"w": torch.zeros(2)},
            },
            ckpt_path,
        )
        with pytest.raises(CheckpointConfigError):
            validate_checkpoint_for_evaluation(str(ckpt_path), board_type="square8", num_players=2)


class TestUnifiedSignalsRegressions:
    def test_record_training_started_invalidates_global_signal_cache(self):
        """Calling record_training_started() must invalidate the 5s global computation cache."""
        comp = UnifiedSignalComputer()
        before = comp.compute_signals(current_games=1000, current_elo=1500.0)
        assert before.should_train is True

        comp.record_training_started(games_count=1000)
        after = comp.compute_signals(current_games=1000, current_elo=1500.0)
        assert after.games_since_last_training == 0
        assert after.should_train is False

    def test_nan_and_inf_elo_win_rate_and_quality_do_not_poison_signals(self):
        """NaN/Inf Elo, win_rate, or quality scores must never produce NaN priority or elo_trend."""
        comp = UnifiedSignalComputer()
        comp.update_data_quality("hex8_2p", float("nan"))
        comp.record_training_completed(new_elo=float("nan"), config_key="hex8_2p")
        comp.update_config_state("hex8_2p", current_elo=float("inf"), win_rate=float("nan"))

        sig = comp.compute_signals(
            current_games=600,
            current_elo=float("nan"),
            config_key="hex8_2p",
            win_rate=float("nan"),
        )
        assert math.isfinite(sig.elo_trend)
        assert math.isfinite(sig.priority)
        assert math.isfinite(sig.data_quality_score)
        assert 0.0 <= sig.data_quality_score <= 1.0

    def test_staleness_hours_non_positive_does_not_raise_zero_division(self):
        """Config staleness_hours <= 0 must not crash compute_signals with ZeroDivisionError."""
        fake_cfg = SimpleNamespace(
            training=SimpleNamespace(
                trigger_threshold_games=500,
                min_interval_seconds=60,
                staleness_hours=0.0,
            ),
            promotion=SimpleNamespace(min_win_rate=0.45),
        )
        comp = UnifiedSignalComputer(config=fake_cfg)
        comp.record_training_started(games_count=100, config_key="square8_2p")
        comp._config_states["square8_2p"].last_training_time = datetime.now() - timedelta(hours=2)

        sig = comp.compute_signals(current_games=200, current_elo=1500.0, config_key="square8_2p")
        assert math.isfinite(sig.staleness_ratio)
        assert isinstance(sig.urgency, TrainingUrgency)

    def test_get_data_quality_score_parses_config_key_without_stripping_p_from_board_name(self):
        """config_key parsing must strip trailing 'p' only from player token, not board name."""
        captured: dict[str, object] = {}

        class _FakeManifest:
            def get_quality_distribution(self, board_type=None, num_players=None):
                captured["board_type"] = board_type
                captured["num_players"] = num_players
                return {"avg_quality_score": 0.85}

        comp = UnifiedSignalComputer()
        comp._manifest = _FakeManifest()
        score = comp.get_data_quality_score(config_key="pentagonal_3p")
        assert score == pytest.approx(0.85)
        assert captured == {"board_type": "pentagonal", "num_players": 3}
