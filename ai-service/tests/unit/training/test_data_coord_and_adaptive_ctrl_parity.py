"""RED->GREEN regression tests for data_coordinator.py and adaptive_controller.py (Wave 52)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.training import (
    adaptive_controller as ac_mod,
    data_coordinator as dc_mod,
)
from app.training.adaptive_controller import AdaptiveController, detect_elo_plateau
from app.training.data_coordinator import (
    CoordinatorConfig,
    DataCoordinatorStats,
    TrainingDataCoordinator,
)

# =============================================================================
# data_coordinator.py RED->GREEN tests
# =============================================================================


class TestDataCoordinatorParity:
    def test_module_all_exports_valid_names_including_data_coordinator_stats(self):
        """Every name in __all__ must exist on the module (CoordinatorStats was undefined F822)."""
        for name in dc_mod.__all__:
            assert hasattr(dc_mod, name), f"{name!r} listed in __all__ is missing from module"
        assert "DataCoordinatorStats" in dc_mod.__all__

    @pytest.mark.asyncio
    async def test_handle_promotion_event_refreshes_hot_buffer_without_attribute_error(self, tmp_path):
        """Production promotion must invoke existing refresh_hot_buffer() instead of failing AttributeError."""
        TrainingDataCoordinator.reset_instance()
        cfg = CoordinatorConfig(enable_quality_scoring=False, enable_sync=False, enable_auto_discovery=False)
        coord = TrainingDataCoordinator(config=cfg, selfplay_dir=tmp_path)
        (tmp_path / "canonical_square8_2p.db").touch()

        mock_buffer = MagicMock()
        mock_buffer.load_from_db.return_value = 12
        coord._hot_buffer = mock_buffer

        assert hasattr(coord, "refresh_hot_buffer")
        await coord.handle_promotion_event(
            {
                "model_id": "m_prod",
                "promotion_type": "production",
                "board_type": "square8",
                "num_players": 2,
            }
        )

        mock_buffer.load_from_db.assert_called_once()
        TrainingDataCoordinator.reset_instance()

    def test_explicit_empty_excluded_db_patterns_not_overridden_by_defaults(self, tmp_path):
        """excluded_db_patterns=() means exclude nothing; must not fall back to EXCLUDED_DB_PATTERNS."""
        TrainingDataCoordinator.reset_instance()
        cfg = CoordinatorConfig(
            enable_quality_scoring=False,
            enable_sync=False,
            enable_auto_discovery=False,
            excluded_db_patterns=(),
        )
        coord = TrainingDataCoordinator(config=cfg, selfplay_dir=tmp_path)
        (tmp_path / "square8_2p.db").touch()

        mock_buffer = MagicMock()
        mock_buffer.load_from_db.return_value = 5
        coord._hot_buffer = mock_buffer

        seen_patterns: list[tuple[str, ...] | None] = []

        def fake_exclude(_path, patterns):
            seen_patterns.append(patterns)
            return False

        with patch("app.training.data_coordinator.should_exclude_database", side_effect=fake_exclude):
            loaded = coord._load_games_from_local_dbs("square8", 2)

        assert loaded == 5
        assert seen_patterns == [()]
        TrainingDataCoordinator.reset_instance()

    @pytest.mark.asyncio
    async def test_prepare_for_training_sets_initialized_and_load_updates_last_load_time(self, tmp_path):
        TrainingDataCoordinator.reset_instance()
        cfg = CoordinatorConfig(
            enable_quality_scoring=False,
            enable_sync=False,
            enable_auto_discovery=False,
            auto_load_from_db=False,
        )
        coord = TrainingDataCoordinator(config=cfg, selfplay_dir=tmp_path)
        assert coord._initialized is False

        await coord.prepare_for_training("square8", 2, load_from_db=False)
        assert coord._initialized is True

        mock_buffer = MagicMock()
        mock_buffer.load_from_db.return_value = 7
        coord._hot_buffer = mock_buffer
        coord.load_high_quality_games(tmp_path / "a.db")
        assert coord._stats.last_load_time > 0.0
        TrainingDataCoordinator.reset_instance()

    @pytest.mark.asyncio
    async def test_promotion_callback_self_unregistration_does_not_skip_next_callback(self):
        TrainingDataCoordinator.reset_instance()
        cfg = CoordinatorConfig(enable_quality_scoring=False, enable_sync=False, enable_auto_discovery=False)
        coord = TrainingDataCoordinator(config=cfg)
        called: list[str] = []

        def cb1(_event):
            called.append("cb1")
            coord.off_promotion(cb1)

        def cb2(_event):
            called.append("cb2")

        coord.on_promotion(cb1)
        coord.on_promotion(cb1)  # duplicate must be ignored
        assert len(coord._promotion_callbacks) == 1
        coord.on_promotion(cb2)

        await coord.handle_promotion_event({"model_id": "m1", "promotion_type": "challenger"})
        assert called == ["cb1", "cb2"]
        TrainingDataCoordinator.reset_instance()

    def test_coordinator_config_validation_rejects_invalid_values(self):
        with pytest.raises(ValueError):
            CoordinatorConfig(min_quality_threshold=1.5)
        with pytest.raises(ValueError):
            CoordinatorConfig(min_quality_threshold=float("nan"))
        with pytest.raises(ValueError):
            CoordinatorConfig(hot_buffer_size=0)
        with pytest.raises(ValueError):
            CoordinatorConfig(refresh_interval_seconds=-1.0)
        with pytest.raises(ValueError):
            CoordinatorConfig(auto_discovery_target_games=0)

    def test_get_stats_sanitizes_non_finite_bridge_metrics(self):
        TrainingDataCoordinator.reset_instance()
        coord = TrainingDataCoordinator(config=CoordinatorConfig(enable_sync=False, enable_auto_discovery=False))
        mock_bridge = MagicMock()
        mock_bridge.get_stats.return_value = SimpleNamespace(
            avg_quality_score=float("nan"),
            avg_elo=float("inf"),
        )
        coord._quality_bridge = mock_bridge

        stats = coord.get_stats()
        assert isinstance(stats, DataCoordinatorStats)
        assert math.isfinite(stats.avg_quality_score)
        assert math.isfinite(stats.avg_elo)
        TrainingDataCoordinator.reset_instance()


# =============================================================================
# adaptive_controller.py RED->GREEN tests
# =============================================================================


class TestAdaptiveControllerParity:
    def test_apply_quality_penalty_ignores_nan_instead_of_maxing_to_one(self):
        """Python min(1.0, float('nan')) == 1.0 previously maxed _quality_penalty on NaN!"""
        controller = AdaptiveController()
        controller.apply_quality_penalty(0.2)
        controller.apply_quality_penalty(float("nan"))
        controller.apply_quality_penalty(float("inf"))
        controller.apply_quality_penalty(float("-inf"))
        controller.apply_quality_penalty(-0.5)
        assert controller._quality_penalty == pytest.approx(0.2)

    def test_detect_elo_plateau_returns_native_bool_handles_nan_constant_and_bad_window(self):
        # Native bool (not numpy.bool_)
        is_plateau, details = detect_elo_plateau([1500.0, 1500.0, 1500.0, 1500.0, 1500.0], window_size=5)
        assert type(is_plateau) is bool
        assert is_plateau is True
        # Constant flat line has exact linear fit => confidence should be 1.0, not 0.0
        assert details["confidence"] == pytest.approx(1.0)

        # NaN/Inf in elo_history must be filtered, not produce NaN slope
        is_p2, d2 = detect_elo_plateau([1500.0, float("nan"), 1500.0, float("inf"), 1500.0, 1500.0], window_size=4)
        assert type(is_p2) is bool
        assert is_p2 is True
        assert math.isfinite(d2["slope"])
        assert math.isfinite(d2["confidence"])

        # Invalid window_size (< 2) must raise ValueError instead of -0 slicing entire history
        with pytest.raises(ValueError, match="window_size"):
            detect_elo_plateau([1500.0, 1510.0, 1520.0], window_size=0)
        with pytest.raises(ValueError, match="window_size"):
            detect_elo_plateau([1500.0, 1510.0, 1520.0], window_size=1)

    def test_load_preserves_config_name_on_corrupt_or_non_dict_json_and_restores_plateau_flag(self, tmp_path):
        # Non-dict JSON root (e.g., list) must not raise AttributeError and must keep config_name
        list_path = tmp_path / "list.json"
        list_path.write_text("[]")
        loaded_list = AdaptiveController.load(list_path, config_name="hex8_2p")
        assert loaded_list.config_name == "hex8_2p"

        # Corrupt JSON must keep config_name override
        bad_path = tmp_path / "bad.json"
        bad_path.write_text("{corrupt")
        loaded_bad = AdaptiveController.load(bad_path, config_name="square19_4p")
        assert loaded_bad.config_name == "square19_4p"

        # Save/load roundtrip preserves _plateau_emitted and sanitizes bad quality_penalty
        good_path = tmp_path / "good.json"
        ctrl = AdaptiveController(config_name="hex8_4p")
        ctrl._plateau_emitted = True
        ctrl.save(good_path)
        data = json.loads(good_path.read_text())
        data["quality_penalty"] = 5.0
        good_path.write_text(json.dumps(data))

        reloaded = AdaptiveController.load(good_path)
        assert reloaded._plateau_emitted is True
        assert reloaded._quality_penalty == 1.0

    def test_adaptive_controller_validation_and_nan_win_rate_guards(self):
        with pytest.raises(ValueError):
            AdaptiveController(plateau_threshold=0)
        with pytest.raises(ValueError):
            AdaptiveController(min_games=300, max_games=100)
        with pytest.raises(ValueError):
            AdaptiveController(min_eval_games=300, max_eval_games=100)
        with pytest.raises(ValueError):
            AdaptiveController(base_win_rate=float("nan"))

        ctrl = AdaptiveController(min_games=50, max_games=200, min_eval_games=50, max_eval_games=200)
        with pytest.raises(ValueError, match="win_rate"):
            ctrl.record_iteration(1, float("nan"), False, 100, 50)

        # Non-finite recent_win_rate falls back to midpoint, not min_games
        assert ctrl.compute_games(recent_win_rate=float("nan")) == 125
        assert ctrl.compute_eval_games(recent_win_rate=float("nan")) == 125

    def test_setup_event_subscriptions_is_idempotent(self):
        ctrl = AdaptiveController(config_name="hex8_2p")
        mock_bus = MagicMock()
        with (
            patch.object(ac_mod, "HAS_EVENT_SYSTEM", True),
            patch.object(ac_mod, "get_event_bus", return_value=mock_bus),
        ):
            ctrl.setup_event_subscriptions()
            ctrl.setup_event_subscriptions()

        # 3 event types subscribed once each, not 6 times
        assert mock_bus.subscribe.call_count == 3

    @pytest.mark.asyncio
    async def test_boost_exploration_on_plateau_sanitizes_nan_confidence(self):
        mock_router = MagicMock()
        mock_router.publish = AsyncMock()
        with patch("app.coordination.event_router.get_router", return_value=mock_router):
            await ac_mod._boost_exploration_on_plateau("hex8_2p", {"confidence": float("nan")})

        mock_router.publish.assert_awaited_once()
        payload = mock_router.publish.call_args.args[1]
        assert math.isfinite(payload["new_value"])
        assert payload["new_value"] == pytest.approx(1.25)
        assert "nan" not in payload["reason"].lower()
