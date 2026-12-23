"""Regression tests for training_triggers.py and model_preservation.py parity/correctness."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app.training.model_preservation import (
    ModelPreservationService,
    PreservationConfig,
    PreservedModel,
)
from app.training.training_triggers import (
    TrainingTriggers,
    TriggerConfig,
    TriggerDecision,
    reset_training_triggers,
)

# =============================================================================
# training_triggers.py Regression Tests
# =============================================================================


class TestTrainingTriggersParity:
    """Parity and correctness regressions for app.training.training_triggers."""

    def teardown_method(self) -> None:
        reset_training_triggers()

    def test_trigger_config_validates_bounds(self) -> None:
        """TriggerConfig must reject non-positive thresholds, negative weights, and NaN."""
        with pytest.raises(ValueError, match="freshness_threshold"):
            TriggerConfig(freshness_threshold=0)

        with pytest.raises(ValueError, match="staleness_hours"):
            TriggerConfig(staleness_hours=0.0)

        with pytest.raises(ValueError, match="min_win_rate"):
            TriggerConfig(min_win_rate=1.5)

        with pytest.raises(ValueError, match="min_win_rate"):
            TriggerConfig(min_win_rate=float("nan"))

        with pytest.raises(ValueError, match="min_interval_minutes"):
            TriggerConfig(min_interval_minutes=-1.0)

        with pytest.raises(ValueError, match="max_concurrent_training"):
            TriggerConfig(max_concurrent_training=0)

        with pytest.raises(ValueError, match="bootstrap_threshold"):
            TriggerConfig(bootstrap_threshold=0)

        with pytest.raises(ValueError, match="freshness_weight"):
            TriggerConfig(freshness_weight=-0.5)

    def test_record_training_complete_updates_local_elo_and_rejects_invalid_inputs(self) -> None:
        """record_training_complete must update local current_elo and reject negative/NaN args."""
        triggers = TrainingTriggers()
        triggers._signal_computer = MagicMock()

        with pytest.raises(ValueError, match="games_at_training"):
            triggers.record_training_complete("hex8_2p", games_at_training=-1)

        with pytest.raises(ValueError, match="new_elo"):
            triggers.record_training_complete("hex8_2p", games_at_training=100, new_elo=float("nan"))

        triggers.record_training_complete("hex8_2p", games_at_training=500, new_elo=1680.0)
        state = triggers.get_config_state("hex8_2p")
        assert state.current_elo == pytest.approx(1680.0)
        assert state.last_training_time == triggers._last_training_times["hex8_2p"]

    def test_update_config_state_clamps_games_reset_and_rejects_nan_or_oob_win_rate(self) -> None:
        """games_since_training clamps >= 0 on DB reset; NaN/out-of-range elo/win_rate rejected."""
        triggers = TrainingTriggers()
        triggers._signal_computer = MagicMock()
        triggers.record_training_complete("square8_2p", games_at_training=1000)

        # Counter drops below last_training_games -> must clamp to 0, never negative!
        triggers.update_config_state("square8_2p", games_count=200)
        assert triggers.get_config_state("square8_2p").games_since_training == 0

        with pytest.raises(ValueError, match="elo"):
            triggers.update_config_state("square8_2p", elo=float("nan"))

        with pytest.raises(ValueError, match="win_rate"):
            triggers.update_config_state("square8_2p", win_rate=1.2)

        with pytest.raises(ValueError, match="games_count"):
            triggers.update_config_state("square8_2p", games_count=-5)

        with pytest.raises(ValueError, match="model_count"):
            triggers.update_config_state("square8_2p", model_count=-1)

    def test_unsubscribe_from_quality_events_safe_when_bus_none_or_raises(self) -> None:
        """unsubscribe_from_quality_events must handle None bus and router errors cleanly."""
        triggers = TrainingTriggers()
        triggers._event_subscribed = True

        with patch("app.training.training_triggers.get_event_bus", return_value=None):
            triggers.unsubscribe_from_quality_events()
        assert triggers._event_subscribed is False

        triggers._event_subscribed = True
        bad_bus = MagicMock()
        bad_bus.unsubscribe.side_effect = RuntimeError("bus closed")
        with patch("app.training.training_triggers.get_event_bus", return_value=bad_bus):
            triggers.unsubscribe_from_quality_events()
        assert triggers._event_subscribed is False

    def test_quality_event_handlers_sanitize_nan_negative_count_none_and_config_key(self) -> None:
        """Quality event handlers must sanitize NaN/None/negative inputs and accept config_key."""
        triggers = TrainingTriggers()
        triggers._signal_computer = MagicMock()

        # High quality with negative count + NaN avg_quality + config_key alias
        ev_high = SimpleNamespace(
            payload={
                "config_key": "hex8_2p",
                "high_quality_count": -500,
                "avg_quality": float("nan"),
            }
        )
        triggers._handle_high_quality_event(ev_high)
        qs = triggers.get_quality_state("hex8_2p")
        assert qs.high_quality_count == 0
        assert 0.0 <= qs.avg_quality_score <= 1.0
        assert math.isfinite(qs.quality_priority_boost)
        assert qs.quality_priority_boost >= 0.0

        # Low quality with avg_quality=None must not crash on :.3f formatting
        ev_low = SimpleNamespace(payload={"config": "hex8_2p", "avg_quality": None})
        triggers._handle_low_quality_event(ev_low)
        assert 0.0 <= triggers.get_quality_state("hex8_2p").avg_quality_score <= 1.0

        # Distribution changed with NaN avg_quality must not poison quality_state
        ev_dist = SimpleNamespace(
            payload={"config": "hex8_2p", "avg_quality": float("nan"), "high_quality_count": -10}
        )
        triggers._handle_quality_distribution_event(ev_dist)
        qs_after = triggers.get_quality_state("hex8_2p")
        assert math.isfinite(qs_after.avg_quality_score)
        assert math.isfinite(qs_after.quality_priority_boost)
        assert qs_after.high_quality_count == 0

    def test_get_training_queue_nan_safe_and_deterministic_tiebreak(self) -> None:
        """get_training_queue places NaN priorities last and tie-breaks deterministically."""
        triggers = TrainingTriggers()
        for key in ["z_cfg", "a_cfg", "nan_cfg"]:
            triggers.get_config_state(key)

        decisions = {
            "nan_cfg": TriggerDecision(should_train=True, reason="r", config_key="nan_cfg", priority=float("nan")),
            "z_cfg": TriggerDecision(should_train=True, reason="r", config_key="z_cfg", priority=0.5),
            "a_cfg": TriggerDecision(should_train=True, reason="r", config_key="a_cfg", priority=0.5),
        }
        with patch.object(triggers, "should_train", side_effect=lambda k: decisions[k]):
            queue = triggers.get_training_queue()

        assert [d.config_key for d in queue] == ["a_cfg", "z_cfg", "nan_cfg"]

    def test_trigger_decision_to_dict_defensive_copy_and_adjusted_priority_guard(self) -> None:
        """TriggerDecision.to_dict copies signal_scores; get_quality_adjusted_priority guards NaN."""
        decision = TriggerDecision(
            should_train=True,
            reason="freshness",
            signal_scores={"freshness": 1.2},
            config_key="hex8_2p",
            priority=0.8,
        )
        as_dict = decision.to_dict()
        as_dict["signal_scores"]["freshness"] = 999.0
        assert decision.signal_scores["freshness"] == pytest.approx(1.2)

        triggers = TrainingTriggers()
        with pytest.raises(ValueError, match="base_priority"):
            triggers.get_quality_adjusted_priority("hex8_2p", float("nan"))


# =============================================================================
# model_preservation.py Regression Tests
# =============================================================================


class TestModelPreservationParity:
    """Parity and correctness regressions for app.training.model_preservation."""

    def teardown_method(self) -> None:
        ModelPreservationService.reset_instance()

    def test_preservation_config_validates_bounds(self, tmp_path: Path) -> None:
        """PreservationConfig must reject invalid counts and non-finite fallback_min_elo."""
        with pytest.raises(ValueError, match="top_decile_min_count"):
            PreservationConfig(top_decile_min_count=0, preservation_dir=tmp_path)

        with pytest.raises(ValueError, match="min_games_for_preservation"):
            PreservationConfig(min_games_for_preservation=-1, preservation_dir=tmp_path)

        with pytest.raises(ValueError, match="max_preserved_per_config"):
            PreservationConfig(max_preserved_per_config=0, preservation_dir=tmp_path)

        with pytest.raises(ValueError, match="fallback_min_elo"):
            PreservationConfig(fallback_min_elo=float("nan"), preservation_dir=tmp_path)

    def test_preserve_checkpoint_handles_none_elo_without_format_crash(self, tmp_path: Path) -> None:
        """preserve_checkpoint must succeed when _get_elo_for_hash returns elo_rating=None."""
        ckpt = tmp_path / "model.pth"
        ckpt.write_bytes(b"weights-v1")
        cfg = PreservationConfig(preservation_dir=tmp_path / "preserved")
        svc = ModelPreservationService(cfg)

        with patch.object(svc, "_get_elo_for_hash", return_value=(None, 0, None)):
            preserved_path = svc.preserve_checkpoint(ckpt, "hex8", 2)

        assert preserved_path is not None
        assert preserved_path.exists()
        assert len(svc.get_preserved_models("hex8", 2)) == 1
        assert svc.get_preserved_models("hex8", 2)[0].elo_rating == 0.0

    def test_preserve_checkpoint_rejects_path_traversal_and_avoids_same_second_collision(
        self, tmp_path: Path
    ) -> None:
        """Path traversal board_type raises ValueError; same-second saves create distinct files."""
        ckpt1 = tmp_path / "m1.pth"
        ckpt2 = tmp_path / "m2.pth"
        ckpt1.write_bytes(b"weights-A")
        ckpt2.write_bytes(b"weights-B")

        cfg = PreservationConfig(preservation_dir=tmp_path / "preserved")
        svc = ModelPreservationService(cfg)

        with pytest.raises(ValueError, match="board_type"):
            svc.preserve_checkpoint(ckpt1, "../../etc", 2)

        with (
            patch.object(svc, "_get_elo_for_hash", return_value=(1650.0, 80, "p1")),
            patch("app.training.model_preservation.time.time", return_value=1700000000.0),
        ):
            p1 = svc.preserve_checkpoint(ckpt1, "hex8", 2)
            p2 = svc.preserve_checkpoint(ckpt2, "hex8", 2)
            # Preserving ckpt1 again returns existing path without duplicating record
            p1_dup = svc.preserve_checkpoint(ckpt1, "hex8", 2)

        assert p1 is not None and p2 is not None
        assert p1 != p2
        assert p1.read_bytes() == b"weights-A"
        assert p2.read_bytes() == b"weights-B"
        assert p1_dup == p1
        assert len(svc.get_preserved_models("hex8", 2)) == 2

    def test_preserve_checkpoint_and_registry_writes_are_atomic(self, tmp_path: Path) -> None:
        """Registry JSON writes must be atomic and preserve prior file on mid-write failure."""
        ckpt = tmp_path / "m1.pth"
        ckpt.write_bytes(b"weights-1")
        pres_dir = tmp_path / "preserved"
        svc = ModelPreservationService(PreservationConfig(preservation_dir=pres_dir))

        with patch.object(svc, "_get_elo_for_hash", return_value=(1600.0, 60, "p1")):
            p1 = svc.preserve_checkpoint(ckpt, "hex8", 2)
        assert p1 is not None
        registry_path = pres_dir / "registry.json"
        original_json = registry_path.read_text(encoding="utf-8")

        def partial_dump_then_fail(_data: object, fp: Any, **_kwargs: object) -> None:
            fp.write("{CORRUPT")
            raise OSError("disk full")

        with (
            patch("json.dump", side_effect=partial_dump_then_fail),
            pytest.raises(OSError, match="disk full"),
        ):
            svc._save_preserved_registry()

        assert registry_path.read_text(encoding="utf-8") == original_json
        assert not list(pres_dir.glob("*.tmp*"))

    def test_load_preserved_registry_resilient_to_corrupt_entries_and_non_dict_root(
        self, tmp_path: Path
    ) -> None:
        """Corrupt registry entries or non-dict JSON root must not crash service init."""
        pres_dir = tmp_path / "preserved_list"
        pres_dir.mkdir()
        (pres_dir / "registry.json").write_text("[]", encoding="utf-8")
        svc_list = ModelPreservationService(PreservationConfig(preservation_dir=pres_dir))
        assert svc_list.get_preserved_models() == []

        pres_dir2 = tmp_path / "preserved_mixed"
        pres_dir2.mkdir()
        valid_entry = {
            "original_path": "/a.pth",
            "preserved_path": "/p/a.pth",
            "board_type": "hex8",
            "num_players": 2,
            "content_hash": "abc123",
            "elo_rating": 1620.0,
            "games_played": 60,
            "preserved_at": 1700000000.0,
            "participant_id": "p1",
        }
        (pres_dir2 / "registry.json").write_text(
            json.dumps({"preserved": [valid_entry, {"bad_key": 123}, "not_a_dict"]}),
            encoding="utf-8",
        )
        svc_mixed = ModelPreservationService(PreservationConfig(preservation_dir=pres_dir2))
        assert len(svc_mixed.get_preserved_models()) == 1
        assert svc_mixed.get_preserved_models()[0].content_hash == "abc123"

    def test_get_current_threshold_and_relative_threshold_filter_null_nan_and_report_accurate_percentile(
        self, tmp_path: Path
    ) -> None:
        """_get_preservation_threshold filters NULL/NaN; get_current_threshold reports accurate mode."""
        mock_elo = MagicMock()
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        # Simulate 25 rows with NULL/NaN entries mixed in
        mock_cursor.fetchall.return_value = [
            (None,),
            (float("nan"),),
            (1800.0,),
            (1700.0,),
            (1600.0,),
            (1500.0,),
        ]
        mock_cursor.fetchone.return_value = (25,)
        mock_conn.execute.return_value = mock_cursor
        mock_elo._get_connection.return_value = mock_conn

        svc_rel = ModelPreservationService(
            PreservationConfig(preservation_dir=tmp_path / "rel", use_relative_threshold=True)
        )
        with patch("app.training.model_preservation._get_elo_service", return_value=mock_elo):
            thresh = svc_rel._get_preservation_threshold("hex8", 2)
            info = svc_rel.get_current_threshold("hex8", 2)

        assert math.isfinite(thresh)
        assert thresh == pytest.approx(1600.0)
        assert info["percentile_used"] == "half (50th)"

        svc_fixed = ModelPreservationService(
            PreservationConfig(
                preservation_dir=tmp_path / "fixed",
                use_relative_threshold=False,
                fallback_min_elo=1450.0,
            )
        )
        with patch("app.training.model_preservation._get_elo_service", return_value=mock_elo):
            fixed_info = svc_fixed.get_current_threshold("hex8", 2)
        assert fixed_info["elo_threshold"] == pytest.approx(1450.0)
        assert fixed_info["percentile_used"] == "fixed"

    def test_get_best_preserved_ignores_nan_and_get_preserved_models_returns_copy(
        self, tmp_path: Path
    ) -> None:
        """get_best_preserved ignores NaN; get_preserved_models returns copy; should_preserve rejects dirs."""
        svc = ModelPreservationService(PreservationConfig(preservation_dir=tmp_path / "p"))
        m_nan = PreservedModel("/a", "/p/a", "hex8", 2, "h1", float("nan"), 60, 1.0)
        m_good = PreservedModel("/b", "/p/b", "hex8", 2, "h2", 1620.0, 60, 2.0)
        svc._preserved_models = [m_nan, m_good]

        best = svc.get_best_preserved("hex8", 2)
        assert best is m_good

        listed = svc.get_preserved_models()
        listed.clear()
        assert len(svc._preserved_models) == 2

        # Directory must not pass should_preserve()
        subdir = tmp_path / "not_a_file"
        subdir.mkdir()
        assert svc.should_preserve(subdir, "hex8", 2) is False
