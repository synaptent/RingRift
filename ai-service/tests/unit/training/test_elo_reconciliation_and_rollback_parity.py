"""Regression tests for Wave 40: elo_reconciliation.py and rollback_manager.py.

Covers verified bugs in:
- EloReconciler._import_matches (in-batch duplicate match_id, missing player IDs,
  pre-existing participant overcount)
- EloReconciler._is_newer_timestamp (mixed naive/aware ISO and numeric timestamps)
- EloDrift / _get_ratings (NaN/Inf handling)
- DriftHistory.add_snapshot (max_snapshots <= 0 bound)
- QualityRollbackWatcher._trigger_quality_rollback (real dict result handling)
- RollbackManager.check_performance (win_rate=0.0 / elo=0.0 falsy zero & NaN)
- RollbackManager.rollback_model (self-rollback guard & STAGING target transition)
- RollbackManager.should_rollback (multi-model production registry parity)
- RollbackManager.get_rollback_stats & get_rollback_history (aware timestamps, negative limit)
- AutoRollbackHandler (enum/severe boost lookup, ELO_SIGNIFICANT_CHANGE unsubscribe leak,
  None elo_drop/elo_delta guards)
"""

from __future__ import annotations

import math
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.training.elo_reconciliation import (
    ConflictResolution,
    DriftHistory,
    EloDrift,
    EloReconciler,
)
from app.training.model_registry import ModelMetrics, ModelRegistry, ModelStage
from app.training.regression_detector import RegressionSeverity
from app.training.rollback_manager import (
    AutoRollbackHandler,
    QualityRollbackWatcher,
    RollbackEvent,
    RollbackManager,
    RollbackThresholds,
)

# =============================================================================
# elo_reconciliation.py regression tests
# =============================================================================


class TestEloReconciliationParity:
    def test_import_matches_handles_duplicate_and_conflicting_ids_within_same_batch(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "elo.db"
        reconciler = EloReconciler(
            local_db_path=db_path,
            conflict_resolution=ConflictResolution.SKIP,
            track_history=False,
        )

        matches = [
            {
                "match_id": "m_dup",
                "player1_id": "p1",
                "player2_id": "p2",
                "winner_id": "p1",
                "timestamp": "2026-01-01T00:00:00Z",
            },
            {
                "match_id": "m_dup",
                "player1_id": "p1",
                "player2_id": "p2",
                "winner_id": "p1",
                "timestamp": "2026-01-01T00:00:00Z",
            },
            {
                "match_id": "m_dup",
                "player1_id": "p1",
                "player2_id": "p2",
                "winner_id": "p2",
                "timestamp": "2026-01-01T00:05:00Z",
            },
        ]

        result = reconciler._import_matches("host-1", "2026-01-01T01:00:00Z", matches)
        assert result.matches_added == 1
        assert result.matches_skipped == 1
        assert result.matches_conflict == 1

    def test_import_matches_skips_missing_player_ids_without_crashing_batch(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "elo.db"
        reconciler = EloReconciler(local_db_path=db_path, track_history=False)

        matches = [
            {
                "match_id": "m_bad_1",
                "player1_id": None,
                "player2_id": "p2",
                "winner_id": "p2",
            },
            {
                "match_id": "m_bad_2",
                "player1_id": "p1",
                "player2_id": "",
                "winner_id": "p1",
            },
            {
                "match_id": "m_good",
                "player1_id": "p1",
                "player2_id": "p2",
                "winner_id": "p1",
            },
        ]

        result = reconciler._import_matches("host-1", "2026-01-01T01:00:00Z", matches)
        assert result.matches_added == 1
        assert result.matches_skipped == 2

    def test_import_matches_participants_added_counts_only_new_participants(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "elo.db"
        reconciler = EloReconciler(local_db_path=db_path, track_history=False)

        first = reconciler._import_matches(
            "host-1",
            "2026-01-01T00:00:00Z",
            [
                {
                    "match_id": "m1",
                    "player1_id": "p1",
                    "player2_id": "p2",
                    "winner_id": "p1",
                }
            ],
        )
        assert first.participants_added == 2

        second = reconciler._import_matches(
            "host-1",
            "2026-01-01T00:05:00Z",
            [
                {
                    "match_id": "m2",
                    "player1_id": "p1",
                    "player2_id": "p2",
                    "winner_id": "p2",
                },
                {
                    "match_id": "m3",
                    "player1_id": "p1",
                    "player2_id": "p3",
                    "winner_id": "p3",
                },
            ],
        )
        assert second.matches_added == 2
        assert second.participants_added == 1

    def test_is_newer_timestamp_handles_mixed_naive_aware_and_numeric(
        self, tmp_path: Path
    ) -> None:
        reconciler = EloReconciler(
            local_db_path=tmp_path / "elo.db",
            track_history=False,
        )

        # Offset-aware incoming vs offset-naive SQLite datetime('now') existing
        assert reconciler._is_newer_timestamp(
            "2026-01-02T00:00:00Z",
            "2026-01-01 23:00:00",
        ) is True
        assert reconciler._is_newer_timestamp(
            "2026-01-01 23:00:00",
            "2026-01-02T00:00:00Z",
        ) is False
        # Numeric Unix timestamp vs ISO string
        assert reconciler._is_newer_timestamp(
            1767312000.0,  # 2026-01-02T00:00:00Z
            "2026-01-01T00:00:00Z",
        ) is True

    def test_elo_drift_and_get_ratings_ignore_non_finite_values(
        self, tmp_path: Path
    ) -> None:
        drift = EloDrift(
            source="local",
            target="remote",
            checked_at="2026-01-01T00:00:00Z",
            participants_in_source=2,
            participants_in_target=2,
            participants_in_both=2,
            rating_diffs={"bad": float("nan"), "real": 100.0},
        )
        assert math.isfinite(drift.max_rating_diff)
        assert drift.max_rating_diff == 100.0
        assert drift.avg_rating_diff == 100.0
        assert drift.is_significant is True

        db_path = tmp_path / "nan.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE participants (participant_id TEXT PRIMARY KEY, rating REAL)")
        conn.execute("INSERT INTO participants VALUES ('good', 1550.0)")
        conn.execute("INSERT INTO participants VALUES ('inf_row', 9e999)")
        conn.commit()
        conn.close()

        reconciler = EloReconciler(local_db_path=db_path, track_history=False)
        ratings = reconciler._get_ratings(db_path)
        assert ratings == {"good": 1550.0}

    def test_drift_history_bounds_when_max_snapshots_non_positive(self) -> None:
        history = DriftHistory(config_key="hex8_2p", max_snapshots=0)
        drift = EloDrift(
            source="local",
            target="remote",
            checked_at="2026-01-01T00:00:00Z",
            participants_in_source=1,
            participants_in_target=1,
            participants_in_both=1,
            rating_diffs={"p1": 10.0},
        )
        history.add_snapshot(drift)
        assert history.snapshots == []


# =============================================================================
# rollback_manager.py regression tests
# =============================================================================


def _setup_two_version_registry(tmp_path: Path, model_id: str = "hex8_2p") -> ModelRegistry:
    registry = ModelRegistry(tmp_path / "registry")
    p1 = tmp_path / f"{model_id}_v1.pt"
    p2 = tmp_path / f"{model_id}_v2.pt"
    p1.write_bytes(b"v1-weights")
    p2.write_bytes(b"v2-weights")

    _, v1 = registry.register_model(
        name=model_id,
        model_path=p1,
        metrics=ModelMetrics(elo=1600.0),
        initial_stage=ModelStage.DEVELOPMENT,
        model_id=model_id,
    )
    registry.promote(model_id, v1, ModelStage.STAGING)
    registry.promote(model_id, v1, ModelStage.PRODUCTION)

    _, v2 = registry.register_model(
        name=model_id,
        model_path=p2,
        metrics=ModelMetrics(elo=1500.0),
        initial_stage=ModelStage.DEVELOPMENT,
        model_id=model_id,
    )
    registry.promote(model_id, v2, ModelStage.STAGING)
    registry.promote(model_id, v2, ModelStage.PRODUCTION)
    return registry


class TestRollbackManagerParity:
    def test_quality_rollback_watcher_handles_real_dict_rollback_result(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("RINGRIFT_AUTO_ROLLBACK", "true")
        registry = _setup_two_version_registry(tmp_path, "hex8_2p")
        manager = RollbackManager(
            registry=registry,
            history_path=tmp_path / "rollback_history.json",
        )
        watcher = QualityRollbackWatcher(
            rollback_manager=manager,
            critical_threshold=0.3,
            sustained_minutes=10.0,
        )
        watcher._low_quality_start["hex8_2p"] = 100.0

        with patch.object(watcher, "_emit_rollback_event") as mock_emit:
            # Without a version nothing is rolled back
            watcher._trigger_quality_rollback("hex8_2p", 0.1, 15.0, payload={"timestamp": time.time()})
            assert watcher._rollbacks_triggered == 0
            mock_emit.assert_not_called()
            assert registry.get_model("hex8_2p", 2).stage == ModelStage.PRODUCTION

            watcher._trigger_quality_rollback(
                "hex8_2p", 0.1, 15.0, payload={"version": 2, "timestamp": time.time()}
            )

        assert watcher._rollbacks_triggered == 1
        assert "hex8_2p" not in watcher._low_quality_start
        mock_emit.assert_called_once()
        # Verify production actually rolled back to v1
        assert registry.get_model("hex8_2p", 1).stage == ModelStage.PRODUCTION

    def test_check_performance_detects_zero_win_rate_and_zero_elo_collapse(
        self, tmp_path: Path
    ) -> None:
        manager = RollbackManager(
            registry=MagicMock(),
            thresholds=RollbackThresholds(
                elo_drop_threshold=50.0,
                win_rate_drop_threshold=0.10,
                min_games_for_evaluation=10,
            ),
            history_path=tmp_path / "history.json",
        )
        manager.set_baseline(
            "hex8_2p",
            {"elo": 1600.0, "win_rate": 0.55, "games_played": 0},
        )

        # 100% win rate collapse to 0.0 must be detected!
        is_degraded, reason = manager.check_performance(
            "hex8_2p",
            {"elo": 1590.0, "win_rate": 0.0, "games_played": 20},
        )
        assert is_degraded is True
        assert "Win rate dropped" in reason

        # Elo collapse to 0.0 must also be detected!
        is_degraded_elo, reason_elo = manager.check_performance(
            "hex8_2p",
            {"elo": 0.0, "win_rate": 0.55, "games_played": 20},
        )
        assert is_degraded_elo is True
        assert "Elo dropped" in reason_elo

    def test_rollback_model_rejects_self_rollback_and_supports_staging_target(
        self, tmp_path: Path
    ) -> None:
        registry = _setup_two_version_registry(tmp_path, "hex8_2p")
        manager = RollbackManager(
            registry=registry,
            history_path=tmp_path / "history.json",
        )

        # Rolling back to the version already in production (v2) must fail cleanly
        self_res = manager.rollback_model("hex8_2p", to_version=2, reason="oops")
        assert self_res["success"] is False
        assert "already in production" in self_res["error"].lower()
        assert registry.get_model("hex8_2p", 2).stage == ModelStage.PRODUCTION

        # Register v3 in STAGING and roll back to it (must not fail STAGING->STAGING)
        p3 = tmp_path / "hex8_2p_v3.pt"
        p3.write_bytes(b"v3-weights")
        _, v3 = registry.register_model(
            name="hex8_2p",
            model_path=p3,
            metrics=ModelMetrics(elo=1620.0),
            initial_stage=ModelStage.DEVELOPMENT,
            model_id="hex8_2p",
        )
        registry.promote("hex8_2p", v3, ModelStage.STAGING)

        staging_res = manager.rollback_model("hex8_2p", to_version=v3, reason="staging target")
        assert staging_res["success"] is True
        assert registry.get_model("hex8_2p", v3).stage == ModelStage.PRODUCTION

    def test_should_rollback_supports_multi_model_production_registry(
        self, tmp_path: Path
    ) -> None:
        registry = MagicMock()
        other_prod = MagicMock()
        other_prod.model_id = "square8_2p"
        other_prod.version = 3
        other_prod.metrics.to_dict.return_value = {"elo": 1600}
        registry.get_production_model.return_value = other_prod

        def list_models_side_effect(stage=None):
            if stage == ModelStage.PRODUCTION:
                return [
                    {"model_id": "square8_2p", "version": 3, "metrics": {"elo": 1600}},
                    {
                        "model_id": "hex8_2p",
                        "version": 2,
                        "metrics": {"elo": 1400, "games_played": 100},
                    },
                ]
            if stage == ModelStage.ARCHIVED:
                return [{"model_id": "hex8_2p", "version": 1, "metrics": {"elo": 1550}}]
            return []

        registry.list_models.side_effect = list_models_side_effect

        manager = RollbackManager(
            registry=registry,
            thresholds=RollbackThresholds(elo_drop_threshold=50.0, min_games_for_evaluation=10),
            history_path=tmp_path / "history.json",
        )
        manager.set_baseline("hex8_2p", {"elo": 1550.0, "games_played": 0})

        should, reason = manager.should_rollback("hex8_2p")
        assert should is True
        assert "Elo dropped" in reason

    def test_exploration_boost_factor_handles_enum_and_severe_severity(
        self, tmp_path: Path
    ) -> None:
        manager = RollbackManager(registry=MagicMock(), history_path=tmp_path / "h.json")
        handler = AutoRollbackHandler(manager)

        assert handler._get_exploration_boost_factor(RegressionSeverity.CRITICAL) == 2.0
        assert handler._get_exploration_boost_factor(RegressionSeverity.SEVERE) == 1.75
        assert handler._get_exploration_boost_factor("severe") == 1.75
        assert handler._get_exploration_boost_factor(RegressionSeverity.MINOR) == 1.25

    def test_unsubscribe_removes_elo_significant_change_listener(
        self, tmp_path: Path
    ) -> None:
        manager = RollbackManager(registry=MagicMock(), history_path=tmp_path / "h.json")
        handler = AutoRollbackHandler(manager)

        with patch("app.coordination.event_router.get_event_bus") as mock_get_bus:
            mock_bus = MagicMock()
            mock_get_bus.return_value = mock_bus

            assert handler.subscribe_to_regression_events() is True
            subscribed_events = {call.args[0] for call in mock_bus.subscribe.call_args_list}

            handler.unsubscribe_from_regression_events()
            unsubscribed_events = {call.args[0] for call in mock_bus.unsubscribe.call_args_list}

            assert subscribed_events == unsubscribed_events

    def test_get_rollback_stats_handles_timezone_aware_and_malformed_timestamps(
        self, tmp_path: Path
    ) -> None:
        manager = RollbackManager(registry=MagicMock(), history_path=tmp_path / "h.json")
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        manager._history = [
            RollbackEvent(
                model_id="hex8_2p",
                from_version=2,
                to_version=1,
                reason="utc aware",
                triggered_by="manual",
                timestamp=now_utc,
                success=True,
            ),
            RollbackEvent(
                model_id="hex8_2p",
                from_version=3,
                to_version=2,
                reason="corrupt ts",
                triggered_by="manual",
                timestamp="not-a-timestamp",
                success=False,
            ),
        ]

        stats = manager.get_rollback_stats()
        assert stats["total_rollbacks"] == 2
        assert stats["recent_24h"] == 1

    def test_negative_history_limit_and_none_event_deltas_do_not_corrupt_or_crash(
        self, tmp_path: Path
    ) -> None:
        manager = RollbackManager(registry=MagicMock(), history_path=tmp_path / "h.json")
        for i in range(3):
            manager._history.append(
                RollbackEvent(
                    model_id="hex8_2p",
                    from_version=i + 2,
                    to_version=i + 1,
                    reason="r",
                    triggered_by="manual",
                    timestamp=datetime.now().isoformat(),
                )
            )
        assert manager.get_rollback_history(limit=-1) == []
        assert manager.get_rollback_history(limit=0) == []

        handler = AutoRollbackHandler(manager)
        event_mod = MagicMock()
        event_mod.event_type.value = "regression_detected"
        event_mod.payload = {
            "model_id": "hex8_2p",
            "severity": "moderate",
            "elo_drop": None,
        }
        with patch.object(handler, "_emit_regression_recovery_selfplay"):
            handler._on_regression_event(event_mod)

        event_elo = MagicMock()
        event_elo.payload = {"model_id": "hex8_2p", "elo_delta": None}
        handler._on_elo_significant_change(event_elo)
        assert "hex8_2p" not in handler._pending_rollbacks
