"""Focused parity and edge-case tests for data_quality_orchestrator & metrics.parity."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.metrics import parity as parity_metrics
from app.quality.data_quality_orchestrator import (
    DataQualityOrchestrator,
    QualityLevel,
)

# ---------------------------------------------------------------------------
# data_quality_orchestrator.py tests
# ---------------------------------------------------------------------------


def test_orchestrator_validates_init_parameters():
    with pytest.raises(ValueError, match="max_history_per_config"):
        DataQualityOrchestrator(max_history_per_config=0)
    with pytest.raises(ValueError, match="stale_threshold_seconds"):
        DataQualityOrchestrator(stale_threshold_seconds=-1.0)
    with pytest.raises(ValueError, match="low_quality_threshold"):
        DataQualityOrchestrator(high_quality_threshold=0.4, low_quality_threshold=0.8)


def test_quality_score_updated_accepts_dict_event_and_tracks_trend_from_zero():
    orch = DataQualityOrchestrator()
    # Passing plain dict event directly (not wrapped in object with .payload)
    orch._on_quality_score_updated({"config": "hex8_2p", "quality_score": 0.0})
    orch._on_quality_score_updated({"config": "hex8_2p", "quality_score": 0.8})

    state = orch.get_config_quality("hex8_2p")
    assert state is not None
    assert state.total_games == 2
    assert state.avg_quality_score == pytest.approx(0.4)
    # Previously old_avg == 0.0 skipped trend calculation, leaving trend at 0.0
    assert state.quality_trend == pytest.approx(0.8)


def test_quality_score_updated_ignores_non_finite_scores():
    orch = DataQualityOrchestrator()
    orch._on_quality_score_updated(SimpleNamespace(payload={"config": "sq8_2p", "quality_score": 0.8}))
    orch._on_quality_score_updated(SimpleNamespace(payload={"config": "sq8_2p", "quality_score": float("nan")}))
    orch._on_quality_score_updated(SimpleNamespace(payload={"config": "sq8_2p", "quality_score": float("inf")}))

    state = orch.get_config_quality("sq8_2p")
    assert state is not None
    assert state.total_games == 1
    assert state.avg_quality_score == pytest.approx(0.8)
    assert math.isfinite(orch.get_stats().avg_quality_across_configs)


def test_high_quality_available_updates_quality_level():
    orch = DataQualityOrchestrator()
    orch._on_low_quality_warning(
        SimpleNamespace(
            payload={"config": "hex8_4p", "low_quality_count": 50, "low_quality_ratio": 0.8, "avg_quality": 0.2}
        )
    )
    state = orch.get_config_quality("hex8_4p")
    assert state is not None and state.quality_level == QualityLevel.CRITICAL

    orch._on_high_quality_available(
        SimpleNamespace(payload={"config": "hex8_4p", "high_quality_count": 200, "avg_quality": 0.92})
    )
    assert state.is_ready_for_training is True
    assert state.quality_level == QualityLevel.EXCELLENT


def test_distribution_changed_clamps_negative_total_games_and_non_finite_values():
    orch = DataQualityOrchestrator()
    orch._on_distribution_changed(
        SimpleNamespace(
            payload={
                "config": "sq8_4p",
                "avg_quality": float("nan"),
                "high_quality_ratio": 2.0,
                "low_quality_ratio": -0.5,
                "total_games": -10,
            }
        )
    )
    # Non-finite avg_quality must be rejected cleanly without corrupting state
    assert orch.get_config_quality("sq8_4p") is None

    orch._on_distribution_changed(
        SimpleNamespace(
            payload={
                "config": "sq8_4p",
                "avg_quality": 0.75,
                "high_quality_ratio": 1.5,
                "low_quality_ratio": -0.2,
                "total_games": -5,
            }
        )
    )
    state = orch.get_config_quality("sq8_4p")
    assert state is not None
    assert state.total_games == 0
    assert state.high_quality_count == 0
    assert state.low_quality_count == 0


def test_get_config_history_returns_defensive_copy_and_subscribe_rolls_back_on_error():
    orch = DataQualityOrchestrator()
    orch._on_quality_alert(
        SimpleNamespace(payload={"config": "hex8_2p", "alert_type": "drift", "message": "m"})
    )
    hist = orch.get_config_history("hex8_2p")["hex8_2p"]
    hist.clear()
    assert len(orch.get_config_history("hex8_2p")["hex8_2p"]) == 1

    # Partial subscribe failure must roll back already-registered handlers
    subscribed = []
    unsubscribed = []

    class FlakyBus:
        def subscribe(self, event_type, cb):
            if len(subscribed) == 2:
                raise RuntimeError("bus failed on 3rd subscribe")
            subscribed.append((event_type, cb))

        def unsubscribe(self, event_type, cb):
            unsubscribed.append((event_type, cb))

    with patch("app.coordination.event_router.get_event_bus", return_value=FlakyBus()):
        assert orch.subscribe_to_events() is False
    assert orch._subscribed is False
    assert unsubscribed == list(reversed(subscribed))


# ---------------------------------------------------------------------------
# metrics/parity.py tests
# ---------------------------------------------------------------------------


def test_update_parity_pass_rate_clamps_and_rejects_non_finite():
    suite = "test_suite_clamp_nan"
    parity_metrics.update_parity_pass_rate(suite, 0.85)
    gauge = parity_metrics.PARITY_HEALTHCHECK_PASS_RATE.labels(suite=suite)
    assert gauge._value.get() == pytest.approx(0.85)

    # Non-finite must not overwrite gauge with NaN
    parity_metrics.update_parity_pass_rate(suite, float("nan"))
    assert gauge._value.get() == pytest.approx(0.85)

    # Out-of-range values must clamp into [0.0, 1.0]
    parity_metrics.update_parity_pass_rate(suite, 1.75)
    assert gauge._value.get() == pytest.approx(1.0)
    parity_metrics.update_parity_pass_rate(suite, -0.4)
    assert gauge._value.get() == pytest.approx(0.0)


def test_update_parity_pass_rate_with_event_not_poisoned_by_nan():
    suite = "test_suite_event_nan"
    key = f"{suite}:hex8:2"
    parity_metrics._previous_rates.pop(key, None)

    parity_metrics.update_parity_pass_rate_with_event(suite, 0.95, board_type="hex8", num_players=2)
    assert parity_metrics._previous_rates[key] == pytest.approx(0.95)

    # NaN update must NOT poison _previous_rates[key]
    parity_metrics.update_parity_pass_rate_with_event(suite, float("nan"), board_type="hex8", num_players=2)
    assert parity_metrics._previous_rates[key] == pytest.approx(0.95)


def test_record_parity_check_duration_rejects_negative_and_non_finite():
    hist = parity_metrics.PARITY_CHECK_DURATION_SECONDS.labels(board_type="test_dur_bt", num_players="2")
    before_count = hist._sum.get()

    parity_metrics.record_parity_check_duration("test_dur_bt", 2, -5.0)
    parity_metrics.record_parity_check_duration("test_dur_bt", 2, float("nan"))
    parity_metrics.record_parity_check_duration("test_dur_bt", 2, float("inf"))

    assert hist._sum.get() == pytest.approx(before_count)
    assert math.isfinite(hist._sum.get())


def test_record_semantic_divergence_rejects_negative_move_index():
    hist = parity_metrics.PARITY_DIVERGENCE_MOVE_INDEX.labels(board_type="test_mv_bt", num_players="2")
    before_sum = hist._sum.get()

    parity_metrics.record_semantic_divergence("test_mv_bt", 2, "hash", move_index=-10)
    assert hist._sum.get() == pytest.approx(before_sum)


def test_emit_parity_summary_metrics_clamps_pass_rate_when_mismatches_exceed_cases():
    with patch.object(parity_metrics, "update_parity_pass_rate") as mock_update:
        parity_metrics.emit_parity_summary_metrics(
            {
                "total_cases": 10,
                "total_mismatches": 15,  # multiple mismatch types per case
                "mismatches_by_type": None,
                "mismatches_by_suite": None,
                "pass_rate_by_suite": None,
            }
        )
        mock_update.assert_called_once_with("all", 0.0)


def test_emit_parity_summary_metrics_skips_non_finite_counts_and_bad_dict():
    mock_counter = MagicMock()
    with patch.object(parity_metrics, "PARITY_MISMATCHES_TOTAL", mock_counter):
        parity_metrics.emit_parity_summary_metrics(
            {
                "total_cases": 0,
                "total_mismatches": 0,
                "mismatches_by_type": {"hash": float("nan"), "status": -3, "valid": 2},
                "mismatches_by_suite": {"s1": float("inf"), "s2": 1},
            }
        )
    # Only finite positive counts should increment
    assert mock_counter.labels.call_count == 2
