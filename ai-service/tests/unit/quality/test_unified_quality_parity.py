"""Focused parity and edge-case tests for app.quality.unified_quality."""

from __future__ import annotations

import math
import time

import pytest

from app.quality.unified_quality import (
    GameQuality,
    QualityWeights,
    UnifiedQualityScorer,
)


def test_integer_created_at_timestamp_preserved_not_zeroed():
    scorer = UnifiedQualityScorer()
    ts = int(time.time()) - 7200  # integer Unix timestamp (2 hours ago)
    q = scorer.compute_game_quality({"game_id": "g1", "total_moves": 60, "winner": 1, "created_at": ts})
    assert q.created_at == pytest.approx(float(ts))

    # Bool must not be accepted as a timestamp
    q_bool = scorer.compute_game_quality({"game_id": "g2", "total_moves": 60, "winner": 1, "created_at": True})
    assert q_bool.created_at == 0.0


def test_degenerate_elo_and_length_bounds_do_not_divide_by_zero():
    w = QualityWeights(
        min_elo=1500.0,
        max_elo=1500.0,
        min_game_length=80,
        optimal_game_length=80,
        max_game_length=80,
    )
    scorer = UnifiedQualityScorer(weights=w)
    q = scorer.compute_game_quality({"game_id": "deg", "total_moves": 80, "winner": 1})
    assert 0.0 <= q.elo_score <= 1.0
    assert 0.0 <= q.length_score <= 1.0
    assert 0.0 <= q.sync_priority <= 1.0
    assert math.isfinite(q.quality_score)


def test_compute_sample_weight_clamps_negative_recency_and_guards_half_life():
    scorer = UnifiedQualityScorer()
    q = GameQuality(game_id="future", quality_score=0.8)
    # Huge negative recency (clock skew / future timestamp) previously raised OverflowError
    w_future = scorer.compute_sample_weight(q, recency_hours=-50000.0)
    w_now = scorer.compute_sample_weight(q, recency_hours=0.0)
    assert math.isfinite(w_future)
    assert w_future == pytest.approx(w_now)

    # Non-positive half-life must not ZeroDivisionError
    bad_hl_scorer = UnifiedQualityScorer(weights=QualityWeights(recency_half_life_hours=0.0))
    w_zero_hl = bad_hl_scorer.compute_sample_weight(q, recency_hours=5.0)
    assert math.isfinite(w_zero_hl) and w_zero_hl >= 0.0


def test_compute_sync_priority_clamps_negative_urgency_hours():
    scorer = UnifiedQualityScorer()
    q = GameQuality(
        game_id="urg",
        avg_player_elo=1800.0,
        game_length=100,
        is_decisive=True,
        quality_score=0.85,
    )
    p_zero = scorer.compute_sync_priority(q, urgency_hours=0.0)
    p_neg = scorer.compute_sync_priority(q, urgency_hours=-500.0)
    assert p_neg == pytest.approx(p_zero)
    assert p_neg > 0.0


def test_compute_elo_weight_handles_extreme_diffs_without_overflow():
    scorer = UnifiedQualityScorer()
    w_low = scorer.compute_elo_weight(player_elo=500000.0, opponent_elo=0.0)
    w_high = scorer.compute_elo_weight(player_elo=0.0, opponent_elo=500000.0)
    assert math.isfinite(w_low) and w_low == pytest.approx(0.5)
    assert math.isfinite(w_high) and w_high == pytest.approx(2.0)

    # Non-finite input falls back cleanly to neutral midpoint (1.25)
    w_nan = scorer.compute_elo_weight(player_elo=float("nan"), opponent_elo=1500.0)
    assert w_nan == pytest.approx(1.25)


def test_compute_elo_weights_batch_handles_extreme_and_nan_without_poisoning():
    scorer = UnifiedQualityScorer()
    weights = scorer.compute_elo_weights_batch(
        opponent_elos=[-500000.0, 1500.0, float("nan"), 500000.0],
        model_elo=1500.0,
        normalize=True,
    )
    assert len(weights) == 4
    assert all(math.isfinite(w) and w > 0.0 for w in weights)
    assert sum(weights) / len(weights) == pytest.approx(1.0)


def test_compute_elo_weights_batch_validates_scale_and_weight_bounds():
    scorer = UnifiedQualityScorer()
    with pytest.raises(ValueError, match="elo_scale"):
        scorer.compute_elo_weights_batch([1500.0], model_elo=1500.0, elo_scale=0.0)
    with pytest.raises(ValueError, match="min_weight"):
        scorer.compute_elo_weights_batch([1500.0], model_elo=1500.0, min_weight=3.0, max_weight=1.0)


def test_compute_game_quality_handles_none_and_non_finite_component_scores():
    scorer = UnifiedQualityScorer()
    q = scorer.compute_game_quality(
        {
            "game_id": "nan-comp",
            "total_moves": -10,
            "winner": 1,
            "phase_balance_score": None,
            "diversity_score": float("nan"),
        },
        elo_lookup=lambda _: float("inf"),
    )
    assert q.game_length == 0
    assert math.isfinite(q.avg_player_elo) and q.avg_player_elo == scorer.weights.default_elo
    assert math.isfinite(q.phase_balance_score)
    assert math.isfinite(q.diversity_score)
    assert math.isfinite(q.quality_score) and 0.0 <= q.quality_score <= 1.0


def test_compute_sample_weight_guards_non_finite_quality_and_priority():
    scorer = UnifiedQualityScorer()
    w1 = scorer.compute_sample_weight(0.5, recency_hours=0.0, base_priority=float("inf"))
    assert math.isfinite(w1) and w1 >= 0.0
    w2 = scorer.compute_sample_weight(float("nan"), recency_hours=float("nan"), base_priority=1.0)
    assert math.isfinite(w2) and w2 > 0.0


def test_compute_freshness_score_guards_non_finite_and_zero_half_life():
    scorer = UnifiedQualityScorer(weights=QualityWeights(recency_half_life_hours=0.0))
    f1 = scorer.compute_freshness_score(game_timestamp=1000.0, current_time=2000.0)
    assert math.isfinite(f1) and 0.0 <= f1 <= 1.0

    f2 = scorer.compute_freshness_score(game_timestamp=float("nan"), current_time=2000.0)
    assert f2 == pytest.approx(0.5)


def test_track_quality_distribution_ignores_non_finite_scores():
    scorer = UnifiedQualityScorer()
    scorer._distribution_window = 4
    scorer._track_quality_distribution("hex8_2p", float("nan"))
    scorer._track_quality_distribution("hex8_2p", 0.8)
    scorer._track_quality_distribution("hex8_2p", 0.6)
    dist = scorer._last_distribution.get("hex8_2p")
    assert dist is not None
    assert math.isfinite(dist["avg_quality"])
    assert dist["avg_quality"] == pytest.approx(0.7)


def test_compute_game_quality_from_params_handles_none_termination_reason():
    from app.quality.unified_quality import compute_game_quality_from_params

    q = compute_game_quality_from_params(
        game_id="p1",
        game_status="completed",
        winner=1,
        termination_reason=None,
        total_moves=60,
        source=None,
    )
    assert q.termination_reason == ""
    assert math.isfinite(q.quality_score)
