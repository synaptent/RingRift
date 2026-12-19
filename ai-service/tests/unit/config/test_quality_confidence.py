"""Tests for quality-score confidence helpers in app.config.thresholds."""

from __future__ import annotations

import math
from itertools import pairwise

import pytest

from app.config.thresholds import (
    QUALITY_CONFIDENCE_LAMBDA,
    QUALITY_NEUTRAL_SCORE,
    apply_quality_confidence_weighting,
    get_quality_confidence,
)


class TestGetQualityConfidence:
    @pytest.mark.parametrize("games", [0, -1, -100])
    def test_zero_for_non_positive_games(self, games):
        assert get_quality_confidence(games) == 0.0

    def test_strictly_increasing(self):
        counts = [1, 5, 10, 50, 100, 200, 500, 1000]
        values = [get_quality_confidence(n) for n in counts]
        assert all(a < b for a, b in pairwise(values))

    def test_below_one_and_approaches_one(self):
        assert get_quality_confidence(1000) < 1.0
        assert get_quality_confidence(2000) > 0.999999
        assert get_quality_confidence(2000) > get_quality_confidence(1000)

    @pytest.mark.parametrize("games", [1, 10, 37, 100, 250, 1000])
    def test_matches_exponential_formula(self, games):
        expected = 1.0 - math.exp(-QUALITY_CONFIDENCE_LAMBDA * games)
        assert get_quality_confidence(games) == pytest.approx(expected, abs=1e-12)

    def test_docstring_examples(self):
        assert get_quality_confidence(50) == pytest.approx(0.29, abs=0.005)
        assert get_quality_confidence(100) == pytest.approx(0.50, abs=0.005)
        assert get_quality_confidence(200) == pytest.approx(0.75, abs=0.005)
        assert get_quality_confidence(500) == pytest.approx(0.97, abs=0.005)


class TestApplyQualityConfidenceWeighting:
    @pytest.mark.parametrize("quality", [0.0, 0.2, 0.8, 1.0])
    def test_zero_games_returns_neutral(self, quality):
        assert apply_quality_confidence_weighting(quality, 0) == QUALITY_NEUTRAL_SCORE

    @pytest.mark.parametrize("quality", [0.1, 0.8, 0.95])
    def test_very_large_count_returns_nearly_raw_quality(self, quality):
        result = apply_quality_confidence_weighting(quality, 100_000)
        assert result == pytest.approx(quality, abs=1e-9)

    @pytest.mark.parametrize("quality", [0.0, 0.1, 0.3, 0.7, 0.8, 1.0])
    @pytest.mark.parametrize("games", [1, 10, 50, 100, 500])
    def test_between_neutral_and_quality(self, quality, games):
        result = apply_quality_confidence_weighting(quality, games)
        lo, hi = sorted((quality, QUALITY_NEUTRAL_SCORE))
        assert lo <= result <= hi

    @pytest.mark.parametrize("games", [0, 10, 100, 1000])
    def test_neutral_quality_is_fixed_point(self, games):
        result = apply_quality_confidence_weighting(QUALITY_NEUTRAL_SCORE, games)
        assert result == pytest.approx(QUALITY_NEUTRAL_SCORE, abs=1e-12)

    def test_docstring_examples(self):
        assert apply_quality_confidence_weighting(0.8, 10) == pytest.approx(0.520, abs=0.0005)
        assert apply_quality_confidence_weighting(0.8, 100) == pytest.approx(0.650, abs=0.0005)
        assert apply_quality_confidence_weighting(0.8, 1000) == pytest.approx(0.800, abs=0.0005)
