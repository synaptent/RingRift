"""Unit tests for converting a score against N - 1 equal opponents into Elo."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

from app.training.elo_algorithms import elo_diff_from_score, expected_scores

AI_SERVICE_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_equal_players_differ_by_zero(num_players: int) -> None:
    assert elo_diff_from_score(1.0 / num_players, num_players=num_players) == pytest.approx(
        0.0, abs=1e-9
    )


@pytest.mark.parametrize("score", [0.01, 0.1, 0.25, 0.5, 0.52, 0.75, 0.9, 0.99])
def test_two_players_use_the_usual_formula(score: float) -> None:
    diff = elo_diff_from_score(score, num_players=2)

    assert diff == 400.0 * math.log10(score / (1.0 - score))
    assert expected_scores(1500.0 + diff, 1500.0)[0] == pytest.approx(score)


@pytest.mark.parametrize("num_players", [2, 3, 4])
@pytest.mark.parametrize("true_diff", [-400.0, -100.0, 0.0, 100.0, 400.0])
def test_recovers_the_strength_that_produced_the_score(num_players: int, true_diff: float) -> None:
    strength = 10.0 ** (true_diff / 400.0)
    score = strength / (strength + (num_players - 1))

    assert elo_diff_from_score(score, num_players=num_players) == pytest.approx(true_diff)


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_higher_scores_never_rate_lower(num_players: int) -> None:
    diffs = [elo_diff_from_score(i / 1000, num_players=num_players) for i in range(1001)]

    assert diffs == sorted(diffs)


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_perfect_and_zero_scores_stay_finite(num_players: int) -> None:
    lowest = elo_diff_from_score(0.0, num_players=num_players)
    highest = elo_diff_from_score(1.0, num_players=num_players)

    assert lowest == elo_diff_from_score(0.01, num_players=num_players)
    assert highest == elo_diff_from_score(0.99, num_players=num_players)
    assert math.isfinite(lowest) and math.isfinite(highest)
    assert lowest < 0.0 < highest


@pytest.mark.parametrize("num_players", [-1, 0, 1])
def test_rejects_fewer_than_two_players(num_players: int) -> None:
    with pytest.raises(ValueError, match="num_players must be >= 2"):
        elo_diff_from_score(0.5, num_players=num_players)


def test_player_count_must_be_given() -> None:
    with pytest.raises(TypeError, match="num_players"):
        elo_diff_from_score(0.5)


def test_importing_the_helpers_does_not_load_torch() -> None:
    code = "import sys, app.training.elo_algorithms; sys.exit('torch' in sys.modules)"

    subprocess.run([sys.executable, "-c", code], cwd=AI_SERVICE_ROOT, check=True, timeout=60)
