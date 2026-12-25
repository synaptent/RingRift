"""run_unified_cmaes.py without a GPU: real games, scored for the right side."""

from __future__ import annotations

from scripts import run_unified_cmaes as unified_cmaes

BASELINE = dict(unified_cmaes.BASE_V1_BALANCED_WEIGHTS)
AIMLESS = dict.fromkeys(BASELINE, 0.0)


def _evaluate(candidate, opponent, **options):
    config = unified_cmaes.CMAESConfig(use_gpu=False, games_per_eval=2, max_moves=400, **options)
    return unified_cmaes.evaluate_fitness(candidate, opponent, config)


def test_finished_games_are_scored_for_the_side_that_won():
    fitness, stats = _evaluate(BASELINE, AIMLESS)
    assert stats["draws"] == 0
    assert fitness == stats["candidate_wins"] / 2
    # The same two games seen from the other side
    mirrored, mirrored_stats = _evaluate(AIMLESS, BASELINE)
    assert mirrored == 1 - fitness
    assert mirrored_stats["candidate_wins"] == stats["baseline_wins"]
    assert fitness == 1.0
