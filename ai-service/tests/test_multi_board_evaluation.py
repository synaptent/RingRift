"""
Multi-board evaluation fitness tests for CMA-ES optimization.

The slow tests play whole games on several boards, which takes a few minutes. They run
every night (gpu-regression-nightly.yml), not on pull requests.
"""

import os
import sys
import unittest

import pytest

# Ensure app.* and scripts.* imports resolve when running tests
# directly under ai-service/.
sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

from app.ai.heuristic_weights import (  # type: ignore
    BASE_V1_BALANCED_WEIGHTS,
)
from app.models import BoardType  # type: ignore
from app.rules.core import get_max_game_moves
from scripts.run_cmaes_optimization import (  # type: ignore
    evaluate_fitness_over_boards,
)


class MultiBoardEvaluationTest(unittest.TestCase):
    def test_single_board_aggregate_matches_per_board(self) -> None:
        baseline = dict(BASE_V1_BALANCED_WEIGHTS)
        boards = [BoardType.SQUARE8]

        agg, per_board = evaluate_fitness_over_boards(
            candidate_weights=baseline,
            baseline_weights=baseline,
            games_per_eval=2,
            boards=boards,
            opponent_mode="baseline-only",
            max_moves=10,
            verbose=False,
            eval_mode="initial-only",
            state_pool_id=None,
            seed=12345,
        )

        self.assertIn(BoardType.SQUARE8, per_board)
        self.assertAlmostEqual(agg, per_board[BoardType.SQUARE8])
        self.assertGreaterEqual(agg, 0.0)
        self.assertLessEqual(agg, 1.0)


@pytest.mark.slow
@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    ("boards", "games"),
    [
        # On this small board the zero profile does win a game now and then.
        ([BoardType.SQUARE8], 16),
        ([BoardType.SQUARE19, BoardType.HEXAGONAL], 2),
    ],
    ids=["small-board", "large-boards"],
)
def test_zero_profile_loses_to_baseline_on_every_board(boards: list[BoardType], games: int) -> None:
    """A profile without any weights must lose most games that are played to the end.

    With win limits that are too low for a large board, it wins most of them instead.
    """
    baseline = dict(BASE_V1_BALANCED_WEIGHTS)
    stats: list[dict] = []

    aggregate, per_board = evaluate_fitness_over_boards(
        candidate_weights=dict.fromkeys(baseline, 0.0),
        baseline_weights=baseline,
        games_per_eval=games,
        boards=boards,
        opponent_mode="baseline-only",
        max_moves=max(get_max_game_moves(board, 2) for board in boards),
        eval_mode="initial-only",
        seed=10777,  # With square8's limits, the zero profile wins these games on both large boards.
        eval_randomness=0.02,  # With 0.0 the seed is ignored.
        debug_hook=stats.append,
    )

    assert [(s["board_type"], s["draws"]) for s in stats] == [(board, 0) for board in boards], "a game has no winner"
    assert list(per_board) == boards
    assert all(fitness < 0.5 for fitness in per_board.values()), per_board
    assert aggregate == pytest.approx(sum(per_board.values()) / len(boards))


if __name__ == "__main__":
    unittest.main()
