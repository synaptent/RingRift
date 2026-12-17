"""Gumbel's game-phase budget reads the game's history, not the AI's own counter.

The server builds a new AI for every move, so its own move counter is
always 0; with no move_count on GameState every move got the "very early
game" half budget.
"""

from types import SimpleNamespace

from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.models import AIConfig, BoardType


def _state(board: str, turns: int, players: int = 2):
    history = [SimpleNamespace(player=1 + (i // 2) % players) for i in range(turns * 2)]
    return SimpleNamespace(
        move_history=history,
        players=[object()] * players,
        board=SimpleNamespace(type=BoardType(board)),
    )


def _ai():
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.simulation_budget = 400
    ai.move_count = 0
    return ai


def test_fresh_ai_late_in_game_gets_full_budget():
    ai = _ai()
    assert ai._get_adaptive_budget(_state("square8", 2 * 40)) == 400
    assert ai._get_adaptive_budget(_state("square8", 2 * 2)) == 200


def test_large_board_phase_uses_its_own_size():
    ai = _ai()
    # 40 turns each is late on square8 but still early-mid on square19.
    assert ai._get_adaptive_budget(_state("square19", 2 * 40)) == 300
