"""Which judgement the levels use in games with points."""

from __future__ import annotations

from ..models import AIType, BoardType, GameState
from ..rules.multiplier_scoring import uses_multiplier_scoring


def hand_judgement_is_better(state: GameState, ai_type: AIType) -> bool:
    """Two players on square8 with points: the networks learned the rules without points.

    With the same search and 2 s a turn the hand judgement beat them in 36 of 40 games
    (Descent), 29 of 40 (MCTS) and 29 of 40 (minimax), 28 Dec 2026. The hex8 networks
    held up in the same test (13, 13 and 22 of 40 for the hand judgement). Other boards
    and player counts are not measured; they keep their networks. Gumbel search needs one.
    """
    return (
        uses_multiplier_scoring(state)
        and state.board.type == BoardType.SQUARE8
        and len(state.players) == 2
        and ai_type in (AIType.MINIMAX, AIType.DESCENT, AIType.MCTS)
    )
