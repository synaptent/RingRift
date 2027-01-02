"""Which recorded actions belong to the current turn. Mirrors turnHistory.ts."""

from __future__ import annotations

from collections.abc import Iterator

from ..models import GameState, Move, MoveType

# Every turn records exactly one of these first (RR-CANON-R075).
_TURN_OPENING = frozenset({MoveType.PLACE_RING, MoveType.SKIP_PLACEMENT, MoveType.NO_PLACEMENT_ACTION})


def current_turn_moves(state: GameState, player: int) -> Iterator[Move]:
    """The recorded actions of ``player``'s current turn, latest first.

    A change of player does not mark every turn boundary: the last player with
    rings takes one turn after another, and those are separate turns.
    """
    for move in reversed(state.move_history):
        if move.player != player:
            return
        yield move
        if move.type in _TURN_OPENING:
            return


def claims_cost_buried_ring(state: GameState, player: int) -> bool:
    """After a recovery slide a claim costs a buried ring (RR-CANON-R114).

    Not for a player who had a stack when the turn began: that claim has the usual rule and price.
    """
    points = state.turn_points
    return not (points and points.stack_at_turn_start) and any(
        move.type == MoveType.RECOVERY_SLIDE for move in current_turn_moves(state, player)
    )
