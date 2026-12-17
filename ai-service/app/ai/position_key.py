"""Board contents shared by move generation and in-process search keys."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.models import BoardState
    from app.rules.mutable_state import MutableGameState


def board_contents(board: BoardState | MutableGameState) -> tuple:
    """Snapshot values, independent of insertion order or mutable ring lists.

    Distinct stacks can map to the same slot in the finite Zobrist table.
    Collapsed cell ownership also matters even at equal territory counts.
    """
    stacks = frozenset(
        (key, stack.controlling_player, stack.stack_height, stack.cap_height, tuple(stack.rings))
        for key, stack in board.stacks.items()
    )
    markers = frozenset(
        (key, marker.player, marker.type if hasattr(marker, "type") else marker.marker_type)
        for key, marker in board.markers.items()
    )
    return stacks, markers, frozenset(board.collapsed_spaces.items())
