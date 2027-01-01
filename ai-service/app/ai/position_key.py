"""Board contents shared by move generation and in-process search keys."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.models import BoardState
    from app.rules.mutable_state import MutableGameState


_EMPTY_FROZENSET: frozenset = frozenset()


def board_contents(board: BoardState | MutableGameState) -> tuple:
    """Snapshot values, independent of insertion order or mutable ring lists.

    Distinct stacks can map to the same slot in the finite Zobrist table.
    Collapsed cell ownership also matters even at equal territory counts.
    """
    raw_stacks = board.stacks
    stacks = (
        frozenset(
            (key, stack.controlling_player, stack.stack_height, stack.cap_height, tuple(stack.rings))
            for key, stack in raw_stacks.items()
        )
        if raw_stacks
        else _EMPTY_FROZENSET
    )
    raw_markers = board.markers
    markers = (
        frozenset(
            (key, marker.player, marker.type if hasattr(marker, "type") else marker.marker_type)
            for key, marker in raw_markers.items()
        )
        if raw_markers
        else _EMPTY_FROZENSET
    )
    raw_collapsed = board.collapsed_spaces
    collapsed = frozenset(raw_collapsed.items()) if raw_collapsed else _EMPTY_FROZENSET
    return stacks, markers, collapsed, frozenset(board.left_rings or ())
