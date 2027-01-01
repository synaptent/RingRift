"""``rulesOptions.leaveRing``: leaving a ring behind. Mirrors ``src/shared/engine/leaveRing.ts``.

With ``"either"`` a stack of two or more that moves or jumps may leave its top or its bottom ring on
the space instead of a marker, with ``"jumps"`` only when it jumps. Distance and what may be jumped go by the stack as it stood. The ring left is
a stack of its own for the player of its colour. With ``leftRings = "safe"`` it cannot be jumped again
in the same turn: ``board.left_rings`` lists those spaces until the jumps of the turn end.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from app.board_manager import BoardManager
from app.models import GameState, Move, MoveType, RingStack

if TYPE_CHECKING:
    from app.rules.mutable_state import MutableStack

LEAVE_RING = ("either", "jumps")
_STEPS = frozenset({MoveType.MOVE_STACK, MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT})


def may_leave_rings(state: GameState) -> bool:
    """Whether the game has the option."""
    return (state.rules_options or {}).get("leaveRing") in LEAVE_RING


def rings_stay_safe(rules: dict | None) -> bool:
    """Whether a ring just left cannot be jumped again in the same turn."""
    return (rules or {}).get("leftRings") == "safe"


def rings_to_leave(rings: list[int]) -> tuple[str, ...]:
    """What a stack can leave instead of a marker. With rings of one colour both ends are the same."""
    if len(rings) < 2:
        return ()
    return ("top",) if len(set(rings)) == 1 else ("top", "bottom")


def _choices(state: GameState, move: Move) -> tuple[str, ...]:
    if not may_leave_rings(state) or move.type not in _STEPS or move.from_pos is None:
        return ()
    if move.type == MoveType.MOVE_STACK and state.rules_options["leaveRing"] == "jumps":
        return ()
    stack = BoardManager.get_stack(move.from_pos, state.board)
    return rings_to_leave(stack.rings) if stack else ()


def with_rings_to_leave(state: GameState, moves: list[Move]) -> list[Move]:
    """Every step with a marker, followed by the same step with each ring that may stay instead."""
    if not may_leave_rings(state):
        return moves
    return [
        variant
        for move in moves
        for variant in (
            move,
            *(
                move.model_copy(update={"id": f"{move.id}-leaves-{ring}", "leaves": ring})
                for ring in _choices(state, move)
            ),
        )
    ]


def leaves_legally(state: GameState, move: Move) -> bool:
    """Whether a move leaves nothing, or a ring that its stack may leave."""
    return move.leaves is None or move.leaves in _choices(state, move)


def split_rings(rings: list[int], leaves: str) -> tuple[int, list[int]]:
    """The ring that stays and the rings that go on, both from bottom to top."""
    return (rings[-1], rings[:-1]) if leaves == "top" else (rings[0], rings[1:])


def stack_of(stack: RingStack | MutableStack, rings: list[int]) -> RingStack:
    """A stack with these rings on the space of ``stack``."""
    owner = rings[-1]
    cap = next((i for i, ring in enumerate(reversed(rings)) if ring != owner), len(rings))
    return RingStack(
        position=stack.position, rings=rings, stackHeight=len(rings), capHeight=cap, controllingPlayer=owner
    )
