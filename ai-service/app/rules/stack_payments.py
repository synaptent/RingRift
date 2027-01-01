"""Apply explicit stack payments and single-ring removals to replay boards.

Python stacks are bottom-first. A stack's stored map key also identifies its
incremental hash entry. Keep that key even when the move uses the other hex form.
"""

from __future__ import annotations

from collections.abc import Container, Mapping
from typing import TYPE_CHECKING

from app.board_manager import BoardManager, _get_position_keys_for_lookup
from app.core.zobrist import ZobristHash
from app.models import BoardType, GameState, Move, Position, RingStack
from app.rules.elimination import bottom_buried_index, calculate_cap_height

if TYPE_CHECKING:
    from app.rules.mutable_state import MutableStack


def payment_key(position: Position, board_type: BoardType, stacks: Container[str]) -> str:
    """Find the stored entry without projecting an invalid cube onto a valid cell."""
    primary = position.to_key()
    if primary in stacks or board_type not in (BoardType.HEX8, BoardType.HEXAGONAL):
        return primary
    if position.z is not None and position.z != -position.x - position.y:
        return primary
    return next((k for k in _get_position_keys_for_lookup(position, board_type) if k in stacks), primary)


def _remove_rings(state: GameState, key: str, player: int, indices: slice) -> None:
    """Update the counters and incremental hash once, including for a tall cap."""
    board = state.board
    original = board.stacks[key]
    if state.zobrist_hash is not None:
        state.zobrist_hash ^= ZobristHash().get_stack_hash(
            key, original.controlling_player, original.stack_height, tuple(original.rings)
        )

    stack = original.model_copy(deep=True)
    del stack.rings[indices]
    count = len(original.rings) - len(stack.rings)
    stack.stack_height = len(stack.rings)
    if stack.rings:
        stack.controlling_player = stack.rings[-1]
        stack.cap_height = calculate_cap_height(stack.rings)
        board.stacks[key] = stack
        if state.zobrist_hash is not None:
            state.zobrist_hash ^= ZobristHash().get_stack_hash(
                key, stack.controlling_player, stack.stack_height, tuple(stack.rings)
            )
    else:
        del board.stacks[key]

    board.eliminated_rings[str(player)] = board.eliminated_rings.get(str(player), 0) + count
    state.total_rings_eliminated += count
    for owner in state.players:
        if owner.player_number == player:
            owner.eliminated_rings += count
            break


def select_recovery_payment(move: Move, stacks: Mapping[str, RingStack | MutableStack]) -> tuple[str, int]:
    """R113 chooses a buried ring before the strike can expose it.

    Old records without a choice pay from the first eligible stack in board order.
    Removing the top ring leaves the bottom-first index of the payment unchanged.
    """
    if move.extraction_stacks:
        if len(move.extraction_stacks) != 1 or move.extraction_stacks[0] not in stacks:
            raise ValueError("Invalid recovery extraction stack")
        key = move.extraction_stacks[0]
        return key, bottom_buried_index(stacks[key].rings, move.player)

    for key, stack in stacks.items():
        if move.player in stack.rings[:-1]:
            return key, bottom_buried_index(stack.rings, move.player)
    raise ValueError("No buried ring for recovery")


def pay_recovery_cost(state: GameState, player: int, payment: tuple[str, int]) -> None:
    """Apply the preselected ring even if it is now exposed."""
    key, index = payment
    _remove_rings(state, key, player, slice(index, index + 1))


def eliminate_top_ring_at(state: GameState, position: Position, credited_player: int) -> None:
    # Territory collapse repeatedly removes rings until BoardManager.get_stack
    # sees no stack. Use that same lookup here, including for an opponent's rings.
    key = BoardManager.get_stack_key(position, state.board)
    stack = state.board.stacks.get(key)
    if stack and stack.stack_height > 0:
        _remove_rings(state, key, credited_player, slice(-1, None))


def extract_buried_ring_at(state: GameState, position: Position, credited_player: int) -> None:
    key = payment_key(position, state.board.type, state.board.stacks)
    stack = state.board.stacks.get(key)
    if not stack or stack.stack_height <= 1:
        raise ValueError(f"Cannot extract buried ring - no eligible stack at {key}")
    index = bottom_buried_index(stack.rings, credited_player)
    _remove_rings(state, key, credited_player, slice(index, index + 1))


def apply_stack_payment(state: GameState, move: Move) -> None:
    """R022, R100, R114, R122, R145. The caller validates the phase and target."""
    if move.to is None:
        raise ValueError("Missing stack payment target")
    if move.elimination_context == "recovery":
        extract_buried_ring_at(state, move.to, move.player)
        return

    key = payment_key(move.to, state.board.type, state.board.stacks)
    stack = state.board.stacks.get(key)
    if not stack:
        raise ValueError(f"Cannot apply forced elimination - no stack at {key} for player {move.player}")

    # The legacy cap fallback is one. A line payment always takes exactly one.
    count = 1 if move.elimination_context == "line" else max(1, stack.cap_height or 0)
    _remove_rings(state, key, move.player, slice(-count, None))
