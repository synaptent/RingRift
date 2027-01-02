"""Chain capture logic for RingRift rules engine.

Implements chain capture mechanics including segment recording, jump validation,
and attack direction calculation. Mirrors TS ChainCaptureAggregate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.board_manager import BoardManager, _movement_rays
from app.models import (
    BoardState,
    BoardType,
    GameState,
    Move,
    MoveType,
    Position,
)

from .geometry import BoardGeometry


@dataclass
class PyChainCaptureSegment:
    """
    Python analogue of TS ChainCaptureSegment.

    Records one capture segment within a chain.
    """

    from_pos: Position
    target_pos: Position
    landing_pos: Position
    captured_cap_height: int


@dataclass
class PyChainCaptureStateSnapshot:
    """
    Lightweight snapshot for capture-chain enumeration.

    Mirrors TS ChainCaptureStateSnapshot.
    """

    player: int
    current_position: Position
    captured_this_chain: list[Position]


@dataclass
class PyChainCaptureEnumerationOptions:
    """
    Enumeration options for chain-capture segments.

    disallow_revisited_targets is intended for analysis/search tools only
    and must remain False for rules-level enumeration.
    """

    disallow_revisited_targets: bool = False
    move_number: int | None = None
    kind: Literal["initial", "continuation"] = "continuation"


@dataclass
class PyChainCaptureContinuationInfo:
    """
    Python analogue of TS ChainCaptureContinuationInfo.
    """

    must_continue: bool
    available_continuations: list[Move]


@dataclass
class PyCaptureSegmentParams:
    """
    Parameters for applying a single capture segment.
    """

    from_pos: Position
    target_pos: Position
    landing_pos: Position
    player: int
    leaves: Literal["top", "bottom"] | None = None


@dataclass
class PyCaptureApplicationOutcome:
    """
    Result of applying a capture segment.
    """

    next_state: GameState
    rings_transferred: int
    chain_continuation_required: bool


def validate_capture_segment_on_board_py(
    board_type: BoardType,
    from_pos: Position,
    target_pos: Position,
    landing_pos: Position,
    player: int,
    board: BoardState,
) -> bool:
    """
    Canonical, board-local validator for a single capture segment.

    Mirrors the shared TS core.validateCaptureSegmentOnBoard helper and
    the Python GameEngine._validate_capture_segment_on_board_for_reachability
    semantics. Landing on a marker is legal and incurs a cap cost.

    This helper is intentionally pure: it depends only on the provided
    board view and does not mutate it.
    """
    # Square and cube keys must agree with the board representation.
    hex_board = board_type in (BoardType.HEXAGONAL, BoardType.HEX8)
    if any((p.z is not None) != hex_board for p in (from_pos, target_pos, landing_pos)):
        return False

    # Basic position validity
    if not BoardManager.is_valid_position(from_pos, board_type, board.size):
        return False
    if not BoardManager.is_valid_position(target_pos, board_type, board.size):
        return False
    if not BoardManager.is_valid_position(landing_pos, board_type, board.size):
        return False

    attacker = BoardManager.get_stack(from_pos, board)
    if not attacker or attacker.controlling_player != player:
        return False

    target_stack = BoardManager.get_stack(target_pos, board)
    if not target_stack:
        return False

    # Cap-height constraint: attacker.cap_height >= target.cap_height
    if attacker.cap_height < target_stack.cap_height:
        return False
    # A ring that this stack has just left there.
    if board.left_rings and BoardManager.get_stack_key(target_pos, board) in board.left_rings:
        return False

    # Direction from attacker to target must lie on a legal capture ray.
    dx = target_pos.x - from_pos.x
    dy = target_pos.y - from_pos.y
    dz = (target_pos.z or 0) - (from_pos.z or 0)

    if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
        coord_changes = sum(1 for d in (dx, dy, dz) if d != 0)
        if coord_changes != 2:
            return False
    else:
        if dx == 0 and dy == 0:
            return False
        if dx != 0 and dy != 0 and abs(dx) != abs(dy):
            return False

    # Path from attacker to target (exclusive) must be clear of stacks and
    # collapsed spaces; markers are allowed.
    path_to_target = BoardGeometry.get_path_positions(
        from_pos,
        target_pos,
    )[1:-1]
    for pos in path_to_target:
        if not BoardManager.is_valid_position(pos, board_type, board.size):
            return False
        if BoardManager.is_collapsed_space(pos, board):
            return False
        if BoardManager.get_stack(pos, board):
            return False

    # Landing must be beyond target in the same direction from from_pos.
    dx2 = landing_pos.x - from_pos.x
    dy2 = landing_pos.y - from_pos.y
    dz2 = (landing_pos.z or 0) - (from_pos.z or 0)

    # R101 requires one straight ray, including any zero component.
    target_steps = max(abs(dx), abs(dy), abs(dz))
    landing_steps = max(abs(dx2), abs(dy2), abs(dz2))
    if (
        landing_steps <= target_steps
        or dx * landing_steps != dx2 * target_steps
        or dy * landing_steps != dy2 * target_steps
        or dz * landing_steps != dz2 * target_steps
    ):
        return False

    # Total distance must be at least the attacker's stack height.
    segment_distance = BoardGeometry.calculate_distance(
        board_type,
        from_pos,
        landing_pos,
    )
    if segment_distance < attacker.stack_height:
        return False

    # Path from target to landing (exclusive) must also be clear.
    path_from_target = BoardGeometry.get_path_positions(
        target_pos,
        landing_pos,
    )[1:-1]
    for pos in path_from_target:
        if not BoardManager.is_valid_position(pos, board_type, board.size):
            return False
        if BoardManager.is_collapsed_space(pos, board):
            return False
        if BoardManager.get_stack(pos, board):
            return False

    # Landing space must be empty (no stack) and not collapsed.
    if BoardManager.is_collapsed_space(landing_pos, board):
        return False
    # A marker of either color is legal. The mutator charges the cap cost.
    return BoardManager.get_stack(landing_pos, board) is None


def enumerate_capture_moves_py(
    state: GameState,
    player: int,
    from_pos: Position,
    *,
    move_number: int | None = None,
    kind: Literal["initial", "continuation"] = "initial",
) -> list[Move]:
    """
    Enumerate all legal overtaking capture segments from a given origin.

    This is the Python analogue of TS CaptureAggregate.enumerateCaptureMoves.

    It walks each capture ray, finds the first capturable target stack with
    attacker.cap_height >= target.cap_height, and then enumerates all legal
    landing positions beyond that target.

    OPTIMIZATION: This version inlines the distance and path validation to
    avoid redundant re-validation of attacker/target/path-to-target that
    was being done in validate_capture_segment_on_board_py for each landing.
    """
    board = state.board
    board_type = board.type
    size = board.size

    from_pos = BoardManager.move_origin(from_pos, board_type)
    attacker = BoardManager.get_stack(from_pos, board)
    if not attacker or attacker.controlling_player != player:
        return []

    attacker_stack_height = attacker.stack_height
    move_num = move_number if move_number is not None else len(state.move_history) + 1
    moves: list[Move] = []
    stacks = board.stacks
    collapsed = board.collapsed_spaces
    left_rings = board.left_rings or ()

    for ray in _movement_rays(board_type, size, from_pos):
        # Consume through the first blocking stack, then continue along the
        # same ray for landings. Markers permit passage and landing (R102).
        cells = iter(ray)
        target_pos: Position | None = None

        for pos, key, alternate in cells:
            if key in collapsed or (alternate is not None and alternate in collapsed):
                break
            stack_at_pos = stacks.get(key)
            if stack_at_pos is None and alternate is not None:
                stack_at_pos = stacks.get(alternate)
            if stack_at_pos and stack_at_pos.stack_height > 0:
                # Per RR-CANON-R101 and SHARED_ENGINE_CONSOLIDATION_PLAN:
                # Self-capture IS legal (can overtake own stacks).
                # Cap-height comparison: attacker.cap_height >= target.cap_height
                if attacker.cap_height >= stack_at_pos.cap_height and key not in left_rings:
                    target_pos = pos
                # Any stack (own or enemy) blocks the ray
                break

        if target_pos is None:
            continue

        # Step 2: enumerate possible landing positions beyond the target
        # along the remainder of the same ray.
        for landing_pos, key, alternate in cells:
            if key in collapsed or stacks.get(key):
                break
            if alternate is not None and (alternate in collapsed or stacks.get(alternate)):
                break

            # Total distance from attacker to landing - always use proper distance
            # calculation to match TypeScript SSoT at src/shared/engine/core.ts:429
            segment_distance = BoardGeometry.calculate_distance(
                board_type, from_pos, landing_pos
            )

            if segment_distance >= attacker_stack_height:
                move_type = (
                    MoveType.OVERTAKING_CAPTURE
                    if kind == "initial"
                    else MoveType.CONTINUE_CAPTURE_SEGMENT
                )
                moves.append(
                    Move(
                        id=(
                            f"capture-"
                            f"{from_pos.to_key()}-"
                            f"{target_pos.to_key()}-"
                            f"{landing_pos.to_key()}-"
                            f"{move_num}"
                        ),
                        type=move_type,
                        player=player,
                        from_pos=from_pos,  # type: ignore[arg-type]
                        to=landing_pos,
                        capture_target=target_pos,  # type: ignore[arg-type]
                        timestamp=state.last_move_at,
                        thinkTime=0,
                        moveNumber=move_num,
                    )
                )

    return moves


def enumerate_chain_capture_segments_py(
    state: GameState,
    snapshot: PyChainCaptureStateSnapshot,
    options: PyChainCaptureEnumerationOptions | None = None,
) -> list[Move]:
    """
    Enumerate all legal chain-capture continuation segments from a snapshot.

    Mirrors TS CaptureAggregate.enumerateChainCaptureSegments:

    - Uses enumerate_capture_moves_py for geometry.
    - Optionally filters revisited targets when
      disallow_revisited_targets is set.
    - Normalises Move.type based on kind ("initial" vs "continuation").
    """
    opts = options or PyChainCaptureEnumerationOptions()
    move_num = (
        opts.move_number
        if opts.move_number is not None
        else len(state.move_history) + 1
    )

    base_moves = enumerate_capture_moves_py(
        state,
        snapshot.player,
        snapshot.current_position,
        move_number=move_num,
        kind=opts.kind,
    )

    if opts.disallow_revisited_targets and snapshot.captured_this_chain:
        visited_keys = {
            BoardManager.move_origin(pos, state.board.type).to_key()
            for pos in snapshot.captured_this_chain
        }
        filtered: list[Move] = []
        for move in base_moves:
            if move.capture_target is None:
                filtered.append(move)
                continue
            if move.capture_target.to_key() not in visited_keys:
                filtered.append(move)
        return filtered

    return base_moves


def get_chain_capture_continuation_info_py(
    state: GameState,
    player: int,
    current_position: Position,
) -> PyChainCaptureContinuationInfo:
    """
    Convenience wrapper that answers "must this chain continue?" in a
    single call, returning both the boolean and the concrete segment list.

    Mirrors TS CaptureAggregate.getChainCaptureContinuationInfo.
    """
    snapshot = PyChainCaptureStateSnapshot(
        player=player,
        current_position=current_position,
        captured_this_chain=[],
    )
    segments = enumerate_chain_capture_segments_py(
        state,
        snapshot,
        PyChainCaptureEnumerationOptions(kind="continuation"),
    )
    return PyChainCaptureContinuationInfo(
        must_continue=len(segments) > 0,
        available_continuations=segments,
    )


def apply_capture_segment_py(
    state: GameState,
    params: PyCaptureSegmentParams,
) -> PyCaptureApplicationOutcome:
    """
    Apply a single capture segment and return the resulting state and
    whether further captures are available.

    This function delegates the actual mutation semantics to the canonical
    GameEngine.apply_move implementation to avoid duplicating capture
    mutation logic in multiple places. It is therefore pure with respect
    to the input GameState: the returned GameState is a new instance, and
    the input ``state`` is left unchanged.
    """
    from app.game_engine import GameEngine  # Local import to avoid cycles

    move_number = len(state.move_history) + 1
    move = Move(
        id=(
            f"capture-"
            f"{params.from_pos.to_key()}-"
            f"{params.target_pos.to_key()}-"
            f"{params.landing_pos.to_key()}-"
            f"{move_number}"
        ),
        type=MoveType.OVERTAKING_CAPTURE,
        player=params.player,
        from_pos=params.from_pos,  # type: ignore[arg-type]
        to=params.landing_pos,
        capture_target=params.target_pos,  # type: ignore[arg-type]
        leaves=params.leaves,
        timestamp=state.last_move_at,
        thinkTime=0,
        moveNumber=move_number,
    )

    next_state = GameEngine.apply_move(state, move)

    continuation_info = get_chain_capture_continuation_info_py(
        next_state,
        params.player,
        params.landing_pos,
    )

    return PyCaptureApplicationOutcome(
        next_state=next_state,
        rings_transferred=1,
        chain_continuation_required=continuation_info.must_continue,
    )


def apply_capture_py(
    state: GameState,
    move: Move,
) -> tuple[bool, GameState | None, list[Position] | str]:
    """
    High-level capture application helper, analogous to TS applyCapture.

    Returns a triple ``(success, next_state_or_none, continuation_or_error)``:

    - On success, ``success`` is True, ``next_state_or_none`` is the new
      GameState produced by applying the capture, and ``continuation_or_error``
      is a list of landing positions for any mandatory continuation segments.
    - On failure, ``success`` is False, ``next_state_or_none`` is None,
      and ``continuation_or_error`` is a human-readable error string.
    """
    if move.type not in (
        MoveType.OVERTAKING_CAPTURE,
        MoveType.CONTINUE_CAPTURE_SEGMENT,
        MoveType.CHAIN_CAPTURE,
    ):
        return (
            False,
            None,
            f"Expected overtaking or chain capture move, got {move.type}",
        )

    if move.from_pos is None or move.capture_target is None:
        return (
            False,
            None,
            "Move.from and Move.captureTarget are required for capture moves",
        )

    params = PyCaptureSegmentParams(
        from_pos=move.from_pos,
        target_pos=move.capture_target,
        landing_pos=move.to,
        player=move.player,
        leaves=move.leaves,
    )

    outcome = apply_capture_segment_py(state, params)

    continuation_info = get_chain_capture_continuation_info_py(
        outcome.next_state,
        move.player,
        move.to,
    )
    continuation_landings = [
        seg.to
        for seg in continuation_info.available_continuations
        if seg.to is not None
    ]

    return True, outcome.next_state, continuation_landings
