"""
Recovery Action Implementation for RingRift AI Service.

This module implements the recovery action (RR-CANON-R110–R115) which allows
players without stacks, but with markers and buried rings, to slide a marker.
Rings in hand do not prevent it: such a player records skip_placement first.

Mirrors src/shared/engine/aggregates/RecoveryAggregate.ts

Cost Model (Option 1 / Option 2):
- Exact-length lines: Always collapse all markers, cost = 1 buried ring (Option 1 only)
- Overlength lines: Player chooses:
  - Option 1: Collapse all markers, cost = 1 buried ring
  - Option 2: Collapse exactly lineLength consecutive markers, cost = 0 (free)
- Two or more lines completed at once: the player chooses which one to collapse,
  and collapse_positions records the choice for both options.

**Important:** Recovery moves use buried ring extraction, NOT stack cap elimination.
This is intentionally cheaper than normal territory processing which requires
eliminating an entire stack cap. All controlled stacks (including height-1
standalone rings) are eligible for territory cap elimination.

Recovery moves CAN cause territory disconnection. If a recovery slide (line or
fallback) results in territory disconnection, the triggered territory processing
uses the recovery exception cost (1 buried ring), not an entire stack cap.

**SSoT Policy:**
The canonical rules defined in RULES_CANONICAL_SPEC.md are the ultimate
authority. The TS shared engine (src/shared/engine/**) is the primary
executable derivation. This Python module must mirror the canonical rules
and TS implementation. If this code disagrees with either, this code must
be updated—never the other way around.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from app.board_manager import BoardManager
from app.core.zobrist import ZobristHash
from app.models import (
    BoardState,
    BoardType,
    GamePhase,
    GameState,
    MarkerInfo,
    Move,
    MoveType,
    Position,
)
from app.rules.core import (
    count_buried_rings,
    get_effective_line_length,
    is_eligible_for_recovery,
)

# Recovery option type alias (for line recovery Option 1/2)
RecoveryOption = Literal[1, 2]

# Recovery mode type alias (which success criterion was met per RR-CANON-R112)
# - "line": Condition (a) - completes a line of at least lineLength markers
# - "fallback": Condition (b) - no line available, but any adjacent slide is legal
# - "stack_strike": Experimental (v1) fallback-class recovery. When enabled via
#   RINGRIFT_RECOVERY_STACK_STRIKE_V1=1 and no line-forming recovery exists,
#   a player may slide a marker onto an adjacent stack to eliminate that stack's
#   top ring; the marker is removed. Costs 1 buried ring extraction.
# Note: Territory disconnection was removed as a recovery criterion
RecoveryMode = Literal["line", "fallback", "stack_strike"]


# ═══════════════════════════════════════════════════════════════════════════
# RECOVERY TYPES
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class RecoverySlideTarget:
    """A valid target position for a recovery slide move (before option selection)."""

    from_pos: Position
    to_pos: Position
    markers_in_line: int  # number of markers (including the sliding marker) that form the line
    is_overlength: bool  # whether this is an overlength line (> lineLength)
    option1_cost: int  # always 1 for Option 1 (collapse all)
    option2_available: bool  # True only for overlength lines
    option2_cost: int  # always 0 for Option 2 (collapse lineLength, free)
    line_positions: list[Position]  # all marker positions in the line
    # Deprecated: use option1_cost/option2_cost instead
    cost: int = 1  # kept for backwards compatibility


@dataclass
class RecoveryValidationResult:
    """Result of validating a recovery slide move."""

    valid: bool
    reason: str | None = None
    markers_in_line: int = 0
    is_overlength: bool = False
    option_used: RecoveryOption | None = None
    cost: int = 0  # Effective cost based on option used
    line_positions: list[Position] = field(default_factory=list)  # Positions in the formed line


@dataclass
class RecoveryApplicationOutcome:
    """Outcome of applying a recovery slide."""

    success: bool
    error: str | None = None
    option_used: RecoveryOption | None = None
    rings_extracted: int = 0  # 1 for Option 1, 0 for Option 2
    line_positions: list[Position] = field(default_factory=list)  # All markers in the formed line
    collapsed_positions: list[Position] = field(default_factory=list)  # Markers that were collapsed


@dataclass
class EligibleExtractionStack:
    """Information about a stack eligible for buried ring extraction."""

    position_key: str  # Position key of the stack (e.g., "3,4")
    position: Position  # Position of the stack
    bottom_ring_index: int  # Index of the bottommost buried ring in the stack.rings list
    stack_height: int  # Total stack height
    controlling_player: int  # Current controlling player (top ring owner)


@dataclass
class ExpandedRecoveryTarget:
    """
    An expanded recovery target supporting line and fallback criteria (RR-CANON-R112).

    This replaces RecoverySlideTarget for the expanded recovery rules.
    Note: Territory disconnection was removed as a recovery criterion.
    """

    from_pos: Position
    to_pos: Position
    recovery_mode: RecoveryMode  # "line" or "fallback"

    # Line recovery fields (mode == "line")
    markers_in_line: int = 0
    is_overlength: bool = False
    line_positions: list[Position] = field(default_factory=list)

    # Cost information
    # - Line: Option 1 = 1, Option 2 (overlength only) = 0
    # - Fallback: 1
    min_cost: int = 1  # Minimum buried rings needed


# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════


_ZOBRIST = ZobristHash()

_HEX_MOORE_DIRECTIONS: tuple[tuple[int, int, int | None], ...] = (
    (1, 0, -1),
    (0, 1, -1),
    (-1, 1, 0),
    (-1, 0, 1),
    (0, -1, 1),
    (1, -1, 0),
)

_SQUARE_MOORE_DIRECTIONS: tuple[tuple[int, int, int | None], ...] = (
    (-1, -1, None),
    (-1, 0, None),
    (-1, 1, None),
    (0, -1, None),
    (0, 1, None),
    (1, -1, None),
    (1, 0, None),
    (1, 1, None),
)


def _get_moore_directions(board_type: BoardType) -> tuple[tuple[int, int, int | None], ...]:
    """
    Get Moore neighborhood directions (8 directions for square boards,
    6 axial directions for hex).
    """
    if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
        return _HEX_MOORE_DIRECTIONS
    return _SQUARE_MOORE_DIRECTIONS


def _get_position_keys_for_lookup(pos: Position, board_type: BoardType) -> list[str]:
    """
    Get all possible key formats for a position to handle hex parity.

    RR-PARITY-FIX-2025-12-22: For hex boards, markers may be stored with
    "x,y,z" or "x,y" key format. Try both to match TypeScript behavior.

    Args:
        pos: Position to get keys for
        board_type: Board type to determine if hex fallback needed

    Returns:
        List of key strings to try (primary first, then alternates)
    """
    primary_key = pos.to_key()
    keys = [primary_key]

    is_hex = board_type in (BoardType.HEXAGONAL, BoardType.HEX8)
    if is_hex:
        parts = primary_key.split(",")
        if len(parts) == 3:
            # Primary was "x,y,z", also try "x,y"
            short_key = f"{parts[0]},{parts[1]}"
            keys.append(short_key)
        elif len(parts) == 2:
            # Primary was "x,y", also try "x,y,z"
            z = -int(parts[0]) - int(parts[1])
            full_key = f"{parts[0]},{parts[1]},{z}"
            keys.append(full_key)

    return keys


def _find_marker_key_with_fallback(
    board: BoardState,
    pos: Position,
) -> tuple[str | None, MarkerInfo | None]:
    """Find ``(dict_key, marker)`` at ``pos``, trying alternate hex key formats."""
    for key in _get_position_keys_for_lookup(pos, board.type):
        marker = board.markers.get(key)
        if marker is not None:
            return key, marker
    return None, None


def _get_marker_with_fallback(
    board: BoardState,
    pos: Position,
) -> MarkerInfo | None:
    """
    Get marker at position, trying alternate key formats for hex boards.

    RR-PARITY-FIX-2025-12-22: Mirrors TypeScript getMarker() fallback logic.
    """
    _, marker = _find_marker_key_with_fallback(board, pos)
    return marker


def _add_direction(pos: Position, direction: tuple[int, int, int | None], scale: int = 1) -> Position:
    """Add a direction vector to a position.

    RR-PARITY-FIX-2025-12-22: For hex boards, if pos.z is None but direction
    has a z component (hex direction), compute z from the cube coordinate
    constraint x + y + z = 0.
    """
    new_x = pos.x + direction[0] * scale
    new_y = pos.y + direction[1] * scale
    new_z = None

    if direction[2] is not None:
        # This is a hex direction with z component
        if pos.z is not None:
            # Position has z, add normally
            new_z = pos.z + direction[2] * scale
        else:
            # Position missing z - compute from cube constraint x + y + z = 0
            # First infer original z, then add direction
            inferred_z = -pos.x - pos.y
            new_z = inferred_z + direction[2] * scale
    elif pos.z is not None:
        # Position has z but direction doesn't (non-hex direction)
        new_z = pos.z

    return Position(x=new_x, y=new_y, z=new_z)


def _is_adjacent(board_type: BoardType, pos1: Position, pos2: Position) -> bool:
    """Check if two positions are adjacent (Moore neighborhood for square, hex-adjacent for hex)."""
    is_hex = board_type in (BoardType.HEXAGONAL, BoardType.HEX8)
    pos2_z = (
        pos2.z
        if pos2.z is not None
        else (-pos2.x - pos2.y)
    ) if is_hex else None
    directions = _get_moore_directions(board_type)
    for direction in directions:
        neighbor = _add_direction(pos1, direction, 1)
        if neighbor.x == pos2.x and neighbor.y == pos2.y:
            if is_hex:
                if neighbor.z == pos2_z:
                    return True
            else:
                return True
    return False


def _can_marker_slide_to(
    board: BoardState,
    from_pos: Position,
    to_pos: Position,
    player: int,
) -> bool:
    """
    Check if a marker can slide from from_pos to to_pos.

    Requirements:
    - Target must be adjacent (Moore/hex-adjacent)
    - Target must be empty (no stack, no marker, not collapsed)
    - Target must be a valid board position
    """
    # Must be adjacent
    if not _is_adjacent(board.type, from_pos, to_pos):
        return False

    # Must be valid position on board
    if not BoardManager.is_valid_position(to_pos, board.type, board.size):
        return False

    # Must not be collapsed
    if BoardManager.is_collapsed_space(to_pos, board):
        return False

    # Must not have a stack
    if BoardManager.get_stack(to_pos, board) is not None:
        return False

    # Must not have a marker (supporting alternate hex key formats)
    return _get_marker_with_fallback(board, to_pos) is None


def _count_markers_in_line_through(
    board: BoardState,
    marker_pos: Position,
    player: int,
    direction: tuple[int, int, int | None],
) -> tuple[int, list[Position]]:
    """
    Count consecutive markers of the player's colour in a line through marker_pos
    in the given direction, returning the count and positions.

    Mirrors the TS findLineInDirection logic but returns a tuple.

    RR-PARITY-FIX-2025-12-22: Uses _get_marker_with_fallback for hex key parity.
    """
    positions = [marker_pos]

    # Forward
    current = marker_pos
    while True:
        next_pos = _add_direction(current, direction, 1)
        if not BoardManager.is_valid_position(next_pos, board.type, board.size):
            break
        if BoardManager.is_collapsed_space(next_pos, board):
            break
        if BoardManager.get_stack(next_pos, board) is not None:
            break

        marker = _get_marker_with_fallback(board, next_pos)
        if marker is None or marker.player != player:
            break

        positions.append(next_pos)
        current = next_pos

    # Reverse direction
    reverse_dir = (
        -direction[0],
        -direction[1],
        -direction[2] if direction[2] is not None else None,
    )

    # Backward
    current = marker_pos
    while True:
        prev_pos = _add_direction(current, reverse_dir, 1)
        if not BoardManager.is_valid_position(prev_pos, board.type, board.size):
            break
        if BoardManager.is_collapsed_space(prev_pos, board):
            break
        if BoardManager.get_stack(prev_pos, board) is not None:
            break

        marker = _get_marker_with_fallback(board, prev_pos)
        if marker is None or marker.player != player:
            break

        positions.insert(0, prev_pos)
        current = prev_pos

    return len(positions), positions


def _completed_lines_at(
    board: BoardState,
    player: int,
    to_pos: Position,
    line_length: int,
    exclude_pos: Position | None = None,
) -> list[list[Position]]:
    """
    Every line of at least line_length that a marker at to_pos completes, in
    BoardManager._get_line_directions order. Mirrors TS getCompletedLines.

    When ``exclude_pos`` is given, that coordinate is treated as empty without
    mutating ``board.markers`` (safe for hex 2D/3D keys and read-only enumeration).

    RR-PARITY-FIX-2025-12-22: Uses _get_marker_with_fallback for hex key parity.
    """
    directions = BoardManager._get_line_directions(board.type)
    ex_x = exclude_pos.x if exclude_pos is not None else None
    ex_y = exclude_pos.y if exclude_pos is not None else None
    lines: list[list[Position]] = []

    for direction in directions:
        positions = [to_pos]

        # Forward
        current = to_pos
        while True:
            next_pos = _add_direction(current, direction, 1)
            if ex_x is not None and next_pos.x == ex_x and next_pos.y == ex_y:
                break
            if not BoardManager.is_valid_position(next_pos, board.type, board.size):
                break
            if BoardManager.is_collapsed_space(next_pos, board):
                break
            if BoardManager.get_stack(next_pos, board) is not None:
                break

            marker = _get_marker_with_fallback(board, next_pos)
            if marker is None or marker.player != player:
                break

            positions.append(next_pos)
            current = next_pos

        # Backward (reverse direction)
        reverse_dir = (
            -direction[0],
            -direction[1],
            -direction[2] if direction[2] is not None else None,
        )
        current = to_pos
        while True:
            prev_pos = _add_direction(current, reverse_dir, 1)
            if ex_x is not None and prev_pos.x == ex_x and prev_pos.y == ex_y:
                break
            if not BoardManager.is_valid_position(prev_pos, board.type, board.size):
                break
            if BoardManager.is_collapsed_space(prev_pos, board):
                break
            if BoardManager.get_stack(prev_pos, board) is not None:
                break

            marker = _get_marker_with_fallback(board, prev_pos)
            if marker is None or marker.player != player:
                break

            positions.insert(0, prev_pos)
            current = prev_pos

        if len(positions) >= line_length:
            lines.append(positions)

    return lines


def _choose_recovery_line(
    lines: list[list[Position]],
    line_length: int,
    option: RecoveryOption | None,
    collapse_positions: tuple[Position, ...] | list[Position] | None,
) -> list[Position] | None:
    """
    The completed line a recovery move collapses (RR-CANON-R112/R115).

    With one line there is nothing to choose. With several, collapse_positions
    names the choice: the whole line for Option 1, a segment of an overlength
    line for Option 2. Returns None when it names none of them.

    Records made before the choice existed have no collapse_positions on
    Option 1. They collapsed the first line in direction order, so replay
    keeps doing that. Mirrors TS chooseRecoveryLine.
    """
    if not lines:
        return None
    if len(lines) == 1 or not collapse_positions:
        return lines[0]

    # x and y identify a cell on every board; hex records may omit z.
    chosen = {(p.x, p.y) for p in collapse_positions}
    for line in lines:
        if len(line) <= line_length if option == 2 else len(line) != len(chosen):
            continue
        if chosen <= {(p.x, p.y) for p in line}:
            return line
    return None


# NOTE: _would_cause_territory_disconnection() was removed per RR-CANON-R112(b) update.
# Recovery fallback moves now ALLOW territory disconnection - no restriction applies.
# The function was previously used to PREVENT fallback recovery moves that would cause
# territory disconnection, but the rules have changed to permit such moves.


# ═══════════════════════════════════════════════════════════════════════════
# RECOVERY COST CALCULATION
# ═══════════════════════════════════════════════════════════════════════════


def calculate_recovery_cost(option: RecoveryOption) -> int:
    """
    Calculate the recovery cost for a given option.

    Cost Model (Option 1 / Option 2):
    - Option 1 (collapse all): 1 buried ring extraction
    - Option 2 (collapse lineLength, overlength only): 0 (free)

    Per RR-CANON-R113.

    Args:
        option: Which option (1 or 2)

    Returns:
        Number of buried rings to extract (1 for Option 1, 0 for Option 2)
    """
    return 1 if option == 1 else 0


def enumerate_eligible_extraction_stacks(
    board: BoardState,
    player: int,
) -> list[EligibleExtractionStack]:
    """
    Enumerate all stacks from which a player can extract a buried ring.

    Per RR-CANON-R113: The player chooses which stack to extract from if
    multiple stacks contain their buried rings. The bottommost ring from
    the chosen stack is extracted.

    A stack is eligible if:
    1. It contains at least one of the player's rings
    2. At least one of those rings is buried (not the top ring)

    Args:
        board: Current board state
        player: Player seeking extraction

    Returns:
        List of eligible extraction stacks with metadata
    """
    eligible_stacks: list[EligibleExtractionStack] = []

    for pos_key, stack in board.stacks.items():
        # Find the bottommost ring of this player
        try:
            bottom_ring_index = stack.rings.index(player)
        except ValueError:
            continue  # Player has no ring in this stack

        # Check if it's buried (not the top ring)
        is_top_ring = bottom_ring_index == len(stack.rings) - 1
        if is_top_ring:
            continue  # Not buried, cannot extract

        # Position.from_key is not available; parse manually.
        parts = pos_key.split(",")
        pos = Position(
            x=int(parts[0]),
            y=int(parts[1]),
            z=int(parts[2]) if len(parts) > 2 else None,
        )

        eligible_stacks.append(
            EligibleExtractionStack(
                position_key=pos_key,
                position=pos,
                bottom_ring_index=bottom_ring_index,
                stack_height=stack.stack_height,
                controlling_player=stack.controlling_player,
            )
        )

    return eligible_stacks


# ═══════════════════════════════════════════════════════════════════════════
# RECOVERY MOVE ENUMERATION
# ═══════════════════════════════════════════════════════════════════════════


def enumerate_recovery_slide_targets(
    state: GameState,
    player: int,
) -> list[RecoverySlideTarget]:
    """
    Enumerate all valid recovery slide targets for a player.

    A valid recovery slide:
    1. Moves one of the player's markers
    2. To an adjacent empty space (Moore/hex-adjacent)
    3. Where the final position completes a line of at least lineLength markers

    Cost Model (Option 1 / Option 2):
    - Exact-length lines: Only Option 1 available (cost = 1 buried ring)
    - Overlength lines: Player chooses:
      - Option 1: Collapse all markers, cost = 1 buried ring
      - Option 2: Collapse exactly lineLength markers, cost = 0 (free)

    Mirrors src/shared/engine/aggregates/RecoveryAggregate.enumerateRecoverySlideTargets.

    Args:
        state: Current game state
        player: Player to enumerate recovery moves for

    Returns:
        List of valid recovery slide targets
    """
    targets: list[RecoverySlideTarget] = []
    board = state.board
    line_length = get_effective_line_length(board.type, len(state.players))
    buried_ring_count = count_buried_rings(board, player)

    # Find all markers owned by the player
    player_marker_positions: list[Position] = []
    for _pos_key, marker in board.markers.items():
        if marker.player == player:
            player_marker_positions.append(marker.position)

    directions = _get_moore_directions(board.type)

    # For each marker, check adjacent empty spaces
    for marker_pos in player_marker_positions:
        for direction in directions:
            to_pos = _add_direction(marker_pos, direction, 1)

            # to_pos is already adjacent by construction; validate destination directly
            if not BoardManager.is_valid_position(to_pos, board.type, board.size):
                continue
            if BoardManager.is_collapsed_space(to_pos, board):
                continue
            if BoardManager.get_stack(to_pos, board) is not None:
                continue
            if _get_marker_with_fallback(board, to_pos) is not None:
                continue

            # One target per line the slide marker_pos -> to_pos completes
            # (R112(a), no board mutation)
            for line_positions in _completed_lines_at(
                board, player, to_pos, line_length, exclude_pos=marker_pos
            ):
                is_overlength = len(line_positions) > line_length

                # For exact-length: need 1 buried ring (Option 1 only)
                # For overlength: Option 2 is free, so always legal
                if buried_ring_count >= 1 or is_overlength:
                    targets.append(
                        RecoverySlideTarget(
                            from_pos=marker_pos,
                            to_pos=to_pos,
                            markers_in_line=len(line_positions),
                            is_overlength=is_overlength,
                            option1_cost=1,
                            option2_available=is_overlength,
                            option2_cost=0,
                            line_positions=line_positions,
                            cost=1,  # Deprecated, kept for backwards compatibility
                        )
                    )

    return targets


def enumerate_expanded_recovery_targets(
    state: GameState,
    player: int,
) -> list[ExpandedRecoveryTarget]:
    """
    Enumerate all valid recovery targets using the expanded criteria (RR-CANON-R112).

    A recovery slide is legal if ANY of these conditions are satisfied:
    (a) Line formation: Completes a line of at least lineLength markers
    (b) Fallback repositioning: If no slide satisfies (a), any slide is legal

    Note: Territory disconnection is NOT a recovery criterion. Territory may be
    disconnected as a side effect of line formation, but cannot be the primary
    reason for a recovery slide.

    Args:
        state: Current game state
        player: Player to enumerate recovery moves for

    Returns:
        List of expanded recovery targets
    """
    targets: list[ExpandedRecoveryTarget] = []
    board = state.board
    line_length = get_effective_line_length(board.type, len(state.players))
    buried_ring_count = count_buried_rings(board, player)

    # Stack-strike recovery is enabled by default (v1 rules)
    # Set RINGRIFT_RECOVERY_STACK_STRIKE_V1=0 to disable
    stack_strike_enabled = os.getenv("RINGRIFT_RECOVERY_STACK_STRIKE_V1", "1").lower() in {
        "1",
        "true",
    }

    # Track all valid slide destinations for fallback
    all_valid_slides: list[tuple[Position, Position]] = []
    all_valid_stack_strikes: list[tuple[Position, Position]] = []

    # Find all markers owned by the player
    player_marker_positions: list[Position] = []
    for _pos_key, marker in board.markers.items():
        if marker.player == player:
            player_marker_positions.append(marker.position)

    # Check each marker for line recovery
    has_line_recovery = False
    directions = _get_moore_directions(board.type)

    for marker_pos in player_marker_positions:
        for direction in directions:
            to_pos = _add_direction(marker_pos, direction, 1)

            # Shared destination validity checks (for empty fallback vs stack-strike).
            if not BoardManager.is_valid_position(to_pos, board.type, board.size):
                continue
            if BoardManager.is_collapsed_space(to_pos, board):
                continue
            if _get_marker_with_fallback(board, to_pos) is not None:
                continue

            dest_stack = BoardManager.get_stack(to_pos, board)
            if dest_stack is not None:
                if stack_strike_enabled:
                    all_valid_stack_strikes.append((marker_pos, to_pos))
                continue

            # Track for potential fallback (to_pos is adjacent, valid, uncollapsed,
            # has no marker and no stack)
            all_valid_slides.append((marker_pos, to_pos))

            # Condition (a): one target per line completed, without mutating board.markers
            for line_positions in _completed_lines_at(
                board, player, to_pos, line_length, exclude_pos=marker_pos
            ):
                is_overlength = len(line_positions) > line_length
                # For exact-length: need 1 buried ring (Option 1 only)
                # For overlength: Option 2 is free, so always legal
                if buried_ring_count >= 1 or is_overlength:
                    targets.append(
                        ExpandedRecoveryTarget(
                            from_pos=marker_pos,
                            to_pos=to_pos,
                            recovery_mode="line",
                            markers_in_line=len(line_positions),
                            is_overlength=is_overlength,
                            line_positions=line_positions,
                            min_cost=0 if is_overlength else 1,
                        )
                    )
                    has_line_recovery = True

    # If no line recovery options exist, add fallback options (condition b)
    # Per RR-CANON-R112(b): Fallback slides now ALLOW territory disconnection
    if not has_line_recovery and buried_ring_count >= 1:
        for from_pos, to_pos in all_valid_slides:
            # All adjacent slides are permitted for fallback (including territory disconnect)
            targets.append(
                ExpandedRecoveryTarget(
                    from_pos=from_pos,
                    to_pos=to_pos,
                    recovery_mode="fallback",
                    min_cost=1,
                )
            )
        for from_pos, to_pos in all_valid_stack_strikes:
            targets.append(
                ExpandedRecoveryTarget(
                    from_pos=from_pos,
                    to_pos=to_pos,
                    recovery_mode="stack_strike",
                    min_cost=1,
                )
            )

    return targets


def has_any_recovery_move(state: GameState, player: int) -> bool:
    """
    Check if a player has any valid recovery moves.

    This is an optimized check that can short-circuit early.

    Uses the expanded recovery criteria (RR-CANON-R112):
    (a) Line formation - completes a line of lineLength markers
    (b) Fallback repositioning - if no line available, any adjacent slide is permitted
        (including slides that cause territory disconnection)

    Args:
        state: Current game state
        player: Player to check

    Returns:
        True if the player has at least one valid recovery move
    """
    # First check eligibility (cheap check)
    if not is_eligible_for_recovery(state, player):
        return False

    buried_ring_count = count_buried_rings(state.board, player)
    if buried_ring_count < 1:
        return False

    board = state.board
    # Stack-strike recovery is enabled by default (v1 rules)
    # Set RINGRIFT_RECOVERY_STACK_STRIKE_V1=0 to disable
    stack_strike_enabled = os.getenv("RINGRIFT_RECOVERY_STACK_STRIKE_V1", "1").lower() in {
        "1",
        "true",
    }
    directions = _get_moore_directions(board.type)

    # Since buried_ring_count >= 1 is already established, ANY valid adjacent
    # empty slide (fallback or line) OR valid adjacent stack-strike target
    # guarantees at least one legal recovery move under RR-CANON-R112.
    # Short-circuit immediately without mutating board.markers or scanning lines.
    for marker in board.markers.values():
        if marker.player != player:
            continue

        marker_pos = marker.position
        for direction in directions:
            to_pos = _add_direction(marker_pos, direction, 1)
            if not BoardManager.is_valid_position(to_pos, board.type, board.size):
                continue
            if BoardManager.is_collapsed_space(to_pos, board):
                continue
            if _get_marker_with_fallback(board, to_pos) is not None:
                continue
            dest_stack = BoardManager.get_stack(to_pos, board)
            if dest_stack is not None:
                if stack_strike_enabled:
                    return True
                continue
            return True

    return False


# ═══════════════════════════════════════════════════════════════════════════
# RECOVERY MOVE VALIDATION
# ═══════════════════════════════════════════════════════════════════════════


def validate_recovery_slide(
    state: GameState,
    move: Move,
) -> RecoveryValidationResult:
    """
    Validate a recovery slide move.

    Checks:
    1. Player is eligible for recovery
    2. From position has a marker owned by the player
    3. To position is adjacent and empty
    4. Move completes a line of at least lineLength markers
    5. Player has enough buried rings to pay the cost

    Args:
        state: Current game state
        move: The recovery slide move to validate

    Returns:
        RecoveryValidationResult with validity and details
    """
    player = move.player
    board = state.board

    # Check eligibility
    if not is_eligible_for_recovery(state, player):
        return RecoveryValidationResult(
            valid=False,
            reason="Player is not eligible for recovery",
        )

    # Check phase
    if state.current_phase != GamePhase.MOVEMENT:
        return RecoveryValidationResult(
            valid=False,
            reason="Recovery slide only valid in movement phase",
        )

    # Check from_pos has player's marker
    if move.from_pos is None:
        return RecoveryValidationResult(
            valid=False,
            reason="Recovery slide requires from position",
        )

    _, from_marker = _find_marker_key_with_fallback(board, move.from_pos)
    if from_marker is None or from_marker.player != player:
        return RecoveryValidationResult(
            valid=False,
            reason="No marker owned by player at from position",
        )

    # Check to position
    if move.to is None:
        return RecoveryValidationResult(
            valid=False,
            reason="Recovery slide requires to position",
        )
    # Square adjacency ignores z, but map keys include it. Never charge a
    # recovery payment for a cell outside the board. Hex can use axial or cube.
    if board.type not in (BoardType.HEX8, BoardType.HEXAGONAL) and any(
        pos.z is not None or not BoardManager.is_valid_position(pos, board.type, board.size)
        for pos in (move.from_pos, move.to)
    ):
        return RecoveryValidationResult(valid=False, reason="Invalid recovery coordinates")

    recovery_mode = getattr(move, "recovery_mode", None)
    # Stack-strike recovery is enabled by default (v1 rules)
    # Set RINGRIFT_RECOVERY_STACK_STRIKE_V1=0 to disable
    stack_strike_enabled = os.getenv("RINGRIFT_RECOVERY_STACK_STRIKE_V1", "1").lower() in {
        "1",
        "true",
    }

    # R113: reject an explicit invalid payment before changing any stack.
    # Older replays may omit the stack and rely on the historical default.
    payments = move.extraction_stacks or ()
    if payments and (len(payments) != 1 or payments[0] not in {
        item.position_key for item in enumerate_eligible_extraction_stacks(board, player)
    }):
        return RecoveryValidationResult(valid=False, reason="Invalid recovery extraction stack")

    # Fallback-class recovery (fallback or stack_strike) bypasses line checks.
    if recovery_mode in {"fallback", "stack_strike"}:
        line_targets = enumerate_recovery_slide_targets(state, player)
        if line_targets:
            return RecoveryValidationResult(
                valid=False,
                reason="Fallback-class recovery is only allowed when no line-forming recovery exists",
            )

        buried_rings = count_buried_rings(board, player)
        if buried_rings < 1:
            return RecoveryValidationResult(
                valid=False,
                reason="Fallback-class recovery requires at least 1 buried ring",
            )

        if recovery_mode == "fallback":
            if not _can_marker_slide_to(board, move.from_pos, move.to, player):
                return RecoveryValidationResult(
                    valid=False,
                    reason="Invalid fallback destination (not adjacent or occupied)",
                )
        else:
            if not stack_strike_enabled:
                return RecoveryValidationResult(
                    valid=False,
                    reason="Stack-strike recovery is not enabled",
                )
            if not _is_adjacent(board.type, move.from_pos, move.to):
                return RecoveryValidationResult(
                    valid=False,
                    reason="Destination is not adjacent",
                )
            if not BoardManager.is_valid_position(move.to, board.type, board.size):
                return RecoveryValidationResult(
                    valid=False,
                    reason="Invalid destination position",
                )
            if BoardManager.is_collapsed_space(move.to, board):
                return RecoveryValidationResult(
                    valid=False,
                    reason="Destination is collapsed space",
                )
            if _get_marker_with_fallback(board, move.to) is not None:
                return RecoveryValidationResult(
                    valid=False,
                    reason="Destination has a marker",
                )
            if BoardManager.get_stack(move.to, board) is None:
                return RecoveryValidationResult(
                    valid=False,
                    reason="Stack-strike recovery requires a destination stack",
                )

        return RecoveryValidationResult(
            valid=True,
            line_positions=[],
            is_overlength=False,
            option_used=None,
            cost=1,
        )

    if not _can_marker_slide_to(board, move.from_pos, move.to, player):
        return RecoveryValidationResult(
            valid=False,
            reason="Invalid slide destination (not adjacent or occupied)",
        )

    # Check line without mutating board.markers
    line_length = get_effective_line_length(board.type, len(state.players))
    requested_option = getattr(move, "recovery_option", None)
    lines = _completed_lines_at(
        board,
        player,
        move.to,
        line_length,
        exclude_pos=move.from_pos,
    )

    if not lines:
        return RecoveryValidationResult(
            valid=False,
            reason=f"Move does not complete a line (need {line_length} markers)",
        )

    line_positions = _choose_recovery_line(
        lines, line_length, requested_option, move.collapse_positions
    )
    if line_positions is None:
        return RecoveryValidationResult(
            valid=False,
            reason="Collapse positions do not name one of the lines this slide completes",
        )
    markers_count = len(line_positions)

    # Option 1/2 cost model (RR-CANON-R113)
    is_overlength = markers_count > line_length
    buried_rings = count_buried_rings(board, player)

    option_used: RecoveryOption
    cost: int

    if requested_option is not None:
        if requested_option == 2 and not is_overlength:
            return RecoveryValidationResult(
                valid=False,
                reason="Option 2 is only available for overlength lines",
            )
        if requested_option == 1 and buried_rings < 1:
            return RecoveryValidationResult(
                valid=False,
                reason="Option 1 requires 1 buried ring",
            )
        option_used = requested_option  # type: ignore[assignment]
        cost = 0 if option_used == 2 else 1
    else:
        # Option 2 is free but only available for overlength lines
        # Option 1 costs 1 buried ring
        can_use_option1 = buried_rings >= 1
        can_use_option2 = is_overlength  # Free, only for overlength

        if not can_use_option1 and not can_use_option2:
            return RecoveryValidationResult(
                valid=False,
                reason="Insufficient buried rings: need 1, have 0 (and no free Option 2 available)",
            )

        # Determine which option to use (prefer free Option 2 when available)
        if can_use_option2:
            option_used = 2
            cost = 0
        else:
            option_used = 1
            cost = 1

    if option_used == 2 and payments:
        return RecoveryValidationResult(valid=False, reason="Free recovery cannot extract a ring")

    # Validate collapse positions for Option 2 when provided
    if option_used == 2:
        collapse_positions = getattr(move, "collapse_positions", None)
        if collapse_positions is None:
            return RecoveryValidationResult(
                valid=False,
                reason="Option 2 requires collapse_positions",
            )
        if len(collapse_positions) != line_length:
            return RecoveryValidationResult(
                valid=False,
                reason=f"Option 2 requires exactly {line_length} collapse positions",
            )
        # Ensure all collapse positions are drawn from the formed line and include destination
        line_keys = {p.to_key() for p in line_positions}
        dest_key = move.to.to_key()
        for pos in collapse_positions:
            if pos.to_key() not in line_keys:
                return RecoveryValidationResult(
                    valid=False,
                    reason="Collapse positions must be part of the formed line",
                )
        if dest_key not in {p.to_key() for p in collapse_positions}:
            return RecoveryValidationResult(
                valid=False,
                reason="Collapse positions must include the destination",
            )

        selected = {p.to_key() for p in collapse_positions}
        if not any(
            selected == {p.to_key() for p in line_positions[start : start + line_length]}
            for start in range(len(line_positions) - line_length + 1)
        ):
            return RecoveryValidationResult(valid=False, reason="Collapse positions must be consecutive")

    return RecoveryValidationResult(
        valid=True,
        markers_in_line=markers_count,
        is_overlength=is_overlength,
        option_used=option_used,
        cost=cost,
    )


# ═══════════════════════════════════════════════════════════════════════════
# RECOVERY MOVE APPLICATION
# ═══════════════════════════════════════════════════════════════════════════


def apply_recovery_slide(
    state: GameState,
    move: Move,
    option: RecoveryOption | None = None,
    collapse_positions: list[Position] | None = None,
) -> RecoveryApplicationOutcome:
    """
    Apply a recovery slide move to the game state (mutates in place).

    Steps:
    1. Move the marker from from_pos to to_pos
    2. Find the completed line
    3. Collapse markers based on option:
       - Option 1: Collapse all markers in the line
       - Option 2: Collapse only the specified lineLength consecutive markers
    4. Extract buried rings as self-elimination cost (Option 1 = 1 ring, Option 2 = 0)

    Cost Model (Option 1 / Option 2):
    - Option 1 (collapse all): 1 buried ring extraction
    - Option 2 (collapse lineLength, overlength only): 0 (free)

    Args:
        state: Current game state (will be mutated)
        move: The recovery slide move to apply
        option: Which option to use (1 or 2). For overlength, required.
                For exact-length, defaults to Option 1.
        collapse_positions: For Option 2, which positions to collapse.
                           Must be exactly lineLength consecutive positions.

    Returns:
        RecoveryApplicationOutcome with details
    """
    # Direct callers and GameEngine must validate exactly the choice they apply.
    if option is not None or collapse_positions is not None:
        move = move.model_copy(update={
            "recovery_option": option if option is not None else move.recovery_option,
            "collapse_positions": collapse_positions if collapse_positions is not None else move.collapse_positions,
        })
    collapse_positions = move.collapse_positions
    # Validate first
    validation = validate_recovery_slide(state, move)
    if not validation.valid:
        return RecoveryApplicationOutcome(
            success=False,
            error=validation.reason,
        )

    player = move.player
    board = state.board

    actual_from_key, from_marker = _find_marker_key_with_fallback(board, move.from_pos)
    from_key = actual_from_key if actual_from_key is not None else move.from_pos.to_key()
    to_key = move.to.to_key()
    recovery_mode = getattr(move, "recovery_mode", None)

    if recovery_mode == "stack_strike":
        # Stack-strike recovery (v1, RR-CANON-R112(b2)): sacrifice marker to strike adjacent stack.
        attacked_existing = board.stacks.get(to_key)
        if not attacked_existing or attacked_existing.stack_height == 0:
            return RecoveryApplicationOutcome(success=False, error="No stack to strike")

        if from_marker is not None and state.zobrist_hash is not None:
            state.zobrist_hash ^= _ZOBRIST.get_marker_hash(from_key, from_marker.player)
        del board.markers[from_key]

        if state.zobrist_hash is not None:
            state.zobrist_hash ^= _ZOBRIST.get_stack_hash(
                to_key,
                attacked_existing.controlling_player,
                attacked_existing.stack_height,
                tuple(attacked_existing.rings),
            )

        attacked = attacked_existing.model_copy(deep=True)
        board.stacks[to_key] = attacked

        attacked.rings.pop()  # rings stored bottom->top; pop removes top
        attacked.stack_height = len(attacked.rings)

        # Credit elimination to recovering player.
        player_id_str = str(player)
        board.eliminated_rings[player_id_str] = board.eliminated_rings.get(player_id_str, 0) + 1
        state.total_rings_eliminated += 1
        for p in state.players:
            if p.player_number == player:
                p.eliminated_rings += 1
                break

        if attacked.stack_height == 0:
            del board.stacks[to_key]
        else:
            attacked.controlling_player = attacked.rings[-1]
            cap_height = 0
            for r in reversed(attacked.rings):
                if r == attacked.controlling_player:
                    cap_height += 1
                else:
                    break
            attacked.cap_height = cap_height
            if state.zobrist_hash is not None:
                state.zobrist_hash ^= _ZOBRIST.get_stack_hash(
                    to_key,
                    attacked.controlling_player,
                    attacked.stack_height,
                    tuple(attacked.rings),
                )

        cost = 1
        collapsed_positions = []
        effective_option = None
        line_positions = []
    else:
        # Move the marker
        if from_marker is not None and state.zobrist_hash is not None:
            state.zobrist_hash ^= _ZOBRIST.get_marker_hash(from_key, from_marker.player)
        del board.markers[from_key]
        board.markers[to_key] = MarkerInfo(
            position=move.to,
            player=player,
            type="regular",
        )
        if state.zobrist_hash is not None:
            state.zobrist_hash ^= _ZOBRIST.get_marker_hash(to_key, player)

        if recovery_mode == "fallback":
            # Fallback mode: no line collapse, just marker move + ring extraction
            cost = 1
            collapsed_positions = []
            effective_option = None
            line_positions = []
        else:
            # Line mode: find and collapse the completed line
            line_length = get_effective_line_length(board.type, len(state.players))
            line_positions = _choose_recovery_line(
                _completed_lines_at(board, player, move.to, line_length),
                line_length,
                move.recovery_option,
                collapse_positions,
            )

            is_overlength = len(line_positions) > line_length

            if option is not None:
                effective_option = option
            elif getattr(move, "recovery_option", None) is not None:
                effective_option = move.recovery_option
            elif is_overlength:
                effective_option = 2
            else:
                effective_option = 1

            if effective_option == 2 and collapse_positions is not None:
                positions_to_collapse = collapse_positions
            elif effective_option == 2 and is_overlength:
                positions_to_collapse = line_positions[:line_length]
            else:
                positions_to_collapse = line_positions

            collapsed_positions = list(positions_to_collapse)
            spaces_gained = 0
            for pos in collapsed_positions:
                key = pos.to_key()
                m_key, m_info = _find_marker_key_with_fallback(board, pos)
                if m_key is not None and m_info is not None:
                    if state.zobrist_hash is not None:
                        state.zobrist_hash ^= _ZOBRIST.get_marker_hash(m_key, m_info.player)
                    del board.markers[m_key]
                was_collapsed = key in board.collapsed_spaces
                board.collapsed_spaces[key] = player
                if not was_collapsed:
                    spaces_gained += 1
                    if state.zobrist_hash is not None:
                        state.zobrist_hash ^= _ZOBRIST.get_collapsed_hash(key)

            for p in state.players:
                if p.player_number == player:
                    p.territory_spaces = getattr(p, "territory_spaces", 0) + spaces_gained
                    break

            cost = calculate_recovery_cost(effective_option)

    # Extract buried rings to pay cost
    # Per RR-CANON-R113: Extract the bottommost ring from chosen stack(s)
    rings_extracted = 0

    if cost > 0:
        # Get extraction stacks from move, or auto-select if not provided
        extraction_stacks = getattr(move, "extraction_stacks", None)
        if not extraction_stacks:
            # Auto-select: find eligible stacks and pick the first one(s)
            eligible = enumerate_eligible_extraction_stacks(board, player)
            extraction_stacks = tuple(es.position_key for es in eligible[:cost])

        # Extract from each specified stack
        for stack_key in extraction_stacks:
            if rings_extracted >= cost:
                break

            stack_existing = board.stacks.get(stack_key)
            if not stack_existing or stack_existing.stack_height == 0:
                continue

            # Find player's bottommost ring (first occurrence = bottommost)
            try:
                bottom_index = stack_existing.rings.index(player)
            except ValueError:
                continue  # Player has no ring in this stack

            if state.zobrist_hash is not None:
                state.zobrist_hash ^= _ZOBRIST.get_stack_hash(
                    stack_key,
                    stack_existing.controlling_player,
                    stack_existing.stack_height,
                    tuple(stack_existing.rings),
                )

            stack = stack_existing.model_copy(deep=True)
            board.stacks[stack_key] = stack

            # Extract (remove) the bottommost ring
            stack.rings.pop(bottom_index)
            stack.stack_height = len(stack.rings)
            rings_extracted += 1

            # Update stack state after extraction
            if stack.rings:
                # Recalculate cap height and controlling player
                cap_height = 0
                controlling = stack.rings[-1]
                for r in reversed(stack.rings):
                    if r == controlling:
                        cap_height += 1
                    else:
                        break
                stack.cap_height = cap_height
                stack.controlling_player = controlling
                if state.zobrist_hash is not None:
                    state.zobrist_hash ^= _ZOBRIST.get_stack_hash(
                        stack_key,
                        stack.controlling_player,
                        stack.stack_height,
                        tuple(stack.rings),
                    )
            else:
                # Stack is empty, remove it
                del board.stacks[stack_key]

    # Extracted rings are eliminated (self-elimination cost)
    # Per RR-CANON-R113: Extracted ring is credited as self-eliminated, NOT returned
    # to hand. This is the mandatory cost for recovery actions.
    if rings_extracted > 0:
        player_id_str = str(player)
        board.eliminated_rings[player_id_str] = board.eliminated_rings.get(player_id_str, 0) + rings_extracted
        state.total_rings_eliminated += rings_extracted
        for p in state.players:
            if p.player_number == player:
                p.eliminated_rings = getattr(p, "eliminated_rings", 0) + rings_extracted
                # NOTE: Do NOT add to rings_in_hand - extracted rings are eliminated,
                # not returned. This was a bug that caused ring count divergence vs TS.
                break

    return RecoveryApplicationOutcome(
        success=True,
        option_used=effective_option,
        rings_extracted=rings_extracted,
        line_positions=line_positions,
        collapsed_positions=collapsed_positions,
    )


# ═══════════════════════════════════════════════════════════════════════════
# MOVE GENERATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def get_recovery_moves(state: GameState, player: int) -> list[Move]:
    """Line-only recovery actions, using the same choices as live play."""
    return [move for move in get_expanded_recovery_moves(state, player) if move.recovery_mode == "line"]


def get_expanded_recovery_moves(state: GameState, player: int) -> list[Move]:
    """
    Get all valid recovery moves using the expanded criteria (RR-CANON-R112).

    This includes:
    - Line recovery moves (condition a) - forms a line of lineLength markers
    - Fallback repositioning moves (condition b) - if no line available
    - Skip recovery option, only when at least one slide exists (R075)

    Note: Territory disconnection is NOT a recovery criterion. Territory may be
    disconnected as a side effect of line formation, but cannot be the primary
    reason for a recovery slide.

    Args:
        state: Current game state
        player: Player to generate moves for

    Returns:
        List of recovery moves including all modes and skip option
    """
    # Check eligibility first
    if not is_eligible_for_recovery(state, player):
        return []

    targets = enumerate_expanded_recovery_targets(state, player)
    moves: list[Move] = []
    move_number = len(state.move_history) + 1

    payments = enumerate_eligible_extraction_stacks(state.board, player)
    line_length = get_effective_line_length(state.board.type, len(state.players))
    for target in targets:
        mode = target.recovery_mode
        key = f"recovery-{mode}-{target.from_pos.to_key()}-{target.to_pos.to_key()}-{move_number}"
        # R112/R115: a slide can complete several lines. Each is its own choice.
        same_slide = [
            t for t in targets if t.from_pos is target.from_pos and t.to_pos is target.to_pos
        ]
        several_lines = len(same_slide) > 1
        if several_lines:
            key += f"-line-{next(i for i, t in enumerate(same_slide, 1) if t is target)}"
        base_kwargs = {
            "type": MoveType.RECOVERY_SLIDE,
            "player": player,
            "from_pos": target.from_pos,
            "to": target.to_pos,
            "timestamp": datetime.now(),
            "thinkTime": 0,
            "moveNumber": move_number,
            "recoveryMode": mode,
        }
        if mode == "line" and target.is_overlength:
            for start in range(len(target.line_positions) - line_length + 1):
                segment = target.line_positions[start : start + line_length]
                if not any(p.to_key() == target.to_pos.to_key() for p in segment):
                    continue
                moves.append(Move(id=f"{key}-free-{start}", recoveryOption=2,
                                  collapsePositions=tuple(segment), **base_kwargs))

        for payment in payments:
            moves.append(Move(
                id=f"{key}-pay-{payment.position_key}",
                recoveryOption=1 if mode == "line" else None,
                collapsePositions=tuple(target.line_positions) if several_lines else None,
                extractionStacks=(payment.position_key,), **base_kwargs,
            ))

    # R075 (user decision 21 Dec 2026): skip_recovery declines a choice, so it
    # is offered only when at least one slide exists. With no slide the player
    # records no_movement_action (get_phase_requirement).
    if moves:
        moves.append(
            Move(
                id=f"skip-recovery-{move_number}",
                type=MoveType.SKIP_RECOVERY,
                player=player,
                timestamp=datetime.now(),
                thinkTime=0,
                moveNumber=move_number,
            )
        )

    return moves
