"""GPU territory processing for parallel games.

This module provides territory processing functions for the GPU parallel games
system. Extracted from gpu_parallel_games.py for modularity.

December 2025: Extracted as part of R9 refactoring.

Territory processing per RR-CANON-R140-R146:
- R140: Find all maximal regions of non-collapsed cells
- R141: Check physical disconnection (single-color barrier)
- R142: Check color-disconnection (RegionColors ⊂ ActiveColors)
- R143: Self-elimination prerequisite
- R145: Region collapse and elimination
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from .gpu_game_types import HEX_DIRECTIONS, MoveType, get_board_cell_count, is_hex_board
from .gpu_move_generation import refresh_stack_metadata

if TYPE_CHECKING:
    from .gpu_parallel_games import BatchGameState


# =============================================================================
# Territory Processing (RR-CANON-R140-R146)
# =============================================================================

# Square boards: 4-connectivity (von Neumann). Hex boards use HEX_DIRECTIONS.
SQUARE_DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def _get_neighbors(
    y: int,
    x: int,
    board_size: int,
    is_hex: bool,
) -> list[tuple[int, int]]:
    """Get valid neighbor positions for a cell.

    Args:
        y: Row coordinate
        x: Column coordinate
        board_size: Size of the board grid
        is_hex: True for hexagonal boards, False for square boards

    Returns:
        List of (ny, nx) neighbor positions within board bounds
    """
    directions = HEX_DIRECTIONS if is_hex else SQUARE_DIRECTIONS

    neighbors = []
    for dy, dx in directions:
        ny, nx = y + dy, x + dx
        if 0 <= ny < board_size and 0 <= nx < board_size:
            neighbors.append((ny, nx))
    return neighbors


def _find_eligible_territory_cap(
    state: BatchGameState,
    game_idx: int,
    player: int,
    excluded_positions: set | None = None,
) -> tuple[int, int, int] | None:
    """Find an eligible stack for territory self-elimination.

    Per RR-CANON-R145: All controlled stacks outside the region are eligible,
    including height-1 standalone rings.

    Optimized 2025-12-13: Use numpy to find eligible stack without .item() calls.

    Args:
        state: BatchGameState
        game_idx: Game index
        player: Player performing territory processing
        excluded_positions: Set of (y, x) positions to exclude (e.g., in region)

    Returns:
        Tuple of (y, x, cap_height) or None if no eligible stack
    """
    board_size = state.board_size
    if excluded_positions is None:
        excluded_positions = set()

    # Use numpy to find eligible stacks (avoids .item() per cell)
    stack_owner_np = state.stack_owner[game_idx].cpu().numpy()
    stack_height_np = state.stack_height[game_idx].cpu().numpy()

    # Per RR-CANON-R145: All controlled stacks are eligible (including height-1)
    # Eligible: player owns stack AND height >= 1
    eligible = (stack_owner_np == player) & (stack_height_np >= 1)

    # Apply exclusions if any
    if excluded_positions:
        for y, x in excluded_positions:
            if 0 <= y < board_size and 0 <= x < board_size:
                eligible[y, x] = False

    positions = np.argwhere(eligible)

    if len(positions) == 0:
        return None

    # Take first eligible position
    y, x = int(positions[0, 0]), int(positions[0, 1])

    # Get actual cap_height (not full stack height)
    cap_height_np = state.cap_height[game_idx].cpu().numpy()
    cap = int(cap_height_np[y, x])

    return (y, x, cap)


def _recovered_this_turn(state: BatchGameState, game_idx: int, player: int) -> bool:
    """Whether the player's current turn includes a recovery slide, from the move history.

    Mirrors app.rules.turn_history.did_current_turn_include_recovery_slide.
    """
    recorded = min(int(state.move_count[game_idx].item()), state.max_history_moves)
    openings = (MoveType.PLACEMENT, MoveType.SKIP_PLACEMENT, MoveType.NO_PLACEMENT_ACTION)
    for move_type, mover in reversed(state.move_history[game_idx, :recorded, :2].cpu().tolist()):
        if mover != player or move_type in openings:
            return False
        if move_type == MoveType.RECOVERY_SLIDE:
            return True
    return False


def _find_buried_ring_stack(
    state: BatchGameState,
    game_idx: int,
    player: int,
    excluded_positions: set[tuple[int, int]],
) -> tuple[int, int] | None:
    """First stack outside the region that holds a ring of the player's below its top ring."""
    rings = state.ring_stack[game_idx].cpu().numpy()
    height = state.stack_height[game_idx].cpu().numpy()
    below_top = np.arange(1, rings.shape[-1] + 1) < height[..., None]
    for y, x in np.argwhere(((rings == player) & below_top).any(axis=-1)).tolist():
        if (y, x) not in excluded_positions:
            return y, x
    return None


def _find_territory_payment(
    state: BatchGameState,
    game_idx: int,
    player: int,
    region: set[tuple[int, int]],
    recovered: bool,
) -> tuple[int, int, int] | None:
    """Find the stack that pays for a region, as (y, x, rings), or None if the player cannot.

    The price is the cap of a controlled stack outside the region (RR-CANON-R145). In a
    turn with a recovery slide it is one buried ring instead, from any stack outside the
    region, whoever controls it (RR-CANON-R114).
    """
    if not recovered:
        return _find_eligible_territory_cap(state, game_idx, player, excluded_positions=region)
    stack = _find_buried_ring_stack(state, game_idx, player, region)
    return None if stack is None else (*stack, 1)


def _extract_buried_ring(state: BatchGameState, game_idx: int, player: int, y: int, x: int) -> None:
    """Eliminate the player's lowest ring in a stack. The caller refreshes owner and cap."""
    rings = state.ring_stack[game_idx, y, x].tolist()
    rings.pop(rings.index(player))
    state.ring_stack[game_idx, y, x] = torch.tensor(
        [*rings, 0], dtype=state.ring_stack.dtype, device=state.device
    )
    state.stack_height[game_idx, y, x] -= 1
    state.buried_at[game_idx, player, y, x] -= 1
    state.buried_rings[game_idx, player] -= 1
    state.eliminated_rings[game_idx, player] += 1
    state.rings_caused_eliminated[game_idx, player] += 1


def _find_all_regions(
    state: BatchGameState,
    game_idx: int,
) -> list[set[tuple[int, int]]]:
    """Find all maximal connected regions of non-collapsed cells (R140).

    Uses BFS to discover all connected regions of non-collapsed cells.
    A region is a maximal set of non-collapsed cells where each cell is connected
    to at least one other cell in the region.

    December 2025: Fixed to use proper neighbor connectivity:
    - Square boards: 4-connectivity (von Neumann)
    - Hexagonal boards: 6-connectivity

    Optimized 2025-12-13: Use deque for O(1) queue ops and numpy for visited tracking.

    Args:
        state: BatchGameState
        game_idx: Game index

    Returns:
        List of regions, where each region is a set of (y, x) positions
    """
    board_size = state.board_size
    g = game_idx
    is_hex = is_hex_board(board_size)

    # Non-collapsed cells are those that are not territory (collapsed spaces)
    non_collapsed = ~state.is_collapsed[g].cpu().numpy()

    # Use numpy array for visited tracking (faster than Python list of lists)
    visited = np.zeros((board_size, board_size), dtype=np.bool_)
    regions = []

    for start_y in range(board_size):
        for start_x in range(board_size):
            if visited[start_y, start_x] or not non_collapsed[start_y, start_x]:
                continue

            # BFS to find connected region using deque for O(1) popleft
            region = set()
            queue = deque([(start_y, start_x)])
            visited[start_y, start_x] = True

            while queue:
                y, x = queue.popleft()  # O(1) instead of O(n) with list.pop(0)
                region.add((y, x))

                # Use board-type-appropriate neighbor connectivity
                for ny, nx in _get_neighbors(y, x, board_size, is_hex):
                    if not visited[ny, nx] and non_collapsed[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))

            if region:
                regions.append(region)

    return regions


def _find_regions_with_border_color(
    state: BatchGameState,
    game_idx: int,
    border_color: int,
) -> list[tuple[set[tuple[int, int]], int]]:
    """Find regions where markers of border_color act as barriers.

    This mirrors CPU's BoardManager._find_regions_with_border_color:
    - Flood-fills regions while treating collapsed spaces AND markers of
      border_color as impassable boundaries
    - Returns regions that could be territory (will be filtered by caller)

    December 2025: Added to match CPU territory detection algorithm.

    Args:
        state: BatchGameState
        game_idx: Game index
        border_color: Player whose markers act as walls during flood-fill

    Returns:
        List of (region, border_color) tuples where region is a set of (y, x) positions
    """
    board_size = state.board_size
    g = game_idx
    is_hex = is_hex_board(board_size)

    # Pre-extract numpy arrays
    non_collapsed = ~state.is_collapsed[g].cpu().numpy()
    marker_owner_np = state.marker_owner[g].cpu().numpy()

    # A cell is passable if: not collapsed AND not a marker of border_color
    passable = non_collapsed & (marker_owner_np != border_color)

    visited = np.zeros((board_size, board_size), dtype=np.bool_)
    regions = []

    for start_y in range(board_size):
        for start_x in range(board_size):
            if visited[start_y, start_x] or not passable[start_y, start_x]:
                continue

            # BFS flood-fill treating border_color markers as walls
            region = set()
            queue = deque([(start_y, start_x)])
            visited[start_y, start_x] = True

            while queue:
                y, x = queue.popleft()
                region.add((y, x))

                for ny, nx in _get_neighbors(y, x, board_size, is_hex):
                    if not visited[ny, nx] and passable[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))

            if region:
                # Use BFS start position as representative
                rep = (start_y, start_x)
                regions.append((region, border_color, rep))

    return regions


def _is_physically_disconnected(
    state: BatchGameState,
    game_idx: int,
    region: set[tuple[int, int]],
) -> tuple[bool, int | None]:
    """Check if a region is physically disconnected per R141.

    A region R is physically disconnected if every path from any cell in R to
    any non-collapsed cell outside R must cross:
    - Collapsed spaces (any color), and/or
    - Board edge (off-board), and/or
    - Markers belonging to exactly ONE player B (the border color)

    December 2025: Fixed to use proper neighbor connectivity for hexagonal boards.

    Optimized 2025-12-13: Use numpy arrays for membership checks.

    Args:
        state: BatchGameState
        game_idx: Game index
        region: Set of (y, x) positions in the region

    Returns:
        Tuple of (is_disconnected, border_player) where border_player is the
        single player B whose markers form the barrier (or None if not disconnected)
    """
    board_size = state.board_size
    g = game_idx
    is_hex = is_hex_board(board_size)

    # Pre-extract all numpy arrays at once
    non_collapsed = ~state.is_collapsed[g].cpu().numpy()
    marker_owner_np = state.marker_owner[g].cpu().numpy() if hasattr(state, 'marker_owner') else None

    # Create numpy mask for region membership (faster than set for dense checks)
    region_mask = np.zeros((board_size, board_size), dtype=np.bool_)
    for y, x in region:
        region_mask[y, x] = True

    # Find outside_non_collapsed using numpy vectorized operation
    outside_mask = non_collapsed & ~region_mask
    outside_positions = np.argwhere(outside_mask)

    # If no cells outside region, region spans entire non-collapsed board
    if len(outside_positions) == 0:
        return (False, None)

    # BFS from region boundary to check what separates region from outside
    blocking_marker_players = set()

    # Find region boundary cells (region cells adjacent to non-region cells or board edge)
    region_boundary = set()
    for y, x in region:
        neighbors = _get_neighbors(y, x, board_size, is_hex)
        # Check if any neighbor is outside region or if we're at board edge
        has_outside_neighbor = any(not region_mask[ny, nx] for ny, nx in neighbors)
        # For hex boards, also check if we have fewer than expected neighbors (at edge)
        expected_neighbors = 6 if is_hex else 4
        at_edge = len(neighbors) < expected_neighbors
        if has_outside_neighbor or at_edge:
            region_boundary.add((y, x))

    # Check what separates region from outside by examining all neighbors of boundary cells
    # Use numpy array for visited tracking (faster than set for dense boards)
    visited = np.copy(region_mask)
    can_reach_outside = False

    for y, x in region_boundary:
        # Use board-type-appropriate neighbor connectivity
        for ny, nx in _get_neighbors(y, x, board_size, is_hex):
            if visited[ny, nx]:
                continue

            # Mark as visited to avoid rechecking
            visited[ny, nx] = True

            # Collapsed space - counts as barrier
            if not non_collapsed[ny, nx]:
                continue

            # Non-collapsed cell outside region
            if outside_mask[ny, nx]:
                # Check if there's a marker barrier
                cell_marker_owner = 0
                if marker_owner_np is not None:
                    cell_marker_owner = marker_owner_np[ny, nx]

                if cell_marker_owner > 0:
                    blocking_marker_players.add(int(cell_marker_owner))
                else:
                    # Empty cell or stack - we can reach outside without marker barrier
                    can_reach_outside = True

    # If we can reach outside directly (without crossing markers), not disconnected
    # Note: Even if there are ALSO markers in other directions, having ANY escape route
    # means the region is not physically disconnected.
    if can_reach_outside:
        return (False, None)

    # If blocking markers belong to multiple players, not physically disconnected
    if len(blocking_marker_players) > 1:
        return (False, None)

    # If exactly one player's markers form the barrier
    if len(blocking_marker_players) == 1:
        border_player = blocking_marker_players.pop()
        return (True, border_player)

    # Edge case: region is isolated by collapsed spaces and/or board edges only (no markers)
    # Per CPU semantics, this is NOT considered a disconnected territory region.
    # CPU's find_disconnected_regions iterates through marker colors as borders -
    # if there are no blocking markers, the region is not bounded by a single-color barrier.
    # December 2025: Fixed to match CPU behavior - require marker barrier for territory.
    return (False, None)


def _is_color_disconnected(
    state: BatchGameState,
    game_idx: int,
    region: set[tuple[int, int]],
) -> bool:
    """Check if a region is color-disconnected per RR-CANON-R142.

    R is color-disconnected if RegionColors is a strict subset of ActiveColors.

    CRITICAL per RR-CANON-R142:
    - ActiveColors: players with at least one ring ANYWHERE on the board
      (INCLUDING buried rings, not just controlling players)
    - RegionColors: players CONTROLLING at least one stack (by top ring) in R

    Empty regions (no stacks) have RegionColors = empty set, which is always a strict
    subset of any non-empty ActiveColors, so they satisfy color-disconnection.

    December 2025: Fixed to use ring_stack to count ALL rings (including buried),
    not just stack_owner (controlling player). This matches canonical spec R142.

    Args:
        state: BatchGameState
        game_idx: Game index
        region: Set of (y, x) positions in the region

    Returns:
        True if region is color-disconnected (eligible for processing)
    """
    g = game_idx

    # Use numpy to avoid .item() calls in board scan
    stack_owner_np = state.stack_owner[g].cpu().numpy()
    stack_height_np = state.stack_height[g].cpu().numpy()

    # FIXED: Compute ActiveColors per RR-CANON-R142 - ALL players with ANY ring on board
    # This includes buried rings, not just controlling players (top rings)
    active_colors = set()
    if hasattr(state, 'ring_stack'):
        # Use ring_stack to find all players with any ring on board
        ring_stack_np = state.ring_stack[g].cpu().numpy()
        board_size = stack_height_np.shape[0]
        for y in range(board_size):
            for x in range(board_size):
                height = stack_height_np[y, x]
                if height > 0:
                    # Check all rings in the stack (bottom to top)
                    for depth in range(min(int(height), ring_stack_np.shape[-1])):
                        ring_owner = ring_stack_np[y, x, depth]
                        if ring_owner > 0:
                            active_colors.add(int(ring_owner))
    else:
        # Fallback: use stack_owner (less accurate but works if ring_stack unavailable)
        active_mask = (stack_owner_np > 0) & (stack_height_np > 0)
        active_colors = set(stack_owner_np[active_mask].tolist())

    # If no active colors (empty board), no territory processing possible
    if not active_colors:
        return False

    # Compute RegionColors: players CONTROLLING stacks in the region (top ring only)
    region_colors = set()
    for y, x in region:
        owner = stack_owner_np[y, x]
        height = stack_height_np[y, x]
        if owner > 0 and height > 0:
            region_colors.add(int(owner))

    # R is color-disconnected if RegionColors < ActiveColors (strict subset)
    # This means RegionColors != ActiveColors AND RegionColors is subset of ActiveColors
    # Empty set is always a strict subset of non-empty set

    is_strict_subset = region_colors < active_colors  # Python set comparison
    return is_strict_subset


def _find_disconnected_regions(
    state: BatchGameState,
    game_idx: int,
) -> list[tuple[set[tuple[int, int]], tuple[int, int]]]:
    """Find every region that RR-CANON-R141 and R142 let a player claim.

    A region is closed off by collapsed spaces, board edges and the markers of at most
    one player. Mirrors BoardManager.find_disconnected_regions, with the same cells
    listed once.

    Returns:
        List of (region, representative), where the representative is the region's first cell
    """
    markers = np.unique(state.marker_owner[game_idx].cpu().numpy()).tolist()
    candidates = [
        (region, rep)
        for color in markers
        if color > 0
        for region, _, rep in _find_regions_with_border_color(state, game_idx, color)
    ]
    # Regions closed off by collapsed spaces and edges alone, whatever markers they hold.
    # A single one is the whole open board, which leaves no stack outside to pay with.
    islands = _find_all_regions(state, game_idx)
    if len(islands) > 1:
        candidates.extend((region, min(region)) for region in islands)

    distinct: dict[frozenset[tuple[int, int]], tuple[set[tuple[int, int]], tuple[int, int]]] = {}
    for region, rep in candidates:
        distinct.setdefault(frozenset(region), (region, rep))
    return [
        (region, rep) for region, rep in distinct.values() if _is_color_disconnected(state, game_idx, region)
    ]


def _has_claimable_region(state: BatchGameState, game_idx: int, player: int) -> bool:
    """Whether the player can claim and pay for a region now."""
    regions = _find_disconnected_regions(state, game_idx)
    if not regions:
        return False
    recovered = _recovered_this_turn(state, game_idx, player)
    return any(
        _find_territory_payment(state, game_idx, player, region, recovered) is not None for region, _ in regions
    )


def _initial_territory_view(state: BatchGameState) -> BatchGameState:
    """Read inputs once per MPS batch instead of synchronizing per game/region.

    Only the initial read-only scan uses this view. Games are independent, but
    claims can change eligibility within a game. Writes, cap selection, and
    every cascade scan continue to operate on the live state.
    """
    if state.stack_height.device.type != "mps" or state.batch_size < 2:
        return state
    return replace(
        state,
        current_player=state.current_player.cpu(),
        stack_height=state.stack_height.cpu(),
        stack_owner=state.stack_owner.cpu(),
        is_collapsed=state.is_collapsed.cpu(),
        marker_owner=state.marker_owner.cpu(),
        ring_under_cap=state.ring_under_cap.cpu(),
        buried_at=state.buried_at.cpu(),
        territory_count=state.territory_count.cpu(),
        ring_stack=state.ring_stack.cpu(),
    )


def compute_territory_batch(
    state: BatchGameState,
    game_mask: torch.Tensor | None = None,
    current_player_only: bool = False,
) -> tuple[dict[int, list[tuple[int, int, int, int, int, int]]], dict[int, tuple[int, int, int]]]:
    """Compute and update territory claims (in-place).

    Per RR-CANON-R140-R146:
    - R140: Find all maximal regions of non-collapsed cells
    - R141: Check physical disconnection (all blocking markers belong to ONE player)
    - R142: Check color-disconnection (RegionColors is strict subset of ActiveColors)
    - R143: Self-elimination prerequisite (player must have eligible cap outside)
    - R145: Region collapse and elimination (collapse interior + border markers)

    December 2025: Refactored to match CPU's BoardManager.find_disconnected_regions algorithm:
    - For each marker color, find regions treating that color's markers as barriers
    - Find regions closed off by collapsed spaces and edges alone
    - Check each region for color-disconnection (missing some active player's stacks)
    - This correctly detects territory isolated by single-color marker lines

    Cap eligibility is checked per RR-CANON-R145: all controlled stacks
    (including height-1 standalone rings) are eligible for territory elimination cost.
    In a turn with a recovery slide, one buried ring is the cost instead (RR-CANON-R114).

    Args:
        state: BatchGameState to modify
        game_mask: Mask of games to process
        current_player_only: If True, only process regions for the current_player of each game.
            This matches CPU semantics where territory is processed turn-by-turn.

    Returns:
        Tuple of:
        - Dictionary mapping game_idx to list of (player, region_y, region_x, elim_y, elim_x, border)
          Each tuple pairs a territory region with its elimination stack for proper CHOOSE+ELIM recording.
          border is the color of the markers around the region, or 0 if there are none.
        - Dictionary mapping game_idx to (y, x, border) of the last region processed.
          When that region wins the game it has no entry in the first dictionary.
    """
    # Changed: territory_moves now includes region position for each elimination
    territory_moves: dict[int, list[tuple[int, int, int, int, int, int]]] = {}
    region_positions: dict[int, tuple[int, int, int]] = {}  # Last region position per game
    batch_size = state.batch_size
    board_size = state.board_size
    is_hex = is_hex_board(board_size)

    if game_mask is None:
        game_mask = state.get_active_mask()

    initial = _initial_territory_view(state)
    if initial is not state:
        game_mask = game_mask.cpu()

    for g in range(batch_size):
        if not game_mask[g]:
            continue

        # Determine which players to process for
        if current_player_only:
            target_players = [int(initial.current_player[g].cpu().numpy())]
        else:
            target_players = list(range(1, initial.num_players + 1))

        # Pre-extract game arrays as numpy to avoid .item() calls in loops
        # Optimized Dec 2025: Added ring_under_cap_np, buried_at_np, territory_count_np
        stack_height_np = initial.stack_height[g].cpu().numpy()
        stack_owner_np = initial.stack_owner[g].cpu().numpy()
        is_collapsed_np = initial.is_collapsed[g].cpu().numpy()
        marker_owner_np = initial.marker_owner[g].cpu().numpy() if hasattr(initial, 'marker_owner') else None
        ring_under_cap_np = initial.ring_under_cap[g].cpu().numpy() if hasattr(initial, 'ring_under_cap') else None
        buried_at_np = initial.buried_at[g].cpu().numpy() if hasattr(initial, 'buried_at') else None
        # Copy territory_count_np so CPU zero-copy tensor views never alias
        # state.territory_count during in-place += updates below.
        territory_count_np = initial.territory_count[g].cpu().numpy().copy()

        # RR-CANON-R142: ActiveColors = ALL players with ANY ring on board (including buried)
        # Only skip if no rings exist on board at all
        # NOTE: We do NOT skip when only 1 active color - empty regions can still be processed
        active_colors = set()
        if hasattr(initial, 'ring_stack'):
            ring_stack_np = initial.ring_stack[g].cpu().numpy()
            board_size = stack_height_np.shape[0]
            for y in range(board_size):
                for x in range(board_size):
                    height = int(stack_height_np[y, x])
                    if height > 0:
                        for depth in range(min(height, ring_stack_np.shape[-1])):
                            ring_owner = int(ring_stack_np[y, x, depth])
                            if ring_owner > 0:
                                active_colors.add(ring_owner)
        else:
            # Fallback: use controlling players if ring_stack not available
            active_mask = (stack_owner_np > 0) & (stack_height_np > 0)
            active_colors = set(stack_owner_np[active_mask].tolist())

        if not active_colors:
            continue  # No rings on board at all, skip territory detection

        eligible_regions = _find_disconnected_regions(initial, g)

        # If no eligible regions, no territory processing
        if not eligible_regions:
            continue

        # Process each eligible region
        # Track processed region representatives to avoid double-processing
        processed_representatives: set[tuple[int, int]] = set()

        recovered = {player: _recovered_this_turn(state, g, player) for player in target_players}

        won = False
        max_iterations = 10  # Safety limit
        for _iteration in range(max_iterations):
            found_processable = False

            # The representative is the region's first cell by row. The rules engine lists cells
            # by column, so it can name the same region by another cell.
            for region, rep in eligible_regions:
                if rep in processed_representatives:
                    continue

                # For each player who could claim this territory
                for player in target_players:
                    # R143: Find what pays for the region (outside it)
                    payment = _find_territory_payment(state, g, player, region, recovered[player])
                    if payment is None:
                        continue

                    # Player can process this region
                    cap_y, cap_x, cap_height = payment

                    # R145: Process the region
                    # 1. Collapse interior (all cells in region become territory)
                    territory_count = 0
                    for y, x in region:
                        # Remove any stacks - use numpy for reading
                        sh = int(stack_height_np[y, x])
                        if sh > 0:
                            # Each ring is lost by its own player, buried ones included
                            rings = state.ring_stack[g, y, x, :sh].cpu().numpy()
                            for owner in rings[rings > 0].tolist():
                                state.eliminated_rings[g, owner] += 1
                            # Rings beyond the recorded depth count for the stack's owner
                            so = int(stack_owner_np[y, x])
                            if so > 0:
                                state.eliminated_rings[g, so] += sh - int((rings > 0).sum())
                            # Player processing territory CAUSED these eliminations (for victory)
                            state.rings_caused_eliminated[g, player] += sh
                            state.stack_height[g, y, x] = 0
                            state.stack_owner[g, y, x] = 0
                            state.ring_stack[g, y, x, :] = 0
                            # Update local numpy copy for consistency
                            stack_height_np[y, x] = 0
                            stack_owner_np[y, x] = 0

                        # Collapse the cell - use numpy for reading
                        # RR-CANON-R145: Remove any markers when collapsing interior cells
                        if not is_collapsed_np[y, x]:
                            state.is_collapsed[g, y, x] = True
                            state.territory_owner[g, y, x] = player
                            # Clear any marker at this position (per R145: "remove any stacks or markers")
                            if marker_owner_np is not None and marker_owner_np[y, x] > 0:
                                state.marker_owner[g, y, x] = 0
                                marker_owner_np[y, x] = 0
                            territory_count += 1
                            is_collapsed_np[y, x] = True

                    # 2. Collapse border markers (RR-CANON-R145 step 2).
                    # Only markers adjacent to the region under territory
                    # adjacency (the same neighbourhood used to find regions)
                    # collapse; for a disconnected region these are exactly
                    # the single border colour B. Mirrors CPU
                    # BoardManager.get_border_marker_positions and TS
                    # territoryBorders.ts (no Moore flood-fill across other
                    # markers, Dec 2026).
                    border_color = 0  # Closed off by collapsed spaces and edges alone
                    if marker_owner_np is not None:
                        region_set = set(region) if not isinstance(region, set) else region
                        border_markers: set[tuple[int, int]] = set()
                        for ry, rx in region:
                            for ny, nx in _get_neighbors(ry, rx, board_size, is_hex):
                                if (ny, nx) not in region_set and marker_owner_np[ny, nx] > 0:
                                    border_markers.add((ny, nx))

                        # Collapse all border markers
                        for y, x in border_markers:
                            border_color = int(marker_owner_np[y, x])
                            if not is_collapsed_np[y, x]:
                                state.is_collapsed[g, y, x] = True
                                state.territory_owner[g, y, x] = player
                                state.marker_owner[g, y, x] = 0
                                territory_count += 1
                                is_collapsed_np[y, x] = True
                                marker_owner_np[y, x] = 0

                    # Track the region for CHOOSE_TERRITORY_OPTION recording. Regions with other
                    # borders can start at the same cell, so the border color is part of the name.
                    region_positions[g] = (*rep, border_color)

                    # Update territory count BEFORE checking victory
                    state.territory_count[g, player] += territory_count
                    # Keep numpy mirror in sync for subsequent reads (Dec 2025 optimization)
                    territory_count_np[player] += territory_count

                    # Check for territory victory AFTER region collapse but BEFORE self-elimination
                    # Per RR-CANON-R171/R062: territory victory if player has >= min AND > all opponents
                    # If victory achieved, skip self-elimination - game ends immediately (matches CPU)
                    total_spaces = get_board_cell_count(board_size)
                    min_threshold = total_spaces // state.num_players + 1
                    # Use pre-extracted territory_count_np to avoid .item() calls (Dec 2025 optimization)
                    player_territory = int(territory_count_np[player])
                    opponent_total = 0
                    for opp in range(1, state.num_players + 1):
                        if opp != player:
                            opponent_total += int(territory_count_np[opp])

                    territory_victory = (player_territory >= min_threshold and player_territory > opponent_total)

                    if not territory_victory:
                        # 4. Mandatory self-elimination (eliminate cap, or one buried
                        # ring after a recovery slide, RR-CANON-R114)
                        # Per RR-CANON-R145, this is required when processing a region
                        # Skip only if territory victory achieved (game ends immediately)

                        if recovered[player]:
                            _extract_buried_ring(state, g, player, cap_y, cap_x)
                        else:
                            # Get current stack state (use pre-extracted numpy)
                            current_height = int(stack_height_np[cap_y, cap_x])
                            new_height = current_height - cap_height

                            # Player eliminates own rings for territory cap cost
                            state.eliminated_rings[g, player] += cap_height
                            # Player CAUSED these eliminations (self-elimination counts for victory)
                            state.rings_caused_eliminated[g, player] += cap_height

                            if new_height > 0:
                                # There are buried rings - transfer ownership (use pre-extracted numpy)
                                ring_under = int(ring_under_cap_np[cap_y, cap_x]) if ring_under_cap_np is not None else 0
                                new_owner = ring_under if ring_under > 0 else (1 if player == 2 else 2)

                                state.stack_height[g, cap_y, cap_x] = new_height
                                state.stack_owner[g, cap_y, cap_x] = new_owner
                                stack_height_np[cap_y, cap_x] = new_height
                                stack_owner_np[cap_y, cap_x] = new_owner

                                # Update ring_stack: shift remaining rings down (remove player's cap)
                                # Ring stack is stored bottom-to-top, so we need to keep bottom rings
                                if hasattr(state, 'ring_stack'):
                                    # Pre-extract slice to avoid .item() in loop
                                    ring_stack_slice = state.ring_stack[g, cap_y, cap_x, :current_height].cpu().numpy()
                                    for i in range(new_height):
                                        state.ring_stack[g, cap_y, cap_x, i] = int(ring_stack_slice[i])
                                    for i in range(new_height, current_height):
                                        state.ring_stack[g, cap_y, cap_x, i] = 0

                                # Compute new cap from remaining rings
                                from .gpu_move_generation import compute_cap_from_ring_stack
                                new_cap = compute_cap_from_ring_stack(state, g, cap_y, cap_x)
                                state.cap_height[g, cap_y, cap_x] = new_cap

                                # Update ring_under_cap from buried_at (find next buried player)
                                # Use pre-extracted buried_at_np to avoid .item() calls
                                new_ring_under = 0
                                for p in range(1, state.num_players + 1):
                                    if p != new_owner:
                                        if buried_at_np is not None and int(buried_at_np[p, cap_y, cap_x]) > 0:
                                            new_ring_under = p
                                            break
                                state.ring_under_cap[g, cap_y, cap_x] = new_ring_under

                                # Decrement buried_at for eliminated player if they had buried rings
                                if buried_at_np is not None:
                                    buried_count = int(buried_at_np[player, cap_y, cap_x])
                                    if buried_count > 0:
                                        state.buried_at[g, player, cap_y, cap_x] = 0
                                        state.buried_rings[g, player] = max(0, state.buried_rings[g, player] - buried_count)
                            else:
                                # Stack fully eliminated
                                state.stack_height[g, cap_y, cap_x] = 0
                                state.stack_owner[g, cap_y, cap_x] = 0
                                state.cap_height[g, cap_y, cap_x] = 0
                                state.ring_under_cap[g, cap_y, cap_x] = 0
                                stack_height_np[cap_y, cap_x] = 0
                                stack_owner_np[cap_y, cap_x] = 0
                                if hasattr(state, 'ring_stack'):
                                    state.ring_stack[g, cap_y, cap_x, :] = 0

                        # Track territory move for CHOOSE+ELIM recording
                        # Include region position so each elimination is paired with its territory
                        if g not in territory_moves:
                            territory_moves[g] = []
                        # rep is (y, x) tuple from BFS seed position
                        territory_moves[g].append((player, rep[0], rep[1], cap_y, cap_x, border_color))

                    processed_representatives.add(rep)
                    found_processable = True
                    won = territory_victory
                    break  # Move to next region (processed one region for this player)

                if found_processable:
                    break

            if found_processable:
                # The region's stacks are gone and the cap that paid for it may have
                # uncovered another player's rings: work out control from the rings.
                refresh_stack_metadata(state, torch.tensor([g], device=state.device))

            if not found_processable or won:
                break  # Nothing left to process, or the game is over

            # Recompute eligible regions after processing (new disconnections may appear)
            # Re-extract numpy arrays since state changed
            stack_height_np = state.stack_height[g].cpu().numpy()
            stack_owner_np = state.stack_owner[g].cpu().numpy()
            is_collapsed_np = state.is_collapsed[g].cpu().numpy()
            marker_owner_np = state.marker_owner[g].cpu().numpy() if hasattr(state, 'marker_owner') else None
            ring_under_cap_np = state.ring_under_cap[g].cpu().numpy() if hasattr(state, 'ring_under_cap') else None
            buried_at_np = state.buried_at[g].cpu().numpy() if hasattr(state, 'buried_at') else None

            # RR-CANON-R142 fix: Compute ActiveColors correctly (ALL rings, not just controlling)
            # Empty regions can still be color-disconnected even with 1 controlling player
            # if another player has buried rings. Let _is_color_disconnected handle filtering.
            # Only break if no rings exist on board at all.
            has_any_stacks = (stack_height_np > 0).any()
            if not has_any_stacks:
                break  # No stacks on board, no territory processing possible

            eligible_regions = _find_disconnected_regions(state, g)

    return territory_moves, region_positions


__all__ = [
    '_find_all_regions',
    '_find_disconnected_regions',
    '_find_eligible_territory_cap',
    '_find_regions_with_border_color',
    '_is_color_disconnected',
    '_is_physically_disconnected',
    'compute_territory_batch',
]
