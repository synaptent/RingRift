"""GPU move application for parallel games.

This module provides move application functions for the GPU parallel games
system. Extracted from gpu_parallel_games.py for modularity.

December 2025: Extracted as part of R16 refactoring.

Move application per RR-CANON rules:
- R080: Placement moves
- R090-R092: Movement moves
- R100-R103: Capture moves
- R110-R115: Recovery slide moves
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from .gpu_game_types import (
    MAX_RING_STACK_DEPTH,
    GamePhase,
    MoveType,
    get_required_line_length,
    is_hex_board,
)
from .gpu_move_generation import compute_cap_from_ring_stack, refresh_stack_metadata

if TYPE_CHECKING:
    from .gpu_move_generation import BatchMoves
    from .gpu_parallel_games import BatchGameState


# =============================================================================
# Vectorized Apply Functions (for move selection)
# =============================================================================


def apply_capture_moves_vectorized(
    state: BatchGameState,
    selected_local_idx: torch.Tensor,
    moves: BatchMoves,
    active_mask: torch.Tensor,
) -> None:
    """Apply capture moves in a vectorized manner.

    This applies selected capture moves for multiple games simultaneously,
    minimizing Python loops and .item() calls.

    Note: Some operations (like path marker flipping) still require iteration
    due to variable-length paths. This is a known limitation documented in
    GPU_PIPELINE_ROADMAP.md Section 2.2 (Irregular Data Access Patterns).

    December 2025: Optimized with batch numpy pre-extraction to reduce .item() calls
    from ~25 per game to ~6 per game (path-dependent lookups only).

    Args:
        state: BatchGameState to modify
        selected_local_idx: (batch_size,) local move indices
        moves: BatchMoves containing capture moves
        active_mask: (batch_size,) bool tensor of games with captures to apply
    """
    # Identify games that have moves to apply
    has_selection = (selected_local_idx >= 0) & active_mask & (moves.moves_per_game > 0)

    if not has_selection.any():
        return

    # Compute global indices for selected moves
    global_idx = moves.move_offsets + selected_local_idx
    global_idx = torch.clamp(global_idx, 0, max(0, moves.total_moves - 1))

    # Get move data for all selected moves at once
    selected_from_y = moves.from_y[global_idx]
    selected_from_x = moves.from_x[global_idx]
    selected_to_y = moves.to_y[global_idx]
    selected_to_x = moves.to_x[global_idx]

    # Get current players for active games
    current_players = state.current_player

    # Apply moves game by game (some operations require iteration due to variable paths)
    # This is the minimal iteration - just for path processing
    game_indices = torch.where(has_selection)[0]

    # =========================================================================
    # Phase 1 Optimization: Batch pre-extraction to numpy
    # This reduces CPU-GPU sync overhead by doing one bulk transfer
    # instead of many individual .item() calls per game.
    # =========================================================================
    game_indices_np = game_indices.cpu().numpy()
    from_y_np = selected_from_y.cpu().numpy()
    from_x_np = selected_from_x.cpu().numpy()
    to_y_np = selected_to_y.cpu().numpy()
    to_x_np = selected_to_x.cpu().numpy()
    players_np = current_players.cpu().numpy()
    move_counts_np = state.move_count.cpu().numpy()
    current_phase_np = state.current_phase.cpu().numpy()

    # Pre-extract position-indexed arrays for stack info
    stack_height_np = state.stack_height.cpu().numpy()
    stack_owner_np = state.stack_owner.cpu().numpy()
    cap_height_np = state.cap_height.cpu().numpy()
    ring_under_cap_np = state.ring_under_cap.cpu().numpy()
    marker_owner_np = state.marker_owner.cpu().numpy()
    is_collapsed_np = state.is_collapsed.cpu().numpy()
    buried_at_np = state.buried_at.cpu().numpy().copy()  # Detached copy for CPU/MPS parity

    for g in game_indices_np:
        from_y = int(from_y_np[g])
        from_x = int(from_x_np[g])
        to_y = int(to_y_np[g])
        to_x = int(to_x_np[g])
        player = int(players_np[g])
        mc = int(move_counts_np[g])
        # Clear must-move constraint after the first movement/capture action
        # following a placement (RR-CANON-R090).
        state.must_move_from_y[g] = -1
        state.must_move_from_x[g] = -1

        # Get attacker stack info at origin using numpy (no .item() calls).
        attacker_height = int(stack_height_np[g, from_y, from_x])
        attacker_cap_height = int(cap_height_np[g, from_y, from_x])
        attacker_ring_under = int(ring_under_cap_np[g, from_y, from_x])

        # Capture move representation:
        # - (from -> landing) is stored in BatchMoves
        # - The target stack is implicit as the first stack along the ray
        dy = 0 if to_y == from_y else (1 if to_y > from_y else -1)
        dx = 0 if to_x == from_x else (1 if to_x > from_x else -1)
        dist = max(abs(to_y - from_y), abs(to_x - from_x))

        target_y = None
        target_x = None
        for step in range(1, int(dist)):
            check_y = from_y + dy * step
            check_x = from_x + dx * step
            # Use numpy array instead of .item()
            if stack_owner_np[g, check_y, check_x] != 0:
                target_y = check_y
                target_x = check_x
                break

        # Record in history AFTER finding target
        # 9 columns: move_type, player, from_y, from_x, to_y, to_x, phase, capture_target_y, capture_target_x
        if mc < state.max_history_moves:
            state.move_history[g, mc, 0] = MoveType.CAPTURE
            state.move_history[g, mc, 1] = player
            state.move_history[g, mc, 2] = from_y
            state.move_history[g, mc, 3] = from_x
            state.move_history[g, mc, 4] = to_y
            state.move_history[g, mc, 5] = to_x
            # Use pre-extracted numpy array
            state.move_history[g, mc, 6] = int(current_phase_np[g])
            # December 2025: Record capture target for canonical export
            state.move_history[g, mc, 7] = target_y if target_y is not None else -1
            state.move_history[g, mc, 8] = target_x if target_x is not None else -1
        state.move_count[g] += 1

        if target_y is None or target_x is None:
            # Defensive fallback: treat this as a movement to landing.
            attacker_ring_under = int(ring_under_cap_np[g, from_y, from_x])
            state.stack_height[g, to_y, to_x] = attacker_height
            state.stack_owner[g, to_y, to_x] = player
            state.cap_height[g, to_y, to_x] = min(attacker_cap_height, attacker_height)
            state.ring_under_cap[g, to_y, to_x] = attacker_ring_under
            state.ring_stack[g, to_y, to_x, :] = state.ring_stack[g, from_y, from_x, :]
            state.stack_height[g, from_y, from_x] = 0
            state.stack_owner[g, from_y, from_x] = 0
            state.cap_height[g, from_y, from_x] = 0
            state.ring_under_cap[g, from_y, from_x] = 0
            state.ring_stack[g, from_y, from_x, :] = 0
            state.marker_owner[g, from_y, from_x] = player
            for p in range(1, state.num_players + 1):
                count = int(buried_at_np[g, p, from_y, from_x])
                if count > 0:
                    state.buried_at[g, p, to_y, to_x] += count
                    state.buried_at[g, p, from_y, from_x] = 0
            continue

        # Process markers along the full path (RR-CANON-R102 delegates to R092),
        # excluding the implicit target stack cell.
        for step in range(1, int(dist)):
            check_y = from_y + dy * step
            check_x = from_x + dx * step
            if check_y == target_y and check_x == target_x:
                continue

            # Use numpy array instead of .item()
            marker_owner = int(marker_owner_np[g, check_y, check_x])
            if marker_owner == 0:
                continue
            if marker_owner != player:
                state.marker_owner[g, check_y, check_x] = player
                continue

            # Own marker on intermediate cell: collapse to territory.
            state.marker_owner[g, check_y, check_x] = 0
            # Use numpy array for is_collapsed check
            if not is_collapsed_np[g, check_y, check_x]:
                state.is_collapsed[g, check_y, check_x] = True
                state.territory_owner[g, check_y, check_x] = player
                state.territory_count[g, player] += 1

        # Landing marker interaction (RR-CANON-R102): remove any marker on landing
        # (do not collapse), then eliminate the top ring of the moving stack's cap.
        # Use numpy array
        dest_marker = int(marker_owner_np[g, to_y, to_x])
        landing_ring_cost = 1 if dest_marker != 0 else 0
        if landing_ring_cost:
            state.marker_owner[g, to_y, to_x] = 0
            state.eliminated_rings[g, player] += 1
            state.rings_caused_eliminated[g, player] += 1

        # Pop the top ring from the implicit target and append it to the bottom
        # of the attacking stack (RR-CANON-R102). We do not store full ring
        # sequences on GPU; we approximate by updating stack/cap metadata and
        # tracking captured rings via buried_rings.
        # Use numpy arrays for target stack info
        target_owner = int(stack_owner_np[g, target_y, target_x])
        target_height = int(stack_height_np[g, target_y, target_x])
        target_cap_height = int(cap_height_np[g, target_y, target_x])
        target_ring_under = int(ring_under_cap_np[g, target_y, target_x])

        # Target cell should not contain a marker; clear defensively.
        state.marker_owner[g, target_y, target_x] = 0

        # December 2025: BUG FIX - When capturing the target's entire cap, ownership
        # transfers to the opponent.
        new_target_height = max(0, target_height - 1)
        state.stack_height[g, target_y, target_x] = new_target_height

        # Check if target's cap was fully captured (capturing the LAST cap ring)
        # Use == 1: only transfer when cap_height is exactly 1 (RR-CANON-R022)
        target_cap_fully_captured = target_cap_height == 1

        # Pop top ring from target's ring_stack
        if 0 < target_height <= MAX_RING_STACK_DEPTH:
            state.ring_stack[g, target_y, target_x, target_height - 1] = 0

        if new_target_height <= 0:
            state.stack_owner[g, target_y, target_x] = 0
            state.cap_height[g, target_y, target_x] = 0
            state.ring_under_cap[g, target_y, target_x] = 0
            state.ring_stack[g, target_y, target_x, :] = 0
            for p in range(1, state.num_players + 1):
                buried_count = int(buried_at_np[g, p, target_y, target_x])
                if buried_count > 0:
                    state.buried_at[g, p, target_y, target_x] = 0
                    state.buried_rings[g, p] -= buried_count
        elif target_cap_fully_captured:
            # Cap captured, ownership transfers to exposed ring (ring_stack / ring_under_cap)
            top_remaining = (
                int(state.ring_stack[g, target_y, target_x, new_target_height - 1].cpu().numpy())
                if new_target_height <= MAX_RING_STACK_DEPTH
                else 0
            )
            new_owner = (
                top_remaining
                if top_remaining > 0
                else (target_ring_under if target_ring_under > 0 else (1 if target_owner == 2 else 2))
            )
            state.stack_owner[g, target_y, target_x] = new_owner
            computed_target_cap = compute_cap_from_ring_stack(state, g, target_y, target_x)
            new_target_cap = computed_target_cap if computed_target_cap > 0 else new_target_height
            state.cap_height[g, target_y, target_x] = new_target_cap
            # Compute new ring_under_cap from ring_stack first, fallback buried_at_np
            new_ring_under = 0
            if new_target_height <= MAX_RING_STACK_DEPTH and new_target_height > new_target_cap:
                under_val = int(
                    state.ring_stack[g, target_y, target_x, new_target_height - new_target_cap - 1]
                    .cpu()
                    .numpy()
                )
                if under_val > 0 and under_val != new_owner:
                    new_ring_under = under_val
            if new_ring_under == 0:
                for p in range(1, state.num_players + 1):
                    if p != new_owner and buried_at_np[g, p, target_y, target_x] > 0:
                        new_ring_under = p
                        break
            state.ring_under_cap[g, target_y, target_x] = new_ring_under
            # Decrement buried_at for the newly exposed ring(s)
            if new_owner > 0:
                buried_count = int(buried_at_np[g, new_owner, target_y, target_x])
                if buried_count > 0:
                    exposed = min(buried_count, new_target_cap)
                    state.buried_at[g, new_owner, target_y, target_x] -= exposed
                    state.buried_rings[g, new_owner] -= exposed
        else:
            # Cap not fully captured, defender keeps ownership
            # new_target_cap can be 0 as transient state (RR-CANON-R022)
            new_target_cap = max(0, target_cap_height - 1)
            if new_target_cap > new_target_height:
                new_target_cap = new_target_height
            state.cap_height[g, target_y, target_x] = new_target_cap
            # ring_under_cap unchanged when cap is not fully captured

        # Track captured ring as "buried" for the ring's owner (when capturing an opponent).
        added_buried_to_owner = 0
        if target_owner != 0 and target_owner != player:
            state.buried_rings[g, target_owner] += 1
            # December 2025: Track buried ring count at position for recovery extraction
            # BUG FIX (2025-12-22): Only add to buried_at if the attacker ALREADY HAS a
            # ring_under_cap. When attacker_ring_under == 0, the captured ring BECOMES
            # the new ring_under_cap (not buried). When attacker_ring_under > 0, the
            # captured ring goes UNDER the existing ring_under_cap (buried).
            if attacker_ring_under > 0:
                state.buried_at[g, target_owner, to_y, to_x] += 1
                added_buried_to_owner = target_owner

        # Move attacker to landing and apply net height change:
        # +1 captured ring (to bottom) - landing marker elimination cost.
        new_height = attacker_height + 1 - landing_ring_cost
        state.stack_height[g, to_y, to_x] = new_height

        # Build landing ring_stack from attacker + captured ring BEFORE computing transferred owner/cap
        state.ring_stack[g, to_y, to_x, :] = state.ring_stack[g, from_y, from_x, :]
        if landing_ring_cost > 0 and 0 < attacker_height <= MAX_RING_STACK_DEPTH:
            state.ring_stack[g, to_y, to_x, attacker_height - 1] = 0
        if attacker_height > 0 and 0 < new_height <= MAX_RING_STACK_DEPTH:
            keep_attacker = min(MAX_RING_STACK_DEPTH - 1, max(0, attacker_height - landing_ring_cost))
            for idx_r in range(keep_attacker - 1, -1, -1):
                state.ring_stack[g, to_y, to_x, idx_r + 1] = state.ring_stack[g, to_y, to_x, idx_r]
            state.ring_stack[g, to_y, to_x, 0] = target_owner
            if new_height < MAX_RING_STACK_DEPTH:
                state.ring_stack[g, to_y, to_x, new_height:] = 0

        # Move buried_at tracking from origin to landing BEFORE clearing exposed rings
        for p in range(1, state.num_players + 1):
            count = int(buried_at_np[g, p, from_y, from_x])
            if count > 0:
                state.buried_at[g, p, to_y, to_x] += count
                state.buried_at[g, p, from_y, from_x] = 0

        # Check if landing cost eliminated entire cap
        cap_fully_eliminated = landing_ring_cost >= attacker_cap_height
        attacker_has_buried = attacker_cap_height < attacker_height
        buried_count = attacker_height - attacker_cap_height

        if cap_fully_eliminated and attacker_has_buried:
            # Ownership transfers to exposed top ring (ring_stack / ring_under_cap) in 2p, 3p, and 4p
            top_landing = (
                int(state.ring_stack[g, to_y, to_x, new_height - 1].cpu().numpy())
                if 0 < new_height <= MAX_RING_STACK_DEPTH
                else 0
            )
            new_owner = (
                top_landing
                if top_landing > 0
                else (attacker_ring_under if attacker_ring_under > 0 else (1 if player == 2 else 2))
            )
            state.stack_owner[g, to_y, to_x] = new_owner
            computed_cap = compute_cap_from_ring_stack(state, g, to_y, to_x)
            if computed_cap > 0:
                new_cap = computed_cap
            elif target_owner == new_owner:
                new_cap = new_height
            else:
                new_cap = buried_count

            # The buried rings are now exposed - clear buried tracking for new owner.
            buried_count_at_pos = (
                int(buried_at_np[g, new_owner, to_y, to_x])
                + int(buried_at_np[g, new_owner, from_y, from_x])
                + (1 if added_buried_to_owner == new_owner else 0)
            )
            if buried_count_at_pos > 0:
                state.buried_at[g, new_owner, to_y, to_x] = 0
                state.buried_rings[g, new_owner] -= buried_count_at_pos

            # Compute new ring_under_cap for landing from ring_stack / remaining buried / target
            new_ring_under = 0
            if 0 < new_height <= MAX_RING_STACK_DEPTH and new_height > new_cap:
                under_val = int(
                    state.ring_stack[g, to_y, to_x, new_height - new_cap - 1].cpu().numpy()
                )
                if under_val > 0 and under_val != new_owner:
                    new_ring_under = under_val
            if new_ring_under == 0 and new_height > new_cap:
                for p in range(1, state.num_players + 1):
                    if p != new_owner and buried_at_np[g, p, from_y, from_x] > 0:
                        new_ring_under = p
                        break
                if new_ring_under == 0 and target_owner != new_owner:
                    new_ring_under = target_owner
        elif cap_fully_eliminated:
            # Ownership transfers to target owner, new cap is all remaining rings
            new_owner = target_owner
            new_cap = new_height
            new_ring_under = 0
        elif target_owner == player and attacker_cap_height == attacker_height:
            # SELF-CAPTURE without buried rings
            new_owner = player
            new_cap = new_height
            new_ring_under = 0
        else:
            # ENEMY CAPTURE or SELF-CAPTURE with buried rings
            new_owner = player
            new_cap = max(0, attacker_cap_height - landing_ring_cost)
            if new_cap > new_height:
                new_cap = new_height
            if attacker_ring_under > 0:
                new_ring_under = attacker_ring_under
            elif target_owner != player:
                new_ring_under = target_owner
            else:
                new_ring_under = attacker_ring_under

        state.stack_owner[g, to_y, to_x] = new_owner
        state.cap_height[g, to_y, to_x] = new_cap
        state.ring_under_cap[g, to_y, to_x] = new_ring_under

        # Clear origin stack and leave a departure marker (RR-CANON-R092).
        state.stack_height[g, from_y, from_x] = 0
        state.stack_owner[g, from_y, from_x] = 0
        state.cap_height[g, from_y, from_x] = 0
        state.ring_under_cap[g, from_y, from_x] = 0
        state.ring_stack[g, from_y, from_x, :] = 0
        state.marker_owner[g, from_y, from_x] = player


def apply_movement_moves_vectorized(
    state: BatchGameState,
    selected_local_idx: torch.Tensor,
    moves: BatchMoves,
    active_mask: torch.Tensor,
) -> None:
    """Apply movement moves in a vectorized manner.

    Similar to capture moves but without defender elimination.
    Still requires iteration for path marker processing.

    December 2025: Optimized with batch numpy pre-extraction to reduce .item() calls.
    """
    has_selection = (selected_local_idx >= 0) & active_mask & (moves.moves_per_game > 0)

    if not has_selection.any():
        return

    global_idx = moves.move_offsets + selected_local_idx
    global_idx = torch.clamp(global_idx, 0, max(0, moves.total_moves - 1))

    selected_from_y = moves.from_y[global_idx]
    selected_from_x = moves.from_x[global_idx]
    selected_to_y = moves.to_y[global_idx]
    selected_to_x = moves.to_x[global_idx]

    current_players = state.current_player
    game_indices = torch.where(has_selection)[0]

    # =========================================================================
    # Phase 1 Optimization: Batch pre-extraction to numpy
    # =========================================================================
    game_indices_np = game_indices.cpu().numpy()
    from_y_np = selected_from_y.cpu().numpy()
    from_x_np = selected_from_x.cpu().numpy()
    to_y_np = selected_to_y.cpu().numpy()
    to_x_np = selected_to_x.cpu().numpy()
    players_np = current_players.cpu().numpy()
    move_counts_np = state.move_count.cpu().numpy()

    # Pre-extract position-indexed arrays
    stack_height_np = state.stack_height.cpu().numpy()
    cap_height_np = state.cap_height.cpu().numpy()
    ring_under_cap_np = state.ring_under_cap.cpu().numpy()
    marker_owner_np = state.marker_owner.cpu().numpy()
    is_collapsed_np = state.is_collapsed.cpu().numpy()
    buried_at_np = state.buried_at.cpu().numpy().copy()  # Detached copy for CPU/MPS parity

    for g in game_indices_np:
        from_y = int(from_y_np[g])
        from_x = int(from_x_np[g])
        to_y = int(to_y_np[g])
        to_x = int(to_x_np[g])
        player = int(players_np[g])
        mc = int(move_counts_np[g])
        state.must_move_from_y[g] = -1
        state.must_move_from_x[g] = -1

        # Record in history (7 columns: move_type, player, from_y, from_x, to_y, to_x, phase)
        # CANONICAL: Always use MOVEMENT phase for movement moves
        if mc < state.max_history_moves:
            state.move_history[g, mc, 0] = MoveType.MOVEMENT
            state.move_history[g, mc, 1] = player
            state.move_history[g, mc, 2] = from_y
            state.move_history[g, mc, 3] = from_x
            state.move_history[g, mc, 4] = to_y
            state.move_history[g, mc, 5] = to_x
            state.move_history[g, mc, 6] = GamePhase.MOVEMENT
        state.move_count[g] += 1

        # Use numpy arrays
        moving_height = int(stack_height_np[g, from_y, from_x])
        moving_cap_height = int(cap_height_np[g, from_y, from_x])

        # Process markers along path (RR-CANON-R092):
        # - Flip opponent markers along the path
        # - Collapse own markers on intermediate cells to territory
        dy = 0 if to_y == from_y else (1 if to_y > from_y else -1)
        dx = 0 if to_x == from_x else (1 if to_x > from_x else -1)
        dist = max(abs(to_y - from_y), abs(to_x - from_x))

        for step in range(1, int(dist)):
            check_y = from_y + dy * step
            check_x = from_x + dx * step
            # Use numpy array
            marker_owner = int(marker_owner_np[g, check_y, check_x])
            if marker_owner == 0:
                continue
            if marker_owner != player:
                state.marker_owner[g, check_y, check_x] = player
                continue

            # Own marker on intermediate cell: collapse to territory.
            state.marker_owner[g, check_y, check_x] = 0
            # Use numpy array
            if not is_collapsed_np[g, check_y, check_x]:
                state.is_collapsed[g, check_y, check_x] = True
                state.territory_owner[g, check_y, check_x] = player
                state.territory_count[g, player] += 1

        # Handle landing on ANY marker (own or opponent):
        # remove the marker (do not collapse), then eliminate the top cap ring.
        # Use numpy array
        dest_marker = int(marker_owner_np[g, to_y, to_x])
        landing_ring_cost = 1 if dest_marker != 0 else 0
        if landing_ring_cost:
            state.marker_owner[g, to_y, to_x] = 0

        # Movement cannot land on stacks; destination is guaranteed empty by move generation.
        new_height = moving_height - landing_ring_cost

        # Track eliminated ring from landing cost
        if landing_ring_cost > 0:
            # Use tensor increment directly (more efficient than .item() + assignment)
            state.eliminated_rings[g, player] += landing_ring_cost
            # Player eliminates their own ring for landing cost (self-elimination counts for victory)
            state.rings_caused_eliminated[g, player] += landing_ring_cost

        # Update destination
        final_height = max(0, new_height)
        moving_ring_under = int(ring_under_cap_np[g, from_y, from_x])

        # Transfer ring_stack from origin to destination (keeping final_height bottom rings)
        if final_height <= 0:
            state.ring_stack[g, to_y, to_x, :] = 0
        else:
            state.ring_stack[g, to_y, to_x, :] = state.ring_stack[g, from_y, from_x, :]
            if final_height < MAX_RING_STACK_DEPTH:
                state.ring_stack[g, to_y, to_x, final_height:] = 0

        if final_height <= 0:
            # Landing cost eliminated the final ring; clear destination and any buried rings
            state.stack_height[g, to_y, to_x] = 0
            state.stack_owner[g, to_y, to_x] = 0
            state.cap_height[g, to_y, to_x] = 0
            state.ring_under_cap[g, to_y, to_x] = 0
            for p in range(1, state.num_players + 1):
                count = int(buried_at_np[g, p, from_y, from_x])
                if count > 0:
                    state.buried_at[g, p, from_y, from_x] = 0
                    state.buried_rings[g, p] -= count
        else:
            # Move buried_at tracking from origin to destination first
            for p in range(1, state.num_players + 1):
                count = int(buried_at_np[g, p, from_y, from_x])
                if count > 0:
                    state.buried_at[g, p, to_y, to_x] += count
                    state.buried_at[g, p, from_y, from_x] = 0

            state.stack_height[g, to_y, to_x] = final_height
            new_cap = max(0, moving_cap_height - landing_ring_cost)
            if new_cap > final_height:
                new_cap = final_height

            if new_cap == 0:
                # Entire cap eliminated by landing marker while buried rings remain: transfer ownership
                top_remaining = (
                    int(state.ring_stack[g, to_y, to_x, final_height - 1].cpu().numpy())
                    if final_height <= MAX_RING_STACK_DEPTH
                    else 0
                )
                new_owner = top_remaining if top_remaining > 0 else moving_ring_under
                if new_owner > 0:
                    state.stack_owner[g, to_y, to_x] = new_owner
                    computed_cap = compute_cap_from_ring_stack(state, g, to_y, to_x)
                    final_cap = computed_cap if computed_cap > 0 else final_height
                    state.cap_height[g, to_y, to_x] = final_cap

                    exposed_buried = int(buried_at_np[g, new_owner, from_y, from_x]) + int(
                        buried_at_np[g, new_owner, to_y, to_x]
                    )
                    state.buried_at[g, new_owner, to_y, to_x] = 0
                    if exposed_buried > 0:
                        state.buried_rings[g, new_owner] -= exposed_buried

                    next_ring_under = 0
                    if final_height <= MAX_RING_STACK_DEPTH and final_height > final_cap:
                        under_val = int(
                            state.ring_stack[g, to_y, to_x, final_height - final_cap - 1]
                            .cpu()
                            .numpy()
                        )
                        if under_val > 0 and under_val != new_owner:
                            next_ring_under = under_val
                    if next_ring_under == 0 and final_height > final_cap:
                        for p in range(1, state.num_players + 1):
                            if p != new_owner and buried_at_np[g, p, from_y, from_x] > 0:
                                next_ring_under = p
                                break
                    state.ring_under_cap[g, to_y, to_x] = next_ring_under
                else:
                    state.stack_owner[g, to_y, to_x] = player
                    state.cap_height[g, to_y, to_x] = new_cap
                    state.ring_under_cap[g, to_y, to_x] = moving_ring_under
            else:
                state.stack_owner[g, to_y, to_x] = player
                state.cap_height[g, to_y, to_x] = new_cap
                state.ring_under_cap[g, to_y, to_x] = moving_ring_under

        # Clear origin
        state.stack_height[g, from_y, from_x] = 0
        state.stack_owner[g, from_y, from_x] = 0
        state.cap_height[g, from_y, from_x] = 0
        state.ring_under_cap[g, from_y, from_x] = 0
        state.ring_stack[g, from_y, from_x, :] = 0
        # Leave a marker on the departure space (RR-CANON-R092).
        state.marker_owner[g, from_y, from_x] = player


# (dy, dx) line axes in the order the rules engines try them for a recovery slide
# (app.board_manager.BoardManager._get_line_directions); the order settles ties.
_RECOVERY_LINE_AXES = ((0, 1), (1, 1), (1, 0), (1, -1))
_HEX_RECOVERY_LINE_AXES = ((0, 1), (1, -1), (1, 0))


def _collapse_recovery_lines(
    state: BatchGameState,
    game_indices: torch.Tensor,
    players: torch.Tensor,
    to_y: torch.Tensor,
    to_x: torch.Tensor,
) -> None:
    """Collapse the line each recovery slide completed, as part of the slide itself.

    A line-forming recovery bundles its line (RR-CANON-R115): the whole line
    collapses at once, the buried ring extracted for the recovery is its only
    cost, and no separate line move is recorded.

    A slide can complete several lines, and the player may choose which one
    collapses (RR-CANON-R112). The simulator does not record a choice, so it
    takes the line the engines take for such a record: the first in direction
    order (``_choose_recovery_line`` in ``app.rules.recovery``).
    """
    board_size = state.board_size
    required = get_required_line_length(board_size, state.num_players)
    axes = _HEX_RECOVERY_LINE_AXES if is_hex_board(board_size) else _RECOVERY_LINE_AXES
    markers = state.marker_owner[game_indices].cpu().numpy()
    blocked = ((state.stack_owner[game_indices] != 0) | state.is_collapsed[game_indices]).cpu().numpy()
    moves = zip(game_indices.tolist(), players.tolist(), to_y.tolist(), to_x.tolist(), strict=True)
    for i, (g, player, start_y, start_x) in enumerate(moves):
        completed: list[tuple[int, int]] = []
        for dy, dx in axes:
            line = [(start_y, start_x)]
            for sign in (1, -1):
                y, x = start_y + sign * dy, start_x + sign * dx
                while (
                    0 <= y < board_size
                    and 0 <= x < board_size
                    and markers[i, y, x] == player
                    and not blocked[i, y, x]
                ):
                    line.append((y, x))
                    y, x = y + sign * dy, x + sign * dx
            if len(line) >= required:
                completed = line
                break
        for y, x in completed:
            state.marker_owner[g, y, x] = 0
            state.territory_owner[g, y, x] = player
            state.is_collapsed[g, y, x] = True
        state.territory_count[g, player] += len(completed)


def _pay_with_uncovered_ring(
    state: BatchGameState,
    game_indices: torch.Tensor,
    players: torch.Tensor,
    to_y: torch.Tensor,
    to_x: torch.Tensor,
) -> None:
    """Pay for stack-strikes that uncovered the player's only buried ring.

    A stack-strike always costs one ring besides the struck one (RR-CANON-R112,
    R115), and the paying stack is chosen before the strike. When the strike
    brings the player's last buried ring to the top, that ring is the payment.
    The caller refreshes the stack's owner and cap afterwards.
    """
    for g, player, y, x in zip(
        game_indices.tolist(), players.tolist(), to_y.tolist(), to_x.tolist(), strict=True
    ):
        height = int(state.stack_height[g, y, x])
        if height <= 0 or int(state.stack_owner[g, y, x]) != player:
            continue
        state.stack_height[g, y, x] = height - 1
        if height <= MAX_RING_STACK_DEPTH:
            state.ring_stack[g, y, x, height - 1] = 0
        state.eliminated_rings[g, player] += 1
        state.rings_caused_eliminated[g, player] += 1
        record = int(state.move_count[g]) - 1
        if 0 <= record < state.max_history_moves:
            state.move_history[g, record, 7] = y
            state.move_history[g, record, 8] = x


def apply_recovery_moves_vectorized(
    state: BatchGameState,
    selected_local_idx: torch.Tensor,
    moves: BatchMoves,
    active_mask: torch.Tensor,
) -> None:
    """Apply recovery slide moves in a fully vectorized manner.

    Optimized 2025-12-13: Eliminated Python loops and .item() calls.
    December 2025: Further optimized with batch numpy pre-extraction.
    """
    device = state.device

    has_selection = (selected_local_idx >= 0) & active_mask & (moves.moves_per_game > 0)

    if not has_selection.any():
        return

    game_indices = torch.where(has_selection)[0]

    global_idx = moves.move_offsets[game_indices] + selected_local_idx[game_indices]
    global_idx = torch.clamp(global_idx, 0, max(0, moves.total_moves - 1))

    from_y = moves.from_y[global_idx].long()
    from_x = moves.from_x[global_idx].long()
    to_y = moves.to_y[global_idx].long()
    to_x = moves.to_x[global_idx].long()

    players = state.current_player[game_indices]

    # Record in history (7 columns: move_type, player, from_y, from_x, to_y, to_x, phase)
    # CANONICAL: Recovery slide is always in MOVEMENT phase (RR-CANON-R110-R115)
    move_idx = state.move_count[game_indices]
    hist_idx = torch.where(move_idx < state.max_history_moves)[0]
    if hist_idx.numel() > 0:
        hist_games = game_indices[hist_idx]
        hist_move_idx = move_idx[hist_idx].long()
        hist_dtype = state.move_history.dtype
        state.move_history[hist_games, hist_move_idx, 0] = MoveType.RECOVERY_SLIDE
        state.move_history[hist_games, hist_move_idx, 1] = players[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 2] = from_y[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 3] = from_x[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 4] = to_y[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 5] = to_x[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 6] = GamePhase.MOVEMENT

    state.move_count[game_indices] += 1

    # Clear source marker
    state.marker_owner[game_indices, from_y, from_x] = 0

    # Check destination for stack-strike vs normal recovery
    dest_height = state.stack_height[game_indices, to_y, to_x]
    dest_owner = state.stack_owner[game_indices, to_y, to_x]
    is_stack_strike = (dest_height > 0) & (dest_owner > 0)

    # Handle stack-strike recovery (RR-CANON-R112(b2))
    if is_stack_strike.any():
        ss_games = game_indices[is_stack_strike]
        ss_to_y = to_y[is_stack_strike]
        ss_to_x = to_x[is_stack_strike]
        ss_players = players[is_stack_strike]
        ss_dest_owner = dest_owner[is_stack_strike]
        ss_dest_height = dest_height[is_stack_strike]
        ss_old_cap = state.cap_height[ss_games, ss_to_y, ss_to_x]

        # Update eliminated rings tracking
        ones = torch.ones(ss_games.shape[0], dtype=state.eliminated_rings.dtype, device=device)
        state.eliminated_rings.index_put_(
            (ss_games, ss_dest_owner.long()),
            ones,
            accumulate=True
        )
        state.rings_caused_eliminated.index_put_(
            (ss_games, ss_players.long()),
            ones,
            accumulate=True
        )

        # Update stack
        new_height = torch.clamp(ss_dest_height - 1, min=0)
        # December 2025 BUG FIX: Change min=1 to min=0 to allow cap to reach 0
        # When cap reaches 0 but stack still has height, ownership needs recalculation
        new_cap = torch.clamp(ss_old_cap - 1, min=0)
        new_cap = torch.minimum(new_cap, new_height)
        new_cap = torch.where(new_height > 0, new_cap, torch.zeros_like(new_cap))

        state.stack_height[ss_games, ss_to_y, ss_to_x] = new_height.to(state.stack_height.dtype)
        is_cleared = new_height == 0
        state.stack_owner[ss_games[is_cleared], ss_to_y[is_cleared], ss_to_x[is_cleared]] = 0
        state.cap_height[ss_games, ss_to_y, ss_to_x] = new_cap.to(state.cap_height.dtype)
        # December 2025: Clear ring_under_cap when stack is cleared
        state.ring_under_cap[ss_games[is_cleared], ss_to_y[is_cleared], ss_to_x[is_cleared]] = 0

        # December 2025: Update ring_stack for stack-strike (pop top ring)
        # Pre-extract to numpy for efficient loop
        ss_games_np = ss_games.cpu().numpy()
        ss_to_y_np = ss_to_y.cpu().numpy()
        ss_to_x_np = ss_to_x.cpu().numpy()
        ss_dest_height_np = ss_dest_height.cpu().numpy()
        is_cleared_np = is_cleared.cpu().numpy()
        for i in range(len(ss_games_np)):
            g = int(ss_games_np[i])
            y_pos = int(ss_to_y_np[i])
            x_pos = int(ss_to_x_np[i])
            old_h = int(ss_dest_height_np[i])
            if 0 < old_h <= MAX_RING_STACK_DEPTH:
                state.ring_stack[g, y_pos, x_pos, old_h - 1] = 0
            if is_cleared_np[i]:
                state.ring_stack[g, y_pos, x_pos, :] = 0

        # December 2025 BUG FIX: When cap becomes 0 but height > 0, the entire
        # cap was eliminated and a buried ring is now on top. Recalculate ownership
        # from ring_stack / ring_under_cap first (accurate in 3p/4p and when buried_at==0).
        needs_ownership_recalc = (new_cap == 0) & (new_height > 0)
        if needs_ownership_recalc.any():
            # Extract fresh detached slices for recalc games only
            recalc_indices_t = torch.where(needs_ownership_recalc)[0]
            recalc_indices = recalc_indices_t.cpu().numpy()
            recalc_games_t = ss_games[recalc_indices_t]
            buried_at_recalc_np = state.buried_at[recalc_games_t].cpu().numpy().copy()
            ring_under_recalc_np = state.ring_under_cap[recalc_games_t].cpu().numpy().copy()
            ring_stack_recalc_np = state.ring_stack[recalc_games_t].cpu().numpy().copy()
            new_height_recalc_np = new_height[recalc_indices_t].cpu().numpy()
            for r_idx, i in enumerate(recalc_indices):
                g = int(ss_games_np[i])
                y_pos = int(ss_to_y_np[i])
                x_pos = int(ss_to_x_np[i])
                new_h = int(new_height_recalc_np[r_idx])

                # Find new owner: prefer authoritative ring_stack top, then ring_under_cap, then buried_at
                top_ring = (
                    int(ring_stack_recalc_np[r_idx, y_pos, x_pos, new_h - 1])
                    if 0 < new_h <= MAX_RING_STACK_DEPTH
                    else 0
                )
                ruc = int(ring_under_recalc_np[r_idx, y_pos, x_pos])
                new_owner = top_ring if top_ring > 0 else ruc
                if new_owner == 0:
                    for p in range(1, state.num_players + 1):
                        if buried_at_recalc_np[r_idx, p, y_pos, x_pos] > 0:
                            new_owner = p
                            break

                if new_owner > 0:
                    state.stack_owner[g, y_pos, x_pos] = new_owner
                    # Use ring_stack for authoritative cap computation (fallback to new_h if unpopulated)
                    new_owner_cap = compute_cap_from_ring_stack(state, g, y_pos, x_pos)
                    if new_owner_cap == 0:
                        new_owner_cap = new_h
                    state.cap_height[g, y_pos, x_pos] = new_owner_cap
                    # Compute new ring_under_cap from ring_stack first, fallback to buried_at
                    new_ring_under = 0
                    if 0 < new_h <= MAX_RING_STACK_DEPTH and new_h > new_owner_cap:
                        under_val = int(
                            ring_stack_recalc_np[r_idx, y_pos, x_pos, new_h - new_owner_cap - 1]
                        )
                        if under_val > 0 and under_val != new_owner:
                            new_ring_under = under_val
                    if new_ring_under == 0:
                        for pp in range(1, state.num_players + 1):
                            if pp != new_owner and buried_at_recalc_np[r_idx, pp, y_pos, x_pos] > 0:
                                new_ring_under = pp
                                break
                    state.ring_under_cap[g, y_pos, x_pos] = new_ring_under
                    # Decrement the exposed buried ring count for new owner
                    if buried_at_recalc_np[r_idx, new_owner, y_pos, x_pos] > 0:
                        state.buried_at[g, new_owner, y_pos, x_pos] -= 1
                        state.buried_rings[g, new_owner] -= 1

    # Handle normal recovery slide
    is_normal = ~is_stack_strike
    if is_normal.any():
        nr_games = game_indices[is_normal]
        nr_to_y = to_y[is_normal]
        nr_to_x = to_x[is_normal]
        nr_players = players[is_normal]
        state.marker_owner[nr_games, nr_to_y, nr_to_x] = nr_players.to(state.marker_owner.dtype)
        _collapse_recovery_lines(state, nr_games, nr_players, nr_to_y, nr_to_x)

    # A stack-strike can bring the player's own ring to the top, so count again
    # before choosing the buried ring that pays for the recovery (RR-CANON-R113).
    refresh_stack_metadata(state, game_indices)

    # Deduct buried ring cost - only if player has buried rings
    current_buried = state.buried_rings[game_indices, players.long()]
    has_buried = current_buried > 0
    uncovered = is_stack_strike & ~has_buried
    if uncovered.any():
        _pay_with_uncovered_ring(
            state, game_indices[uncovered], players[uncovered], to_y[uncovered], to_x[uncovered]
        )
    if has_buried.any():
        hb_games = game_indices[has_buried]
        hb_players = players[has_buried].long()
        neg_ones = torch.full((hb_games.shape[0],), -1, dtype=state.buried_rings.dtype, device=device)
        pos_ones = torch.ones(hb_games.shape[0], dtype=state.eliminated_rings.dtype, device=device)

        state.buried_rings.index_put_((hb_games, hb_players), neg_ones, accumulate=True)
        # Self-elimination for buried ring extraction (RR-CANON-R114/R115)
        state.eliminated_rings.index_put_((hb_games, hb_players), pos_ones, accumulate=True)
        state.rings_caused_eliminated.index_put_((hb_games, hb_players), pos_ones, accumulate=True)

        # December 2025 - Recovery fix: Also decrement the stack that contains the buried ring
        # Extract fresh detached snapshots AFTER stack-strike mutations so CPU and MPS/CUDA
        # see identical post-stack-strike state and cache updates never double-decrement state.
        hb_games_np = hb_games.cpu().numpy()
        hb_players_np = hb_players.cpu().numpy()
        buried_at_np = state.buried_at[hb_games].cpu().numpy().copy()
        stack_owner_np = state.stack_owner[hb_games].cpu().numpy().copy()
        stack_height_np = state.stack_height[hb_games].cpu().numpy().copy()
        cap_height_np = state.cap_height[hb_games].cpu().numpy().copy()
        ring_stack_np = state.ring_stack[hb_games].cpu().numpy().copy()
        for i in range(len(hb_games_np)):
            g = int(hb_games_np[i])
            p = int(hb_players_np[i])
            # Find a position where this player has a buried ring (use detached snapshot)
            buried_mask_np = buried_at_np[i, p] > 0  # (board_size, board_size)
            if buried_mask_np.any():
                # Get first buried position using numpy
                buried_indices = np.where(buried_mask_np)
                if len(buried_indices[0]) > 0:
                    extraction_y = int(buried_indices[0][0])
                    extraction_x = int(buried_indices[1][0])

                    # Record the stack that pays (RR-CANON-R113) in the two target columns,
                    # which a recovery does not use otherwise.
                    record = int(state.move_count[g].item()) - 1
                    if 0 <= record < state.max_history_moves:
                        state.move_history[g, record, 7] = extraction_y
                        state.move_history[g, record, 8] = extraction_x

                    # Decrement stack height at this position (use detached snapshot)
                    old_height = int(stack_height_np[i, extraction_y, extraction_x])
                    if old_height > 0:
                        new_height = old_height - 1
                        state.stack_height[g, extraction_y, extraction_x] = new_height
                        # Update detached numpy cache for subsequent reads
                        stack_height_np[i, extraction_y, extraction_x] = new_height

                        # If stack is now empty, clear owner
                        if new_height == 0:
                            state.stack_owner[g, extraction_y, extraction_x] = 0
                            state.cap_height[g, extraction_y, extraction_x] = 0
                            state.ring_under_cap[g, extraction_y, extraction_x] = 0
                            # December 2025: Clear ring_stack when stack is eliminated
                            state.ring_stack[g, extraction_y, extraction_x, :] = 0
                            # Clear all buried_at for this empty position
                            for pp in range(1, state.num_players + 1):
                                state.buried_at[g, pp, extraction_y, extraction_x] = 0
                                buried_at_np[i, pp, extraction_y, extraction_x] = 0
                        else:
                            # December 2025 BUG FIX: Recalculate cap_height properly.
                            owner = int(stack_owner_np[i, extraction_y, extraction_x])
                            # Player still has buried at THIS position if count > 1 (we're about to decrement)
                            player_still_has_buried_here = buried_at_np[i, p, extraction_y, extraction_x] > 1
                            other_player_buried_remaining = False
                            for pp in range(1, state.num_players + 1):
                                if pp != owner and pp != p and buried_at_np[i, pp, extraction_y, extraction_x] > 0:
                                    other_player_buried_remaining = True
                                    break

                            # Include extracting player's remaining buried rings in the check
                            non_owner_buried_remaining = (
                                other_player_buried_remaining or
                                (p != owner and player_still_has_buried_here)
                            )

                            # Calculate new cap_height FIRST (before decrementing buried_at)
                            if non_owner_buried_remaining:
                                # Still have non-owner buried rings, cap stays same or decreases
                                old_cap = int(cap_height_np[i, extraction_y, extraction_x])
                                new_cap = min(old_cap, new_height)
                            elif owner == p:
                                # Owner extracted from own stack, use conservative approach
                                old_cap = int(cap_height_np[i, extraction_y, extraction_x])
                                new_cap = min(old_cap, new_height)
                            else:
                                # Non-owner extracted and no non-owner buried rings remaining
                                # All remaining rings belong to owner, cap = height
                                new_cap = new_height
                            state.cap_height[g, extraction_y, extraction_x] = new_cap

                            # December 2025: Update ring_under_cap after extraction
                            if not non_owner_buried_remaining:
                                state.ring_under_cap[g, extraction_y, extraction_x] = 0
                            else:
                                # Find the player who has rings under the cap
                                new_ring_under = 0
                                for pp in range(1, state.num_players + 1):
                                    if pp != owner:
                                        # Check if this player still has buried rings after extraction
                                        count = int(buried_at_np[i, pp, extraction_y, extraction_x])
                                        if pp == p:
                                            count -= 1  # Account for the extraction we're about to do
                                        if count > 0:
                                            new_ring_under = pp
                                            break
                                state.ring_under_cap[g, extraction_y, extraction_x] = new_ring_under

                            # December 2025: Update ring_stack - remove extracted ring and shift
                            # Find the bottommost ring of extracting player and remove it
                            max_ring_depth = ring_stack_np.shape[-1]
                            scan_height = min(old_height, max_ring_depth)
                            extraction_idx = -1
                            for ring_i in range(scan_height):
                                if int(ring_stack_np[i, extraction_y, extraction_x, ring_i]) == p:
                                    extraction_idx = ring_i
                                    break
                            if extraction_idx >= 0:
                                shift_end = min(new_height, max_ring_depth - 1)
                                for ring_i in range(extraction_idx, shift_end):
                                    state.ring_stack[g, extraction_y, extraction_x, ring_i] = (
                                        state.ring_stack[g, extraction_y, extraction_x, ring_i + 1]
                                    )
                                if new_height < max_ring_depth:
                                    state.ring_stack[g, extraction_y, extraction_x, new_height] = 0

                            # December 2025: Use ring_stack for authoritative cap computation
                            computed_cap = compute_cap_from_ring_stack(state, g, extraction_y, extraction_x)
                            if computed_cap > 0:
                                state.cap_height[g, extraction_y, extraction_x] = computed_cap

                            # Decrement buried_at count for the extracted position.
                            # Update detached cache separately (no CPU aliasing double-decrement).
                            state.buried_at[g, p, extraction_y, extraction_x] -= 1
                            buried_at_np[i, p, extraction_y, extraction_x] -= 1

    refresh_stack_metadata(state, game_indices)


def reset_capture_chain_batch(
    state: BatchGameState,
    mask: torch.Tensor,
) -> None:
    """Reset capture chain tracking for games where turn is ending.

    This should be called after captures complete when transitioning
    to LINE_PROCESSING or next player's turn.

    December 2025: Added for canonical CAPTURE/CHAIN_CAPTURE phase support.

    Args:
        state: BatchGameState to modify
        mask: (batch_size,) bool tensor of games to reset
    """
    active_mask = mask & state.get_active_mask()
    if not active_mask.any():
        return

    game_indices = torch.where(active_mask)[0]
    state.in_capture_chain[game_indices] = False
    state.capture_chain_depth[game_indices] = 0


def mark_real_action_batch(
    state: BatchGameState,
    mask: torch.Tensor,
) -> None:
    """Mark that a real action occurred for games in the mask.

    Real actions are: placement, movement, capture
    Non-real actions are: recovery, bookkeeping (NO_*_ACTION)

    December 2025: Added for FORCED_ELIMINATION detection (RR-CANON-R160).

    Args:
        state: BatchGameState to modify
        mask: (batch_size,) bool tensor of games with real action
    """
    active_mask = mask & state.get_active_mask()
    if not active_mask.any():
        return

    game_indices = torch.where(active_mask)[0]
    state.turn_had_real_action[game_indices] = True


def reset_turn_tracking_batch(
    state: BatchGameState,
    mask: torch.Tensor,
) -> None:
    """Reset per-turn tracking for games starting a new turn.

    Resets: turn_had_real_action, in_capture_chain, capture_chain_depth

    December 2025: Added for canonical phase tracking.

    Args:
        state: BatchGameState to modify
        mask: (batch_size,) bool tensor of games starting new turn
    """
    active_mask = mask & state.get_active_mask()
    if not active_mask.any():
        return

    game_indices = torch.where(active_mask)[0]
    state.turn_had_real_action[game_indices] = False
    state.in_capture_chain[game_indices] = False
    state.capture_chain_depth[game_indices] = 0


def check_and_apply_forced_elimination_batch(
    state: BatchGameState,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Check for and apply FORCED_ELIMINATION for games in the mask.

    FORCED_ELIMINATION occurs when (RR-CANON-R160):
    - Player had no real action this turn (no placement, movement, or capture)
    - Player still has stacks on the board

    If triggered, this:
    - Selects a target stack (smallest cap height, then first position per RR-CANON-R100)
    - Eliminates the entire cap from the target stack
    - Records a FORCED_ELIMINATION move with target position
    - Updates eliminated_rings and rings_caused_eliminated counters
    - Transitions phase to FORCED_ELIMINATION
    - May lead to player elimination if no rings remain

    December 2025: Added for canonical phase parity.
    December 2025: Fixed to actually apply elimination (was only recording move).

    Args:
        state: BatchGameState to modify
        mask: (batch_size,) bool tensor of games to check (usually after territory processing)

    Returns:
        (batch_size,) bool tensor of games where forced elimination was triggered
    """
    active_mask = mask & state.get_active_mask()
    if not active_mask.any():
        return torch.zeros(state.batch_size, dtype=torch.bool, device=state.device)

    game_indices = torch.where(active_mask)[0]

    # Check conditions: no real action AND player has stacks
    no_real_action = ~state.turn_had_real_action[game_indices]

    # Check if current player has any stacks completely on-device (avoids full
    # stack_owner GPU→CPU round-trip on the common no-trigger path).
    players = state.current_player[game_indices].long()
    has_stacks = (
        state.stack_owner[game_indices] == players.view(-1, 1, 1)
    ).flatten(1).any(dim=1)

    # Forced elimination triggers when: no real action AND has stacks
    triggers = no_real_action & has_stacks

    if not triggers.any():
        return torch.zeros(state.batch_size, dtype=torch.bool, device=state.device)

    # Apply forced elimination for triggered games
    triggered_games = game_indices[triggers]
    triggered_players = players[triggers]

    # For each triggered game, find target stack and apply elimination
    # Per RR-CANON-R100: Select stack with smallest positive cap height, then first position
    n_triggered = len(triggered_games)
    target_positions_y_np = np.full(n_triggered, -1, dtype=np.int32)
    target_positions_x_np = np.full(n_triggered, -1, dtype=np.int32)
    eliminated_counts_np = np.zeros(n_triggered, dtype=np.int32)

    # Batch pre-extract ONLY triggered games to numpy (detached copies for CPU/MPS parity)
    triggered_games_np = triggered_games.cpu().numpy()
    triggered_players_np = triggered_players.cpu().numpy()
    stack_owner_np = state.stack_owner[triggered_games].cpu().numpy().copy()
    cap_height_np = state.cap_height[triggered_games].cpu().numpy().copy()
    stack_height_np = state.stack_height[triggered_games].cpu().numpy().copy()
    ring_under_cap_np = state.ring_under_cap[triggered_games].cpu().numpy().copy()
    ring_stack_np = state.ring_stack[triggered_games].cpu().numpy().copy()
    buried_at_np = state.buried_at[triggered_games].cpu().numpy().copy()

    for i, (g, player) in enumerate(zip(triggered_games_np, triggered_players_np, strict=True)):
        g_int = int(g)
        player_int = int(player)
        # Find all stacks owned by this player using numpy
        player_mask = stack_owner_np[i] == player_int
        if not player_mask.any():
            continue

        # Get positions and cap heights of player's stacks
        ys, xs = np.where(player_mask)
        cap_heights = cap_height_np[i, ys, xs]

        # Select stack with smallest positive cap height (per RR-CANON-R100)
        # If all caps are 0, select first stack
        positive_caps = cap_heights > 0
        if positive_caps.any():
            positive_cap_values = cap_heights[positive_caps]
            min_cap = positive_cap_values.min()
            candidate_mask = (cap_heights == min_cap) & positive_caps
        else:
            candidate_mask = np.ones_like(cap_heights, dtype=bool)

        candidate_indices = np.where(candidate_mask)[0]
        if len(candidate_indices) == 0:
            continue

        target_idx = candidate_indices[0]
        target_y = int(ys[target_idx])
        target_x = int(xs[target_idx])
        current_cap = int(cap_height_np[i, target_y, target_x])
        current_height = int(stack_height_np[i, target_y, target_x])

        # Per TS parity: eliminate entire cap (at least 1 ring, clamped to stack height)
        rings_to_eliminate = min(current_height, max(1, current_cap)) if current_height > 0 else 0

        target_positions_y_np[i] = target_y
        target_positions_x_np[i] = target_x
        eliminated_counts_np[i] = rings_to_eliminate

        new_cap = max(0, current_cap - rings_to_eliminate)
        new_height = max(0, current_height - rings_to_eliminate)

        state.stack_height[g_int, target_y, target_x] = new_height
        state.eliminated_rings[g_int, player_int] += rings_to_eliminate
        state.rings_caused_eliminated[g_int, player_int] += rings_to_eliminate

        # Pop eliminated top rings from ring_stack
        if new_height == 0:
            state.stack_owner[g_int, target_y, target_x] = 0
            state.cap_height[g_int, target_y, target_x] = 0
            state.ring_under_cap[g_int, target_y, target_x] = 0
            state.ring_stack[g_int, target_y, target_x, :] = 0
            for p in range(1, state.num_players + 1):
                b_cnt = int(buried_at_np[i, p, target_y, target_x])
                if b_cnt > 0:
                    state.buried_at[g_int, p, target_y, target_x] = 0
                    state.buried_rings[g_int, p] -= b_cnt
        else:
            if new_height < MAX_RING_STACK_DEPTH:
                state.ring_stack[g_int, target_y, target_x, new_height:] = 0
                ring_stack_np[i, target_y, target_x, new_height:] = 0

            if new_cap == 0:
                # Entire cap eliminated while buried rings remain: transfer ownership
                top_remaining = (
                    int(ring_stack_np[i, target_y, target_x, new_height - 1])
                    if new_height <= MAX_RING_STACK_DEPTH
                    else 0
                )
                ruc = int(ring_under_cap_np[i, target_y, target_x])
                new_owner = top_remaining if top_remaining > 0 else ruc
                if new_owner == 0:
                    for p in range(1, state.num_players + 1):
                        if p != player_int and buried_at_np[i, p, target_y, target_x] > 0:
                            new_owner = p
                            break

                if new_owner > 0:
                    state.stack_owner[g_int, target_y, target_x] = new_owner
                    computed_cap = compute_cap_from_ring_stack(state, g_int, target_y, target_x)
                    exposed_cap = computed_cap if computed_cap > 0 else new_height
                    state.cap_height[g_int, target_y, target_x] = exposed_cap

                    # Compute next ring_under_cap below the newly exposed cap
                    next_ring_under = 0
                    if new_height <= MAX_RING_STACK_DEPTH and new_height > exposed_cap:
                        under_val = int(
                            ring_stack_np[i, target_y, target_x, new_height - exposed_cap - 1]
                        )
                        if under_val > 0 and under_val != new_owner:
                            next_ring_under = under_val
                    if next_ring_under == 0:
                        for p in range(1, state.num_players + 1):
                            if p != new_owner and buried_at_np[i, p, target_y, target_x] > 0:
                                next_ring_under = p
                                break
                    state.ring_under_cap[g_int, target_y, target_x] = next_ring_under

                    # Clear exposed buried rings for new_owner
                    exposed_buried = int(buried_at_np[i, new_owner, target_y, target_x])
                    if exposed_buried > 0:
                        state.buried_at[g_int, new_owner, target_y, target_x] = 0
                        state.buried_rings[g_int, new_owner] -= exposed_buried
                else:
                    state.cap_height[g_int, target_y, target_x] = new_cap
            else:
                state.cap_height[g_int, target_y, target_x] = new_cap

    refresh_stack_metadata(state, triggered_games)

    # Convert numpy results to tensors
    target_positions_y = torch.from_numpy(target_positions_y_np).to(device=state.device)
    target_positions_x = torch.from_numpy(target_positions_x_np).to(device=state.device)

    # Record FORCED_ELIMINATION move with target position
    move_idx = state.move_count[triggered_games]
    history_mask = move_idx < state.max_history_moves
    if history_mask.any():
        hist_games = triggered_games[history_mask]
        hist_move_idx = move_idx[history_mask].long()
        hist_dtype = state.move_history.dtype
        hist_target_y = target_positions_y[history_mask]
        hist_target_x = target_positions_x[history_mask]

        state.move_history[hist_games, hist_move_idx, 0] = MoveType.FORCED_ELIMINATION
        state.move_history[hist_games, hist_move_idx, 1] = triggered_players[history_mask].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 2] = -1  # from_y (not used)
        state.move_history[hist_games, hist_move_idx, 3] = -1  # from_x (not used)
        state.move_history[hist_games, hist_move_idx, 4] = hist_target_y.to(hist_dtype)  # to_y: target stack
        state.move_history[hist_games, hist_move_idx, 5] = hist_target_x.to(hist_dtype)  # to_x: target stack
        state.move_history[hist_games, hist_move_idx, 6] = GamePhase.FORCED_ELIMINATION

    state.move_count[triggered_games] += 1
    state.current_phase[triggered_games] = GamePhase.FORCED_ELIMINATION

    # Build result mask
    result = torch.zeros(state.batch_size, dtype=torch.bool, device=state.device)
    result[triggered_games] = True
    return result


def apply_no_action_moves_batch(
    state: BatchGameState,
    mask: torch.Tensor,
) -> None:
    """Record a phase-specific NO_*_ACTION move for each masked active game.

    This is used to avoid silent phase progression when a player has no
    legal action in an interactive phase (RR-CANON-R075).

    December 2025: Updated to use canonical phase-specific move types:
    - RING_PLACEMENT → NO_PLACEMENT_ACTION
    - MOVEMENT → NO_MOVEMENT_ACTION
    - LINE_PROCESSING → NO_LINE_ACTION
    - TERRITORY_PROCESSING → NO_TERRITORY_ACTION
    - Others → NO_ACTION (fallback)

    Optimized 2025-12-13: Eliminated Python loops and .item() calls.
    """
    active_mask = mask & state.get_active_mask()
    if not active_mask.any():
        return

    game_indices = torch.where(active_mask)[0]
    move_idx = state.move_count[game_indices]
    players = state.current_player[game_indices]
    phases = state.current_phase[game_indices]

    # Map current phase to canonical NO_*_ACTION move type
    # Create tensor of move types based on phase
    move_types = torch.full_like(phases, MoveType.NO_ACTION, dtype=torch.int16)
    move_types[phases == GamePhase.RING_PLACEMENT] = MoveType.NO_PLACEMENT_ACTION
    move_types[phases == GamePhase.MOVEMENT] = MoveType.NO_MOVEMENT_ACTION
    move_types[phases == GamePhase.LINE_PROCESSING] = MoveType.NO_LINE_ACTION
    move_types[phases == GamePhase.TERRITORY_PROCESSING] = MoveType.NO_TERRITORY_ACTION
    # CAPTURE/CHAIN_CAPTURE phases use SKIP_CAPTURE
    move_types[phases == GamePhase.CAPTURE] = MoveType.SKIP_CAPTURE
    move_types[phases == GamePhase.CHAIN_CAPTURE] = MoveType.SKIP_CAPTURE
    # GPU internal recovery phase uses SKIP_RECOVERY (exported as movement).
    move_types[phases == GamePhase.RECOVERY] = MoveType.SKIP_RECOVERY

    # Record in history for games with space (7 columns: move_type, player, from_y, from_x, to_y, to_x, phase)
    history_mask = move_idx < state.max_history_moves
    if history_mask.any():
        hist_games = game_indices[history_mask]
        hist_move_idx = move_idx[history_mask].long()
        hist_dtype = state.move_history.dtype
        state.move_history[hist_games, hist_move_idx, 0] = move_types[history_mask].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 1] = players[history_mask].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 2] = -1
        state.move_history[hist_games, hist_move_idx, 3] = -1
        state.move_history[hist_games, hist_move_idx, 4] = -1
        state.move_history[hist_games, hist_move_idx, 5] = -1
        state.move_history[hist_games, hist_move_idx, 6] = phases[history_mask].to(hist_dtype)

    state.move_count[game_indices] += 1


# =============================================================================
# Batch Apply Functions (main API)
# =============================================================================


def apply_placement_moves_batch_vectorized(
    state: BatchGameState,
    move_indices: torch.Tensor,
    moves: BatchMoves,
) -> None:
    """Vectorized placement move application.

    Args:
        state: BatchGameState to modify
        move_indices: (batch_size,) index into moves for each game's selected move
        moves: BatchMoves containing all candidate moves
    """
    device = state.device
    active_mask = state.get_active_mask()

    # Filter to games with valid moves
    # Bug fix 2025-12-20: Check move_indices >= 0 to handle games that weren't
    # selected for this move type (selection returns -1 for inactive games)
    has_moves = moves.moves_per_game > 0
    valid_local_idx = (move_indices >= 0) & (move_indices < moves.moves_per_game)
    process_mask = active_mask & has_moves & valid_local_idx

    if not process_mask.any():
        return

    # Get game indices to process
    game_indices = torch.where(process_mask)[0]
    n_games = game_indices.shape[0]

    # Compute global move indices
    global_indices = moves.move_offsets[game_indices] + move_indices[game_indices]

    # Gather move data
    y = moves.from_y[global_indices].long()
    x = moves.from_x[global_indices].long()
    move_type = moves.move_type[global_indices]
    players = state.current_player[game_indices]

    # Gather destination state
    dest_owner = state.stack_owner[game_indices, y, x]
    dest_height = state.stack_height[game_indices, y, x]
    dest_cap = state.cap_height[game_indices, y, x]

    # Record move history (for games with history space)
    # 7 columns: move_type, player, from_y, from_x, to_y, to_x, phase
    move_idx = state.move_count[game_indices]
    history_mask = move_idx < state.max_history_moves
    if history_mask.any():
        hist_games = game_indices[history_mask]
        hist_move_idx = move_idx[history_mask].long()
        hist_y = y[history_mask]
        hist_x = x[history_mask]
        hist_players = players[history_mask]
        hist_move_type = move_type[history_mask]

        # Cast to match move_history dtype (int16)
        hist_dtype = state.move_history.dtype
        state.move_history[hist_games, hist_move_idx, 0] = hist_move_type.to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 1] = hist_players.to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 2] = hist_y.to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 3] = hist_x.to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 4] = hist_y.to(hist_dtype)  # to_y same for placement
        state.move_history[hist_games, hist_move_idx, 5] = hist_x.to(hist_dtype)  # to_x same for placement
        state.move_history[hist_games, hist_move_idx, 6] = state.current_phase[hist_games].to(hist_dtype)

    # Compute new values based on destination state
    is_empty = dest_height <= 0
    is_same_owner = dest_owner == players

    # New height: 1 if empty, else dest_height + 1 (clamped to 127)
    new_height = torch.where(is_empty, torch.ones_like(dest_height), torch.clamp(dest_height + 1, max=127))

    # New cap_height: 1 if empty or different owner, else dest_cap + 1 (clamped to 127)
    new_cap = torch.where(
        is_empty | ~is_same_owner,
        torch.ones_like(dest_cap),
        torch.clamp(dest_cap + 1, max=127)
    )

    # ring_under_cap tracking (December 2025 - ownership transfer fix)
    # - If empty: no ring under cap -> 0
    # - If same owner: ring_under_cap unchanged (adding to own cap doesn't change what's under)
    # - If opponent: ring_under_cap = dest_owner (opponent's top ring is now under our new cap)
    dest_ring_under = state.ring_under_cap[game_indices, y, x]
    new_ring_under = torch.where(
        is_empty,
        torch.zeros_like(dest_owner),
        torch.where(
            is_same_owner,
            dest_ring_under,  # Same owner - keep existing ring_under_cap
            dest_owner  # Opponent - their top ring (former cap owner) is now under our ring
        )
    )

    # Update stack state (cast to match dtypes)
    state.stack_owner[game_indices, y, x] = players.to(state.stack_owner.dtype)
    state.stack_height[game_indices, y, x] = new_height.to(state.stack_height.dtype)
    state.cap_height[game_indices, y, x] = new_cap.to(state.cap_height.dtype)
    state.ring_under_cap[game_indices, y, x] = new_ring_under.to(state.ring_under_cap.dtype)

    # December 2025: Update ring_stack - add placed ring at top of stack
    # Ring goes at index (old_height) if stacking, or index 0 if empty
    # Clamp to MAX_RING_STACK_DEPTH - 1 to avoid overflow
    ring_idx = torch.clamp(dest_height.long(), min=0, max=MAX_RING_STACK_DEPTH - 1)
    state.ring_stack[game_indices, y, x, ring_idx] = players.to(state.ring_stack.dtype)

    # Handle buried rings for opponent stacks - vectorized with index_put_
    # All rings in the previous owner's cap become buried when control flips.
    is_opponent = ~is_empty & (dest_owner != 0) & (dest_owner != players)
    if is_opponent.any():
        opp_games = game_indices[is_opponent]
        opp_owners = dest_owner[is_opponent].long()
        opp_y = y[is_opponent]
        opp_x = x[is_opponent]
        opp_caps = dest_cap[is_opponent].to(state.buried_rings.dtype)
        state.buried_rings.index_put_(
            (opp_games, opp_owners),
            opp_caps,
            accumulate=True
        )
        # Track buried ring count at position (December 2025 - recovery fix)
        # This enables recovery to correctly find and decrement stacks
        state.buried_at.index_put_(
            (opp_games, opp_owners, opp_y, opp_x),
            opp_caps.to(state.buried_at.dtype),
            accumulate=True
        )

    # Update rings_in_hand - vectorized with index_put_
    neg_ones = torch.full((n_games,), -1, dtype=state.rings_in_hand.dtype, device=device)
    state.rings_in_hand.index_put_(
        (game_indices, players.long()),
        neg_ones,
        accumulate=True
    )

    # Update must_move_from (cast to match dtype)
    state.must_move_from_y[game_indices] = y.to(state.must_move_from_y.dtype)
    state.must_move_from_x[game_indices] = x.to(state.must_move_from_x.dtype)

    # Advance move counter
    state.move_count[game_indices] += 1

    refresh_stack_metadata(state, game_indices)


def apply_placement_moves_batch(
    state: BatchGameState,
    move_indices: torch.Tensor,
    moves: BatchMoves,
) -> None:
    """Apply selected placement moves to batch state (in-place).

    Args:
        state: BatchGameState to modify
        move_indices: (batch_size,) index into moves for each game's selected move
        moves: BatchMoves containing all candidate moves

    Note:
        December 2025: Legacy Python-loop implementation removed.
        Uses vectorized implementation for optimal GPU performance.
    """
    apply_placement_moves_batch_vectorized(state, move_indices, moves)


def apply_movement_moves_batch_vectorized(
    state: BatchGameState,
    move_indices: torch.Tensor,
    moves: BatchMoves,
) -> None:
    """Vectorized movement move application.

    Args:
        state: BatchGameState to modify
        move_indices: (batch_size,) index into moves for each game's selected move
        moves: BatchMoves containing all candidate moves
    """
    device = state.device
    board_size = state.board_size
    active_mask = state.get_active_mask()

    # Filter to games with valid moves
    # Bug fix 2025-12-20: Check move_indices >= 0 to handle games that weren't
    # selected for this move type (selection returns -1 for inactive games)
    has_moves = moves.moves_per_game > 0
    valid_local_idx = (move_indices >= 0) & (move_indices < moves.moves_per_game)
    process_mask = active_mask & has_moves & valid_local_idx

    if not process_mask.any():
        return

    # Get game indices to process
    game_indices = torch.where(process_mask)[0]
    n_games = game_indices.shape[0]

    # Compute global move indices
    global_indices = moves.move_offsets[game_indices] + move_indices[game_indices]

    # Gather move data
    from_y = moves.from_y[global_indices].long()
    from_x = moves.from_x[global_indices].long()
    to_y = moves.to_y[global_indices].long()
    to_x = moves.to_x[global_indices].long()
    move_type = moves.move_type[global_indices]
    players = state.current_player[game_indices]

    # Record move history (7 columns: move_type, player, from_y, from_x, to_y, to_x, phase)
    # Compute integer indices ONCE instead of repeated boolean-mask gathers (each
    # tensor[bool_mask] triggers a separate nonzero() sync on MPS).
    move_idx = state.move_count[game_indices]
    hist_idx = torch.where(move_idx < state.max_history_moves)[0]
    if hist_idx.numel() > 0:
        hist_games = game_indices[hist_idx]
        hist_move_idx = move_idx[hist_idx].long()
        hist_dtype = state.move_history.dtype
        state.move_history[hist_games, hist_move_idx, 0] = move_type[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 1] = players[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 2] = from_y[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 3] = from_x[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 4] = to_y[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 5] = to_x[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 6] = GamePhase.MOVEMENT

    # Get moving stack info
    moving_height = state.stack_height[game_indices, from_y, from_x]
    moving_cap_height = state.cap_height[game_indices, from_y, from_x]
    moving_ring_under_cap = state.ring_under_cap[game_indices, from_y, from_x]

    # Compute direction and distance for each move
    dy = torch.sign(to_y - from_y)
    dx = torch.sign(to_x - from_x)
    dist = torch.maximum(torch.abs(to_y - from_y), torch.abs(to_x - from_x))

    # Feb 2026: Use board_size upper bound to avoid GPU→CPU sync from .item()
    # The valid_path mask handles per-game distances correctly.
    # Process markers along path (flip opposing markers)
    # Create path positions for all games: (n_games, board_size-1) with masking
    if n_games > 0:
        steps = torch.arange(1, board_size, device=device).view(1, -1)  # (1, board_size-1)
        path_y = from_y.unsqueeze(1) + dy.unsqueeze(1) * steps  # (n_games, board_size-1)
        path_x = from_x.unsqueeze(1) + dx.unsqueeze(1) * steps

        # Mask for valid path positions (step < dist, so we don't include destination)
        valid_path = steps < dist.unsqueeze(1)

        # Clamp for safe indexing
        path_y_safe = torch.clamp(path_y, 0, board_size - 1).long()
        path_x_safe = torch.clamp(path_x, 0, board_size - 1).long()

        # Get marker owners along path
        game_indices_exp = game_indices.unsqueeze(1).expand(-1, board_size - 1)
        path_marker_owners = state.marker_owner[game_indices_exp, path_y_safe, path_x_safe]

        # Find opponent markers to flip (not 0 and not player)
        players_exp = players.unsqueeze(1).expand(-1, board_size - 1)
        is_opponent_marker = (path_marker_owners != 0) & (path_marker_owners != players_exp) & valid_path

        # Flip opponent markers (single nonzero() instead of 4 boolean-mask syncs)
        opp_r, opp_c = is_opponent_marker.nonzero(as_tuple=True)
        if opp_r.numel() > 0:
            flip_games = game_indices_exp[opp_r, opp_c]
            flip_y = path_y_safe[opp_r, opp_c]
            flip_x = path_x_safe[opp_r, opp_c]
            flip_players = players_exp[opp_r, opp_c]
            state.marker_owner[flip_games, flip_y, flip_x] = flip_players.to(state.marker_owner.dtype)

        # Find own markers to collapse to territory (per RR-CANON-R090)
        is_own_marker = (path_marker_owners == players_exp) & valid_path
        own_r, own_c = is_own_marker.nonzero(as_tuple=True)
        if own_r.numel() > 0:
            collapse_games = game_indices_exp[own_r, own_c]
            collapse_y = path_y_safe[own_r, own_c]
            collapse_x = path_x_safe[own_r, own_c]
            collapse_players = players_exp[own_r, own_c]
            # Remove marker and convert to territory
            state.marker_owner[collapse_games, collapse_y, collapse_x] = 0
            state.is_collapsed[collapse_games, collapse_y, collapse_x] = True
            state.territory_owner[collapse_games, collapse_y, collapse_x] = collapse_players.to(
                state.territory_owner.dtype
            )
            # Update territory count per player completely on-device (zero GPU→CPU sync)
            ones_t = torch.ones(
                collapse_games.shape[0], dtype=state.territory_count.dtype, device=device
            )
            state.territory_count.index_put_(
                (collapse_games, collapse_players.long()), ones_t, accumulate=True
            )

    # Handle landing on ANY marker (per RR-CANON-R091/R092) completely branchless
    # (zero .any()/nonzero() MPS syncs: writing 0 where already 0 and accumulating 0 are no-ops).
    dest_marker = state.marker_owner[game_indices, to_y, to_x]
    landing_ring_cost = (dest_marker != 0).to(torch.int32)
    state.marker_owner[game_indices, to_y, to_x] = 0
    players_long = players.long()
    state.eliminated_rings.index_put_(
        (game_indices, players_long),
        landing_ring_cost.to(state.eliminated_rings.dtype),
        accumulate=True,
    )
    state.rings_caused_eliminated.index_put_(
        (game_indices, players_long),
        landing_ring_cost.to(state.rings_caused_eliminated.dtype),
        accumulate=True,
    )

    # Place departure marker at origin (per RR-CANON-R090)
    state.marker_owner[game_indices, from_y, from_x] = players.to(state.marker_owner.dtype)

    # Transfer ring_stack from origin to destination completely on-device (zero GPU→CPU syncs):
    # keep rings at depth < max(0, moving_height - landing_ring_cost) and zero remaining slots.
    src_rings = state.ring_stack[game_indices, from_y, from_x]
    depth_idx = torch.arange(src_rings.shape[1], device=device).view(1, -1)
    keep_height = torch.clamp(moving_height.long() - landing_ring_cost.long(), min=0)
    state.ring_stack[game_indices, to_y, to_x] = torch.where(
        depth_idx < keep_height.unsqueeze(1),
        src_rings,
        torch.zeros_like(src_rings),
    )

    # Clear origin stack
    state.stack_owner[game_indices, from_y, from_x] = 0
    state.stack_height[game_indices, from_y, from_x] = 0
    state.cap_height[game_indices, from_y, from_x] = 0
    state.ring_under_cap[game_indices, from_y, from_x] = 0
    # Clear origin ring_stack
    state.ring_stack[game_indices, from_y, from_x, :] = 0

    # Move buried_at tracking from origin to destination (December 2025 - recovery fix)
    # Buried rings move with the stack, so we need to update the position tracking
    # Add buried_at counts from origin to destination, then clear origin
    for p in range(1, state.num_players + 1):
        state.buried_at[game_indices, p, to_y, to_x] += state.buried_at[game_indices, p, from_y, from_x]
        state.buried_at[game_indices, p, from_y, from_x] = 0

    # Set destination
    # BUG FIX December 2025: Allow height to go to 0 (stack elimination) when landing on marker
    # Previously used min=1 which incorrectly prevented stack elimination.
    # Now we allow height 0, which means the stack is eliminated.
    new_height = torch.clamp(moving_height - landing_ring_cost, min=0)
    new_cap_height = torch.clamp(moving_cap_height - landing_ring_cost, min=0)

    # Handle stack elimination & survival branchlessly (avoids 7+ boolean-mask MPS syncs)
    is_eliminated = new_height == 0
    final_owners = torch.where(is_eliminated, torch.zeros_like(players), players)
    final_caps = torch.where(is_eliminated, torch.zeros_like(new_cap_height), new_cap_height)
    final_ring_under_cap = torch.where(
        is_eliminated, torch.zeros_like(moving_ring_under_cap), moving_ring_under_cap
    )

    needs_ownership_transfer = (new_cap_height == 0) & (new_height > 0)
    transfer_idx = torch.where(needs_ownership_transfer)[0]
    if transfer_idx.numel() > 0:
        transfer_games = game_indices[transfer_idx]
        transfer_y = to_y[transfer_idx]
        transfer_x = to_x[transfer_idx]
        transfer_ring_under_cap = moving_ring_under_cap[transfer_idx]

        transfer_games_np = transfer_games.cpu().numpy()
        transfer_y_np = transfer_y.cpu().numpy()
        transfer_x_np = transfer_x.cpu().numpy()
        transfer_ring_under_cap_np = transfer_ring_under_cap.cpu().numpy()
        new_height_np = new_height[transfer_idx].cpu().numpy()
        transfer_idx_np = transfer_idx.cpu().numpy()
        buried_at_np = state.buried_at[transfer_games].cpu().numpy().copy()

        for idx in range(len(transfer_games_np)):
            g = int(transfer_games_np[idx])
            y_pos = int(transfer_y_np[idx])
            x_pos = int(transfer_x_np[idx])
            new_owner = int(transfer_ring_under_cap_np[idx])

            if new_owner > 0:
                slot = int(transfer_idx_np[idx])
                final_owners[slot] = new_owner

                state.stack_owner[g, y_pos, x_pos] = new_owner
                state.stack_height[g, y_pos, x_pos] = int(new_height_np[idx])

                new_cap = compute_cap_from_ring_stack(state, g, y_pos, x_pos)
                final_caps[slot] = new_cap

                buried_count = int(buried_at_np[idx, new_owner, y_pos, x_pos])
                state.buried_at[g, new_owner, y_pos, x_pos] = 0
                buried_at_np[idx, new_owner, y_pos, x_pos] = 0
                if buried_count > 0:
                    state.buried_rings[g, new_owner] -= buried_count

                next_ring_under = 0
                for p in range(1, state.num_players + 1):
                    if buried_at_np[idx, p, y_pos, x_pos] > 0:
                        next_ring_under = p
                        break
                final_ring_under_cap[slot] = next_ring_under

    state.stack_owner[game_indices, to_y, to_x] = final_owners.to(state.stack_owner.dtype)
    state.stack_height[game_indices, to_y, to_x] = new_height.to(state.stack_height.dtype)
    state.cap_height[game_indices, to_y, to_x] = final_caps.to(state.cap_height.dtype)
    state.ring_under_cap[game_indices, to_y, to_x] = final_ring_under_cap.to(state.ring_under_cap.dtype)

    # For eliminated stacks, clear buried_at and decrement buried_rings (ring_stack is already 0)
    elim_idx = torch.where(is_eliminated)[0]
    if elim_idx.numel() > 0:
        elim_games = game_indices[elim_idx]
        elim_to_y = to_y[elim_idx]
        elim_to_x = to_x[elim_idx]
        for p in range(1, state.num_players + 1):
            buried_counts = state.buried_at[elim_games, p, elim_to_y, elim_to_x]
            state.buried_rings[elim_games, p] -= buried_counts.to(state.buried_rings.dtype)
            state.buried_at[elim_games, p, elim_to_y, elim_to_x] = 0

    # Clear must_move_from constraint after movement (RR-CANON-R090)
    # The player has fulfilled their movement obligation.
    # BUG FIX 2025-12-20: This was missing in the vectorized path, causing post-movement
    # capture checks to fail because they still looked at the old position.
    state.must_move_from_y[game_indices] = -1
    state.must_move_from_x[game_indices] = -1

    # Advance move counter only (NOT current_player - that's handled by END_TURN phase)
    # BUG FIX 2025-12-15: Removing player rotation here - it was causing players to
    # advance mid-turn, then advance again in END_TURN, resulting in players getting
    # multiple consecutive turns before opponents.
    state.move_count[game_indices] += 1

    refresh_stack_metadata(state, game_indices)


def apply_movement_moves_batch(
    state: BatchGameState,
    move_indices: torch.Tensor,
    moves: BatchMoves,
) -> None:
    """Apply selected movement moves to batch state (in-place).

    Per RR-CANON-R090-R092:
    - Stack moves from origin to destination
    - Origin becomes empty
    - Destination gets merged stack (if own stack) or new stack
    - Markers along path: flip on pass, collapse cost on landing

    Args:
        state: BatchGameState to modify
        move_indices: (batch_size,) index into moves for each game's selected move
        moves: BatchMoves containing all candidate moves

    Note:
        December 2025: Legacy Python-loop implementation removed.
        Uses vectorized implementation for optimal GPU performance.
    """
    apply_movement_moves_batch_vectorized(state, move_indices, moves)


def apply_capture_moves_batch_vectorized(
    state: BatchGameState,
    move_indices: torch.Tensor,
    moves: BatchMoves,
) -> None:
    """Vectorized capture move application with canonical phase tracking.

    December 2025: Updated for canonical CAPTURE/CHAIN_CAPTURE phases:
    - First capture uses OVERTAKING_CAPTURE and CAPTURE phase
    - Chain captures use CONTINUE_CAPTURE_SEGMENT and CHAIN_CAPTURE phase

    Args:
        state: BatchGameState to modify
        move_indices: (batch_size,) index into moves for each game's selected move
        moves: BatchMoves containing all candidate moves
    """
    device = state.device
    board_size = state.board_size
    active_mask = state.get_active_mask()

    # Filter to games with valid moves
    # Bug fix 2025-12-20: Check move_indices >= 0 to handle games that weren't
    # selected for this move type (selection returns -1 for inactive games)
    has_moves = moves.moves_per_game > 0
    valid_local_idx = (move_indices >= 0) & (move_indices < moves.moves_per_game)
    process_mask = active_mask & has_moves & valid_local_idx

    if not process_mask.any():
        return

    # Get game indices to process
    game_indices = torch.where(process_mask)[0]
    n_games = game_indices.shape[0]

    # Compute global move indices
    global_indices = moves.move_offsets[game_indices] + move_indices[game_indices]

    # Gather move data
    from_y = moves.from_y[global_indices].long()
    from_x = moves.from_x[global_indices].long()
    to_y = moves.to_y[global_indices].long()
    to_x = moves.to_x[global_indices].long()
    players = state.current_player[game_indices]

    # Determine canonical move type based on capture chain state
    # First capture → OVERTAKING_CAPTURE, chain captures → CONTINUE_CAPTURE_SEGMENT
    is_chain_capture = state.in_capture_chain[game_indices]
    canonical_move_type = torch.where(
        is_chain_capture,
        torch.full((n_games,), MoveType.CONTINUE_CAPTURE_SEGMENT, dtype=torch.int16, device=device),
        torch.full((n_games,), MoveType.OVERTAKING_CAPTURE, dtype=torch.int16, device=device),
    )

    # Determine canonical phase based on capture chain state and current game phase
    # Per RR-CANON phase machine:
    # - Direct capture during MOVEMENT phase → record with MOVEMENT phase
    # - First capture after entering CAPTURE phase (via MOVE_STACK) → CAPTURE phase
    # - Chain captures → CHAIN_CAPTURE phase
    #
    # The key distinction is: captures ARE valid during MOVEMENT phase, and when
    # taken directly (without prior MOVE_STACK), they should be recorded with
    # MOVEMENT phase. CAPTURE phase is only entered after a non-capture MOVE_STACK
    # lands where captures are available.
    is_first_capture_during_movement = ~is_chain_capture & (
        state.current_phase[game_indices] == GamePhase.MOVEMENT
    )
    canonical_phase = torch.where(
        is_chain_capture,
        torch.full((n_games,), GamePhase.CHAIN_CAPTURE, dtype=torch.int8, device=device),
        torch.where(
            is_first_capture_during_movement,
            torch.full((n_games,), GamePhase.MOVEMENT, dtype=torch.int8, device=device),
            torch.full((n_games,), GamePhase.CAPTURE, dtype=torch.int8, device=device),
        ),
    )

    # Record move history
    # 9 columns: move_type, player, from_y, from_x, to_y, to_x, phase, capture_target_y, capture_target_x
    # Note: capture_target columns added December 2025 for canonical export parity
    move_idx = state.move_count[game_indices]
    history_mask = move_idx < state.max_history_moves
    # Compute ray coordinates and target positions ONCE (reused for history,
    # target lookup, and intermediate marker flipping).
    # NOTE: `to` is the LANDING position, not the target. We must scan the ray to find the target.
    dy = torch.sign(to_y - from_y)
    dx = torch.sign(to_x - from_x)
    dist = torch.maximum(torch.abs(to_y - from_y), torch.abs(to_x - from_x))
    if n_games > 0:
        steps = torch.arange(1, board_size, device=device).view(1, -1)
        ray_y = from_y.unsqueeze(1) + dy.unsqueeze(1) * steps
        ray_x = from_x.unsqueeze(1) + dx.unsqueeze(1) * steps
        ray_y_safe = torch.clamp(ray_y, 0, board_size - 1).long()
        ray_x_safe = torch.clamp(ray_x, 0, board_size - 1).long()
        game_indices_exp = game_indices.unsqueeze(1).expand(-1, board_size - 1)
        ray_owners = state.stack_owner[game_indices_exp, ray_y_safe, ray_x_safe]
        within_landing = steps < dist.unsqueeze(1)
        ray_has_stack = (ray_owners != 0) & within_landing
        has_valid_target = ray_has_stack.any(dim=1)
        target_step_idx = ray_has_stack.to(torch.int32).argmax(dim=1)
        computed_target_y = from_y + dy * (target_step_idx + 1)
        computed_target_x = from_x + dx * (target_step_idx + 1)
        target_y_hist = torch.where(has_valid_target, computed_target_y, torch.full_like(from_y, -1))
        target_x_hist = torch.where(has_valid_target, computed_target_x, torch.full_like(from_x, -1))
        target_y = torch.where(has_valid_target, computed_target_y, to_y)
        target_x = torch.where(has_valid_target, computed_target_x, to_x)
    else:
        target_y_hist = to_y
        target_x_hist = to_x
        target_y = to_y
        target_x = to_x
    hist_idx = torch.where(history_mask)[0]
    if hist_idx.numel() > 0:
        hist_games = game_indices[hist_idx]
        hist_move_idx = move_idx[hist_idx].long()
        hist_dtype = state.move_history.dtype
        state.move_history[hist_games, hist_move_idx, 0] = canonical_move_type[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 1] = players[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 2] = from_y[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 3] = from_x[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 4] = to_y[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 5] = to_x[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 6] = canonical_phase[hist_idx].to(hist_dtype)
        # December 2025: Record capture target for canonical export
        state.move_history[hist_games, hist_move_idx, 7] = target_y_hist[hist_idx].to(hist_dtype)
        state.move_history[hist_games, hist_move_idx, 8] = target_x_hist[hist_idx].to(hist_dtype)

    # Update capture chain tracking
    state.in_capture_chain[game_indices] = True
    state.capture_chain_depth[game_indices] += 1
    # After any capture, subsequent captures are chain captures (per CPU phase machine).
    # We transition to CHAIN_CAPTURE regardless of whether the first capture was
    # during MOVEMENT or CAPTURE phase. The chain capture loop in _step_movement_phase
    # will check for more captures and either continue the chain or advance phase.
    state.current_phase[game_indices] = GamePhase.CHAIN_CAPTURE

    # Get attacker stack info (snapshot src_rings BEFORE any mutations to origin/target/landing)
    attacker_height = state.stack_height[game_indices, from_y, from_x]
    attacker_cap_height = state.cap_height[game_indices, from_y, from_x]
    attacker_ring_under = state.ring_under_cap[game_indices, from_y, from_x]
    src_rings = state.ring_stack[game_indices, from_y, from_x].clone()

    # Get defender info from TARGET position (not landing)
    defender_owner = state.stack_owner[game_indices, target_y, target_x]
    defender_height = state.stack_height[game_indices, target_y, target_x]
    defender_cap_height = state.cap_height[game_indices, target_y, target_x]
    defender_ring_under = state.ring_under_cap[game_indices, target_y, target_x]

    # Process markers along path excluding target cell (RR-CANON-R102 delegates to R092):
    # - Flip opponent markers to player
    # - Collapse own markers to player's territory
    if n_games > 0:
        path_marker_owners = state.marker_owner[game_indices_exp, ray_y_safe, ray_x_safe]
        players_exp = players.unsqueeze(1).expand(-1, board_size - 1)
        is_not_target = ~has_valid_target.unsqueeze(1) | (steps != (target_step_idx + 1).unsqueeze(1))
        valid_path_step = within_landing & is_not_target

        is_opponent_marker = (path_marker_owners != 0) & (path_marker_owners != players_exp) & valid_path_step
        opp_r, opp_c = is_opponent_marker.nonzero(as_tuple=True)
        if opp_r.numel() > 0:
            flip_games = game_indices_exp[opp_r, opp_c]
            flip_y = ray_y_safe[opp_r, opp_c]
            flip_x = ray_x_safe[opp_r, opp_c]
            flip_players = players_exp[opp_r, opp_c]
            state.marker_owner[flip_games, flip_y, flip_x] = flip_players.to(state.marker_owner.dtype)

        is_own_marker = (path_marker_owners == players_exp) & valid_path_step
        own_r, own_c = is_own_marker.nonzero(as_tuple=True)
        if own_r.numel() > 0:
            collapse_games = game_indices_exp[own_r, own_c]
            collapse_y = ray_y_safe[own_r, own_c]
            collapse_x = ray_x_safe[own_r, own_c]
            collapse_players = players_exp[own_r, own_c]
            was_uncollapsed = ~state.is_collapsed[collapse_games, collapse_y, collapse_x]
            state.marker_owner[collapse_games, collapse_y, collapse_x] = 0
            state.is_collapsed[collapse_games, collapse_y, collapse_x] = True
            state.territory_owner[collapse_games, collapse_y, collapse_x] = collapse_players.to(
                state.territory_owner.dtype
            )
            state.territory_count.index_put_(
                (collapse_games, collapse_players.long()),
                was_uncollapsed.to(state.territory_count.dtype),
                accumulate=True,
            )

    # Note: Captured rings are BURIED, not ELIMINATED. They go under the attacker's stack
    # and can be liberated if the attacker's stack is later captured.
    # We track buried_rings below, not eliminated_rings here.

    # === Update TARGET stack (reduce height by 1, capturing the top ring) ===
    new_target_height = torch.clamp(defender_height - 1, min=0)
    state.stack_height[game_indices, target_y, target_x] = new_target_height.to(state.stack_height.dtype)

    # Pop target's top ring in ring_stack completely on-device (zero GPU→CPU sync)
    target_ring_depth = torch.arange(MAX_RING_STACK_DEPTH, device=device).view(1, -1)
    target_rings = state.ring_stack[game_indices, target_y, target_x]
    state.ring_stack[game_indices, target_y, target_x] = torch.where(
        target_ring_depth < new_target_height.long().unsqueeze(1),
        target_rings,
        torch.zeros_like(target_rings),
    )

    # Check if target's cap was fully captured (capturing the LAST cap ring)
    target_cap_fully_captured = defender_cap_height == 1
    target_is_empty = new_target_height == 0

    # Determine new owner: prefer defender_ring_under (accurate in 3p/4p), fallback 2p opponent
    opponent = torch.where(
        defender_owner == 1,
        torch.full_like(defender_owner, 2),
        torch.ones_like(defender_owner)
    )
    transferred_target_owner = torch.where(
        defender_ring_under > 0,
        defender_ring_under,
        opponent,
    )
    new_target_owner = torch.where(
        target_is_empty,
        torch.zeros_like(defender_owner),  # Empty stack has no owner
        torch.where(
            target_cap_fully_captured,
            transferred_target_owner,  # Cap captured, ownership transfers
            defender_owner  # Cap not fully captured, defender keeps ownership
        )
    )
    state.stack_owner[game_indices, target_y, target_x] = new_target_owner.to(state.stack_owner.dtype)

    # Update target cap height
    # BUG FIX 2025-12-22: When cap fully captured, the new cap is NOT all remaining rings.
    # The new cap is only the count of consecutive rings from the new owner. If there are
    # buried rings from other players, those don't count towards the cap.
    #
    # The new cap equals: buried_count of the new owner (now exposed) + 0 or 1 depending
    # on whether ring_under_cap matched the new owner. But since ring_under_cap IS the
    # new owner when target_cap_fully_captured, we use: 1 + any additional buried rings.
    #
    # More precisely: new_cap = 1 (the ring_under_cap itself) + buried_at[new_owner] - 1
    # (since one of the buried rings is the ring_under_cap that got exposed)
    # = buried_at[new_owner] if > 0, else 1
    #
    # This is computed in the target_cap_fully_captured loop below. For now, set to 1.
    new_target_cap = torch.where(
        target_cap_fully_captured,
        torch.ones_like(new_target_height),  # Placeholder, updated below
        torch.clamp(defender_cap_height - 1, min=0)  # RR-CANON-R022: cap_height CAN be 0
    )
    new_target_cap = torch.minimum(new_target_cap, new_target_height)
    new_target_cap = torch.where(target_is_empty, torch.zeros_like(new_target_cap), new_target_cap)
    state.cap_height[game_indices, target_y, target_x] = new_target_cap.to(state.cap_height.dtype)

    # Update ring_under_cap for target position (December 2025 - ownership transfer fix)
    # - If target empty: ring_under_cap = 0
    # - If cap fully captured: ring_under_cap must be computed from buried_at (see below)
    # - Otherwise: ring_under_cap unchanged
    #
    # BUG FIX 2025-12-22: When target_cap_fully_captured, the OLD ring_under_cap becomes
    # the new owner. The NEW ring_under_cap should be whoever has buried rings below the
    # new owner's exposed ring. This is computed in the target_cap_fully_captured block below.
    # For now, set to 0 as a placeholder that will be updated.
    new_target_ring_under = torch.where(
        target_is_empty,
        torch.zeros_like(defender_ring_under),
        torch.where(
            target_cap_fully_captured,
            torch.zeros_like(defender_ring_under),  # Placeholder, computed below
            defender_ring_under  # Unchanged when cap not fully captured
        )
    )
    state.ring_under_cap[game_indices, target_y, target_x] = new_target_ring_under.to(state.ring_under_cap.dtype)

    # Clear target marker
    state.marker_owner[game_indices, target_y, target_x] = 0

    # Track captured ring as buried for target owner (only on enemy capture, not self-capture)
    is_enemy_target = (defender_owner != 0) & (defender_owner != players)
    tnz_idx = torch.where(is_enemy_target)[0]
    if tnz_idx.numel() > 0:
        tnz_game_indices = game_indices[tnz_idx]
        tnz_defender_owners = defender_owner[tnz_idx].long()
        state.buried_rings.index_put_(
            (tnz_game_indices, tnz_defender_owners),
            torch.ones(tnz_idx.shape[0], dtype=state.buried_rings.dtype, device=device),
            accumulate=True
        )
        should_bury_idx = torch.where(is_enemy_target & (attacker_ring_under > 0))[0]
        if should_bury_idx.numel() > 0:
            tnz_games = game_indices[should_bury_idx]
            tnz_owners = defender_owner[should_bury_idx].long()
            tnz_to_y = to_y[should_bury_idx]
            tnz_to_x = to_x[should_bury_idx]
            state.buried_at[tnz_games, tnz_owners, tnz_to_y, tnz_to_x] += 1

    # If target stack is eliminated, clear any buried_at at target position and decrement buried_rings
    empty_idx = torch.where(target_is_empty)[0]
    if empty_idx.numel() > 0:
        empty_games = game_indices[empty_idx]
        empty_target_y = target_y[empty_idx]
        empty_target_x = target_x[empty_idx]
        for p in range(1, state.num_players + 1):
            buried_counts = state.buried_at[empty_games, p, empty_target_y, empty_target_x]
            state.buried_rings[empty_games, p] -= buried_counts.to(state.buried_rings.dtype)
            state.buried_at[empty_games, p, empty_target_y, empty_target_x] = 0

    # BUG FIX 2025-12-20: When ownership transfers due to cap capture, any previously
    # buried rings of the new owner are now exposed (they become the cap). Clear
    # buried_at and decrement buried_rings for these cases.
    # Only run when the target stack survives (~target_is_empty); destroyed height-1
    # targets have new_target_owner == 0 and need no GPU→CPU sync.
    target_cap_transfer = target_cap_fully_captured & ~target_is_empty
    if target_cap_transfer.any():
        cap_games = game_indices[target_cap_transfer]
        cap_target_y = target_y[target_cap_transfer]
        cap_target_x = target_x[target_cap_transfer]
        cap_new_owners = new_target_owner[target_cap_transfer]
        cap_games_np = cap_games.cpu().numpy()
        cap_target_y_np = cap_target_y.cpu().numpy()
        cap_target_x_np = cap_target_x.cpu().numpy()
        cap_new_owners_np = cap_new_owners.cpu().numpy()
        # Detached copy of cap_games only prevents CPU zero-copy double-decrement!
        buried_at_np = state.buried_at[cap_games].cpu().numpy().copy()

        for i in range(len(cap_games_np)):
            g = int(cap_games_np[i])
            y = int(cap_target_y_np[i])
            x = int(cap_target_x_np[i])
            new_owner = int(cap_new_owners_np[i])
            if new_owner > 0:  # Skip if no owner
                # Check if the new owner had buried rings here (now exposed)
                buried_count = int(buried_at_np[i, new_owner, y, x])
                if buried_count > 0:
                    state.buried_at[g, new_owner, y, x] -= 1
                    state.buried_rings[g, new_owner] -= 1
                    buried_at_np[i, new_owner, y, x] -= 1  # Update detached cache

                # BUG FIX 2025-12-22: Compute new cap_height.
                remaining_buried = int(buried_at_np[i, new_owner, y, x])
                new_cap = 1 + remaining_buried
                state.cap_height[g, y, x] = new_cap

                # BUG FIX 2025-12-22: Also decrement the additional buried rings if any,
                # since they're now all exposed as the cap.
                if remaining_buried > 0:
                    state.buried_at[g, new_owner, y, x] = 0
                    state.buried_rings[g, new_owner] -= remaining_buried
                    buried_at_np[i, new_owner, y, x] = 0  # Update detached cache

                # BUG FIX 2025-12-22: Compute new ring_under_cap by finding which player
                # (other than new_owner) has buried rings at this position
                new_ring_under = 0
                for p in range(1, state.num_players + 1):
                    if p != new_owner and buried_at_np[i, p, y, x] > 0:
                        new_ring_under = p
                        break
                state.ring_under_cap[g, y, x] = new_ring_under

    # === Clear ORIGIN ===
    state.stack_owner[game_indices, from_y, from_x] = 0
    state.stack_height[game_indices, from_y, from_x] = 0
    state.cap_height[game_indices, from_y, from_x] = 0
    state.ring_under_cap[game_indices, from_y, from_x] = 0
    state.ring_stack[game_indices, from_y, from_x, :] = 0

    # Move buried_at tracking from attacker origin to landing (December 2025 - recovery fix)
    # Any buried rings in the attacker's stack move with it
    for p in range(1, state.num_players + 1):
        # Add origin counts to landing counts (from the captured ring added above)
        state.buried_at[game_indices, p, to_y, to_x] += state.buried_at[game_indices, p, from_y, from_x]
        state.buried_at[game_indices, p, from_y, from_x] = 0

    # Leave departure marker at origin (RR-CANON-R092)
    state.marker_owner[game_indices, from_y, from_x] = players.to(state.marker_owner.dtype)

    # === Move attacker to LANDING position ===
    # Check for marker at landing (RR-CANON-R102: landing marker costs 1 ring)
    landing_marker = state.marker_owner[game_indices, to_y, to_x]
    landing_ring_cost = (landing_marker != 0).to(torch.int32)

    # Clear landing marker if present
    state.marker_owner[game_indices, to_y, to_x] = torch.where(
        landing_marker != 0,
        torch.zeros_like(landing_marker),
        landing_marker
    )

    # Track eliminated ring from landing marker cost completely branchlessly
    players_long = players.long()
    state.eliminated_rings.index_put_(
        (game_indices, players_long),
        landing_ring_cost.to(state.eliminated_rings.dtype),
        accumulate=True,
    )
    state.rings_caused_eliminated.index_put_(
        (game_indices, players_long),
        landing_ring_cost.to(state.rings_caused_eliminated.dtype),
        accumulate=True,
    )

    # Attacker gains captured ring (+1) minus landing marker cost
    new_height = torch.clamp(attacker_height + 1 - landing_ring_cost, min=0)

    # Update landing ring_stack completely on-device: captured ring at index 0,
    # surviving attacker rings shifted up by 1, slots >= new_height zeroed.
    depth_idx = torch.arange(MAX_RING_STACK_DEPTH, device=device).view(1, -1)
    shifted_idx = torch.clamp(depth_idx - 1, min=0).expand(n_games, -1)
    shifted_src = torch.gather(src_rings, 1, shifted_idx)
    bottom_ring = defender_owner.unsqueeze(1).to(src_rings.dtype)
    landing_rings = torch.where(depth_idx == 0, bottom_ring, shifted_src)
    landing_rings = torch.where(
        depth_idx < new_height.long().unsqueeze(1),
        landing_rings,
        torch.zeros_like(landing_rings),
    )
    state.ring_stack[game_indices, to_y, to_x] = landing_rings

    # Check if cap is fully eliminated by landing cost
    cap_fully_eliminated = landing_ring_cost >= attacker_cap_height

    # Check if attacker has buried rings (opponent's rings under their cap)
    attacker_has_buried = attacker_cap_height < attacker_height

    # SELF-CAPTURE without buried rings:
    is_self_capture_no_buried = (defender_owner == players) & ~attacker_has_buried

    # When cap is eliminated by landing cost AND attacker has buried rings,
    # ownership transfers to ring_under_cap (works for 2p, 3p, and 4p when ruc > 0).
    cap_elim_with_buried = cap_fully_eliminated & attacker_has_buried
    if state.num_players != 2:
        cap_elim_with_buried = cap_elim_with_buried & (attacker_ring_under > 0)

    # Calculate new cap height
    buried_count = attacker_height - attacker_cap_height
    new_cap_height = torch.where(
        cap_elim_with_buried,
        buried_count,  # Buried opponent rings become the new cap
        torch.where(
            cap_fully_eliminated,
            new_height,  # All remaining rings are target's color
            torch.where(
                is_self_capture_no_buried,
                new_height,  # Self-capture: cap = new_height (no clamp needed)
                torch.clamp(attacker_cap_height - landing_ring_cost, min=0)  # RR-CANON-R022
            )
        )
    )
    new_cap_height = torch.minimum(new_cap_height, new_height)

    # Determine new owner
    opponent = torch.where(
        players == 1,
        torch.full_like(players, 2),
        torch.ones_like(players)
    )
    buried_owner = torch.where(
        attacker_ring_under > 0,
        attacker_ring_under,
        opponent
    )
    new_owner = torch.where(
        cap_elim_with_buried,
        buried_owner,  # Ring under cap becomes new owner
        torch.where(
            cap_fully_eliminated,
            defender_owner,  # Target's original owner
            players  # Capturing player
        )
    )

    # Compute ring_under_cap for landing position
    attacker_no_ruc = attacker_ring_under == 0
    is_enemy_capture = defender_owner != players
    captured_becomes_ruc = attacker_no_ruc & is_enemy_capture & ~cap_fully_eliminated & ~is_self_capture_no_buried

    cap_elim_buried_ruc = torch.where(
        defender_owner != buried_owner,
        defender_owner,
        torch.zeros_like(attacker_ring_under),
    )
    new_ring_under = torch.where(
        cap_elim_with_buried,
        cap_elim_buried_ruc,
        torch.where(
            cap_fully_eliminated | is_self_capture_no_buried,
            torch.zeros_like(attacker_ring_under),
            torch.where(
                captured_becomes_ruc,
                defender_owner,  # Captured ring becomes ring_under_cap
                attacker_ring_under  # Preserved from attacker (captured ring goes below existing ruc)
            )
        )
    )

    # Handle complete stack elimination (RR-CANON-R022) completely branchlessly
    is_eliminated = new_height == 0
    zero_owner = torch.zeros_like(new_owner)
    zero_cap = torch.zeros_like(new_cap_height)
    zero_ruc = torch.zeros_like(new_ring_under)
    state.stack_owner[game_indices, to_y, to_x] = torch.where(
        is_eliminated, zero_owner, new_owner
    ).to(state.stack_owner.dtype)
    state.stack_height[game_indices, to_y, to_x] = new_height.to(state.stack_height.dtype)
    state.cap_height[game_indices, to_y, to_x] = torch.where(
        is_eliminated, zero_cap, new_cap_height
    ).to(state.cap_height.dtype)
    state.ring_under_cap[game_indices, to_y, to_x] = torch.where(
        is_eliminated, zero_ruc, new_ring_under
    ).to(state.ring_under_cap.dtype)

    # When cap is eliminated with buried rings, those rings are now exposed (the cap).
    # Clear buried_at and decrement buried_rings for the ACTUAL new_owner (works in 2p/3p/4p).
    if cap_elim_with_buried.any():
        elim_games = game_indices[cap_elim_with_buried]
        elim_to_y = to_y[cap_elim_with_buried]
        elim_to_x = to_x[cap_elim_with_buried]
        elim_new_owner = new_owner[cap_elim_with_buried]
        elim_games_np = elim_games.cpu().numpy()
        elim_to_y_np = elim_to_y.cpu().numpy()
        elim_to_x_np = elim_to_x.cpu().numpy()
        elim_new_owner_np = elim_new_owner.cpu().numpy()
        buried_at_np = state.buried_at[elim_games].cpu().numpy().copy()

        for i in range(len(elim_games_np)):
            g = int(elim_games_np[i])
            y = int(elim_to_y_np[i])
            x = int(elim_to_x_np[i])
            exposed_owner = int(elim_new_owner_np[i])
            if exposed_owner > 0:
                buried_count_val = int(buried_at_np[i, exposed_owner, y, x])
                if buried_count_val > 0:
                    state.buried_at[g, exposed_owner, y, x] = 0
                    state.buried_rings[g, exposed_owner] -= buried_count_val

    # Note: No marker at landing - there's a stack there. marker_owner should remain 0.
    # (Already cleared on line 1134-1138 if there was a landing marker)

    # Clear must_move_from constraint after capture (RR-CANON-R090)
    # The player has fulfilled their movement obligation by capturing.
    state.must_move_from_y[game_indices] = -1
    state.must_move_from_x[game_indices] = -1

    # Advance move counter only (NOT current_player - that's handled by END_TURN phase)
    # BUG FIX 2025-12-15: Removing player rotation here - it was causing players to
    # advance mid-turn, then advance again in END_TURN, resulting in players getting
    # multiple consecutive turns before opponents.
    state.move_count[game_indices] += 1

    refresh_stack_metadata(state, game_indices)


def apply_capture_moves_batch(
    state: BatchGameState,
    move_indices: torch.Tensor,
    moves: BatchMoves,
) -> None:
    """Apply selected capture moves to batch state (in-place).

    Per RR-CANON-R100-R103:
    - Attacker moves onto defender stack
    - Defender's top ring is eliminated
    - Stacks merge (attacker on top)
    - Control transfers to attacker

    Args:
        state: BatchGameState to modify
        move_indices: (batch_size,) index into moves for each game's selected move
        moves: BatchMoves containing all candidate moves

    Note:
        December 2025: Legacy Python-loop implementation removed.
        Uses vectorized implementation for optimal GPU performance.
    """
    apply_capture_moves_batch_vectorized(state, move_indices, moves)


__all__ = [
    'apply_capture_moves_batch',
    'apply_capture_moves_batch_vectorized',
    # Vectorized apply functions (for move selection)
    'apply_capture_moves_vectorized',
    'apply_movement_moves_batch',
    'apply_movement_moves_batch_vectorized',
    'apply_movement_moves_vectorized',
    'apply_no_action_moves_batch',
    'apply_placement_moves_batch',
    # Batch apply functions (main API)
    'apply_placement_moves_batch_vectorized',
    'apply_recovery_moves_vectorized',
    # Canonical phase tracking (December 2025)
    'check_and_apply_forced_elimination_batch',
    'mark_real_action_batch',
    'reset_capture_chain_batch',
    'reset_turn_tracking_batch',
]
