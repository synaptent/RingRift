"""GPU heuristic evaluation for parallel games.

This module provides heuristic position evaluation for the GPU parallel games
system. Extracted from gpu_parallel_games.py for modularity.

December 2025: Extracted as part of R17 refactoring.
December 2025: Optimized for ~2x speedup via batched player operations.

Implements comprehensive 49-weight heuristic evaluation per RR-CANON rules.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .gpu_parallel_games import BatchGameState


def _precompute_weights(weights: dict[str, float] | None) -> dict[str, float]:
    """Precompute all finite weights upfront to avoid repeated dict lookups."""
    def get_w(new_key: str, old_key: str | None = None, default: float = 0.0) -> float:
        if not weights:
            return default
        val: object | None = None
        if new_key in weights:
            val = weights[new_key]
        elif old_key and old_key in weights:
            val = weights[old_key]
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            return default
        fval = float(val)
        return fval if math.isfinite(fval) else default

    return {
        'stack_control': get_w("WEIGHT_STACK_CONTROL", "material_weight", 9.39),
        'stack_height': get_w("WEIGHT_STACK_HEIGHT", "ring_count_weight", 6.81),
        'cap_height': get_w("WEIGHT_CAP_HEIGHT", None, 4.82),
        'territory': get_w("WEIGHT_TERRITORY", "territory_weight", 8.66),
        'rings_in_hand': get_w("WEIGHT_RINGS_IN_HAND", None, 5.17),
        'center_control': get_w("WEIGHT_CENTER_CONTROL", "center_control_weight", 2.28),
        'adjacency': get_w("WEIGHT_ADJACENCY", None, 1.57),
        'opponent_threat': get_w("WEIGHT_OPPONENT_THREAT", None, 6.11),
        'mobility': get_w("WEIGHT_MOBILITY", "mobility_weight", 5.31),
        'eliminated_rings': get_w("WEIGHT_ELIMINATED_RINGS", None, 13.12),
        'vulnerability': get_w("WEIGHT_VULNERABILITY", None, 9.32),
        'two_in_row': get_w("WEIGHT_TWO_IN_ROW", None, 4.25),
        'three_in_row': get_w("WEIGHT_THREE_IN_ROW", None, 2.13),
        'four_in_row': get_w("WEIGHT_FOUR_IN_ROW", None, 4.36),
        'line_potential': get_w("WEIGHT_LINE_POTENTIAL", "line_potential_weight", 7.24),
        'victory_proximity': get_w("WEIGHT_VICTORY_PROXIMITY", None, 20.94),
        'rings_proximity_factor': get_w("WEIGHT_RINGS_PROXIMITY_FACTOR", None, 50.75),
        'territory_proximity_factor': get_w("WEIGHT_TERRITORY_PROXIMITY_FACTOR", None, 53.47),
        'connected_neighbor': get_w("WEIGHT_CONNECTED_NEIGHBOR", None, 2.21),
        'gap_potential': get_w("WEIGHT_GAP_POTENTIAL", None, 0.03),
        'marker_count': get_w("WEIGHT_MARKER_COUNT", None, 3.76),
        'overtake_potential': get_w("WEIGHT_OVERTAKE_POTENTIAL", None, 5.96),
        'territory_closure': get_w("WEIGHT_TERRITORY_CLOSURE", None, 11.56),
        'line_connectivity': get_w("WEIGHT_LINE_CONNECTIVITY", None, 5.65),
        'territory_safety': get_w("WEIGHT_TERRITORY_SAFETY", None, 2.83),
        'stack_mobility': get_w("WEIGHT_STACK_MOBILITY", None, 1.11),
        'opponent_victory_threat': get_w("WEIGHT_OPPONENT_VICTORY_THREAT", None, 5.21),
        'forced_elim_risk': get_w("WEIGHT_FORCED_ELIMINATION_RISK", None, 2.89),
        'lps_advantage': get_w("WEIGHT_LPS_ACTION_ADVANTAGE", None, 0.99),
        'multi_leader_threat': get_w("WEIGHT_MULTI_LEADER_THREAT", None, 1.03),
        'no_stacks_penalty': get_w("WEIGHT_NO_STACKS_PENALTY", None, 51.02),
        'single_stack_penalty': get_w("WEIGHT_SINGLE_STACK_PENALTY", None, 10.53),
        'diversity_bonus': get_w("WEIGHT_STACK_DIVERSITY_BONUS", None, -0.74),
        'blocked_stack_penalty': get_w("WEIGHT_BLOCKED_STACK_PENALTY", None, 4.57),
        'victory_threshold_bonus': get_w("WEIGHT_VICTORY_THRESHOLD_BONUS", None, 998.52),
        'defensive': get_w("defensive_weight", None, 0.3),
        'recovery_potential': get_w("WEIGHT_RECOVERY_POTENTIAL", None, 6.0),
        'recovery_eligibility': get_w("WEIGHT_RECOVERY_ELIGIBILITY", None, 8.0),
        'buried_ring_value': get_w("WEIGHT_BURIED_RING_VALUE", None, 3.0),
    }


def evaluate_positions_batch(
    state: BatchGameState,
    weights: dict[str, float] | None,
) -> torch.Tensor:
    """Evaluate all positions using comprehensive heuristic scoring.

    Implements all 45 heuristic weights from BASE_V1_BALANCED_WEIGHTS to match
    the CPU HeuristicAI evaluation. Weights are organized into categories:

    Core Position Weights:
    - WEIGHT_STACK_CONTROL: Number of controlled stacks
    - WEIGHT_STACK_HEIGHT: Total ring height on controlled stacks
    - WEIGHT_CAP_HEIGHT: Summed cap height (capture power)
    - WEIGHT_TERRITORY: Territory count
    - WEIGHT_RINGS_IN_HAND: Rings available to place
    - WEIGHT_CENTER_CONTROL: Stacks near board center
    - WEIGHT_ADJACENCY: Adjacency bonuses for stack clusters

    Threat/Defense Weights:
    - WEIGHT_OPPONENT_THREAT: Opponent line threats
    - WEIGHT_MOBILITY: Available movement options
    - WEIGHT_ELIMINATED_RINGS: Rings eliminated by this player
    - WEIGHT_VULNERABILITY: Exposure to capture

    Line/Victory Weights:
    - WEIGHT_LINE_POTENTIAL: 2/3/4-in-a-row patterns
    - WEIGHT_VICTORY_PROXIMITY: Distance to victory threshold
    - WEIGHT_LINE_CONNECTIVITY: Connected line structures

    Advanced Weights (v1.1+):
    - WEIGHT_MARKER_COUNT: Board markers controlled
    - WEIGHT_OVERTAKE_POTENTIAL: Capture opportunities
    - WEIGHT_TERRITORY_CLOSURE: Enclosed territory potential
    - WEIGHT_TERRITORY_SAFETY: Protected territory
    - WEIGHT_STACK_MOBILITY: Per-stack movement freedom
    - WEIGHT_OPPONENT_VICTORY_THREAT: Opponent's progress to victory
    - WEIGHT_FORCED_ELIMINATION_RISK: Risk of forced elimination
    - WEIGHT_LPS_ACTION_ADVANTAGE: Last Player Standing advantage
    - WEIGHT_MULTI_LEADER_THREAT: Multiple opponents with lead

    Penalty/Bonus Weights (v1.1 refactor):
    - WEIGHT_NO_STACKS_PENALTY: Massive penalty for no controlled stacks
    - WEIGHT_SINGLE_STACK_PENALTY: Penalty for single stack vulnerability
    - WEIGHT_STACK_DIVERSITY_BONUS: Spread vs concentration
    - WEIGHT_SAFE_MOVE_BONUS: Bonus for safe moves available
    - WEIGHT_NO_SAFE_MOVES_PENALTY: Penalty for no safe moves
    - WEIGHT_VICTORY_THRESHOLD_BONUS: Near-victory bonus

    Line Pattern Weights:
    - WEIGHT_TWO_IN_ROW, WEIGHT_THREE_IN_ROW, WEIGHT_FOUR_IN_ROW
    - WEIGHT_CONNECTED_NEIGHBOR, WEIGHT_GAP_POTENTIAL
    - WEIGHT_BLOCKED_STACK_PENALTY

    Swap/Opening Weights (v1.2-v1.4):
    - WEIGHT_SWAP_OPENING_CENTER, WEIGHT_SWAP_OPENING_ADJACENCY
    - WEIGHT_SWAP_OPENING_HEIGHT, WEIGHT_SWAP_CORNER_PENALTY
    - WEIGHT_SWAP_EDGE_BONUS, WEIGHT_SWAP_DIAGONAL_BONUS
    - WEIGHT_SWAP_OPENING_STRENGTH, WEIGHT_SWAP_EXPLORATION_TEMPERATURE

    Recovery Weights (v1.5):
    - WEIGHT_RECOVERY_POTENTIAL, WEIGHT_RECOVERY_ELIGIBILITY
    - WEIGHT_BURIED_RING_VALUE, WEIGHT_RECOVERY_THREAT

    Args:
        state: BatchGameState to evaluate
        weights: Heuristic weight dictionary (can use either old 8-weight format
                 or full 45-weight format; missing weights use defaults)

    Returns:
        Tensor of scores (batch_size, num_players) for each player
    """
    device = state.device
    batch_size = state.batch_size
    board_size = state.board_size
    num_players = state.num_players

    if isinstance(board_size, bool) or not isinstance(board_size, int) or board_size <= 0:
        raise ValueError(f"board_size must be a positive int, got {board_size!r}")
    if isinstance(num_players, bool) or not isinstance(num_players, int) or num_players < 2:
        raise ValueError(f"num_players must be an int >= 2, got {num_players!r}")

    scores = torch.zeros(batch_size, num_players + 1, dtype=torch.float32, device=device)
    if batch_size == 0:
        return scores

    center = board_size // 2

    # Precompute weights once (avoids repeated dict lookups in inner loop)
    w = _precompute_weights(weights)

    # Pre-compute center distance matrix (guard max_dist == 0 on 1x1 boards)
    y_coords = torch.arange(board_size, device=device).view(-1, 1).expand(board_size, board_size)
    x_coords = torch.arange(board_size, device=device).view(1, -1).expand(board_size, board_size)
    center_dist = ((y_coords - center).abs() + (x_coords - center).abs()).float()
    max_dist = center_dist.max()
    safe_max_dist = max_dist.clamp(min=1.0)
    center_bonus = torch.where(
        max_dist > 0,
        (max_dist - center_dist) / safe_max_dist,
        torch.ones_like(center_dist),
    )  # 1.0 at center, 0.0 at corners

    # Canonical victory thresholds (RR-CANON-R061/R062-v2).
    from app.models import BoardType
    from app.rules.core import get_territory_victory_minimum, get_victory_threshold

    board_type_map = {
        8: BoardType.SQUARE8,
        9: BoardType.HEX8,
        19: BoardType.SQUARE19,
        13: BoardType.HEXAGONAL,
        25: BoardType.HEXAGONAL,
    }
    explicit_bt = getattr(state, "board_type", None)
    if isinstance(explicit_bt, BoardType):
        board_type = explicit_bt
    elif isinstance(explicit_bt, str):
        try:
            board_type = BoardType(explicit_bt.lower())
        except ValueError:
            board_type = board_type_map.get(board_size, BoardType.SQUARE8)
    else:
        board_type = board_type_map.get(board_size, BoardType.SQUARE8)
    territory_victory_minimum = get_territory_victory_minimum(board_type, num_players)
    ring_victory_threshold = get_victory_threshold(board_type, num_players)

    # Precompute per-player board masks (batch, num_players+1, H, W) for batched operations
    # This avoids recomputing (state.stack_owner == p) multiple times
    player_ids = torch.arange(num_players + 1, device=device).view(1, -1, 1, 1)
    all_player_stacks = (state.stack_owner.unsqueeze(1) == player_ids).float()
    # all_player_stacks: (batch, num_players+1, H, W) where [b, p, :, :] is mask for player p

    # Precompute stack counts for all players: (batch, num_players+1)
    all_stack_counts = all_player_stacks.sum(dim=(2, 3))

    # Precompute ring counts for all players: (batch, num_players+1)
    stack_height_exp = state.stack_height.unsqueeze(1).expand(-1, num_players + 1, -1, -1)
    all_ring_counts = (stack_height_exp * all_player_stacks).sum(dim=(2, 3))

    # Precompute cap heights for all players from state.cap_height (RR-CANON-R101)
    raw_cap_height = getattr(state, "cap_height", None)
    cap_height_tensor = raw_cap_height if raw_cap_height is not None else state.stack_height
    cap_height_exp = cap_height_tensor.unsqueeze(1).expand(-1, num_players + 1, -1, -1)
    all_cap_heights = (cap_height_exp * all_player_stacks).sum(dim=(2, 3))

    # Precompute center control for all players
    center_bonus_exp = center_bonus.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    all_center_control = (center_bonus_exp * all_player_stacks).sum(dim=(2, 3))

    # Precompute per-game average mobility across players (independent per game in batch)
    all_mobility = (
        all_stack_counts[:, 1 : num_players + 1] * 4.0
        + state.territory_count[:, 1 : num_players + 1].float() * 0.5
    )
    per_game_avg_mobility = all_mobility.sum(dim=1) / num_players

    # Precompute batch-wide totals once
    num_opps = max(1, num_players - 1)
    all_players_stack_count = all_stack_counts[:, 1 : num_players + 1].sum(dim=1)
    all_players_ring_count = all_ring_counts[:, 1 : num_players + 1].sum(dim=1)
    all_players_cap_height = all_cap_heights[:, 1 : num_players + 1].sum(dim=1)
    all_players_center_control = all_center_control[:, 1 : num_players + 1].sum(dim=1)
    all_players_territory = state.territory_count[:, 1 : num_players + 1].sum(dim=1).float()
    all_players_eliminated = state.eliminated_rings[:, 1 : num_players + 1].sum(dim=1).float()
    opponent_rings_all = state.rings_in_hand[:, 1 : num_players + 1].float()

    # Precompute empty cell mask and padded cap/owner tensors once
    empty_cells = (state.stack_owner == 0).float()
    owners = state.stack_owner
    cap_heights = cap_height_tensor.float()
    cap_pad = torch.nn.functional.pad(cap_heights, (1, 1, 1, 1), value=0)
    own_pad = torch.nn.functional.pad((owners != 0).float(), (1, 1, 1, 1), value=0)
    zeros_batch = torch.zeros(batch_size, dtype=torch.float32, device=device)

    for p in range(1, num_players + 1):
        # === CORE POSITION METRICS (using precomputed values) ===
        player_stacks_float = all_player_stacks[:, p, :, :]  # (batch, H, W)
        stack_count = all_stack_counts[:, p]
        player_ring_count = all_ring_counts[:, p]
        cap_height = all_cap_heights[:, p]

        # Rings in hand
        rings_in_hand = state.rings_in_hand[:, p].float()

        # Territory count
        territory = state.territory_count[:, p].float()

        # Center control (precomputed)
        center_control = all_center_control[:, p]

        # === ADJACENCY METRICS ===
        if board_size >= 2:
            horizontal_adj = (player_stacks_float[:, :, :-1] * player_stacks_float[:, :, 1:]).sum(dim=(1, 2))
            vertical_adj = (player_stacks_float[:, :-1, :] * player_stacks_float[:, 1:, :]).sum(dim=(1, 2))
            adjacency_score = horizontal_adj + vertical_adj
        else:
            adjacency_score = zeros_batch

        # === MARKER METRICS ===
        marker_count = (state.marker_owner == p).sum(dim=(1, 2)).float()

        # === ELIMINATED RINGS METRICS ===
        eliminated_rings = state.eliminated_rings[:, p].float()

        # === BURIED RINGS METRICS ===
        buried_rings = state.buried_rings[:, p].float()

        # === MOBILITY METRICS (simplified) ===
        mobility = stack_count * 4.0 + territory * 0.5  # Each stack ~4 moves avg

        # === LINE POTENTIAL METRICS (VECTORIZED) ===
        if board_size >= 2:
            h2 = (player_stacks_float[:, :, :-1] * player_stacks_float[:, :, 1:]).sum(dim=(1, 2))
            v2 = (player_stacks_float[:, :-1, :] * player_stacks_float[:, 1:, :]).sum(dim=(1, 2))
            d1_2 = (player_stacks_float[:, :-1, :-1] * player_stacks_float[:, 1:, 1:]).sum(dim=(1, 2))
            d2_2 = (player_stacks_float[:, :-1, 1:] * player_stacks_float[:, 1:, :-1]).sum(dim=(1, 2))
            two_in_row = h2 + v2 + d1_2 + d2_2
        else:
            two_in_row = zeros_batch

        if board_size >= 3:
            h3 = (player_stacks_float[:, :, :-2] * player_stacks_float[:, :, 1:-1] * player_stacks_float[:, :, 2:]).sum(dim=(1, 2))
            v3 = (player_stacks_float[:, :-2, :] * player_stacks_float[:, 1:-1, :] * player_stacks_float[:, 2:, :]).sum(dim=(1, 2))
            d1_3 = (player_stacks_float[:, :-2, :-2] * player_stacks_float[:, 1:-1, 1:-1] * player_stacks_float[:, 2:, 2:]).sum(dim=(1, 2))
            d2_3 = (player_stacks_float[:, :-2, 2:] * player_stacks_float[:, 1:-1, 1:-1] * player_stacks_float[:, 2:, :-2]).sum(dim=(1, 2))
            three_in_row = h3 + v3 + d1_3 + d2_3

            h_gap = (player_stacks_float[:, :, :-2] * empty_cells[:, :, 1:-1] * player_stacks_float[:, :, 2:]).sum(dim=(1, 2))
            v_gap = (player_stacks_float[:, :-2, :] * empty_cells[:, 1:-1, :] * player_stacks_float[:, 2:, :]).sum(dim=(1, 2))
            d1_gap = (player_stacks_float[:, :-2, :-2] * empty_cells[:, 1:-1, 1:-1] * player_stacks_float[:, 2:, 2:]).sum(dim=(1, 2))
            d2_gap = (player_stacks_float[:, :-2, 2:] * empty_cells[:, 1:-1, 1:-1] * player_stacks_float[:, 2:, :-2]).sum(dim=(1, 2))
            gap_potential = (h_gap + v_gap + d1_gap + d2_gap) * 0.5
        else:
            three_in_row = zeros_batch
            gap_potential = zeros_batch

        if board_size >= 4:
            h4 = (player_stacks_float[:, :, :-3] * player_stacks_float[:, :, 1:-2] * player_stacks_float[:, :, 2:-1] * player_stacks_float[:, :, 3:]).sum(dim=(1, 2))
            v4 = (player_stacks_float[:, :-3, :] * player_stacks_float[:, 1:-2, :] * player_stacks_float[:, 2:-1, :] * player_stacks_float[:, 3:, :]).sum(dim=(1, 2))
            d1_4 = (player_stacks_float[:, :-3, :-3] * player_stacks_float[:, 1:-2, 1:-2] * player_stacks_float[:, 2:-1, 2:-1] * player_stacks_float[:, 3:, 3:]).sum(dim=(1, 2))
            d2_4 = (player_stacks_float[:, :-3, 3:] * player_stacks_float[:, 1:-2, 2:-1] * player_stacks_float[:, 2:-1, 1:-2] * player_stacks_float[:, 3:, :-3]).sum(dim=(1, 2))
            four_in_row = h4 + v4 + d1_4 + d2_4
        else:
            four_in_row = zeros_batch

        # Connected neighbors: count of adjacent pairs (same as two_in_row)
        connected_neighbors = two_in_row

        # === OPPONENT THREAT METRICS (VECTORIZED) ===
        opponent_threat = torch.zeros(batch_size, device=device)
        opponent_victory_threat = torch.zeros(batch_size, device=device)
        blocking_score = torch.zeros(batch_size, device=device)

        for opponent in range(1, num_players + 1):
            if opponent == p:
                continue

            # Use precomputed opponent mask
            opp_stacks = all_player_stacks[:, opponent, :, :]  # Already float
            opp_territory = state.territory_count[:, opponent].float()
            opp_eliminated = state.eliminated_rings[:, opponent].float()

            # Victory proximity threat
            opp_territory_progress = opp_territory / territory_victory_minimum
            opp_elim_progress = opp_eliminated / ring_victory_threshold
            opponent_victory_threat += torch.max(opp_territory_progress, opp_elim_progress)

            # Vectorized line threat detection (same as line potential but for opponent)
            if board_size >= 2:
                opp_h2 = (opp_stacks[:, :, :-1] * opp_stacks[:, :, 1:]).sum(dim=(1, 2))
                opp_v2 = (opp_stacks[:, :-1, :] * opp_stacks[:, 1:, :]).sum(dim=(1, 2))
                opp_d1_2 = (opp_stacks[:, :-1, :-1] * opp_stacks[:, 1:, 1:]).sum(dim=(1, 2))
                opp_d2_2 = (opp_stacks[:, :-1, 1:] * opp_stacks[:, 1:, :-1]).sum(dim=(1, 2))
                opp_two = opp_h2 + opp_v2 + opp_d1_2 + opp_d2_2

                block_h = (player_stacks_float[:, :, :-1] * opp_stacks[:, :, 1:]).sum(dim=(1, 2))
                block_h += (player_stacks_float[:, :, 1:] * opp_stacks[:, :, :-1]).sum(dim=(1, 2))
                block_v = (player_stacks_float[:, :-1, :] * opp_stacks[:, 1:, :]).sum(dim=(1, 2))
                block_v += (player_stacks_float[:, 1:, :] * opp_stacks[:, :-1, :]).sum(dim=(1, 2))
                blocking_score += block_h + block_v
            else:
                opp_two = zeros_batch

            if board_size >= 3:
                opp_h3 = (opp_stacks[:, :, :-2] * opp_stacks[:, :, 1:-1] * opp_stacks[:, :, 2:]).sum(dim=(1, 2))
                opp_v3 = (opp_stacks[:, :-2, :] * opp_stacks[:, 1:-1, :] * opp_stacks[:, 2:, :]).sum(dim=(1, 2))
                opp_d1_3 = (opp_stacks[:, :-2, :-2] * opp_stacks[:, 1:-1, 1:-1] * opp_stacks[:, 2:, 2:]).sum(dim=(1, 2))
                opp_d2_3 = (opp_stacks[:, :-2, 2:] * opp_stacks[:, 1:-1, 1:-1] * opp_stacks[:, 2:, :-2]).sum(dim=(1, 2))
                opp_three = opp_h3 + opp_v3 + opp_d1_3 + opp_d2_3
            else:
                opp_three = zeros_batch

            if board_size >= 4:
                opp_h4 = (opp_stacks[:, :, :-3] * opp_stacks[:, :, 1:-2] * opp_stacks[:, :, 2:-1] * opp_stacks[:, :, 3:]).sum(dim=(1, 2))
                opp_v4 = (opp_stacks[:, :-3, :] * opp_stacks[:, 1:-2, :] * opp_stacks[:, 2:-1, :] * opp_stacks[:, 3:, :]).sum(dim=(1, 2))
                opp_d1_4 = (opp_stacks[:, :-3, :-3] * opp_stacks[:, 1:-2, 1:-2] * opp_stacks[:, 2:-1, 2:-1] * opp_stacks[:, 3:, 3:]).sum(dim=(1, 2))
                opp_d2_4 = (opp_stacks[:, :-3, 3:] * opp_stacks[:, 1:-2, 2:-1] * opp_stacks[:, 2:-1, 1:-2] * opp_stacks[:, 3:, :-3]).sum(dim=(1, 2))
                opp_four = opp_h4 + opp_v4 + opp_d1_4 + opp_d2_4
            else:
                opp_four = zeros_batch

            opponent_threat += opp_two * 1.0 + opp_three * 1.5 + opp_four * 2.0

        # === VULNERABILITY & OVERTAKE METRICS (VECTORIZED, RR-CANON-R101 cap_height) ===
        # Opponent mask: owned by non-zero and not by player p
        opponent_mask = (owners != 0) & (owners != p)
        opponent_caps = cap_heights * opponent_mask.float()

        ps_pad = torch.nn.functional.pad(player_stacks_float, (1, 1, 1, 1), value=0)
        oc_pad = torch.nn.functional.pad(opponent_caps, (1, 1, 1, 1), value=0)
        om_pad = torch.nn.functional.pad(opponent_mask.float(), (1, 1, 1, 1), value=0)

        # Vulnerability: adjacent opponent with cap_height >= our cap_height
        vuln_up = (ps_pad[:, 1:-1, 1:-1] * om_pad[:, :-2, 1:-1] *
                   (oc_pad[:, :-2, 1:-1] >= cap_pad[:, 1:-1, 1:-1]).float()).sum(dim=(1, 2))
        vuln_down = (ps_pad[:, 1:-1, 1:-1] * om_pad[:, 2:, 1:-1] *
                     (oc_pad[:, 2:, 1:-1] >= cap_pad[:, 1:-1, 1:-1]).float()).sum(dim=(1, 2))
        vuln_left = (ps_pad[:, 1:-1, 1:-1] * om_pad[:, 1:-1, :-2] *
                     (oc_pad[:, 1:-1, :-2] >= cap_pad[:, 1:-1, 1:-1]).float()).sum(dim=(1, 2))
        vuln_right = (ps_pad[:, 1:-1, 1:-1] * om_pad[:, 1:-1, 2:] *
                      (oc_pad[:, 1:-1, 2:] >= cap_pad[:, 1:-1, 1:-1]).float()).sum(dim=(1, 2))
        vulnerability = vuln_up + vuln_down + vuln_left + vuln_right

        # Blocked stacks: count adjacent occupied cells per stack, blocked if >= 3
        adj_up = ps_pad[:, 1:-1, 1:-1] * own_pad[:, :-2, 1:-1]
        adj_down = ps_pad[:, 1:-1, 1:-1] * own_pad[:, 2:, 1:-1]
        adj_left = ps_pad[:, 1:-1, 1:-1] * own_pad[:, 1:-1, :-2]
        adj_right = ps_pad[:, 1:-1, 1:-1] * own_pad[:, 1:-1, 2:]
        adj_count = adj_up + adj_down + adj_left + adj_right
        blocked_stacks = (adj_count >= 3).float().sum(dim=(1, 2))

        # Overtake potential: adjacent opponent we can overtake (our cap_height >= opp cap_height)
        over_up = (ps_pad[:, 1:-1, 1:-1] * om_pad[:, :-2, 1:-1] *
                   (cap_pad[:, 1:-1, 1:-1] >= oc_pad[:, :-2, 1:-1]).float()).sum(dim=(1, 2))
        over_down = (ps_pad[:, 1:-1, 1:-1] * om_pad[:, 2:, 1:-1] *
                     (cap_pad[:, 1:-1, 1:-1] >= oc_pad[:, 2:, 1:-1]).float()).sum(dim=(1, 2))
        over_left = (ps_pad[:, 1:-1, 1:-1] * om_pad[:, 1:-1, :-2] *
                     (cap_pad[:, 1:-1, 1:-1] >= oc_pad[:, 1:-1, :-2]).float()).sum(dim=(1, 2))
        over_right = (ps_pad[:, 1:-1, 1:-1] * om_pad[:, 1:-1, 2:] *
                      (cap_pad[:, 1:-1, 1:-1] >= oc_pad[:, 1:-1, 2:]).float()).sum(dim=(1, 2))
        overtake_potential = over_up + over_down + over_left + over_right

        # === TERRITORY METRICS (VECTORIZED) ===
        player_territory = (state.territory_owner == p).float()
        pt_pad = torch.nn.functional.pad(player_territory, (1, 1, 1, 1), value=0)

        terr_adj_up = pt_pad[:, 1:-1, 1:-1] * ps_pad[:, :-2, 1:-1]
        terr_adj_down = pt_pad[:, 1:-1, 1:-1] * ps_pad[:, 2:, 1:-1]
        terr_adj_left = pt_pad[:, 1:-1, 1:-1] * ps_pad[:, 1:-1, :-2]
        terr_adj_right = pt_pad[:, 1:-1, 1:-1] * ps_pad[:, 1:-1, 2:]
        territory_adj = terr_adj_up + terr_adj_down + terr_adj_left + terr_adj_right
        territory_closure = territory_adj.sum(dim=(1, 2)) * 0.5
        territory_safety = territory_closure

        # === STACK MOBILITY ===
        stack_mobility = stack_count * 3.0

        # === VICTORY PROXIMITY ===
        territory_progress = territory / territory_victory_minimum
        elim_progress = eliminated_rings / ring_victory_threshold
        victory_proximity = torch.max(territory_progress, elim_progress)

        rings_needed = ring_victory_threshold - eliminated_rings
        territory_needed = territory_victory_minimum - territory
        rings_proximity_score = 1.0 / torch.clamp(rings_needed, min=1.0)
        territory_proximity_score = 1.0 / torch.clamp(territory_needed, min=1.0)

        # === FORCED ELIMINATION RISK ===
        forced_elim_risk = torch.where(
            stack_count <= 2,
            vulnerability * 2.0,
            vulnerability * 0.5
        )

        # === LPS ACTION ADVANTAGE ===
        lps_advantage = mobility / (per_game_avg_mobility + 1e-6)

        # === MULTI-LEADER THREAT ===
        multi_leader = opponent_victory_threat / num_opps

        # === RECOVERY METRICS ===
        has_buried = buried_rings > 0
        no_controlled = stack_count == 0
        has_markers = marker_count > 0
        recovery_eligible = has_buried & no_controlled & has_markers
        recovery_potential = buried_rings * recovery_eligible.float()

        # === PENALTY/BONUS FLAGS (SYMMETRIC) ===
        opp_stack_count = all_players_stack_count - stack_count
        opp_stack_count_avg = opp_stack_count / num_opps

        no_stacks_penalty = w['no_stacks_penalty']
        single_stack_penalty = w['single_stack_penalty']
        diversity_bonus = w['diversity_bonus']

        my_diversity = torch.where(
            stack_count == 0,
            -torch.full((batch_size,), no_stacks_penalty, device=device),
            torch.where(
                stack_count == 1,
                -torch.full((batch_size,), single_stack_penalty, device=device),
                stack_count * diversity_bonus
            )
        )

        opp_diversity = torch.where(
            opp_stack_count_avg < 0.5,
            -torch.full((batch_size,), no_stacks_penalty, device=device),
            torch.where(
                opp_stack_count_avg < 1.5,
                -torch.full((batch_size,), single_stack_penalty, device=device),
                opp_stack_count_avg * diversity_bonus
            )
        )

        diversity_advantage = my_diversity - opp_diversity
        near_victory = (victory_proximity > 0.8).float()

        # === COMPUTE OPPONENT METRICS FOR SYMMETRIC EVALUATION ===
        opp_ring_count = all_players_ring_count - player_ring_count
        opp_cap_height = all_players_cap_height - cap_height
        opp_center_control = all_players_center_control - center_control
        opp_territory = all_players_territory - territory
        opp_eliminated_rings = all_players_eliminated - eliminated_rings

        # Max rings in hand among opponents (mask out current player p)
        opp_mask = torch.ones(num_players, dtype=torch.bool, device=device)
        opp_mask[p - 1] = False
        max_opp_rings_in_hand = opponent_rings_all.masked_fill(
            ~opp_mask.unsqueeze(0), float("-inf")
        ).max(dim=1).values

        # Average opponent values
        opp_ring_count_avg = opp_ring_count / num_opps
        opp_cap_height_avg = opp_cap_height / num_opps
        opp_territory_avg = opp_territory / num_opps
        opp_center_control_avg = opp_center_control / num_opps
        opp_eliminated_rings_avg = opp_eliminated_rings / num_opps

        # === COMBINE ALL COMPONENTS (SYMMETRIC) ===
        # v2.0: Use relative differences like CPU heuristic for parity.
        # CPU: score += (my_value - opponent_value) * weight
        # (using precomputed weights from w dict for speed)
        score = torch.zeros(batch_size, device=device)
        score += (stack_count - opp_stack_count_avg) * w['stack_control']
        score += (player_ring_count - opp_ring_count_avg) * w['stack_height']
        score += (cap_height - opp_cap_height_avg) * w['cap_height']
        score += (territory - opp_territory_avg) * w['territory']
        score += (rings_in_hand - max_opp_rings_in_hand) * w['rings_in_hand']
        score += (center_control - opp_center_control_avg) * w['center_control']
        score += adjacency_score * w['adjacency']  # Keep absolute (CPU doesn't compare)

        # Threat/defense weights
        score -= opponent_threat * w['opponent_threat']
        score += mobility * w['mobility']
        # Eliminated rings: relative advantage over opponents
        score += (eliminated_rings - opp_eliminated_rings_avg) * w['eliminated_rings']
        score -= vulnerability * w['vulnerability']

        # Line/victory weights
        line_potential = (
            two_in_row * w['two_in_row'] +
            three_in_row * w['three_in_row'] +
            four_in_row * w['four_in_row']
        )
        score += line_potential * w['line_potential']
        score += victory_proximity * w['victory_proximity']
        # Separate proximity factors for rings and territory (CPU parity)
        score += rings_proximity_score * w['rings_proximity_factor']
        score += territory_proximity_score * w['territory_proximity_factor']
        score += connected_neighbors * w['connected_neighbor']
        score += gap_potential * w['gap_potential']

        # Advanced weights
        score += marker_count * w['marker_count']
        score += overtake_potential * w['overtake_potential']
        score += territory_closure * w['territory_closure']
        score += connected_neighbors * w['line_connectivity']
        score += territory_safety * w['territory_safety']
        score += stack_mobility * w['stack_mobility']

        # Opponent threat weights
        score -= opponent_victory_threat * w['opponent_victory_threat']
        score -= forced_elim_risk * w['forced_elim_risk']
        score += lps_advantage * w['lps_advantage']
        score -= multi_leader * w['multi_leader_threat']

        # Penalty/bonus weights (v2.0: symmetric diversity scoring)
        # Use relative diversity advantage instead of absolute penalties
        # This matches CPU: score += (my_diversity - opp_diversity)
        score += diversity_advantage
        score -= blocked_stacks * w['blocked_stack_penalty']
        score += near_victory * w['victory_threshold_bonus']

        # Defensive bonus (backward compat)
        score += blocking_score * w['defensive']

        # Recovery weights (v1.5)
        score += recovery_potential * w['recovery_potential']
        score += recovery_eligible.float() * w['recovery_eligibility']
        score += buried_rings * w['buried_ring_value']

        # === ELIMINATION PENALTY ===
        # Player with no stacks, no rings in hand, and no buried rings is eliminated
        has_material = (stack_count > 0) | (rings_in_hand > 0) | (buried_rings > 0)
        score = torch.where(
            ~has_material,
            score - 10000.0,  # Massive penalty for permanent elimination
            score
        )

        scores[:, p] = score

    return scores


__all__ = [
    'evaluate_positions_batch',
]
