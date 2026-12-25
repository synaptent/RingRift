"""GPU move selection utilities for parallel games.

This module provides vectorized move selection functions for the GPU parallel
games system. Extracted from gpu_parallel_games.py for modularity.

December 2025: Extracted as part of R20 refactoring.

Key functions:
- select_moves_vectorized: Fast random sampling with center bias
- select_moves_heuristic: Feature-based scoring for better move quality
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .gpu_game_types import MoveType

if TYPE_CHECKING:
    from .gpu_move_generation import BatchMoves
    from .gpu_parallel_games import BatchGameState


def _sample_from_segment_probs(
    probs: torch.Tensor,
    game_idx: torch.Tensor,
    moves: BatchMoves,
    active_mask: torch.Tensor,
    selected: torch.Tensor,
) -> torch.Tensor:
    """Segment-wise multinomial sampling from per-game probability distributions.

    Fixes negative-index wraparound when leading games have 0 moves
    (game_starts[g] == 0) and guards against float32 cumsum cancellation
    dropping valid moves in large batches.
    """
    device = probs.device
    batch_size = active_mask.shape[0]

    # Check if already sorted (common case: moves generated game-by-game)
    is_sorted = bool((game_idx[1:] >= game_idx[:-1]).all().item()) if moves.total_moves > 1 else True

    if is_sorted:
        sorted_indices = torch.arange(moves.total_moves, device=device)
        sorted_game_idx = game_idx
        sorted_probs = probs
    else:
        sorted_indices = torch.argsort(game_idx)
        sorted_game_idx = game_idx[sorted_indices]
        sorted_probs = probs[sorted_indices]

    cumsum_probs = torch.cumsum(sorted_probs, dim=0)

    game_starts = torch.zeros(batch_size, dtype=torch.long, device=device)
    if batch_size > 1:
        game_starts[1:] = torch.searchsorted(
            sorted_game_idx, torch.arange(1, batch_size, device=device)
        )

    # Guard game_starts[1:] == 0 so we never index cumsum_probs[-1] (wraparound bug
    # when game 0 or any prefix of games has 0 moves).
    cumsum_at_start = torch.zeros(batch_size, dtype=cumsum_probs.dtype, device=device)
    if batch_size > 1:
        prev_idx = game_starts[1:] - 1
        has_prefix = prev_idx >= 0
        cumsum_at_start[1:] = torch.where(
            has_prefix,
            cumsum_probs[prev_idx.clamp(min=0)],
            torch.zeros(batch_size - 1, dtype=cumsum_probs.dtype, device=device),
        )

    per_game_cumsum = cumsum_probs - cumsum_at_start[sorted_game_idx]

    rand_vals = torch.rand(batch_size, device=device)
    exceeds_rand = per_game_cumsum > rand_vals[sorted_game_idx]

    large_val = moves.total_moves + 1
    indices_or_large = torch.where(
        exceeds_rand,
        torch.arange(moves.total_moves, device=device, dtype=torch.float32),
        torch.full((moves.total_moves,), float(large_val), device=device),
    )

    # Use float32 for scatter_reduce_ compatibility on MPS backend
    first_exceed_f = torch.full((batch_size,), float(large_val), dtype=torch.float32, device=device)
    first_exceed_f.scatter_reduce_(0, sorted_game_idx, indices_or_large, reduce='amin')
    first_exceed = first_exceed_f.long()

    has_moves = moves.moves_per_game > 0
    # Fallback to the last move of the game if float32 cumsum cancellation left
    # per_game_cumsum slightly below rand_vals on a valid active game.
    last_move_idx = (game_starts + moves.moves_per_game.long() - 1).clamp(0, moves.total_moves - 1)
    first_exceed = torch.where(
        has_moves & active_mask & (first_exceed >= large_val),
        last_move_idx,
        first_exceed,
    )
    valid_selection = has_moves & active_mask & (first_exceed < large_val)

    if is_sorted:
        local_idx = first_exceed - moves.move_offsets
    else:
        local_idx = first_exceed - game_starts

    selected[valid_selection] = local_idx[valid_selection]
    return selected


def _validate_temperature(temperature: float) -> float:
    """Validate that softmax temperature is a finite positive number."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(
            f"temperature must be a finite positive number, got {temperature!r}"
        )
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be > 0 and finite, got {temperature!r}")
    return temp


def select_moves_vectorized(
    moves: BatchMoves,
    active_mask: torch.Tensor,
    board_size: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Select one move per game using vectorized softmax sampling.

    This replaces the per-game Python loop anti-pattern with fully vectorized
    tensor operations. Key optimizations:
    - No .item() calls (avoids GPU→CPU sync)
    - All scoring done in parallel across all moves
    - Segment-wise softmax using scatter operations
    - Batch multinomial sampling

    Args:
        moves: BatchMoves containing flattened moves for all games
        active_mask: (batch_size,) bool tensor of games to process
        board_size: Board dimension for center-bias calculation
        temperature: Softmax temperature (higher = more random)

    Returns:
        (batch_size,) tensor of selected local move indices per game
    """
    temp = _validate_temperature(temperature)
    device = moves.device
    batch_size = active_mask.shape[0]

    # Initialize output: -1 for games with no moves
    selected = torch.full((batch_size,), -1, dtype=torch.int64, device=device)

    if moves.total_moves == 0:
        return selected

    # Compute center-bias scores for ALL moves at once (vectorized)
    center = board_size // 2
    max_dist = center * 2.0

    # Use to_y/to_x for destination-based scoring (captures/movements)
    # For placements, from_y/from_x == to_y/to_x, so this works universally
    dist_to_center = (
        (moves.to_y.float() - center).abs() +
        (moves.to_x.float() - center).abs()
    )

    # Score: higher for closer to center + random noise for stochasticity.
    # Subtract per-game max BEFORE dividing by temperature so tiny positive
    # temperatures cannot overflow (score / T) to inf - inf = NaN.
    noise = torch.rand(moves.total_moves, device=device) * 2.0
    raw_scores = (max_dist - dist_to_center) + noise * temp
    raw_scores = torch.nan_to_num(raw_scores, nan=0.0, posinf=1e6, neginf=-1e6)

    # Create game assignment for each move
    game_idx = moves.game_idx.long()

    # Segment-wise softmax: compute max per game for numerical stability
    # Use scatter_reduce to get max score per game
    neg_inf = torch.full((batch_size,), float('-inf'), device=device)
    max_per_game = neg_inf.scatter_reduce(0, game_idx, raw_scores, reduce='amax')

    # Subtract max before dividing by temperature for numerical stability
    scores_stable = (raw_scores - max_per_game[game_idx]) / temp

    # Compute exp(scores)
    exp_scores = torch.exp(scores_stable)

    # Sum exp per game using scatter_add
    sum_per_game = torch.zeros(batch_size, device=device)
    sum_per_game.scatter_add_(0, game_idx, exp_scores)

    # Compute probabilities (exp / sum)
    probs = exp_scores / (sum_per_game[game_idx] + 1e-10)

    # Sample from each game's probability distribution via segment-wise multinomial
    # NOTE: Do NOT clamp to 0 here! Games with no valid selection should keep -1.
    # The apply functions check for valid indices >= 0.
    return _sample_from_segment_probs(probs, game_idx, moves, active_mask, selected)


# Key mappings from full profile format to simplified keys
# Full profiles use WEIGHT_* keys, simplified uses lowercase keys
_FULL_PROFILE_KEY_MAP = {
    "center": "WEIGHT_CENTER_CONTROL",
    "capture_value": "WEIGHT_OVERTAKE_POTENTIAL",
    "adjacency": "WEIGHT_ADJACENCY",
    "line_potential": "WEIGHT_LINE_POTENTIAL",
    "noise": None,  # No equivalent in full profiles
}

_DEFAULT_WEIGHTS = {
    "center": 3.0,
    "capture_value": 5.0,
    "adjacency": 2.0,
    "line_potential": 1.5,
    "noise": 1.0,
}

# The strategy weights that select_moves_heuristic reads, with their defaults.
# Scripts that tune weights on the GPU tune these: other names have no effect.
GPU_TUNABLE_WEIGHTS: dict[str, float] = {
    full_key: _DEFAULT_WEIGHTS[key] for key, full_key in _FULL_PROFILE_KEY_MAP.items() if full_key
}

# How far tuning may move each weight. A negative weight avoids the feature.
GPU_TUNING_RANGE = (-10.0, 10.0)


def _get_weight(weights: dict[str, float] | None, key: str, default: float) -> float:
    """Get finite weight from dict supporting both simplified and full profile formats."""
    if not weights:
        return default
    val: object | None = None
    # Try simplified key first
    if key in weights:
        val = weights[key]
    else:
        # Map to full profile key
        full_key = _FULL_PROFILE_KEY_MAP.get(key)
        if full_key and full_key in weights:
            val = weights[full_key]
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    fval = float(val)
    return fval if math.isfinite(fval) else default


def captured_stack_heights(moves: BatchMoves, state: BatchGameState) -> torch.Tensor:
    """Height of the stack each capture jumps over, or 0 for any other move.

    A capture stores only its start and landing cells. The captured stack is the
    only stack between them.
    """
    size = state.board_size
    from_y, from_x = moves.from_y.long(), moves.from_x.long()
    to_y, to_x = moves.to_y.long(), moves.to_x.long()
    heights = torch.zeros(moves.total_moves, dtype=torch.float32, device=moves.device)

    is_capture = moves.move_type == MoveType.CAPTURE
    for coord in (from_y, from_x, to_y, to_x):
        is_capture = is_capture & (coord >= 0) & (coord < size)
    idx = torch.where(is_capture)[0]
    if idx.numel() == 0:
        return heights

    dy = (to_y - from_y)[idx].unsqueeze(1)
    dx = (to_x - from_x)[idx].unsqueeze(1)
    steps = torch.arange(1, size, device=moves.device).unsqueeze(0)
    between = steps < torch.maximum(dy.abs(), dx.abs())
    y = (from_y[idx].unsqueeze(1) + dy.sign() * steps).clamp(0, size - 1)
    x = (from_x[idx].unsqueeze(1) + dx.sign() * steps).clamp(0, size - 1)
    along_path = state.stack_height[moves.game_idx[idx].long().unsqueeze(1), y, x].float()
    heights[idx] = (along_path * between.float()).amax(dim=1)
    return heights


def _compute_heuristic_base_scores(
    moves: BatchMoves,
    state: BatchGameState,
    game_idx: torch.Tensor,
    batch_size: int,
    weights_list: list[dict[str, float] | None] | None,
) -> tuple[torch.Tensor, float | torch.Tensor]:
    """Compute vectorized heuristic base scores and per-move noise weights."""
    device = moves.device
    board_size = state.board_size

    if weights_list is not None:
        center_weights = torch.tensor(
            [_get_weight(weights_list[g], "center", _DEFAULT_WEIGHTS["center"]) for g in range(batch_size)],
            dtype=torch.float32,
            device=device,
        )
        capture_weights = torch.tensor(
            [_get_weight(weights_list[g], "capture_value", _DEFAULT_WEIGHTS["capture_value"]) for g in range(batch_size)],
            dtype=torch.float32,
            device=device,
        )
        adjacency_weights = torch.tensor(
            [_get_weight(weights_list[g], "adjacency", _DEFAULT_WEIGHTS["adjacency"]) for g in range(batch_size)],
            dtype=torch.float32,
            device=device,
        )
        line_weights = torch.tensor(
            [_get_weight(weights_list[g], "line_potential", _DEFAULT_WEIGHTS["line_potential"]) for g in range(batch_size)],
            dtype=torch.float32,
            device=device,
        )
        noise_weights = torch.tensor(
            [_get_weight(weights_list[g], "noise", _DEFAULT_WEIGHTS["noise"]) for g in range(batch_size)],
            dtype=torch.float32,
            device=device,
        )
        center_weight_per_move: float | torch.Tensor = center_weights[game_idx]
        capture_weight_per_move: float | torch.Tensor = capture_weights[game_idx]
        adjacency_weight_per_move: float | torch.Tensor = adjacency_weights[game_idx]
        line_weight_per_move: float | torch.Tensor = line_weights[game_idx]
        noise_weight_per_move: float | torch.Tensor = noise_weights[game_idx]
    else:
        center_weight_per_move = _DEFAULT_WEIGHTS["center"]
        capture_weight_per_move = _DEFAULT_WEIGHTS["capture_value"]
        adjacency_weight_per_move = _DEFAULT_WEIGHTS["adjacency"]
        line_weight_per_move = _DEFAULT_WEIGHTS["line_potential"]
        noise_weight_per_move = _DEFAULT_WEIGHTS["noise"]

    center = board_size // 2
    max_dist = center * 2.0

    to_y = moves.to_y.long()
    to_x = moves.to_x.long()
    in_bounds = (to_y >= 0) & (to_y < board_size) & (to_x >= 0) & (to_x < board_size)
    safe_y = to_y.clamp(0, board_size - 1)
    safe_x = to_x.clamp(0, board_size - 1)
    in_bounds_f = in_bounds.float()

    # === Feature 1: Center distance ===
    dist_to_center = (
        (moves.to_y.float() - center).abs()
        + (moves.to_x.float() - center).abs()
    )
    center_score = (max_dist - dist_to_center) * center_weight_per_move * in_bounds_f

    # === Feature 2: Capture value (for capture moves) ===
    capture_score = captured_stack_heights(moves, state) * capture_weight_per_move

    # === Feature 3: Adjacency to own stacks ===
    current_players = state.current_player[game_idx]
    so_padded = torch.nn.functional.pad(
        state.stack_owner.float(), (1, 1, 1, 1), value=0
    )

    cp_f = current_players.float()
    adj_up = so_padded[game_idx, safe_y, safe_x + 1] == cp_f
    adj_down = so_padded[game_idx, safe_y + 2, safe_x + 1] == cp_f
    adj_left = so_padded[game_idx, safe_y + 1, safe_x] == cp_f
    adj_right = so_padded[game_idx, safe_y + 1, safe_x + 2] == cp_f

    adjacent_count = (
        adj_up.float() + adj_down.float() + adj_left.float() + adj_right.float()
    ) * in_bounds_f
    adjacency_score = adjacent_count * adjacency_weight_per_move

    # === Feature 4: Line potential (simplified) ===
    # Compute own_stacks at batch granularity (batch_size, H+2, W+2) instead of
    # materializing a (total_moves, H+2, W+2) board per move.
    own_stacks = state.stack_owner == state.current_player.view(-1, 1, 1)
    own_stacks_padded = torch.nn.functional.pad(own_stacks.float(), (1, 1, 1, 1), value=0)

    h_left = own_stacks_padded[game_idx, safe_y + 1, safe_x]
    h_right = own_stacks_padded[game_idx, safe_y + 1, safe_x + 2]
    h_line = h_left + h_right

    v_up = own_stacks_padded[game_idx, safe_y, safe_x + 1]
    v_down = own_stacks_padded[game_idx, safe_y + 2, safe_x + 1]
    v_line = v_up + v_down

    line_score = (h_line + v_line) * in_bounds_f * line_weight_per_move

    base_scores = center_score + capture_score + adjacency_score + line_score
    base_scores = torch.nan_to_num(base_scores, nan=0.0, posinf=1e6, neginf=-1e6)
    return base_scores, noise_weight_per_move


def select_moves_heuristic(
    moves: BatchMoves,
    state: BatchGameState,
    active_mask: torch.Tensor,
    weights_list: list[dict[str, float] | None] | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Select one move per game using heuristic scoring.

    This is an enhanced version of select_moves_vectorized that uses
    game state features to score moves, providing better move quality
    for training data generation.

    Features used for scoring:
    - Center distance (closer = better)
    - Capture value (for captures: height of the captured stack)
    - Adjacency bonus (moves near own stacks)
    - Line potential (moves that extend lines)

    Uses symmetric scoring to avoid P1/P2 bias.

    Args:
        moves: BatchMoves containing flattened moves for all games
        state: BatchGameState for feature extraction
        active_mask: (batch_size,) bool tensor of games to process
        weights_list: Optional per-game weights list for feature importance
                     (one dict per game, already resolved to current player's weights)
        temperature: Softmax temperature (higher = more random)

    Returns:
        (batch_size,) tensor of selected local move indices per game
    """
    temp = _validate_temperature(temperature)
    device = moves.device
    batch_size = active_mask.shape[0]
    if weights_list is not None and len(weights_list) != batch_size:
        raise ValueError(
            f"weights_list length ({len(weights_list)}) must match batch_size ({batch_size})"
        )

    # Initialize output: -1 for games with no moves
    selected = torch.full((batch_size,), -1, dtype=torch.int64, device=device)

    if moves.total_moves == 0:
        return selected

    game_idx = moves.game_idx.long()
    base_scores, noise_weight_per_move = _compute_heuristic_base_scores(
        moves, state, game_idx, batch_size, weights_list
    )

    # === Combine all scores ===
    noise = torch.rand(moves.total_moves, device=device) * noise_weight_per_move
    scores = torch.nan_to_num(base_scores + noise, nan=0.0, posinf=1e6, neginf=-1e6)

    # Use the same segment-wise softmax sampling as select_moves_vectorized
    neg_inf = torch.full((batch_size,), float('-inf'), device=device)
    max_per_game = neg_inf.scatter_reduce(0, game_idx, scores, reduce='amax')

    scores_stable = scores - max_per_game[game_idx]
    exp_scores = torch.exp(scores_stable / temp)

    sum_per_game = torch.zeros(batch_size, device=device)
    sum_per_game.scatter_add_(0, game_idx, exp_scores)

    probs = exp_scores / (sum_per_game[game_idx] + 1e-10)

    return _sample_from_segment_probs(probs, game_idx, moves, active_mask, selected)


class PolicyData:
    """Container for move selection policy data.

    Stores the probability distribution over candidate moves for a batch of games.
    Used to capture policy targets during GPU selfplay for training.
    """

    __slots__ = (
        'from_x',
        'from_y',
        'game_idx',
        'move_offsets',
        'move_type',
        'moves_per_game',
        'probabilities',
        'scores',
        'selected_local_idx',
        'to_x',
        'to_y',
    )

    def __init__(
        self,
        game_idx: torch.Tensor,
        move_type: torch.Tensor,
        from_y: torch.Tensor,
        from_x: torch.Tensor,
        to_y: torch.Tensor,
        to_x: torch.Tensor,
        scores: torch.Tensor,
        probabilities: torch.Tensor,
        moves_per_game: torch.Tensor,
        move_offsets: torch.Tensor,
        selected_local_idx: torch.Tensor,
    ):
        self.game_idx = game_idx
        self.move_type = move_type
        self.from_y = from_y
        self.from_x = from_x
        self.to_y = to_y
        self.to_x = to_x
        self.scores = scores
        self.probabilities = probabilities
        self.moves_per_game = moves_per_game
        self.move_offsets = move_offsets
        self.selected_local_idx = selected_local_idx

    def extract_for_game(self, game_idx: int) -> dict:
        """Extract policy data for a single game as a dict.

        Returns dict with:
        - candidates: list of {move_type, from, to, score, probability}
        - selected_idx: index of selected move in candidates list
        """
        if game_idx < 0 or game_idx >= self.selected_local_idx.shape[0]:
            return {"candidates": [], "selected_idx": -1}

        # Find moves belonging to this game
        indices = (self.game_idx == game_idx).nonzero(as_tuple=True)[0]
        if indices.numel() == 0:
            return {"candidates": [], "selected_idx": -1}

        # Batch-transfer all move attributes for this game in minimal device syncs
        int_cols = torch.stack(
            (
                self.move_type[indices].to(torch.int32),
                self.from_y[indices].to(torch.int32),
                self.from_x[indices].to(torch.int32),
                self.to_y[indices].to(torch.int32),
                self.to_x[indices].to(torch.int32),
            ),
            dim=1,
        ).cpu().tolist()
        float_cols = torch.stack(
            (
                self.scores[indices].float(),
                self.probabilities[indices].float(),
            ),
            dim=1,
        ).cpu().tolist()
        selected_idx = int(self.selected_local_idx[game_idx].item())

        candidates = [
            {
                "move_type": row_i[0],
                "from_y": row_i[1],
                "from_x": row_i[2],
                "to_y": row_i[3],
                "to_x": row_i[4],
                "score": row_f[0],
                "probability": row_f[1],
            }
            for row_i, row_f in zip(int_cols, float_cols, strict=True)
        ]

        return {
            "candidates": candidates,
            "selected_idx": selected_idx,
        }

    def extract_batch(self, active_mask: torch.Tensor) -> list[dict | None]:
        """Extract policy data for all active games.

        Returns list of dicts (one per game), None for inactive games.
        """
        batch_size = active_mask.shape[0]
        active_list = active_mask.cpu().tolist()
        if self.game_idx.numel() == 0:
            return [
                {"candidates": [], "selected_idx": -1} if active_list[g] else None
                for g in range(batch_size)
            ]

        # Single batched CPU transfer across the whole batch
        game_idx_list = self.game_idx.cpu().tolist()
        int_cols = torch.stack(
            (
                self.move_type.to(torch.int32),
                self.from_y.to(torch.int32),
                self.from_x.to(torch.int32),
                self.to_y.to(torch.int32),
                self.to_x.to(torch.int32),
            ),
            dim=1,
        ).cpu().tolist()
        float_cols = torch.stack(
            (
                self.scores.float(),
                self.probabilities.float(),
            ),
            dim=1,
        ).cpu().tolist()
        selected_list = self.selected_local_idx.cpu().tolist()

        per_game_candidates: list[list[dict] | None] = [
            [] if active_list[g] else None for g in range(batch_size)
        ]
        for g, row_i, row_f in zip(game_idx_list, int_cols, float_cols, strict=True):
            if g < 0 or g >= batch_size:
                continue
            bucket = per_game_candidates[g]
            if bucket is not None:
                bucket.append({
                    "move_type": row_i[0],
                    "from_y": row_i[1],
                    "from_x": row_i[2],
                    "to_y": row_i[3],
                    "to_x": row_i[4],
                    "score": row_f[0],
                    "probability": row_f[1],
                })

        result: list[dict | None] = []
        for g in range(batch_size):
            bucket = per_game_candidates[g]
            if bucket is None:
                result.append(None)
            elif not bucket:
                result.append({"candidates": [], "selected_idx": -1})
            else:
                result.append({
                    "candidates": bucket,
                    "selected_idx": int(selected_list[g]) if g < len(selected_list) else -1,
                })
        return result


def select_moves_heuristic_with_policy(
    moves: BatchMoves,
    state: BatchGameState,
    active_mask: torch.Tensor,
    weights_list: list[dict[str, float] | None] | None = None,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, PolicyData]:
    """Select moves using heuristic scoring and return full policy distribution.

    Same as select_moves_heuristic but also returns PolicyData containing
    the softmax probabilities for all candidate moves. This enables capturing
    policy targets during GPU selfplay for training.

    Args:
        moves: BatchMoves containing flattened moves for all games
        state: BatchGameState for feature extraction
        active_mask: (batch_size,) bool tensor of games to process
        weights_list: Optional per-game weights list for feature importance
                     (one dict per game, already resolved to current player's weights)
        temperature: Softmax temperature (higher = more random)

    Returns:
        Tuple of:
        - (batch_size,) tensor of selected local move indices per game
        - PolicyData containing scores and probabilities for all moves
    """
    temp = _validate_temperature(temperature)
    device = moves.device
    batch_size = active_mask.shape[0]
    if weights_list is not None and len(weights_list) != batch_size:
        raise ValueError(
            f"weights_list length ({len(weights_list)}) must match batch_size ({batch_size})"
        )

    # Initialize output: -1 for games with no moves
    selected = torch.full((batch_size,), -1, dtype=torch.int64, device=device)

    # Initialize empty policy data for edge case
    if moves.total_moves == 0:
        empty_policy = PolicyData(
            game_idx=torch.tensor([], dtype=torch.long, device=device),
            move_type=torch.tensor([], dtype=torch.int8, device=device),
            from_y=torch.tensor([], dtype=torch.int16, device=device),
            from_x=torch.tensor([], dtype=torch.int16, device=device),
            to_y=torch.tensor([], dtype=torch.int16, device=device),
            to_x=torch.tensor([], dtype=torch.int16, device=device),
            scores=torch.tensor([], dtype=torch.float32, device=device),
            probabilities=torch.tensor([], dtype=torch.float32, device=device),
            moves_per_game=moves.moves_per_game,
            move_offsets=moves.move_offsets,
            selected_local_idx=selected,
        )
        return selected, empty_policy

    game_idx = moves.game_idx.long()
    base_scores, noise_weight_per_move = _compute_heuristic_base_scores(
        moves, state, game_idx, batch_size, weights_list
    )

    # Add noise for selection but keep base_scores for policy
    noise = torch.rand(moves.total_moves, device=device) * noise_weight_per_move
    scores = torch.nan_to_num(base_scores + noise, nan=0.0, posinf=1e6, neginf=-1e6)

    # Segment-wise softmax
    neg_inf = torch.full((batch_size,), float('-inf'), device=device)
    max_per_game = neg_inf.scatter_reduce(0, game_idx, scores, reduce='amax')

    scores_stable = scores - max_per_game[game_idx]
    exp_scores = torch.exp(scores_stable / temp)

    sum_per_game = torch.zeros(batch_size, device=device)
    sum_per_game.scatter_add_(0, game_idx, exp_scores)

    probs = exp_scores / (sum_per_game[game_idx] + 1e-10)

    selected = _sample_from_segment_probs(probs, game_idx, moves, active_mask, selected)

    # Create PolicyData with all move information
    policy_data = PolicyData(
        game_idx=game_idx,
        move_type=moves.move_type,
        from_y=moves.from_y,
        from_x=moves.from_x,
        to_y=moves.to_y,
        to_x=moves.to_x,
        scores=base_scores,  # Without noise for cleaner policy
        probabilities=probs,
        moves_per_game=moves.moves_per_game,
        move_offsets=moves.move_offsets,
        selected_local_idx=selected,
    )

    return selected, policy_data


__all__ = [
    'PolicyData',
    'select_moves_heuristic',
    'select_moves_heuristic_with_policy',
    'select_moves_vectorized',
]
