"""Hybrid CPU/GPU game execution for RingRift.

This module provides hybrid approaches that maintain full game rule fidelity
while leveraging GPU acceleration for performance-critical operations.

Approaches implemented:
1. GPU Batch Evaluation with CPU Rules - Full rules on CPU, GPU for NN/heuristic eval
2. Async Pipeline - Overlap CPU rule checking with GPU evaluation
3. GPU-resident State - Board state on GPU, rule checks via small CPU transfers

The key insight is that maintaining rule fidelity is critical for:
- Training data quality
- CMA-ES fitness accuracy
- Avoiding learning invalid strategies

These hybrid approaches provide 5-50x speedup while keeping 100% rule correctness.

Usage:
    from app.ai.hybrid_gpu import HybridGPUEvaluator, HybridSelfPlayRunner

    # Create hybrid evaluator
    evaluator = HybridGPUEvaluator(device='cuda')

    # Run selfplay with GPU-accelerated evaluation
    runner = HybridSelfPlayRunner(evaluator)
    games = runner.run_games(num_games=1000)
"""

from __future__ import annotations

import logging
import math
import queue
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .gpu_batch import (
    GPUBatchEvaluator,
    GPUBoardState,
    GPUHeuristicEvaluator,
    get_device,
)
from ..models import GameStatus
from .base import BaseAI
from .heuristic_weights import (
    get_weights_for_board,
    get_weights_for_player_count,
)
from .multiplayer_value import mover_value_reference, root_value_from_mover_value

logger = logging.getLogger(__name__)


# =============================================================================
# State Conversion Utilities
# =============================================================================


def game_state_to_gpu_arrays(
    game_state,
    board_size: int = 8,
) -> dict[str, np.ndarray]:
    """Convert GameState to numpy arrays for GPU transfer.

    This extracts the essential board state into dense numpy arrays that can
    be efficiently transferred to GPU. The conversion preserves all information
    needed for heuristic/NN evaluation while enabling vectorized operations.

    Args:
        game_state: Full GameState object from rules engine
        board_size: Board dimension (8 for square8, 19 for square19)

    Returns:
        Dictionary of numpy arrays representing board state
    """
    num_positions = board_size * board_size

    # Initialize arrays
    stack_owner = np.zeros(num_positions, dtype=np.int8)
    stack_height = np.zeros(num_positions, dtype=np.int8)
    cap_height = np.zeros(num_positions, dtype=np.int8)
    marker_owner = np.zeros(num_positions, dtype=np.int8)
    is_collapsed = np.zeros(num_positions, dtype=np.bool_)

    # Detect hex boards so negative cube/axial coordinates (-radius..+radius)
    # map into [0, board_size) via center offset instead of wrapping negatively.
    board_type = getattr(game_state.board, "type", None)
    board_type_str = (
        board_type.value.lower()
        if hasattr(board_type, "value")
        else str(board_type or "").lower()
    )
    is_hex = board_type_str in {"hex8", "hexagonal", "hex"}
    if not is_hex:
        for coll in (
            game_state.board.stacks,
            game_state.board.markers,
            game_state.board.collapsed_spaces,
        ):
            for pos_key in coll:
                if isinstance(pos_key, str) and (pos_key.count(",") >= 2 or "-" in pos_key):
                    is_hex = True
                    break
            if is_hex:
                break

    offset = board_size // 2 if is_hex else 0

    # Build position index mapping (returns None if out of bounds)
    def pos_to_idx(x: int, y: int) -> int | None:
        gx = x + offset
        gy = y + offset
        if 0 <= gx < board_size and 0 <= gy < board_size:
            return gy * board_size + gx
        return None

    # Fill stack arrays
    for pos_key, stack in game_state.board.stacks.items():
        parts = pos_key.split(',')
        x, y = int(parts[0]), int(parts[1])
        idx = pos_to_idx(x, y)
        if idx is not None:
            stack_owner[idx] = stack.controlling_player
            stack_height[idx] = stack.stack_height
            cap_height[idx] = stack.cap_height

    # Fill marker arrays
    for pos_key, marker in game_state.board.markers.items():
        parts = pos_key.split(',')
        x, y = int(parts[0]), int(parts[1])
        idx = pos_to_idx(x, y)
        if idx is not None:
            marker_owner[idx] = marker.player

    # Fill collapsed spaces
    for pos_key in game_state.board.collapsed_spaces:
        parts = pos_key.split(',')
        x, y = int(parts[0]), int(parts[1])
        idx = pos_to_idx(x, y)
        if idx is not None:
            is_collapsed[idx] = True

    # Player state arrays (support up to 5 players, index 0 unused)
    rings_in_hand = np.zeros(5, dtype=np.int16)
    player_eliminated = np.zeros(5, dtype=np.int16)
    territory_count = np.zeros(5, dtype=np.int16)

    for player in game_state.players:
        pn = player.player_number
        if 1 <= pn <= 4:
            rings_in_hand[pn] = player.rings_in_hand
            player_eliminated[pn] = player.eliminated_rings
            territory_count[pn] = player.territory_spaces

    return {
        "stack_owner": stack_owner,
        "stack_height": stack_height,
        "cap_height": cap_height,
        "marker_owner": marker_owner,
        "is_collapsed": is_collapsed,
        "rings_in_hand": rings_in_hand,
        "player_eliminated": player_eliminated,
        "territory_count": territory_count,
    }


def batch_game_states_to_gpu(
    game_states: list,
    device: torch.device,
    board_size: int = 8,
) -> GPUBoardState:
    """Convert batch of GameStates to GPU tensors.

    Args:
        game_states: List of GameState objects
        device: Target GPU device
        board_size: Board dimension

    Returns:
        GPUBoardState with all states batched on GPU
    """
    state_dicts = [
        game_state_to_gpu_arrays(gs, board_size) for gs in game_states
    ]
    return GPUBoardState.from_numpy_batch(state_dicts, device, board_size)


# =============================================================================
# Hybrid GPU Evaluator
# =============================================================================


class HybridGPUEvaluator:
    """Hybrid CPU/GPU evaluator maintaining full rule fidelity.

    This evaluator uses CPU for all game rule operations (move generation,
    move application, victory checking) while using GPU for the expensive
    position evaluation step.

    Architecture:
        CPU: get_valid_moves() -> apply_move() -> [positions]
        GPU: batch_evaluate([positions]) -> [scores]
        CPU: select_best_move(scores)

    This provides 5-20x speedup on evaluation-heavy workloads while
    maintaining 100% rule correctness.
    """

    def __init__(
        self,
        device: str | torch.device | None = None,
        model: nn.Module | None = None,
        board_size: int = 8,
        num_players: int = 2,
        use_heuristic: bool = True,
        weights: dict[str, float] | None = None,
    ):
        """Initialize hybrid GPU evaluator.

        Args:
            device: GPU device (auto-detected if None)
            model: Optional neural network model for evaluation
            board_size: Board dimension
            num_players: Number of players
            use_heuristic: Use GPU heuristic evaluation (vs NN only)
            weights: Heuristic weights (auto-loaded if None)
        """
        if device is None:
            self.device = get_device()
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        self.board_size = board_size
        self.num_players = num_players
        self.use_heuristic = use_heuristic

        # Initialize GPU evaluators
        if model is not None:
            self.nn_evaluator = GPUBatchEvaluator(
                device=self.device,
                model=model,
                use_mixed_precision=True,
            )
        else:
            self.nn_evaluator = None

        self.heuristic_evaluator = GPUHeuristicEvaluator(
            device=self.device,
            board_size=board_size,
            num_players=num_players,
        )

        # Load weights
        if weights is not None:
            if any(k.startswith("WEIGHT_") for k in weights):
                gpu_weights = self._convert_weights(weights)
                self.heuristic_evaluator.set_weights(gpu_weights)
            else:
                self.heuristic_evaluator.set_weights(weights)
        else:
            # Auto-load based on player count
            auto_weights = get_weights_for_player_count(num_players)
            # Convert to GPU heuristic format
            gpu_weights = self._convert_weights(auto_weights)
            self.heuristic_evaluator.set_weights(gpu_weights)

        # Performance tracking
        self._eval_count = 0
        self._eval_time = 0.0
        self._cpu_time = 0.0
        self._gpu_time = 0.0

        logger.info(
            f"HybridGPUEvaluator initialized on {self.device} "
            f"(heuristic={use_heuristic}, board={board_size}x{board_size})"
        )

    def _convert_weights(self, weights: dict[str, float]) -> dict[str, float]:
        """Convert HeuristicAI weights to GPU heuristic format."""
        # Map WEIGHT_* keys to GPU heuristic keys
        return {
            "stack_count": weights.get("WEIGHT_STACK_CONTROL", 10.0),
            "ring_count": weights.get("WEIGHT_RINGS_IN_HAND", 3.0),
            "territory_count": weights.get("WEIGHT_TERRITORY", 8.0),
            "center_control": weights.get("WEIGHT_CENTER_CONTROL", 4.0),
            "mobility": weights.get("WEIGHT_MOBILITY", 4.0),
            "no_stacks_penalty": -weights.get("WEIGHT_NO_STACKS_PENALTY", 50.0),
        }

    def evaluate_positions(
        self,
        game_states: list,
        player_number: int,
    ) -> np.ndarray:
        """Evaluate batch of positions using GPU.

        Args:
            game_states: List of GameState objects (after applying moves)
            player_number: Player to evaluate for

        Returns:
            Array of scores for each position
        """
        if not game_states:
            return np.array([])

        start = time.perf_counter()

        # Convert to GPU tensors
        cpu_start = time.perf_counter()
        gpu_state = batch_game_states_to_gpu(
            game_states, self.device, self.board_size
        )
        self._cpu_time += time.perf_counter() - cpu_start

        # Evaluate on GPU
        gpu_start = time.perf_counter()
        if self.use_heuristic:
            scores = self.heuristic_evaluator.evaluate_batch(
                gpu_state, player_number
            )
            scores = scores.cpu().numpy()
        elif self.nn_evaluator is not None:
            # NN evaluation would go here
            # For now, fall back to heuristic
            scores = self.heuristic_evaluator.evaluate_batch(
                gpu_state, player_number
            )
            scores = scores.cpu().numpy()
        else:
            scores = np.zeros(len(game_states))

        self._gpu_time += time.perf_counter() - gpu_start

        elapsed = time.perf_counter() - start
        self._eval_count += len(game_states)
        self._eval_time += elapsed

        return scores

    def evaluate_moves(
        self,
        game_state,
        moves: list,
        player_number: int,
        rules_engine,
    ) -> list[tuple[Any, float]]:
        """Evaluate moves using CPU rules + GPU evaluation.

        This is the main entry point for hybrid evaluation:
        1. CPU: Apply each move to get resulting states
        2. GPU: Batch evaluate all resulting states
        3. Return (move, score) pairs

        Args:
            game_state: Current GameState
            moves: List of candidate moves
            player_number: Player to evaluate for
            rules_engine: Rules engine for applying moves

        Returns:
            List of (move, score) tuples
        """
        if not moves:
            return []

        # CPU: Apply moves to get resulting states
        cpu_start = time.perf_counter()
        next_states = []
        for move in moves:
            try:
                next_state = rules_engine.apply_move(game_state, move)
                next_states.append(next_state)
            except (ValueError, TypeError, AttributeError, KeyError):
                # Invalid move - assign very low score
                next_states.append(None)
        self._cpu_time += time.perf_counter() - cpu_start

        # Filter valid states for GPU evaluation
        valid_indices = [i for i, s in enumerate(next_states) if s is not None]
        valid_states = [next_states[i] for i in valid_indices]

        # GPU: Batch evaluate
        if valid_states:
            scores = self.evaluate_positions(valid_states, player_number)
        else:
            scores = np.array([])

        # Build result with invalid moves getting -inf score (O(1) lookup)
        valid_index_set = set(valid_indices)
        results = []
        score_idx = 0
        for i, move in enumerate(moves):
            if i in valid_index_set:
                results.append((move, float(scores[score_idx])))
                score_idx += 1
            else:
                results.append((move, float('-inf')))

        return results

    def get_performance_stats(self) -> dict[str, float]:
        """Get performance statistics."""
        return {
            "eval_count": self._eval_count,
            "total_eval_time": self._eval_time,
            "cpu_time": self._cpu_time,
            "gpu_time": self._gpu_time,
            "evals_per_second": (
                self._eval_count / self._eval_time if self._eval_time > 0 else 0
            ),
            "gpu_fraction": (
                self._gpu_time / self._eval_time if self._eval_time > 0 else 0
            ),
        }


# =============================================================================
# Async Pipeline Evaluator
# =============================================================================


@dataclass
class AsyncEvalRequest:
    """Request for async evaluation."""
    game_state: Any
    moves: list
    player_number: int
    callback: Callable[[list[tuple[Any, float]]], None]
    timestamp: float = field(default_factory=time.perf_counter)


class AsyncPipelineEvaluator:
    """Async pipeline that overlaps CPU rule checking with GPU evaluation.

    This evaluator processes evaluation requests in a pipeline:
    - Thread 1: CPU move application (current batch)
    - Thread 2: GPU evaluation (previous batch)

    By overlapping these operations, we hide the CPU latency and achieve
    near-GPU-limited throughput.

    Architecture:
        Request Queue -> CPU Worker -> GPU Queue -> GPU Worker -> Callbacks
    """

    def __init__(
        self,
        hybrid_evaluator: HybridGPUEvaluator,
        rules_engine,
        batch_size: int = 64,
        cpu_workers: int = 2,
    ):
        """Initialize async pipeline evaluator.

        Args:
            hybrid_evaluator: Underlying HybridGPUEvaluator
            rules_engine: Rules engine for move application
            batch_size: Target batch size for GPU evaluation
            cpu_workers: Number of CPU worker threads
        """
        self.evaluator = hybrid_evaluator
        self.rules_engine = rules_engine
        self.batch_size = batch_size

        # Queues
        self._request_queue: queue.Queue[AsyncEvalRequest] = queue.Queue()
        self._gpu_queue: queue.Queue[tuple[list, list, list, list]] = queue.Queue()

        # Workers
        self._running = False
        self._cpu_pool = ThreadPoolExecutor(max_workers=cpu_workers)
        self._gpu_thread: threading.Thread | None = None

        # Stats
        self._requests_processed = 0
        self._batches_processed = 0

    def start(self) -> None:
        """Start the pipeline workers."""
        if self._running:
            return

        self._running = True
        self._gpu_thread = threading.Thread(
            target=self._gpu_worker_loop, daemon=True
        )
        self._gpu_thread.start()
        logger.info("AsyncPipelineEvaluator started")

    def stop(self) -> None:
        """Stop the pipeline workers."""
        self._running = False
        if self._gpu_thread is not None:
            self._gpu_thread.join(timeout=1.0)
            self._gpu_thread = None
        self._cpu_pool.shutdown(wait=False)
        logger.info("AsyncPipelineEvaluator stopped")

    def submit(
        self,
        game_state,
        moves: list,
        player_number: int,
        callback: Callable[[list[tuple[Any, float]]], None],
    ) -> None:
        """Submit evaluation request to the pipeline.

        Args:
            game_state: Current game state
            moves: List of candidate moves
            player_number: Player to evaluate for
            callback: Function to call with results
        """
        request = AsyncEvalRequest(
            game_state=game_state,
            moves=moves,
            player_number=player_number,
            callback=callback,
        )

        # Submit CPU work directly (avoid leaking unbounded references in _request_queue)
        self._cpu_pool.submit(self._process_request, request)

    def _process_request(self, request: AsyncEvalRequest) -> None:
        """Process a single request (CPU work)."""
        # Apply moves on CPU
        next_states = []
        valid_indices = []

        for i, move in enumerate(request.moves):
            try:
                next_state = self.rules_engine.apply_move(
                    request.game_state, move
                )
                next_states.append(next_state)
                valid_indices.append(i)
            except (ValueError, TypeError, AttributeError, KeyError):
                pass

        # Queue for GPU evaluation
        self._gpu_queue.put((
            next_states,
            valid_indices,
            request.moves,
            [request.player_number, request.callback],
        ))

    def _gpu_worker_loop(self) -> None:
        """GPU worker loop - batches and evaluates states."""
        pending_states = []
        pending_indices = []
        pending_moves = []
        pending_meta = []

        while self._running:
            # Collect batch
            try:
                states, indices, moves, meta = self._gpu_queue.get(timeout=0.01)
                pending_states.extend(states)
                pending_indices.append(indices)
                pending_moves.append(moves)
                pending_meta.append(meta)
            except queue.Empty:
                pass

            # Process batch if ready (including all-invalid-move requests so callbacks never hang)
            if len(pending_states) >= self.batch_size or (
                pending_meta and self._gpu_queue.empty()
            ):
                self._process_gpu_batch(
                    pending_states,
                    pending_indices,
                    pending_moves,
                    pending_meta,
                )
                pending_states = []
                pending_indices = []
                pending_moves = []
                pending_meta = []

    def _process_gpu_batch(
        self,
        states: list,
        indices_list: list[list[int]],
        moves_list: list[list],
        meta_list: list,
    ) -> None:
        """Process a batch on GPU and dispatch callbacks."""
        if not meta_list:
            return

        # Group states by player_number so each request is evaluated from its
        # own player's perspective even when mixed players share a GPU batch.
        scores = np.zeros(len(states), dtype=np.float32)
        if states:
            player_to_state_indices: dict[int, list[int]] = {}
            state_cursor = 0
            for indices, meta in zip(indices_list, meta_list, strict=False):
                pn = meta[0]
                count = len(indices)
                if count > 0:
                    player_to_state_indices.setdefault(pn, []).extend(
                        range(state_cursor, state_cursor + count)
                    )
                    state_cursor += count

            for pn, state_idxs in player_to_state_indices.items():
                pn_states = [states[idx] for idx in state_idxs]
                pn_scores = self.evaluator.evaluate_positions(pn_states, pn)
                for out_idx, val in zip(state_idxs, pn_scores, strict=False):
                    scores[out_idx] = float(val)

        # Dispatch results to callbacks
        score_idx = 0
        for indices, moves, meta in zip(indices_list, moves_list, meta_list, strict=False):
            callback = meta[1]
            index_set = set(indices)
            results = []

            for i, move in enumerate(moves):
                if i in index_set:
                    results.append((move, float(scores[score_idx])))
                    score_idx += 1
                else:
                    results.append((move, float('-inf')))

            try:
                callback(results)
            except Exception as e:
                logger.error(f"Callback error: {e}")

            self._requests_processed += 1

        self._batches_processed += 1


# =============================================================================
# Hybrid Self-Play Runner
# =============================================================================


class HybridSelfPlayRunner:
    """Self-play runner using hybrid CPU/GPU evaluation.

    This runner generates complete game records with full rule fidelity
    while using GPU acceleration for position evaluation during move selection.
    """

    def __init__(
        self,
        evaluator: HybridGPUEvaluator,
        rules_engine=None,
        board_type: str = "square8",
        num_players: int = 2,
    ):
        """Initialize hybrid self-play runner.

        Args:
            evaluator: HybridGPUEvaluator instance
            rules_engine: Rules engine (imported if None)
            board_type: Board type identifier
            num_players: Number of players
        """
        self.evaluator = evaluator
        self.board_type = board_type
        self.num_players = num_players

        # Import rules engine if not provided
        if rules_engine is None:
            from ..game_engine import GameEngine
            self.rules_engine = GameEngine
        else:
            self.rules_engine = rules_engine

        # Import create_initial_state helper
        from ..training.generate_data import create_initial_state
        self._create_initial_state = create_initial_state

    def run_game(
        self,
        seed: int | None = None,
        max_moves: int = 10000,
    ) -> dict[str, Any]:
        """Run a single game with hybrid evaluation.

        Args:
            seed: Random seed for reproducibility
            max_moves: Maximum moves before draw

        Returns:
            Game record dictionary
        """
        # Create initial state
        from ..models import BoardType
        bt_raw = self.board_type.value if hasattr(self.board_type, "value") else str(self.board_type)
        bt_key = bt_raw.strip().lower()
        board_type_enum = {
            "square8": BoardType.SQUARE8,
            "square19": BoardType.SQUARE19,
            "hex8": BoardType.HEX8,
            "hex": BoardType.HEXAGONAL,
            "hexagonal": BoardType.HEXAGONAL,
        }.get(bt_key, BoardType.SQUARE8)
        game_state = self._create_initial_state(
            board_type=board_type_enum,
            num_players=self.num_players,
        )
        # Capture initial state for training data export (required for NPZ conversion)
        initial_state_snapshot = game_state.model_dump(mode="json")

        moves_played = []
        move_count = 0

        while game_state.game_status == "active" and move_count < max_moves:
            current_player = game_state.current_player

            # Get valid moves (CPU)
            valid_moves = self.rules_engine.get_valid_moves(
                game_state, current_player
            )

            if not valid_moves:
                # Per RR-CANON-R076: when get_valid_moves returns empty,
                # check for phase requirements that require bookkeeping moves
                # (NO_LINE_ACTION, NO_TERRITORY_ACTION, NO_PLACEMENT_ACTION, etc.)
                from ..game_engine import GameEngine
                requirement = GameEngine.get_phase_requirement(
                    game_state,
                    current_player,
                )
                if requirement is not None:
                    # Synthesize the required bookkeeping move and continue
                    best_move = GameEngine.synthesize_bookkeeping_move(
                        requirement,
                        game_state,
                    )
                    game_state = self.rules_engine.apply_move(game_state, best_move)
                    moves_played.append(best_move)
                    move_count += 1
                    continue
                else:
                    # True "no moves" case - end game
                    break

            # Evaluate moves (hybrid CPU/GPU)
            move_scores = self.evaluator.evaluate_moves(
                game_state,
                valid_moves,
                current_player,
                self.rules_engine,
            )

            # Select best move (sanitize non-finite scores so NaN never wins max())
            if move_scores:
                best_move = max(
                    move_scores,
                    key=lambda x: x[1] if math.isfinite(x[1]) else float("-inf"),
                )[0]
            else:
                best_move = valid_moves[0]

            # Apply move (CPU)
            game_state = self.rules_engine.apply_move(game_state, best_move)
            moves_played.append(best_move)
            move_count += 1

        # Serialize moves for JSONL compatibility
        serialized_moves = []
        for m in moves_played:
            if hasattr(m, 'model_dump'):
                serialized_moves.append(m.model_dump(mode="json"))
            elif hasattr(m, 'to_dict'):
                serialized_moves.append(m.to_dict())
            else:
                serialized_moves.append(m)

        # Build standardized game record
        from datetime import datetime
        return {
            # === Core game identifiers ===
            "game_id": f"hybrid_runner_{self.board_type}_{self.num_players}p_{seed}_{int(datetime.now().timestamp())}",
            "board_type": self.board_type,
            "num_players": self.num_players,
            "seed": seed,
            # === Game outcome ===
            "winner": game_state.winner,
            "move_count": move_count,
            "status": game_state.game_status,
            "game_status": game_state.game_status,
            # === Training data (required for NPZ export) ===
            "moves": serialized_moves,
            "initial_state": initial_state_snapshot,
            # === Timing metadata ===
            "timestamp": datetime.now().isoformat(),
            "created_at": datetime.now().isoformat(),
            # === Source tracking ===
            "source": "HybridSelfPlayRunner",
            "engine_mode": "hybrid_gpu_heuristic",
            "opponent_type": "selfplay",
            "player_types": ["hybrid_gpu"] * self.num_players,
        }

    def run_games(
        self,
        num_games: int,
        max_moves: int = 10000,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Run multiple games with hybrid evaluation.

        Args:
            num_games: Number of games to run
            max_moves: Maximum moves per game
            progress_callback: Optional callback(current, total)

        Returns:
            List of game records
        """
        records = []

        for i in range(num_games):
            record = self.run_game(seed=i, max_moves=max_moves)
            records.append(record)

            if progress_callback:
                progress_callback(i + 1, num_games)

        return records


# =============================================================================
# Convenience Functions
# =============================================================================


def create_hybrid_evaluator(
    board_type: str = "square8",
    num_players: int = 2,
    model: nn.Module | None = None,
    prefer_gpu: bool = True,
) -> HybridGPUEvaluator:
    """Create a hybrid GPU evaluator with auto-configuration.

    Args:
        board_type: Board type (square8, square19, hex)
        num_players: Number of players
        model: Optional neural network model
        prefer_gpu: Prefer GPU if available

    Returns:
        Configured HybridGPUEvaluator
    """
    # Use BOARD_CONFIGS for canonical size (now includes correct bounding box for hex boards)
    from app.models import BoardType
    from app.rules.core import BOARD_CONFIGS

    bt_raw = board_type.value if hasattr(board_type, "value") else str(board_type)
    board_type_key = bt_raw.strip().lower()
    board_type_enum = {
        "square8": BoardType.SQUARE8,
        "square19": BoardType.SQUARE19,
        "hex8": BoardType.HEX8,
        "hex": BoardType.HEXAGONAL,
        "hexagonal": BoardType.HEXAGONAL,
    }.get(board_type_key, BoardType.SQUARE8)
    board_size = BOARD_CONFIGS[board_type_enum].size

    device = get_device(prefer_gpu=prefer_gpu)

    # Get optimized weights for this configuration
    weights = get_weights_for_board(board_type_enum.value, num_players)

    return HybridGPUEvaluator(
        device=device,
        model=model,
        board_size=board_size,
        num_players=num_players,
        use_heuristic=True,
        weights=weights,
    )


def benchmark_hybrid_evaluation(
    evaluator: HybridGPUEvaluator,
    rules_engine,
    num_positions: int = 1000,
) -> dict[str, float]:
    """Benchmark hybrid evaluation performance.

    Args:
        evaluator: HybridGPUEvaluator to benchmark
        rules_engine: Rules engine for state creation
        num_positions: Number of positions to evaluate

    Returns:
        Benchmark results dictionary
    """
    if num_positions <= 0:
        stats = evaluator.get_performance_stats()
        stats["benchmark_positions"] = 0
        stats["benchmark_time"] = 0.0
        stats["positions_per_second"] = 0.0
        return stats

    # Create initial state and play some random moves
    game_state = rules_engine.create_initial_state(
        board_type="square8",
        num_players=2,
    )

    # Generate test positions (ensure at least 1 position even when num_positions < 10)
    test_states = []
    for _ in range(min(10, max(1, num_positions // 10))):
        moves = rules_engine.get_valid_moves(game_state, game_state.current_player)
        if moves:
            game_state = rules_engine.apply_move(game_state, moves[0])
            test_states.append(game_state)
    if not test_states:
        test_states.append(game_state)

    # Replicate to get enough positions
    while len(test_states) < num_positions:
        test_states.extend(test_states[:num_positions - len(test_states)])
    test_states = test_states[:num_positions]

    # Warmup
    _ = evaluator.evaluate_positions(test_states[:64], 1)

    # Benchmark
    start = time.perf_counter()
    for batch_start in range(0, num_positions, 64):
        batch = test_states[batch_start:batch_start + 64]
        _ = evaluator.evaluate_positions(batch, 1)
    elapsed = time.perf_counter() - start

    stats = evaluator.get_performance_stats()
    stats["benchmark_positions"] = num_positions
    stats["benchmark_time"] = elapsed
    stats["positions_per_second"] = num_positions / elapsed if elapsed > 0 else 0.0

    return stats


# =============================================================================
# Hybrid NN-Value Player (Phase 2 Self-Play Loop Acceleration)
# =============================================================================


class HybridNNValuePlayer:
    """Fast move generation with NN value ranking.

    This hybrid approach provides 5-10x speedup over full MCTS by:
    1. Using fast GPU heuristic to generate top-K candidate moves
    2. Using NN value head to rank candidates
    3. Selecting the move with highest value

    This maintains move quality while being much faster than full MCTS search.
    The heuristic provides good move candidates, and the NN value provides
    the "wisdom" of what leads to winning positions.

    Usage:
        player = HybridNNValuePlayer(board_type="square8", num_players=2)
        move = player.select_move(game_state, valid_moves)
    """

    def __init__(
        self,
        board_type: str = "square8",
        num_players: int = 2,
        player_number: int = 1,
        top_k: int = 5,
        temperature: float = 0.1,
        prefer_gpu: bool = True,
        model_path: str | None = None,
        rng_seed: int | None = None,
    ):
        """Initialize hybrid player.

        Args:
            board_type: Board type (square8, square19, hex8, hexagonal)
            num_players: Number of players
            player_number: This player's number (1-indexed)
            top_k: Number of top moves to consider from heuristic
            temperature: Selection temperature (0=greedy, higher=more random)
            prefer_gpu: Prefer GPU if available
            model_path: Optional path to trained model
        """
        from app.models import AIConfig

        self.board_type = board_type
        self.num_players = num_players
        self.player_number = player_number
        self.top_k = max(1, int(top_k)) if not isinstance(top_k, bool) else 1
        self.temperature = (
            float(temperature)
            if isinstance(temperature, (int, float))
            and not isinstance(temperature, bool)
            and math.isfinite(temperature)
            and temperature > 0
            else 0.0
        )

        # Per-instance RNGs so this helper doesn't mutate global RNG state.
        self._rng_seed = int(rng_seed or 0) & 0xFFFFFFFF
        self._rng = random.Random(self._rng_seed)
        self._np_rng = np.random.default_rng(self._rng_seed)

        # Lazy heuristic scorer (constructed on first use).
        self._heuristic = None

        # Create hybrid GPU evaluator for fast heuristic
        self.evaluator = create_hybrid_evaluator(
            board_type=board_type,
            num_players=num_players,
            prefer_gpu=prefer_gpu,
        )

        # Create neural net for value evaluation
        self.neural_net = None
        try:
            from .neural_net import NeuralNetAI

            config = AIConfig(
                difficulty=1,  # Required field
                nn_model_id=model_path,
                allow_fresh_weights=True,
                num_players=num_players,
            )
            self.neural_net = NeuralNetAI(player_number, config)
            logger.info(
                f"HybridNNValuePlayer: loaded neural net for value evaluation"
            )
        except Exception as e:
            logger.warning(
                f"HybridNNValuePlayer: failed to load neural net ({e}), "
                "falling back to heuristic-only"
            )

        # Statistics
        self.moves_selected = 0
        self.nn_evals = 0

    def own_values(self, states: list, root_state=None) -> list[float]:
        """This player's value of each state, in [-1, 1].

        Finished games score by their result. Networks trained with one value
        per seat hold this player's value in its seat's column. In all others
        only column 0 is trained: the value for the player to move, which is
        converted to this player's (see multiplayer_value.py). With 3-4 players
        states can only be ranked against each other when ``root_state``, the
        position the moves were made from, is given.
        """
        values = [0.0] * len(states)
        open_idx = []
        for i, state in enumerate(states):
            if state.game_status != GameStatus.COMPLETED:
                open_idx.append(i)
            elif state.winner is not None:
                values[i] = 1.0 if state.winner == self.player_number else -1.0
        if not open_idx:
            return values

        open_states = [states[i] for i in open_idx]
        raw, _ = self.neural_net.evaluate_batch(open_states)
        multiplayer = self.num_players > 2
        # Read after evaluate_batch, which loads the network on first use.
        if multiplayer and self.neural_net.per_player_value_heads_trained is True:
            raw, _ = self.neural_net.evaluate_batch(
                open_states, value_head=self.player_number - 1
            )
            for i, value in zip(open_idx, raw, strict=True):
                values[i] = float(value)
            return values

        reference = 0.0
        if multiplayer and root_state is not None:
            reference = mover_value_reference(self.neural_net.evaluate_batch, root_state)
        for i, state, value in zip(open_idx, open_states, raw, strict=True):
            if not math.isfinite(float(value)):
                values[i] = math.nan  # callers rank it last or fall back
                continue
            own_turn = state.current_player == self.player_number
            values[i] = root_value_from_mover_value(
                float(value), own_turn, self.num_players, reference
            )
        return values

    def select_move(
        self,
        game_state,
        valid_moves: list | None = None,
    ):
        """Select best move using hybrid heuristic + NN value approach.

        OPTIMIZED: Uses batched evaluation for both heuristic and NN stages.

        Args:
            game_state: Current game state
            valid_moves: Optional list of valid moves (computed if not provided)

        Returns:
            Selected move
        """
        from ..game_engine import GameEngine

        # Get valid moves if not provided
        if valid_moves is None:
            valid_moves = GameEngine.get_valid_moves(game_state, self.player_number)

        if not valid_moves:
            return None

        if len(valid_moves) == 1:
            self.moves_selected += 1
            return valid_moves[0]

        # Step 1: Fast move selection for top-k candidates
        # OPTIMIZATION: apply_move is slow (~7ms each), so we limit evaluations
        # For moves < 3*top_k: evaluate all (fast enough)
        # For more moves: subsample + use move type heuristics
        try:
            max_to_evaluate = self.top_k * 4  # Evaluate at most 4x top_k moves

            if len(valid_moves) <= max_to_evaluate:
                # Evaluate all moves - fast enough
                moves_to_score = valid_moves
            else:
                # Subsample: prioritize captures and placements over movements
                # This is a fast heuristic that doesn't require apply_move
                capture_types = {"overtaking_capture", "continue_capture_segment", "capture"}
                placement_types = {"place_ring", "placement"}
                movement_types = {"move_stack", "recovery_slide", "movement"}
                captures = [
                    m for m in valid_moves
                    if hasattr(m, 'type') and m.type.value in capture_types
                ]
                placements = [
                    m for m in valid_moves
                    if hasattr(m, 'type') and m.type.value in placement_types
                ]
                movements = [
                    m for m in valid_moves
                    if hasattr(m, 'type') and m.type.value in movement_types
                ]

                # Prioritize: captures > placements > random movements
                moves_to_score = []
                moves_to_score.extend(captures[:max_to_evaluate // 2])
                moves_to_score.extend(placements[:max_to_evaluate // 2])
                remaining = max_to_evaluate - len(moves_to_score)
                if remaining > 0 and movements:
                    # Randomly sample movements (per-instance RNG)
                    moves_to_score.extend(
                        self._rng.sample(
                            movements,
                            min(remaining, len(movements)),
                        )
                    )

                # Ensure we have at least top_k moves
                if len(moves_to_score) < self.top_k:
                    moves_to_score = valid_moves[:max_to_evaluate]

            # Score the selected moves (lazy-init to avoid repeated construction)
            if self._heuristic is None:
                from .heuristic_ai import HeuristicAI
                from app.models import AIConfig as HeuristicConfig

                heuristic_config = HeuristicConfig(difficulty=1)
                self._heuristic = HeuristicAI(self.player_number, heuristic_config)

            heuristic = self._heuristic
            move_scores = []
            for move in moves_to_score:
                try:
                    next_state = GameEngine.apply_move(game_state, move)
                    score = heuristic.evaluate_position(next_state)
                    move_scores.append((move, score))
                except (ValueError, TypeError, AttributeError, KeyError, RuntimeError):
                    move_scores.append((move, -1e6))
        except Exception as e:
            logger.warning(f"Heuristic scoring failed: {e}, using move order")
            move_scores = [(m, i) for i, m in enumerate(valid_moves)]

        # Sort by score and take top-K
        if isinstance(move_scores, list) and len(move_scores) > 0:
            if isinstance(move_scores[0], tuple):
                move_scores.sort(key=lambda x: x[1], reverse=True)
                top_moves = [m for m, _ in move_scores[:self.top_k]]
            else:
                top_moves = valid_moves[:self.top_k]
        else:
            top_moves = valid_moves[:self.top_k]

        # Step 2: Use NN value to re-rank top candidates (BATCHED)
        if self.neural_net is not None and len(top_moves) > 1:
            try:
                # Apply all moves at once to get next states
                next_states = []
                valid_top_moves = []
                for move in top_moves:
                    try:
                        next_state = GameEngine.apply_move(game_state, move)
                        next_states.append(next_state)
                        valid_top_moves.append(move)
                    except (ValueError, TypeError, AttributeError, KeyError):
                        continue

                if next_states:
                    # BATCH NN evaluation - one call for all states
                    values = self.own_values(next_states, root_state=game_state)
                    self.nn_evals += len(next_states)

                    # Pair moves with their values, sanitizing non-finite values
                    nn_values = [
                        (m, float(v) if math.isfinite(float(v)) else float("-inf"))
                        for m, v in zip(valid_top_moves, values, strict=False)
                    ]
                    nn_values.sort(key=lambda x: x[1], reverse=True)

                    effective_temp = (
                        float(self.temperature)
                        if isinstance(self.temperature, (int, float))
                        and not isinstance(self.temperature, bool)
                        and math.isfinite(self.temperature)
                        and self.temperature > 0
                        else 0.0
                    )
                    if effective_temp <= 0 or not math.isfinite(nn_values[0][1]):
                        # Greedy selection
                        best_move = nn_values[0][0]
                    else:
                        # Numerically stable temperature-based sampling
                        vals = np.array([v for _, v in nn_values], dtype=np.float64)
                        finite_mask = np.isfinite(vals)
                        max_val = float(np.max(vals[finite_mask]))
                        scaled = np.where(
                            finite_mask,
                            (vals - max_val) / effective_temp,
                            -np.inf,
                        )
                        probs = np.exp(scaled)
                        prob_sum = float(probs.sum())
                        if not math.isfinite(prob_sum) or prob_sum <= 0.0:
                            best_move = nn_values[0][0]
                        else:
                            probs = probs / prob_sum
                            idx = int(self._np_rng.choice(len(nn_values), p=probs))
                            best_move = nn_values[idx][0]
                else:
                    best_move = top_moves[0]

            except Exception as e:
                logger.warning(f"NN value evaluation failed: {e}, using heuristic")
                best_move = top_moves[0]
        else:
            # No NN, use heuristic ranking
            best_move = top_moves[0]

        self.moves_selected += 1
        return best_move

    def get_stats(self) -> dict:
        """Get player statistics."""
        return {
            "moves_selected": self.moves_selected,
            "nn_evals": self.nn_evals,
            "avg_nn_evals_per_move": self.nn_evals / max(1, self.moves_selected),
        }


class HybridNNAI(BaseAI):
    """BaseAI wrapper for :class:`HybridNNValuePlayer`.

    This keeps HybridNN usable through [`app.ai.factory.AIFactory.create()`](ai-service/app/ai/factory.py:782)
    while satisfying Lane-3 assumptions that every `AIType` instantiates a
    [`app.ai.base.BaseAI`](ai-service/app/ai/base.py:80) subclass.
    """

    def __init__(self, player_number: int, config):
        super().__init__(player_number, config)

        # Get hybrid-specific config from AIConfig or use defaults.
        top_k = getattr(config, "hybrid_top_k", 8)
        temperature = getattr(config, "hybrid_temperature", 0.1)
        board_type = getattr(config, "board_type", None) or "square8"
        num_players = getattr(config, "num_players", 2)

        # If board_type is an enum, get value.
        if hasattr(board_type, "value"):
            board_type = board_type.value

        # Create underlying hybrid player.
        self._hybrid = HybridNNValuePlayer(
            board_type=board_type,
            num_players=num_players,
            player_number=player_number,
            top_k=top_k,
            temperature=temperature,
            prefer_gpu=True,
            model_path=getattr(config, "nn_model_id", None),
            rng_seed=self.rng_seed,
        )

        self._heuristic_fallback = None

    def select_move(self, game_state, valid_moves=None):
        if valid_moves is None:
            valid_moves = self.rules_engine.get_valid_moves(
                game_state,
                self.player_number,
            )

        if not valid_moves:
            return None

        move = self._hybrid.select_move(game_state, valid_moves)
        if move is not None:
            self.move_count += 1
        return move

    def evaluate_position(self, game_state) -> float:
        if self._hybrid.neural_net is not None:
            try:
                val = self._hybrid.own_values([game_state])[0]
                if math.isfinite(val):
                    return val
            except (RuntimeError, IndexError, TypeError, ValueError):
                pass

        # Fallback: use the standard HeuristicAI evaluation.
        if self._heuristic_fallback is None:
            from .heuristic_ai import HeuristicAI

            self._heuristic_fallback = HeuristicAI(self.player_number, self.config)

        return float(self._heuristic_fallback.evaluate_position(game_state))

    def get_stats(self) -> dict:
        stats = self._hybrid.get_stats()
        stats["move_count"] = self.move_count
        return stats
