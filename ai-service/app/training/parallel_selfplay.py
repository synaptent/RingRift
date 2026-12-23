"""
Parallel selfplay generation for faster training data collection.

This module provides a worker pool architecture for generating selfplay
games in parallel, achieving 4-8x speedup over sequential generation.

The key insight is that AI objects (DescentAI, MCTSAI) are not pickle-
serializable, so each worker initializes its own AI instances.

Usage:
    from app.training.parallel_selfplay import generate_dataset_parallel

    generate_dataset_parallel(
        num_games=1000,
        output_file="data/dataset.npz",
        num_workers=8,
        board_type=BoardType.SQUARE8,
    )
"""
from __future__ import annotations

import contextlib
import logging
import math
import multiprocessing as mp
import os
import random
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.models import BoardType
from app.utils.paths import AI_SERVICE_ROOT

logger = logging.getLogger(__name__)

# Worker process global configuration (set by _init_worker)
_worker_config: dict[str, Any] = {}
# Worker process opening books keyed by (board_type, num_players)
_worker_opening_books: dict[tuple[str, int], Any] = {}
# Backward compatibility handle pointing to most recently initialized book
_worker_opening_book: Any = None


@dataclass
class ParallelSelfplayConfig:
    """Configuration for parallel selfplay game generation workers.

    This is the internal config for the parallel worker pool.
    For unified per-run configuration, see :class:`app.training.selfplay_config.SelfplayConfig`.
    """
    board_type: BoardType = BoardType.SQUARE8
    num_players: int = 2
    max_moves: int = 10000
    engine: str = "gumbel"  # "descent", "mcts", "gumbel", or "ebmo" - Gumbel provides best soft policy targets
    nn_model_id: str | None = None
    multi_player_values: bool = False
    max_players: int = 4
    graded_outcomes: bool = False
    history_length: int = 3
    feature_version: int = 1
    # Gumbel-MCTS specific settings
    gumbel_simulations: int = 64
    gumbel_top_k: int = 16
    gumbel_c_visit: float = 50.0
    gumbel_c_scale: float = 1.0
    # Temperature scheduling for exploration/exploitation
    temperature: float = 1.0  # Move selection temperature
    use_temperature_decay: bool = False  # Enable temperature decay per game
    move_temp_threshold: int = 30  # Use higher temp for first N moves
    opening_temperature: float = 1.5  # Temperature for opening moves
    temperature_schedule: str = "linear"  # Schedule type: linear, alphazero, cosine, adaptive, curriculum
    # Opening book for position diversity (prevents mode collapse)
    use_opening_book: bool = False  # Enable via RINGRIFT_USE_OPENING_BOOK=1
    opening_book_prob: float = 0.8  # Probability to use opening vs fresh start
    opening_book_min_openings: int = 100  # Min openings to auto-generate
    # EBMO online learning (gradient updates during selfplay)
    ebmo_online_learning: bool = False  # Enable EBMO online learning during games
    ebmo_online_lr: float = 1e-5  # Online learning rate (very low for stability)
    ebmo_online_buffer_size: int = 20  # Games to keep in rolling buffer

    def __post_init__(self) -> None:
        if isinstance(self.num_players, bool) or self.num_players < 2:
            raise ValueError(f"num_players must be >= 2, got {self.num_players!r}")
        if isinstance(self.max_players, bool) or self.max_players < self.num_players:
            raise ValueError(
                f"max_players ({self.max_players!r}) must be >= num_players ({self.num_players!r})"
            )
        if isinstance(self.max_moves, bool) or self.max_moves < 1:
            raise ValueError(f"max_moves must be >= 1, got {self.max_moves!r}")
        if isinstance(self.history_length, bool) or self.history_length < 0:
            raise ValueError(f"history_length must be >= 0, got {self.history_length!r}")
        if isinstance(self.gumbel_simulations, bool) or self.gumbel_simulations < 1:
            raise ValueError(
                f"gumbel_simulations must be >= 1, got {self.gumbel_simulations!r}"
            )
        if isinstance(self.gumbel_top_k, bool) or self.gumbel_top_k < 1:
            raise ValueError(f"gumbel_top_k must be >= 1, got {self.gumbel_top_k!r}")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(f"temperature must be finite and >= 0, got {self.temperature!r}")
        if not math.isfinite(self.opening_temperature) or self.opening_temperature < 0.0:
            raise ValueError(
                f"opening_temperature must be finite and >= 0, got {self.opening_temperature!r}"
            )
        if isinstance(self.move_temp_threshold, bool) or self.move_temp_threshold < 0:
            raise ValueError(
                f"move_temp_threshold must be >= 0, got {self.move_temp_threshold!r}"
            )
        if not math.isfinite(self.opening_book_prob) or not (0.0 <= self.opening_book_prob <= 1.0):
            raise ValueError(
                f"opening_book_prob must be in [0.0, 1.0], got {self.opening_book_prob!r}"
            )
        if not math.isfinite(self.ebmo_online_lr) or self.ebmo_online_lr <= 0.0:
            raise ValueError(
                f"ebmo_online_lr must be finite and > 0, got {self.ebmo_online_lr!r}"
            )
        if isinstance(self.ebmo_online_buffer_size, bool) or self.ebmo_online_buffer_size < 1:
            raise ValueError(
                f"ebmo_online_buffer_size must be >= 1, got {self.ebmo_online_buffer_size!r}"
            )


# Backward compatibility alias (December 2025)
# This config is for parallel worker pool internals.
# For unified per-run configuration, use app.training.selfplay_config.SelfplayConfig
SelfplayConfig = ParallelSelfplayConfig


@dataclass
class GameResult:
    """Result from a single selfplay game."""
    features: np.ndarray  # (N, C, H, W)
    globals: np.ndarray  # (N, D)
    values: np.ndarray  # (N,)
    policy_indices: list[np.ndarray]  # Sparse policy indices
    policy_values: list[np.ndarray]  # Sparse policy values
    values_mp: np.ndarray | None  # (N, max_players) or None
    num_players: np.ndarray | None  # (N,) or None
    num_samples: int
    game_idx: int
    duration_sec: float
    effective_temps: np.ndarray | None = None  # (N,) Per-sample effective temperature
    # Auxiliary task targets (2025-12)
    game_lengths: np.ndarray | None = None  # (N,) Total game length (same for all samples in game)
    piece_counts: np.ndarray | None = None  # (N,) Piece count at each sample
    outcomes: np.ndarray | None = None  # (N,) Outcome class: 0=loss, 1=draw, 2=win


def _worker_init(config_dict: dict) -> None:
    """Initialize worker process with config and PYTHONPATH."""
    import sys
    global _worker_config

    # Limit thread spawning per worker to prevent fork bomb cascades
    # Set these BEFORE importing torch to take effect
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    # Store config in worker global
    _worker_config.clear()
    _worker_config.update(config_dict)

    # Add ai-service root to path for worker processes (passed from main process)
    ai_service_root = config_dict.get('_ai_service_root')
    if ai_service_root and ai_service_root not in sys.path:
        sys.path.insert(0, ai_service_root)

    # Limit PyTorch threads if available
    try:
        import torch
        torch.set_num_threads(1)
        if hasattr(torch, 'set_num_interop_threads'):
            with contextlib.suppress(RuntimeError):
                torch.set_num_interop_threads(1)
    except ImportError:
        pass  # PyTorch not available


def _get_opening_book(board_type: str, num_players: int, min_openings: int):
    """Get or initialize the worker's opening book (lazy, per board/player config)."""
    global _worker_opening_book

    cache_key = (str(board_type), int(num_players))
    if cache_key not in _worker_opening_books:
        try:
            from app.training.opening_book import get_opening_book
            book = get_opening_book(
                board_type=board_type,
                num_players=num_players,
                auto_generate=True,
                min_openings=min_openings,
            )
            _worker_opening_books[cache_key] = book
            _worker_opening_book = book
            logger.debug(
                f"Initialized opening book with {len(book.openings)} openings"
            )
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as e:
            logger.warning(f"Failed to initialize opening book: {e}")
            _worker_opening_books[cache_key] = False  # Mark as failed, don't retry
            _worker_opening_book = False

    cached = _worker_opening_books[cache_key]
    return cached if cached else None


def _normalize_pos_key(pos: Any) -> Any:
    """Normalize a Position object or coordinate dict to a comparable tuple."""
    if pos is None:
        return None
    if isinstance(pos, dict):
        if "x" in pos and "y" in pos:
            return (pos["x"], pos["y"], pos.get("z"))
        return pos
    if hasattr(pos, "x") and hasattr(pos, "y"):
        return (pos.x, pos.y, getattr(pos, "z", None))
    if isinstance(pos, str):
        # opening_book stores Position.to_key() strings: "x,y" or "x,y,z"
        try:
            parts = [int(p) for p in pos.split(",")]
        except ValueError:
            return pos
        if len(parts) in (2, 3):
            return (parts[0], parts[1], parts[2] if len(parts) == 3 else None)
    return pos


def _apply_opening_to_state(env, opening) -> tuple[Any, list[dict], int]:
    """Apply opening moves to environment, returning (state, move_dicts, move_count).

    Args:
        env: RingRiftEnv instance (must already be reset)
        opening: Opening object with moves list

    Returns:
        Tuple of (final_state, move_dicts_applied, num_moves_applied)
    """
    moves_applied = []

    for move_data in opening.moves:
        legal_moves = env.legal_moves()
        if not legal_moves:
            break

        # Find matching move from legal moves
        target_to = _normalize_pos_key(move_data.get("to"))
        target_from = _normalize_pos_key(move_data.get("from"))

        matched_move = None
        for lm in legal_moves:
            lm_to_raw = getattr(lm, "to", getattr(lm, "to_position", None))
            lm_from_raw = getattr(lm, "from_pos", getattr(lm, "from_position", None))
            lm_to = _normalize_pos_key(lm_to_raw)
            lm_from = _normalize_pos_key(lm_from_raw)

            # Match by destination (and optionally source)
            if lm_to == target_to and (target_from is None or lm_from == target_from):
                matched_move = lm
                break

        if matched_move is None:
            # Try to match any legal move if exact match fails
            # This handles cases where move encoding changed
            logger.debug("Opening move not found, breaking early")
            break

        _, _, done, _ = env.step(matched_move)
        moves_applied.append(move_data)

        if done:
            break

    return env.state, moves_applied, len(moves_applied)


def _generate_single_game(args: tuple[int, int]) -> GameResult | None:
    """
    Generate a single selfplay game in a worker process.

    Args:
        args: (game_idx, seed) tuple

    Returns:
        GameResult or None if game failed
    """
    game_idx, base_seed = args

    # Import logger in worker subprocess (module-level logger not available)
    import logging
    logger = logging.getLogger(__name__)

    # Access worker config
    # Filter out internal keys before creating SelfplayConfig
    config_fields = {k: v for k, v in _worker_config.items() if not k.startswith('_')}
    config = SelfplayConfig(**config_fields)

    try:
        start_time = time.time()

        # Ensure ai-service is in path for worker subprocess (use path from config)
        import sys
        ai_service_root = _worker_config.get('_ai_service_root')
        if ai_service_root and ai_service_root not in sys.path:
            sys.path.insert(0, ai_service_root)

        # Import dependencies in worker (avoid serialization issues)
        from app.ai.descent_ai import DescentAI
        from app.ai.mcts_ai import MCTSAI
        from app.ai.neural_net import encode_move_for_board
        from app.ai.nnue import FEATURE_PLANES, extract_features_from_gamestate, get_board_size
        from app.models import AIConfig
        from app.training.env import RingRiftEnv

        # Conditionally import GumbelMCTSAI (heavy dependencies)
        GumbelMCTSAI = None
        if config.engine == "gumbel":
            from app.ai.gumbel_mcts_ai import GumbelMCTSAI

        # Conditionally import EBMO (with optional online learning wrapper)
        EBMO_AI = None
        EBMOOnlineAI = None
        if config.engine == "ebmo":
            from app.ai.ebmo_ai import EBMO_AI
            if config.ebmo_online_learning:
                from app.training.online_learning import EBMOOnlineAI, EBMOOnlineConfig

        # Create environment
        env = RingRiftEnv(
            board_type=config.board_type,
            num_players=config.num_players,
        )

        # Create AI players (per-worker, not shared)
        ai_players = {}
        for pn in range(1, config.num_players + 1):
            # Create AIConfig for this player
            ai_config = AIConfig(
                difficulty=5,  # Mid-range difficulty for selfplay
                nn_model_id=config.nn_model_id,
                self_play=True,  # Enable exploration for selfplay
                use_neural_net=config.nn_model_id is not None,
            )

            if config.engine == "mcts":
                ai_players[pn] = MCTSAI(
                    player_number=pn,
                    config=ai_config,
                )
            elif config.engine == "gumbel":
                # Gumbel-MCTS needs board_type for move encoding
                # Enable GPU tree acceleration for 177x speedup when CUDA available
                ai_config.use_gpu_tree = True
                ai_config.gpu_tree_eval_mode = "hybrid"  # Balance speed and quality
                ai_config.gumbel_simulation_budget = config.gumbel_simulations
                ai_config.gumbel_num_sampled_actions = config.gumbel_top_k
                ai_players[pn] = GumbelMCTSAI(
                    player_number=pn,
                    config=ai_config,
                    board_type=config.board_type,
                )
            elif config.engine == "ebmo":
                # EBMO uses gradient descent on action embeddings
                base_ai = EBMO_AI(
                    player_number=pn,
                    config=ai_config,
                )
                # Wrap with online learning if enabled
                if config.ebmo_online_learning and EBMOOnlineAI is not None:
                    online_config = EBMOOnlineConfig(
                        learning_rate=config.ebmo_online_lr,
                        buffer_size=config.ebmo_online_buffer_size,
                    )
                    ai_players[pn] = EBMOOnlineAI(
                        player_number=pn,
                        config=ai_config,
                        model_path=None,  # Share network from base_ai
                        enable_online_learning=True,
                        online_config=online_config,
                    )
                    # Share the network from the base AI
                    if hasattr(base_ai, 'network') and hasattr(ai_players[pn], 'learner'):
                        ai_players[pn].learner.network = base_ai.network
                else:
                    ai_players[pn] = base_ai
            else:
                ai_players[pn] = DescentAI(
                    player_number=pn,
                    config=ai_config,
                )

        # Seed RNG
        game_seed = base_seed + game_idx if base_seed is not None else None
        if game_seed is not None:
            random.seed(game_seed)
            np.random.seed(game_seed & 0xFFFFFFFF)
            for ai in ai_players.values():
                if hasattr(ai, 'seed'):
                    ai.seed(game_seed)

        # Play game
        state = env.reset(seed=game_seed)
        game_history = []
        state_history = []
        done = False

        # Apply opening book if enabled
        move_count = 0
        if config.use_opening_book and random.random() < config.opening_book_prob:
            board_type_str = (
                config.board_type.value
                if hasattr(config.board_type, 'value')
                else str(config.board_type)
            )
            opening_book = _get_opening_book(
                board_type=board_type_str,
                num_players=config.num_players,
                min_openings=config.opening_book_min_openings,
            )
            if opening_book is not None:
                opening = opening_book.sample_opening()
                if opening is not None:
                    state, _, moves_applied = _apply_opening_to_state(env, opening)
                    move_count = moves_applied
                    status_str = str(getattr(state, "game_status", "")).lower()
                    if getattr(state, "winner", None) is not None or "completed" in status_str:
                        done = True
                    logger.debug(
                        f"Game {game_idx}: Applied {moves_applied} opening moves "
                        f"from {opening.opening_id}"
                    )

        while not done and move_count < config.max_moves:
            current_player = state.current_player

            # Get AI move
            ai = ai_players.get(current_player)
            if ai is None:
                break

            # Calculate temperature for this move (higher early in game for exploration)
            if config.use_temperature_decay:
                # Use advanced temperature scheduling if configured
                if config.temperature_schedule != "linear":
                    try:
                        from app.training.temperature_scheduling import create_scheduler
                        if not hasattr(config, '_temp_scheduler'):
                            config._temp_scheduler = create_scheduler(
                                config.temperature_schedule,
                                initial_temp=config.opening_temperature,
                                final_temp=config.temperature,
                                decay_end_move=config.move_temp_threshold * 2
                            )
                        temp = config._temp_scheduler.get_temperature(move_count, state)
                    except ImportError:
                        # Fallback to linear
                        if move_count < config.move_temp_threshold:
                            progress = move_count / config.move_temp_threshold
                            temp = config.opening_temperature * (1 - progress) + config.temperature * progress
                        else:
                            temp = config.temperature
                else:
                    # Default linear interpolation
                    if move_count < config.move_temp_threshold:
                        progress = move_count / config.move_temp_threshold
                        temp = config.opening_temperature * (1 - progress) + config.temperature * progress
                    else:
                        temp = config.temperature
            else:
                temp = config.temperature

            # Apply temperature to AI if supported
            if hasattr(ai, 'temperature'):
                ai.temperature = temp
            if hasattr(ai, 'config') and hasattr(ai.config, 'temperature'):
                ai.config.temperature = temp

            # Get move and value
            move = ai.select_move(state)
            if move is None:
                break
            root_value = 0.0
            if hasattr(ai, 'last_root_value'):
                root_value = ai.last_root_value

            # Get policy distribution (soft targets for training)
            policy_by_idx: dict[int, float] = {}
            if config.engine == "gumbel" and hasattr(ai, 'get_visit_distribution'):
                # Gumbel-MCTS: use visit-count-based soft policy targets
                moves, probs = ai.get_visit_distribution()
                for mv, prob in zip(moves, probs, strict=False):
                    prob_f = float(prob)
                    if not math.isfinite(prob_f) or prob_f <= 0.0:
                        continue
                    idx = encode_move_for_board(mv, state.board)
                    if idx >= 0:  # Valid move encoding
                        policy_by_idx[idx] = policy_by_idx.get(idx, 0.0) + prob_f
            elif hasattr(ai, 'last_root_policy') and ai.last_root_policy:
                # Standard MCTS/Descent: use last_root_policy
                for mv, prob in ai.last_root_policy.items():
                    prob_f = float(prob)
                    if not math.isfinite(prob_f) or prob_f <= 0.0:
                        continue
                    idx = encode_move_for_board(mv, state.board)
                    if idx >= 0:  # Valid move encoding
                        policy_by_idx[idx] = policy_by_idx.get(idx, 0.0) + prob_f

            policy_indices = list(policy_by_idx.keys())
            prob_sum = sum(policy_by_idx.values())
            if prob_sum > 0.0:
                policy_values = [val / prob_sum for val in policy_by_idx.values()]
            else:
                policy_values = []

            # Get feature planes using NNUE feature extraction
            # Extract 1D features (spatial + global) and split/reshape
            features_1d = extract_features_from_gamestate(state, current_player)
            board_size = get_board_size(config.board_type)
            num_channels = FEATURE_PLANES  # 12 planes
            spatial_size = num_channels * board_size * board_size
            # Split spatial features from global features before reshaping
            spatial_features = features_1d[:spatial_size]
            current_features = spatial_features.reshape(num_channels, board_size, board_size)

            # Build stacked features with history
            if config.history_length > 0:
                hist_frames = list(state_history[-config.history_length:])
                while len(hist_frames) < config.history_length:
                    hist_frames.insert(0, np.zeros_like(current_features))
                stacked_features = np.concatenate([current_features, *hist_frames], axis=0)

                # Update history
                state_history.append(current_features.copy())
                if len(state_history) > config.history_length:
                    state_history.pop(0)
            else:
                stacked_features = current_features.copy()

            # Get globals
            globals_vec = _get_globals(state, current_player)

            # Count total pieces on board for auxiliary task
            piece_count = _count_pieces(state)

            # Store sample (including effective temperature used for this move)
            game_history.append({
                'features': stacked_features,
                'globals': globals_vec,
                'player': current_player,
                'root_value': root_value,
                'policy_indices': np.array(policy_indices, dtype=np.int64),
                'policy_values': np.array(policy_values, dtype=np.float32),
                'effective_temp': temp,  # Track temperature used for this sample
                'piece_count': piece_count,  # Auxiliary task target
                'move_number': move_count,  # For game_length target
            })

            # Make move
            state, _, done, _ = env.step(move)
            move_count += 1

        # Assign values based on game outcome
        if done and state.winner is not None:
            winner = state.winner
            for sample in game_history:
                player = sample['player']
                if player == winner:
                    sample['final_value'] = 1.0
                else:
                    sample['final_value'] = -1.0
        else:
            # Draw or timeout
            winner = None
            for sample in game_history:
                sample['final_value'] = 0.0

        # EBMO online learning: update networks after game completion
        if config.ebmo_online_learning:
            for ai in ai_players.values():
                if hasattr(ai, 'end_game'):
                    try:
                        ai.end_game(winner)
                        logger.debug(f"Game {game_idx}: EBMO online learning updated")
                    except (RuntimeError, ValueError, TypeError, OSError) as e:
                        logger.warning(f"Game {game_idx}: EBMO online learning failed: {e}")

        # Convert to arrays
        if not game_history:
            return None

        num_samples = len(game_history)
        features = np.stack([s['features'] for s in game_history])
        globals_arr = np.stack([s['globals'] for s in game_history])
        values = np.array([s['final_value'] for s in game_history], dtype=np.float32)
        pol_indices = [s['policy_indices'] for s in game_history]
        pol_values = [s['policy_values'] for s in game_history]
        effective_temps = np.array([s['effective_temp'] for s in game_history], dtype=np.float32)

        # Multi-player values if enabled (populate ALL active player slots)
        values_mp = None
        num_players_arr = None
        if config.multi_player_values:
            values_mp = np.zeros((num_samples, config.max_players), dtype=np.float32)
            num_players_arr = np.full(num_samples, config.num_players, dtype=np.int32)
            if winner is not None:
                active_slots = min(config.num_players, config.max_players)
                outcome_vec = np.full(active_slots, -1.0, dtype=np.float32)
                if 1 <= int(winner) <= active_slots:
                    outcome_vec[int(winner) - 1] = 1.0
                values_mp[:, :active_slots] = outcome_vec

        # Auxiliary task targets (2025-12)
        # Game length: total moves in the game (same for all samples)
        game_length = move_count
        game_lengths = np.full(num_samples, game_length, dtype=np.int32)

        # Piece counts: number of pieces at each sample
        piece_counts = np.array([s['piece_count'] for s in game_history], dtype=np.int32)

        # Outcomes: convert values to class labels (0=loss, 1=draw, 2=win)
        outcomes = np.zeros(num_samples, dtype=np.int64)
        for i, sample in enumerate(game_history):
            val = sample['final_value']
            if val > 0.3:
                outcomes[i] = 2  # Win
            elif val < -0.3:
                outcomes[i] = 0  # Loss
            else:
                outcomes[i] = 1  # Draw

        duration = time.time() - start_time

        return GameResult(
            features=features,
            globals=globals_arr,
            values=values,
            policy_indices=pol_indices,
            policy_values=pol_values,
            values_mp=values_mp,
            num_players=num_players_arr,
            num_samples=num_samples,
            game_idx=game_idx,
            duration_sec=duration,
            effective_temps=effective_temps,
            game_lengths=game_lengths,
            piece_counts=piece_counts,
            outcomes=outcomes,
        )

    except Exception as e:  # noqa: BLE001 - worker process boundary
        logger.warning(f"Game {game_idx} failed: {e}")
        return None


def _get_globals(state, current_player: int) -> np.ndarray:
    """Extract global features from game state."""
    # Simple globals: current player, turn number, etc.
    globals_vec = np.zeros(16, dtype=np.float32)
    globals_vec[0] = current_player / 4.0
    globals_vec[1] = getattr(state, 'turn_number', 0) / 200.0
    return globals_vec


def _count_pieces(state) -> int:
    """Count total pieces (rings) on the board."""
    total = 0
    if hasattr(state, 'board') and hasattr(state.board, 'stacks'):
        for stack in state.board.stacks.values():
            if hasattr(stack, 'rings'):
                total += len(stack.rings)
            elif isinstance(stack, (list, tuple)):
                total += len(stack)
    return total


def generate_dataset_parallel(
    num_games: int = 100,
    output_file: str = "data/dataset_parallel.npz",
    num_workers: int | None = None,
    board_type: BoardType = BoardType.SQUARE8,
    seed: int | None = None,
    max_moves: int = 10000,
    num_players: int = 2,
    history_length: int = 3,
    feature_version: int = 1,
    engine: str = "gumbel",  # GPU-accelerated Gumbel MCTS (177x speedup)
    nn_model_id: str | None = None,
    multi_player_values: bool = False,
    max_players: int = 4,
    graded_outcomes: bool = False,
    progress_callback: Callable | None = None,
    # Gumbel-MCTS specific parameters
    gumbel_simulations: int = 64,
    gumbel_top_k: int = 16,
    gumbel_c_visit: float = 50.0,
    gumbel_c_scale: float = 1.0,
    # Temperature scheduling parameters
    temperature: float = 1.0,
    use_temperature_decay: bool = False,
    opening_temperature: float = 1.5,
    move_temp_threshold: int = 30,
    temperature_schedule: str = "linear",
    # Opening book parameters (prevents mode collapse)
    use_opening_book: bool | None = None,  # Default: check RINGRIFT_USE_OPENING_BOOK env
    opening_book_prob: float = 0.8,
    opening_book_min_openings: int = 100,
    # EBMO online learning parameters
    ebmo_online_learning: bool = False,
    ebmo_online_lr: float = 1e-5,
    ebmo_online_buffer_size: int = 20,
) -> int:
    """
    Generate selfplay data using parallel workers.

    Achieves 4-8x speedup over sequential generation by using multiple
    worker processes, each with its own AI instances.

    Args:
        num_games: Number of games to generate
        output_file: Output path for .npz file
        num_workers: Number of worker processes (default: CPU count)
        board_type: Board type
        seed: Random seed for reproducibility
        max_moves: Max moves per game
        num_players: Number of players
        engine: AI engine type ("descent", "mcts", "gumbel", or "ebmo")
        history_length: Number of history frames to stack in features
        nn_model_id: Neural network model ID for AI
        multi_player_values: Include multi-player value vectors
        max_players: Max players for multi-player values
        graded_outcomes: Use graded outcomes
        progress_callback: Optional callback(completed, total) for progress
        gumbel_simulations: Simulations per move for Gumbel-MCTS
        gumbel_top_k: Top-k actions to consider in sequential halving
        gumbel_c_visit: Visit count exploration constant
        gumbel_c_scale: UCB scale factor
        use_opening_book: Enable opening book for position diversity
        opening_book_prob: Probability to use opening vs fresh start (0.0-1.0)
        opening_book_min_openings: Minimum openings to auto-generate
        ebmo_online_learning: Enable EBMO online learning during games
        ebmo_online_lr: Online learning rate
        ebmo_online_buffer_size: Games to keep in rolling buffer

    Returns:
        Total number of samples generated
    """
    if isinstance(num_games, bool) or not isinstance(num_games, int) or num_games < 0:
        raise ValueError(f"num_games must be a non-negative integer, got {num_games!r}")

    if num_workers is not None and (
        isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 1
    ):
        raise ValueError(f"num_workers must be a positive integer or None, got {num_workers!r}")

    if num_games == 0:
        return 0

    if num_workers is None:
        # Cap default workers to prevent fork bomb on high-core systems (RunPod, Lambda, etc.)
        # Use RINGRIFT_PARALLEL_WORKERS env var to override if needed
        try:
            max_default_workers = max(
                1, int(os.environ.get("RINGRIFT_MAX_DEFAULT_WORKERS", "16"))
            )
        except ValueError:
            max_default_workers = 16
        raw_workers = os.environ.get("RINGRIFT_PARALLEL_WORKERS", "").strip()
        if raw_workers:
            try:
                parsed_workers = int(raw_workers)
            except ValueError:
                parsed_workers = 0
            if parsed_workers >= 1:
                num_workers = parsed_workers
            else:
                num_workers = min(max_default_workers, max(1, mp.cpu_count() - 1))
        else:
            num_workers = min(max_default_workers, max(1, mp.cpu_count() - 1))

        if mp.cpu_count() > max_default_workers:
            logger.info(
                f"[Parallel] Capping workers to {num_workers} (cpu_count={mp.cpu_count()}). "
                f"Set RINGRIFT_PARALLEL_WORKERS to override."
            )

    # Check environment variable for opening book if not explicitly set
    if use_opening_book is None:
        use_opening_book = os.environ.get("RINGRIFT_USE_OPENING_BOOK", "0") == "1"

    logger.info(
        f"Starting parallel selfplay: {num_games} games with {num_workers} workers"
        + (" (opening book enabled)" if use_opening_book else "")
    )

    # Prepare config (serializable)
    config = SelfplayConfig(
        board_type=board_type,
        num_players=num_players,
        max_moves=max_moves,
        engine=engine,
        nn_model_id=nn_model_id,
        multi_player_values=multi_player_values,
        max_players=max_players,
        graded_outcomes=graded_outcomes,
        history_length=history_length,
        feature_version=feature_version,
        gumbel_simulations=gumbel_simulations,
        gumbel_top_k=gumbel_top_k,
        gumbel_c_visit=gumbel_c_visit,
        gumbel_c_scale=gumbel_c_scale,
        temperature=temperature,
        use_temperature_decay=use_temperature_decay,
        move_temp_threshold=move_temp_threshold,
        opening_temperature=opening_temperature,
        temperature_schedule=temperature_schedule,
        use_opening_book=use_opening_book,
        opening_book_prob=opening_book_prob,
        opening_book_min_openings=opening_book_min_openings,
        ebmo_online_learning=ebmo_online_learning,
        ebmo_online_lr=ebmo_online_lr,
        ebmo_online_buffer_size=ebmo_online_buffer_size,
    )
    # Get ai-service root path to pass to workers
    ai_service_root = str(AI_SERVICE_ROOT)

    config_dict = {
        'board_type': config.board_type,
        'num_players': config.num_players,
        'max_moves': config.max_moves,
        'engine': config.engine,
        'nn_model_id': config.nn_model_id,
        'multi_player_values': config.multi_player_values,
        'max_players': config.max_players,
        'graded_outcomes': config.graded_outcomes,
        'history_length': config.history_length,
        'feature_version': config.feature_version,
        'gumbel_simulations': config.gumbel_simulations,
        'gumbel_top_k': config.gumbel_top_k,
        'gumbel_c_visit': config.gumbel_c_visit,
        'gumbel_c_scale': config.gumbel_c_scale,
        'temperature': config.temperature,
        'use_temperature_decay': config.use_temperature_decay,
        'move_temp_threshold': config.move_temp_threshold,
        'opening_temperature': config.opening_temperature,
        'temperature_schedule': config.temperature_schedule,
        'use_opening_book': config.use_opening_book,
        'opening_book_prob': config.opening_book_prob,
        'opening_book_min_openings': config.opening_book_min_openings,
        'ebmo_online_learning': config.ebmo_online_learning,
        'ebmo_online_lr': config.ebmo_online_lr,
        'ebmo_online_buffer_size': config.ebmo_online_buffer_size,
        '_ai_service_root': ai_service_root,  # Path for worker processes
    }

    # Generate game arguments
    base_seed = seed if seed is not None else int(time.time())
    game_args = [(i, base_seed) for i in range(num_games)]

    # Run workers
    results: list[GameResult] = []
    completed = 0
    start_time = time.time()

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_worker_init,
        initargs=(config_dict,),
    ) as executor:
        futures = {executor.submit(_generate_single_game, args): args[0]
                   for args in game_args}

        # Calculate adaptive timeout based on board complexity and player count
        # Base: 300s for square8_2p, scaled up for larger boards and more players
        board_complexity = {
            "square8": 1.0, "hex8": 1.0,
            "square19": 2.0, "hexagonal": 2.5,
        }
        player_multiplier = {2: 1.0, 3: 1.5, 4: 2.0}
        raw_board_type = config_dict.get("board_type", "square8")
        board_type_str = (
            raw_board_type.value
            if hasattr(raw_board_type, "value")
            else str(raw_board_type)
        ).lower()
        num_players = config_dict.get("num_players", 2)
        complexity = board_complexity.get(board_type_str, 1.0)
        player_mult = player_multiplier.get(num_players, 1.0)
        game_timeout = int(300 * complexity * player_mult * 2)  # 2x safety margin
        logger.info(f"[parallel-selfplay] Using {game_timeout}s timeout for {board_type_str}_{num_players}p")

        for future in as_completed(futures):
            game_idx = futures[future]
            try:
                result = future.result(timeout=game_timeout)
                if result is not None:
                    results.append(result)
                completed += 1

                if progress_callback:
                    progress_callback(completed, num_games)

                # Enhanced progress logging with ETA
                progress_interval = max(1, min(50, num_games // 20))
                if completed % progress_interval == 0 or completed == num_games:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    remaining = num_games - completed
                    eta_seconds = remaining / rate if rate > 0 else 0
                    pct = completed / num_games * 100
                    samples_so_far = sum(r.num_samples for r in results)
                    logger.info(
                        "[parallel-selfplay] Game %d/%d (%.1f%%) | %.2f games/s | "
                        "ETA: %.0fs | %d samples so far",
                        completed,
                        num_games,
                        pct,
                        rate,
                        eta_seconds,
                        samples_so_far,
                    )

            except Exception as e:  # noqa: BLE001 - isolate worker future failures
                logger.warning(f"Game {game_idx} failed: {e}")
                completed += 1

    # Aggregate results
    if not results:
        logger.error("No games completed successfully")
        return 0

    # Sort deterministically by game_idx so seeded runs produce identical sample ordering
    results.sort(key=lambda r: r.game_idx)

    total_samples = sum(r.num_samples for r in results)
    elapsed_total = time.time() - start_time
    logger.info(
        "[parallel-selfplay] Completed %d/%d games with %d samples in %.1fs (%.2f games/s)",
        len(results),
        num_games,
        total_samples,
        elapsed_total,
        len(results) / elapsed_total if elapsed_total > 0 else 0,
    )

    # Concatenate all data
    all_features = np.concatenate([r.features for r in results], axis=0)
    all_globals = np.concatenate([r.globals for r in results], axis=0)
    all_values = np.concatenate([r.values for r in results], axis=0)

    # Concatenate sparse policies
    all_pol_indices = []
    all_pol_values = []
    for r in results:
        all_pol_indices.extend(r.policy_indices)
        all_pol_values.extend(r.policy_values)

    # Multi-player values
    all_values_mp = None
    all_num_players = None
    if multi_player_values:
        all_values_mp = np.concatenate([r.values_mp for r in results], axis=0)
        all_num_players = np.concatenate([r.num_players for r in results], axis=0)

    # Concatenate per-sample effective temperatures
    all_effective_temps = np.concatenate([r.effective_temps for r in results], axis=0)

    # Concatenate auxiliary task targets (2025-12)
    all_game_lengths = np.concatenate([r.game_lengths for r in results], axis=0)
    all_piece_counts = np.concatenate([r.piece_counts for r in results], axis=0)
    all_outcomes = np.concatenate([r.outcomes for r in results], axis=0)

    # Save to file atomically
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    save_dict = {
        'features': all_features,
        'globals': all_globals,
        'values': all_values,
        'pol_indices': np.array(all_pol_indices, dtype=object),
        'pol_values': np.array(all_pol_values, dtype=object),
        'policy_encoding': np.asarray("board_aware"),
        'history_length': np.asarray(int(config.history_length)),
        'feature_version': np.asarray(int(config.feature_version)),
        # Per-sample effective temperature (for temperature-aware training)
        'effective_temps': all_effective_temps,
        # Temperature config metadata (for reproducibility/analysis)
        'temp_config': np.array([
            config.temperature,
            config.opening_temperature,
            float(config.move_temp_threshold),
            float(config.use_temperature_decay),
        ], dtype=np.float32),
        # Auxiliary task targets (2025-12)
        'game_lengths': all_game_lengths,
        'piece_counts': all_piece_counts,
        'outcomes': all_outcomes,
    }
    if all_values_mp is not None:
        save_dict['values_mp'] = all_values_mp
        save_dict['num_players'] = all_num_players

    tmp_dir = output_dir if output_dir else "."
    fd, tmp_path = tempfile.mkstemp(prefix=".selfplay_", suffix=".npz", dir=tmp_dir)
    os.close(fd)
    try:
        np.savez_compressed(tmp_path, **save_dict)
        os.replace(tmp_path, output_file)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    logger.info(f"Saved {total_samples} samples to {output_file}")

    return total_samples
