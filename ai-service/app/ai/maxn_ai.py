"""Max-N Minimax AI implementation for RingRift.

Max-N is a multi-player extension of minimax that models each player as
self-interested (maximizing their own score) rather than paranoid (assuming
all opponents collude against us).

Algorithm:
- Each node returns a score vector (one score per player)
- At each node, the current player picks the child that maximizes
  their component of the score vector
- Terminal nodes return the evaluation for all players

This is more realistic than Paranoid for games where opponents act
independently to maximize their own scores.

Note: Classic Max-N does not support alpha-beta pruning, though
shallow pruning techniques exist (not implemented here).

GPU Acceleration (default enabled):
- Leaf position evaluation is batched and run on GPU for 10-50x speedup
- Uses CPU rules engine for full parity (no GPU move generation)
- Automatic fallback to CPU if no GPU available
- Control via RINGRIFT_GPU_MAXN_DISABLE=1 environment variable
- Shadow validation available via RINGRIFT_GPU_MAXN_SHADOW_VALIDATE=1
"""
from __future__ import annotations


import logging
import math
import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import NetworkRequiredError
from ..models import AIConfig, BoardType, GameState, Move
from ..core.zobrist import ZobristHash
from ..rules.multiplier_scoring import uses_multiplier_scoring
from ..rules.mutable_state import MutableGameState
from ..rules.recorded_departure import departed_seats
from .search_state import RulesSearchState
from .bounded_transposition_table import BoundedTranspositionTable
from .heuristic_ai import RACE_VALUE_SCALE, HeuristicAI
from .tt_key import tt_key
from .turn_budget import check_search_cancelled
from .turn_race import scored_value

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

# Most consecutive single-move positions searched without spending depth;
# chains of forced moves can cycle and recursed until RecursionError.
MAX_FORCED_EXTENSIONS = 8
# Most consecutive same-player moves searched without spending depth when
# turn_based_depth=True; prevents RecursionError on cyclic multi-move chains.
MAX_SAME_PLAYER_EXTENSIONS = 16
# The score of a won game; no position in play comes near it.
WON = 100000.0


def _is_non_scalar_sequence(val: Any) -> bool:
    """Return True if val is a 1D+ sequence/tensor (not a 0-d tensor or scalar)."""
    if isinstance(val, (int, float, bool, str, bytes)):
        return False
    ndim = getattr(val, "ndim", None)
    if ndim is not None:
        return int(ndim) > 0
    return hasattr(val, "__iter__") and hasattr(val, "__len__")


def _load_trained_network(
    player_number: int, config: AIConfig, board_type: BoardType | None, num_players: int
) -> tuple[Any, Any]:
    """Load the network a player asked for: (MultiPlayerNNUE, None) or (None, NeuralNetAI).

    ``config.nn_model_id`` names it: an NNUE file or id has "nnue" in its name,
    everything else is a full network. Without a name, 3 and 4 players get the
    board's trained NNUE and 2 players the board's full network.
    """
    wanted = str(getattr(config, "nn_model_id", None) or "").strip()
    is_nnue = "nnue" in os.path.basename(wanted).lower() if wanted else num_players >= 3
    label = wanted or ("the trained NNUE" if is_nnue else "the default network")
    try:
        if board_type is None:
            raise ValueError("the board is unknown")
        if is_nnue:
            return _load_trained_nnue(wanted, board_type, num_players), None

        from .neural_net import NeuralNetAI

        config = config.model_copy(update={"allow_fresh_weights": False})
        return None, NeuralNetAI(player_number, config, board_type=board_type, num_players=num_players)
    except TimeoutError:
        raise
    except Exception as e:
        board = board_type.value if board_type is not None else "unknown board"
        raise NetworkRequiredError(
            f"MaxN/BRS asked for a network ({label}, {board}, {num_players} players) "
            f"and cannot play without it: {e}. Name a trained network with nn_model_id, "
            "or set use_neural_net=False for the hand-written evaluation."
        ) from e


def _load_trained_nnue(wanted: str, board_type: BoardType, num_players: int) -> Any:
    from .nnue import MultiPlayerNNUE, get_nnue_model_path
    from .serving_checkpoint import checkpoint_digest, checkpoint_permitted

    if num_players < 3:
        raise ValueError("the NNUE for MaxN and BRS is for 3 or 4 players")
    path = Path(wanted) if wanted else get_nnue_model_path(board_type, num_players)
    if wanted and not path.exists() and path.name == wanted:
        path = get_nnue_model_path(board_type, num_players, wanted)
    digest = checkpoint_digest(path)
    if digest is None:
        raise FileNotFoundError(f"no such file, or an empty one: {path}")
    if not checkpoint_permitted(path, digest):
        raise ValueError(f"{path} is blocked or does not match its checksum")
    model = MultiPlayerNNUE.from_checkpoint(str(path), board_type=board_type, num_players=num_players)
    if model.num_players != num_players:
        raise ValueError(f"{path} is for {model.num_players} players")
    logger.info("Loaded trained MultiPlayerNNUE from %s", path)
    return model


class _SeatValues:
    """Ask a network for the value of each seat separately."""

    _neural_net: Any
    _multi_player_nnue: Any

    def _nnue_seat_values(self, state: GameState, seats: Iterable[int]) -> dict[int, float] | None:
        """One pass of the 3 or 4 player NNUE per seat, all in one batch.

        Its outputs are not "seat 1, seat 2, ...": training gave them all the same
        target, so each says how good the position is for the seat it was encoded
        for. Minimax averages them as well (nnue._collapse_multiplayer_output).
        A player who left the game has lost (R185). One without rings has not: they
        can still win, for example by territory.
        """
        scores = dict.fromkeys(seats, -100000.0)
        gone = departed_seats(state)
        playing = [seat for seat in scores if seat not in gone]
        if playing:
            values = self._multi_player_nnue.evaluate_batch([state] * len(playing), playing)
            scores.update(zip(playing, (values.mean(dim=1) * 100.0).tolist(), strict=True))
        return scores if all(math.isfinite(v) for v in scores.values()) else None

    def _has_seat_values(self) -> bool:
        return getattr(self._neural_net, "per_player_value_heads_trained", False) is True

    def _seat_values(self, state: GameState, seats: Any) -> dict[int, float] | None:
        scores = {}
        for seat in seats:
            values, _ = self._neural_net.evaluate_batch([state], value_head=seat - 1)
            scores[seat] = float(values[0]) * 100.0
        return scores if all(math.isfinite(v) for v in scores.values()) else None


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default

# Environment variable controls
_GPU_MAXN_DISABLE = os.environ.get("RINGRIFT_GPU_MAXN_DISABLE", "").lower() in (
    "1", "true", "yes", "on"
)
_GPU_MAXN_SHADOW_VALIDATE = os.environ.get("RINGRIFT_GPU_MAXN_SHADOW_VALIDATE", "").lower() in (
    "1", "true", "yes", "on"
)


class MaxNAI(_SeatValues, HeuristicAI):
    """AI using Max-N search for multiplayer games.

    Max-N assumes each player maximizes their own score independently,
    which is more realistic than Paranoid search when opponents don't
    coordinate against you.

    The evaluation function returns a score vector where each element
    represents how good the position is for that player.

    GPU Acceleration (default enabled):
        - Batch evaluates leaf positions on GPU for 10-50x speedup
        - Full rule parity via CPU rules engine (only evaluation is GPU)
        - Automatic fallback to CPU if GPU unavailable
        - Control: RINGRIFT_GPU_MAXN_DISABLE=1 to disable
        - Shadow validation: RINGRIFT_GPU_MAXN_SHADOW_VALIDATE=1 to enable parity checks

    Neural Network Evaluation (optional, Dec 2025):
        - Set use_neural_net=True in AIConfig to enable
        - Uses per-player value heads from full NN or NNUE
        - Stops with NetworkRequiredError if the network is unavailable; only the
          live service plays on without it (require_trained_network = False)
        - Control: RINGRIFT_MAXN_USE_NEURAL_NET=1 to force enable
    """

    # A player that asks for a network gets trained weights or stops. The live
    # service alone switches this off (app.main._create_ai_for_request).
    require_trained_network: bool = True

    def __init__(self, player_number: int, config: AIConfig) -> None:
        super().__init__(player_number, config)
        self.transposition_table: BoundedTranspositionTable = (
            BoundedTranspositionTable(max_entries=50000)  # Smaller - no pruning
        )
        self.zobrist: ZobristHash = ZobristHash()
        self.start_time: float = 0.0
        self.time_limit: float = 0.0
        self.nodes_visited: int = 0

        # Cache number of players (detected on first call)
        self._num_players: int | None = None

        # GPU acceleration state (lazy initialized)
        self._gpu_enabled: bool = not _GPU_MAXN_DISABLE
        self._gpu_available: bool | None = None  # None = not yet checked
        self._gpu_device: torch.device | None = None
        self._gpu_evaluator: Any | None = None  # GPUHeuristicEvaluator

        # Leaf buffer for batched GPU evaluation
        # Stores (immutable_state, state_hash) - immutable to avoid mutation during search
        self._leaf_buffer: list[tuple[GameState, int]] = []
        self._leaf_results: dict[int, dict[int, float]] = {}  # hash -> {player: score}
        self._gpu_batch_size: int = getattr(config, 'gpu_batch_size', 64)
        self._gpu_min_batch: int = getattr(config, 'gpu_min_batch', 4)

        # Board configuration (detected on first call)
        self._board_size: int | None = None
        self._board_type: BoardType | None = None

        # Shadow validation for GPU/CPU parity checking
        self._shadow_validator: Any | None = None
        if _GPU_MAXN_SHADOW_VALIDATE:
            self._init_shadow_validator()

        # Neural network evaluation support (Dec 2025 - Phase 2)
        # Enables using Full NN or NNUE for position evaluation
        nn_env = os.environ.get("RINGRIFT_MAXN_USE_NEURAL_NET", "").lower() in (
            "1", "true", "yes", "on"
        )
        self.use_neural_net: bool = getattr(config, 'use_neural_net', False) or nn_env
        self._neural_net: Any | None = None  # NeuralNetAI (lazy loaded)
        self._nnue_evaluator: Any | None = None  # RingRiftNNUEWithPolicy (lazy loaded)
        self._multi_player_nnue: Any | None = None  # MultiPlayerNNUE (lazy loaded)
        self._nn_initialized: bool = False

        # Turn-based depth and branching optimization (Dec 2025)
        # Turn-based depth counts by player changes, not individual moves
        self.turn_based_depth: bool = getattr(config, 'turn_based_depth', True)
        # Max moves to consider at each node (None = all moves)
        self.max_branching_factor: int | None = getattr(config, 'max_branching_factor', None)
        # Skip search for single-move positions (forced moves)
        self.forced_move_extension: bool = getattr(config, 'forced_move_extension', True)

        # Only adopt a depth iteration's move if every root move was searched at
        # that depth, and order root moves by the previous depth's scores.
        # Control: RINGRIFT_MAXN_COMPLETED_DEPTH=1 (default off).
        self.completed_depth_only: bool = os.environ.get(
            "RINGRIFT_MAXN_COMPLETED_DEPTH", ""
        ).lower() in ("1", "true", "yes", "on")
        # Ply-depth mode (only used when completed_depth_only is on): depth counts plies,
        # interior nodes with >=2 plies left search only the top-k moves ranked by a
        # one-ply static evaluation, root moves beyond depth 2 are limited to the top-R
        # of the previous depth, and iterative deepening may go to ply_max_depth.
        self.ply_interior_k: int = _env_int("RINGRIFT_MAXN_PLY_K", 3)
        self.ply_root_r: int = _env_int("RINGRIFT_MAXN_PLY_R", 4)
        self.ply_root_r2: int = _env_int("RINGRIFT_MAXN_PLY_R2", 30)  # depth-2 root cap, 0 = all
        self.ply_max_depth: int = _env_int("RINGRIFT_MAXN_PLY_MAXD", 8)
        self.ply_cache_on: bool = _env_int("RINGRIFT_MAXN_PLY_CACHE", 1) != 0
        self._ply_cache: dict[Any, dict[int, float]] = {}
        self.ply_cache_hits: int = 0
        self.ply_static_evals: int = 0
        # Diagnostic only: the line (tuple of (mover, is_free_forced_move)) traversed below the
        # node that last returned from _maxn_search_ply; never read by the search itself.
        self._ply_line: tuple = ()
        self._time_aborted: bool = False
        # Diagnostics of the last select_move (always recorded, behaviour-neutral);
        # `_root_trace` (list or None) additionally logs every root move result.
        self.last_search_stats: dict[str, Any] = {}
        self._root_trace: list | None = None

        logger.debug(
            f"MaxNAI(player={player_number}, difficulty={config.difficulty}, "
            f"gpu_enabled={self._gpu_enabled}, use_neural_net={self.use_neural_net}, "
            f"turn_based_depth={self.turn_based_depth})"
        )

    def _get_max_depth(self) -> int:
        """Get maximum search depth based on difficulty.

        Max-N is more expensive than alpha-beta (no pruning), so use
        shallower depths for equivalent difficulty.
        """
        if self.config.difficulty >= 9:
            return 4
        elif self.config.difficulty >= 7:
            return 3
        elif self.config.difficulty >= 4:
            return 2
        else:
            return 1

    # =========================================================================
    # GPU Acceleration Methods
    # =========================================================================

    def _ensure_gpu_initialized(self) -> bool:
        """Lazily initialize GPU resources. Returns True if GPU available."""
        if self._gpu_available is not None:
            return self._gpu_available

        if not self._gpu_enabled:
            self._gpu_available = False
            logger.debug("MaxNAI: GPU disabled via environment variable")
            return False

        try:
            from .gpu_batch import get_device

            self._gpu_device = get_device(prefer_gpu=True)
            self._gpu_available = self._gpu_device.type in ('cuda', 'mps')

            if self._gpu_available:
                # Note: Using full-parity 49-feature GPU heuristic (evaluate_positions_batch)
                # instead of simplified GPUHeuristicEvaluator for CPU parity
                logger.info(
                    f"MaxNAI: GPU acceleration enabled on {self._gpu_device} "
                    f"(full 49-feature parity, batch_size={self._gpu_batch_size})"
                )
            else:
                logger.info(
                    f"MaxNAI: No GPU available (device={self._gpu_device.type}), "
                    "using CPU evaluation"
                )
        except TimeoutError:
            raise
        except Exception as e:
            logger.warning(f"MaxNAI: GPU initialization failed, using CPU: {e}")
            self._gpu_available = False

        return self._gpu_available

    def _detect_board_config(self, game_state: GameState) -> None:
        """Detect board configuration from first game state."""
        if self._board_type is not None:
            return

        self._board_type = game_state.board_type
        self._num_players = len(game_state.players)

        # Map board type to size
        board_size_map = {
            BoardType.SQUARE8: 8,
            BoardType.HEX8: 9,
            BoardType.SQUARE19: 19,
            BoardType.HEXAGONAL: 25,
        }
        self._board_size = board_size_map.get(self._board_type, 8)

        logger.debug(
            f"MaxNAI: Detected board={self._board_type}, "
            f"size={self._board_size}, players={self._num_players}"
        )

    def _init_shadow_validator(self) -> None:
        """Initialize shadow validator for GPU/CPU parity checking."""
        try:
            from .shadow_validation import ShadowValidator
            self._shadow_validator = ShadowValidator(
                sample_rate=0.05,  # 5% of evaluations
                threshold=0.01,   # 1% max divergence (higher tolerance for float diffs)
                halt_on_threshold=False,  # Log warnings but don't halt
            )
            logger.info("MaxNAI: Shadow validation enabled for GPU/CPU parity")
        except Exception as e:
            logger.warning(f"MaxNAI: Shadow validator init failed: {e}")
            self._shadow_validator = None

    def _clear_leaf_buffer(self) -> None:
        """Clear leaf buffer and results for new search."""
        self._leaf_buffer.clear()
        self._leaf_results.clear()

    def _flush_leaf_buffer(self) -> None:
        """GPU batch-evaluate all buffered leaf positions for all players.

        This is the core GPU acceleration: instead of evaluating each position
        individually with CPU heuristics, we batch them for parallel GPU evaluation.

        Uses the full 49-feature GPU heuristic (evaluate_positions_batch) for
        CPU parity, rather than the simplified GPUHeuristicEvaluator.
        """
        if not self._leaf_buffer or not self._gpu_available:
            return

        try:
            check_search_cancelled()
            from .gpu_parallel_games import BatchGameState
            from .gpu_heuristic import evaluate_positions_batch
            from .heuristic_weights import get_weights_for_player_count

            # States are already immutable (converted when added to buffer)
            immutable_states = [state for state, _ in self._leaf_buffer]
            hashes = [h for _, h in self._leaf_buffer]

            # Create BatchGameState for full-parity evaluation
            batch_state = BatchGameState.from_game_states(
                immutable_states,
                device=self._gpu_device,
            )

            # Get weights for current player count (uses CMA-ES optimized weights)
            num_players = self._num_players or 2
            weights = get_weights_for_player_count(num_players)

            # Full 49-feature GPU evaluation - returns (batch_size, num_players+1) tensor
            scores_tensor = evaluate_positions_batch(batch_state, weights)

            # Store results indexed by state hash
            for i, state_hash in enumerate(hashes):
                player_scores: dict[int, float] = {}
                for player_num in range(1, num_players + 1):
                    player_scores[player_num] = float(scores_tensor[i, player_num].item())
                self._leaf_results[state_hash] = player_scores

            # Shadow validation if enabled
            if self._shadow_validator is not None:
                self._validate_batch(immutable_states, hashes)

            logger.debug(f"MaxNAI: GPU batch evaluated {len(self._leaf_buffer)} leaves (full parity)")

        except TimeoutError:
            raise
        except Exception as e:
            logger.warning(f"MaxNAI: GPU batch flush failed, falling back to CPU: {e}")
            import traceback
            logger.debug(f"MaxNAI: Traceback: {traceback.format_exc()}")
            # Fall back to CPU evaluation for this batch
            for state, state_hash in self._leaf_buffer:
                check_search_cancelled()
                mutable = RulesSearchState.from_immutable(state, self.rules_engine)
                self._leaf_results[state_hash] = self._evaluate_all_players_cpu(mutable)

        finally:
            self._leaf_buffer.clear()

    def _validate_batch(
        self,
        states: list[GameState],
        hashes: list[int],
    ) -> None:
        """Validate GPU results against CPU for a sample of positions."""
        if self._shadow_validator is None:
            return

        import random
        sample_rate = 0.05  # Check 5% of batch

        for _i, (state, state_hash) in enumerate(zip(states, hashes, strict=False)):
            if random.random() > sample_rate:
                continue

            # Get GPU result
            gpu_result = self._leaf_results.get(state_hash, {})

            # Compute CPU result
            mutable = RulesSearchState.from_immutable(state, self.rules_engine)
            cpu_result = self._evaluate_all_players_cpu(mutable)

            # Check for significant divergence (> 1% relative difference)
            for player_num in gpu_result:
                gpu_score = gpu_result.get(player_num, 0.0)
                cpu_score = cpu_result.get(player_num, 0.0)

                if abs(cpu_score) > 0.01:  # Avoid division by zero
                    divergence = abs(gpu_score - cpu_score) / abs(cpu_score)
                    if divergence > 0.01:  # 1% tolerance
                        logger.warning(
                            f"MaxNAI: GPU/CPU eval divergence for player {player_num}: "
                            f"GPU={gpu_score:.2f}, CPU={cpu_score:.2f} ({divergence:.1%})"
                        )

    def _evaluate_all_players_cpu(self, state: MutableGameState) -> dict[int, float]:
        """CPU fallback for evaluating position for all players."""
        # Check for terminal state
        if state.is_game_over():
            winner = state.get_winner()
            scores = {}
            for p in range(1, (self._num_players or 2) + 1):
                if winner == p:
                    scores[p] = 100000.0
                elif winner is not None:
                    scores[p] = -100000.0
                else:
                    scores[p] = 0.0
            return scores

        # Use heuristic evaluation for each player's perspective
        immutable = state.to_immutable()
        if self.config.race_scoring and self._num_players == 2:
            value = scored_value(self, immutable)
            if value is not None:  # one side's gain is the other's loss
                mine = RACE_VALUE_SCALE * value
                return {self.player_number: mine, 3 - self.player_number: -mine}
        scores = {}
        original_player = self.player_number

        try:
            for p in range(1, (self._num_players or 2) + 1):
                self.player_number = p
                scores[p] = self.evaluate_position(immutable)
        finally:
            # Always restore original player even if evaluation raises
            self.player_number = original_player
        return scores

    def _ensure_nn_initialized(self) -> bool:
        """Lazily initialize neural network resources. Returns True if NN available."""
        if self._nn_initialized:
            return (
                self._neural_net is not None
                or self._nnue_evaluator is not None
                or self._multi_player_nnue is not None
            )

        self._nn_initialized = True

        if not self.use_neural_net:
            return False

        num_players = self._num_players or 2
        if self.require_trained_network:
            try:
                self._multi_player_nnue, self._neural_net = _load_trained_network(
                    self.player_number, self.config, self._board_type, num_players
                )
            except NetworkRequiredError:
                self._nn_initialized = False  # the next move must stop as well
                raise
            return True

        load_trained_nnue = os.environ.get("RINGRIFT_MAXN_LOAD_TRAINED_NNUE") == "1"

        # For multiplayer (3+), prefer MultiPlayerNNUE for true per-player scores
        if num_players >= 3 and self._board_type is not None:
            try:
                from .nnue import MultiPlayerNNUE, get_nnue_model_path
                if load_trained_nnue:
                    model_path = get_nnue_model_path(self._board_type, num_players)
                    if not model_path.exists():
                        raise FileNotFoundError(
                            f"Trained MultiPlayerNNUE checkpoint not found: {model_path}"
                        )
                    loaded = MultiPlayerNNUE.from_checkpoint(
                        str(model_path),
                        board_type=self._board_type,
                        num_players=num_players,
                    )
                    if loaded.num_players != num_players:
                        raise ValueError(
                            f"Checkpoint {model_path} has {loaded.num_players} outputs, "
                            f"expected {num_players}"
                        )
                    self._multi_player_nnue = loaded
                    logger.info(
                        f"MaxNAI: Loaded trained MultiPlayerNNUE from {model_path} "
                        f"for {num_players}p board_type={self._board_type.value}"
                    )
                    return True
                self._multi_player_nnue = MultiPlayerNNUE(
                    num_players=num_players,
                    board_type=self._board_type,
                    hidden_dim=256,
                    num_hidden_layers=2,
                )
                logger.info(
                    f"MaxNAI: Loaded MultiPlayerNNUE for {num_players}p "
                    f"board_type={self._board_type.value}"
                )
                return True
            except (ImportError, ModuleNotFoundError, RuntimeError, FileNotFoundError, OSError, ValueError) as e:
                logger.debug(f"MaxNAI: Could not load MultiPlayerNNUE: {e}")

        # Try to load Full NN
        try:
            from .neural_net import NeuralNetAI
            self._neural_net = NeuralNetAI(self.player_number, self.config)
            logger.info(
                f"MaxNAI: Loaded Full NN for player {self.player_number}"
            )
            return True
        except (ImportError, ModuleNotFoundError, RuntimeError, FileNotFoundError, OSError) as e:
            logger.debug(f"MaxNAI: Could not load Full NN: {e}")

        # Fall back to NNUE (scalar output, will be converted to per-player).
        # Under RINGRIFT_MAXN_LOAD_TRAINED_NNUE=1, do not construct random untrained weights.
        if not load_trained_nnue:
            try:
                from .nnue_policy import RingRiftNNUEWithPolicy
                if self._board_type is not None:
                    self._nnue_evaluator = RingRiftNNUEWithPolicy(
                        board_type=self._board_type,
                        hidden_dim=128,
                        num_hidden_layers=2,
                    )
                    logger.info(
                        f"MaxNAI: Loaded NNUE for board_type={self._board_type.value}"
                    )
                    return True
            except (ImportError, ModuleNotFoundError, RuntimeError, FileNotFoundError, OSError) as e:
                logger.debug(f"MaxNAI: Could not load NNUE: {e}")

        logger.warning("MaxNAI: Neural network requested but not available, using heuristic")
        return False

    def _evaluate_all_players_nn(self, state: MutableGameState) -> dict[int, float] | None:
        """Evaluate position for ALL players using neural network.

        Returns None if NN not available (caller should fall back to heuristic).

        Evaluation priority:
            1. MultiPlayerNNUE - asked once per seat
            2. Full NN - per-player value head
            3. NNUE - single value converted to per-player perspective
        """
        if not self._ensure_nn_initialized():
            return None

        immutable = state.to_immutable()
        num_players = self._num_players or 2

        if self._multi_player_nnue is not None:
            try:
                if self.require_trained_network:
                    return self._nnue_seat_values(immutable, range(1, num_players + 1))
                # Live service only: hands out one pass for the player to move
                from .nnue import extract_features_from_gamestate
                features = extract_features_from_gamestate(immutable, state.current_player)
                per_player_values = self._multi_player_nnue.forward_single(features)
                scores = {}
                for p in range(1, num_players + 1):
                    if p - 1 < len(per_player_values):
                        v = float(per_player_values[p - 1])
                        if not math.isfinite(v):
                            return None
                        # Scale from [-1, 1] to heuristic range [-100, 100]
                        scores[p] = v * 100.0
                    else:
                        scores[p] = 0.0
                return scores
            except (RuntimeError, ValueError, TypeError, AttributeError) as e:
                if self.require_trained_network:
                    raise NetworkRequiredError(f"MaxNAI: the network failed on a position: {e}") from e
                logger.debug(f"MaxNAI: MultiPlayerNNUE evaluation failed: {e}")
                # Fall through to other NN types

        if self._neural_net is not None:
            # Full NN: Get per-player value estimates
            try:
                if self.require_trained_network and self._has_seat_values():
                    return self._seat_values(immutable, range(1, num_players + 1))
                # Use vector value head for multiplayer
                values, _ = self._neural_net.evaluate_batch(
                    [immutable],
                    value_head=None,  # Get all value heads
                )
                if values is not None and len(values) > 0:
                    val = values[0]
                    # If val is a 1D+ vector (multiplayer), extract per-player
                    if _is_non_scalar_sequence(val):
                        scores = {}
                        for p in range(1, num_players + 1):
                            if p - 1 < len(val):
                                v = float(val[p - 1])
                                if not math.isfinite(v):
                                    return None
                                scores[p] = v * 100.0  # Scale to heuristic range
                            else:
                                scores[p] = 0.0
                        return scores
                    else:
                        # Scalar value (including 0-d tensor) - convert to per-player
                        v = float(val.item() if hasattr(val, "item") else val)
                        if not math.isfinite(v):
                            return None
                        scores = {}
                        current_player = state.current_player
                        denom = max(1, num_players - 1)
                        for p in range(1, num_players + 1):
                            if p == current_player:
                                scores[p] = v * 100.0
                            else:
                                scores[p] = -v * 100.0 / denom
                        return scores
            except (RuntimeError, ValueError, TypeError, AttributeError) as e:
                if self.require_trained_network:
                    raise NetworkRequiredError(f"MaxNAI: the network failed on a position: {e}") from e
                logger.debug(f"MaxNAI: NN evaluation failed: {e}")
                return None

        if self._nnue_evaluator is not None:
            # NNUE: Single value, convert to per-player perspective
            try:
                # NNUE evaluates from current player's perspective
                val = self._nnue_evaluator.evaluate(immutable)
                if val is None:
                    return None
                v = float(val.item() if hasattr(val, "item") else val)
                if not math.isfinite(v):
                    return None
                scores = {}
                current_player = state.current_player
                denom = max(1, num_players - 1)
                for p in range(1, num_players + 1):
                    if p == current_player:
                        scores[p] = v * 100.0
                    else:
                        scores[p] = -v * 100.0 / denom
                return scores
            except (RuntimeError, ValueError, TypeError, AttributeError) as e:
                logger.debug(f"MaxNAI: NNUE evaluation failed: {e}")
                return None

        return None

    def select_move(self, game_state: GameState) -> Move | None:
        """Select the best move using Max-N search.

        Returns:
            The move that maximizes this player's score component
            in the resulting score vector.
        """
        check_search_cancelled()
        valid_moves = self.get_valid_moves(game_state)
        if not valid_moves:
            return None

        if len(valid_moves) == 1:
            return valid_moves[0]

        # Detect board configuration and number of players
        self._detect_board_config(game_state)
        if self._num_players is None:
            self._num_players = len(game_state.players)

        # Before the clock starts, and before any move is chosen.
        if self.use_neural_net and self.require_trained_network:
            self._ensure_nn_initialized()

        # Initialize GPU on first use (after board config detected)
        if self._gpu_enabled and self._gpu_available is None:
            self._ensure_gpu_initialized()

        # Initialize search parameters
        self.start_time = time.time()
        if self.config.think_time is not None and self.config.think_time > 0:
            self.time_limit = self.config.think_time / 1000.0
        else:
            self.time_limit = 0.3 + (self.config.difficulty * 0.15)
        self.nodes_visited = 0

        # Clear caches for new search
        self.transposition_table.clear()
        self._clear_leaf_buffer()

        max_depth = self._get_max_depth()
        mutable_state = RulesSearchState.from_immutable(game_state, self.rules_engine)

        best_move = valid_moves[0]

        completed_only = self.completed_depth_only
        if completed_only:
            max_depth = max(max_depth, self.ply_max_depth)
            self._ply_cache = {}
            self.ply_cache_hits = 0
            self.ply_static_evals = 0
        self._time_aborted = False
        depth_log: list[dict[str, Any]] = []
        have_complete = False
        prev_scores: dict[int, float] | None = None  # root index -> score, last full depth
        deepest_complete = 0
        last_complete_pv: dict[str, Any] = self._ply_pv_stats(())
        last_started_depth = 0
        last_started_searched = 0

        if not completed_only:
            prev_scores = self._first_look(mutable_state, valid_moves)
            best_move = valid_moves[max(prev_scores, key=prev_scores.__getitem__)]

        # Iterative deepening
        for depth in range(1, max_depth + 1):
            check_search_cancelled()
            if time.time() - self.start_time > self.time_limit:
                break

            current_best_move = None
            current_best_score = float('-inf')

            root_order = list(range(len(valid_moves)))
            if prev_scores is not None:
                # Stable sort: best previous score first, ties keep original order.
                def _sort_key(i: int) -> float:
                    sc = prev_scores.get(i, float('-inf'))
                    return -sc if math.isfinite(sc) else float('inf')

                root_order.sort(key=_sort_key)
                if not completed_only:
                    pass  # every root move, best first
                elif depth >= 3:
                    root_order = root_order[: max(1, self.ply_root_r)]
                elif depth == 2 and self.ply_root_r2 > 0:
                    root_order = root_order[: self.ply_root_r2]
            n_candidates = len(root_order)

            depth_scores: dict[int, float] = {}
            current_best_line: tuple = ()
            searched = 0
            last_started_depth = depth
            for idx in root_order:
                check_search_cancelled()
                if time.time() - self.start_time > self.time_limit:
                    break
                move = valid_moves[idx]

                undo = mutable_state.make_move(move)
                # As at the nodes below: a move that leaves the turn with us
                # (a placement before its movement) does not use up the depth.
                # It used to, so depth 1 judged positions in the middle of a turn.
                same_turn = (
                    not completed_only
                    and self.turn_based_depth
                    and mutable_state.current_player == game_state.current_player
                )
                try:
                    score_vector = self._maxn_search(mutable_state, depth if same_turn else depth - 1)
                finally:
                    mutable_state.unmake_move(undo)
                if self._time_aborted and searched and not completed_only:
                    break  # cut off: its score cannot be compared with the finished ones

                # Extract our score from the vector
                my_score = score_vector.get(self.player_number, 0.0)
                searched += 1
                depth_scores[idx] = my_score
                if self._root_trace is not None:
                    self._root_trace.append(
                        (depth, idx, my_score, self.nodes_visited, self._time_aborted)
                    )

                if math.isfinite(my_score) and my_score > current_best_score:
                    current_best_score = my_score
                    current_best_move = move
                    if completed_only:
                        current_best_line = (
                            (getattr(move, 'player', self.player_number), False),
                        ) + self._ply_line
                    elif my_score >= WON:
                        break
            last_started_searched = searched

            # Flush any remaining GPU leaf buffer after each depth
            if self._gpu_available:
                self._flush_leaf_buffer()

            won = not completed_only and current_best_score >= WON
            depth_complete = (searched == n_candidates or won) and not self._time_aborted
            if depth_complete:
                deepest_complete = depth
                have_complete = True
                prev_scores = depth_scores
                if completed_only:
                    # PV of this completed depth, retained from the traversal itself.
                    last_complete_pv = self._ply_pv_stats(current_best_line)
            if completed_only:
                # per-depth log (flag on only): lets a harness derive what a smaller
                # budget would have completed from one long run.
                bm_idx = valid_moves.index(current_best_move) if current_best_move is not None else None
                rec = {
                    'depth': depth, 'complete': depth_complete, 'searched': searched,
                    'candidates': n_candidates, 'nodes': self.nodes_visited,
                    't': round(time.time() - self.start_time, 4), 'best_idx': bm_idx,
                }
                if depth_complete and current_best_move is not None:
                    rec.update(last_complete_pv)
                depth_log.append(rec)

            if current_best_move:
                if not completed_only or depth_complete or not have_complete:
                    best_move = current_best_move
            if won or (self._time_aborted and not completed_only):
                break

        self.last_search_stats = {
            'deepest_complete': deepest_complete,
            'last_started_depth': last_started_depth,
            'root_searched_at_last_depth': last_started_searched,
            'root_total': len(valid_moves),
            'nodes': self.nodes_visited,
        }
        if completed_only:
            # last completed depth's record (pv_len 0 if no depth completed)
            self.last_search_stats.update(last_complete_pv)
            self.last_search_stats['depth_log'] = depth_log
            self.last_search_stats['cache_hits'] = self.ply_cache_hits
            self.last_search_stats['static_evals'] = self.ply_static_evals

        # Final flush for any remaining leaves
        if self._gpu_available:
            self._flush_leaf_buffer()

        return best_move

    def _first_look(self, state: MutableGameState, moves: list[Move]) -> dict[int, float]:
        """The position right after each root move, valued for this player: the order for depth 1.

        A depth cut short by the clock then has seen the most promising moves,
        not the first ones the rules list.
        """
        scores: dict[int, float] = {}
        for i, move in enumerate(moves):
            check_search_cancelled()
            if scores and time.time() - self.start_time > self.time_limit / 4:
                break
            undo = state.make_move(move)
            try:
                score = self._evaluate_all_players(state).get(self.player_number, 0.0)
            finally:
                state.unmake_move(undo)
            scores[i] = score if math.isfinite(score) else float('-inf')
        return scores

    def _maxn_search(
        self,
        state: MutableGameState,
        depth: int
    ) -> dict[int, float]:
        """Recursive Max-N search.

        Args:
            state: Current game state (mutable)
            depth: Remaining search depth

        Returns:
            Dictionary mapping player_number -> score
        """
        if self.completed_depth_only:
            return self._maxn_search_ply(state, depth)

        check_search_cancelled()
        self.nodes_visited += 1

        # Time check
        if self.nodes_visited % 500 == 0 and time.time() - self.start_time > self.time_limit:
            self._time_aborted = True
            return self._evaluate_all_players(state)

        # Terminal conditions
        if state.is_game_over() or depth <= 0:
            return self._evaluate_all_players(state)

        # Transposition table lookup
        state_hash = tt_key(state, state.zobrist_hash)
        entry = self.transposition_table.get(state_hash)
        if entry is not None and entry.get('depth', 0) >= depth:
            return entry['scores']

        current_player = state.current_player
        immutable = state.to_immutable()
        valid_moves = self.rules_engine.get_valid_moves(immutable, current_player)

        if not valid_moves:
            return self._evaluate_all_players(state)

        # Forced move extension (Dec 2025): Single move = play without depth cost
        # Capped: chains of single forced moves can cycle (blocked seats
        # passing in turn), which recursed until RecursionError.
        if (
            self.forced_move_extension
            and len(valid_moves) == 1
            and getattr(self, "_forced_ext_chain", 0) < MAX_FORCED_EXTENSIONS
        ):
            undo = state.make_move(valid_moves[0])
            self._forced_ext_chain = getattr(self, "_forced_ext_chain", 0) + 1
            # The bookkeeping step that ends a turn is such a move. While it was
            # free as well, every turn was, and depth 1 searched several turns.
            ends_turn = self.turn_based_depth and state.current_player != current_player
            try:
                result = self._maxn_search(state, depth - 1 if ends_turn else depth)
            finally:
                self._forced_ext_chain -= 1
                state.unmake_move(undo)
            return result

        # Apply max branching factor limit (Dec 2025)
        # On large boards with chain captures, there can be 100,000+ moves.
        # Use heuristic ordering to sample the most promising moves.
        if (
            self.max_branching_factor is not None
            and self.max_branching_factor > 0
            and len(valid_moves) > self.max_branching_factor
        ):
            valid_moves = self._order_moves_for_branching(valid_moves, self.max_branching_factor)

        # Current player picks move that maximizes their own score
        best_scores: dict[int, float] | None = None
        best_my_score = float('-inf')

        for move in valid_moves:
            check_search_cancelled()
            if time.time() - self.start_time > self.time_limit:
                self._time_aborted = True
                break

            player_before = current_player
            undo = state.make_move(move)
            player_after = state.current_player

            # Turn-based depth (Dec 2025): Only decrement when player changes,
            # with a bounded cap so cyclic same-player multi-move chains cannot RecursionError.
            same_player_extended = False
            if (
                self.turn_based_depth
                and player_after == player_before
                and getattr(self, "_same_player_ext_chain", 0) < MAX_SAME_PLAYER_EXTENSIONS
            ):
                next_depth = depth
                same_player_extended = True
                self._same_player_ext_chain = getattr(self, "_same_player_ext_chain", 0) + 1
            else:
                next_depth = depth - 1

            try:
                child_scores = self._maxn_search(state, next_depth)
            finally:
                if same_player_extended:
                    self._same_player_ext_chain -= 1
                state.unmake_move(undo)

            my_score = child_scores.get(current_player, 0.0)
            if math.isfinite(my_score) and my_score > best_my_score:
                best_my_score = my_score
                best_scores = child_scores
                if my_score >= WON:
                    break  # nothing is better than a won game

        if best_scores is None:
            best_scores = self._evaluate_all_players(state)

        # Cache result only if search completed without time abort
        if not self._time_aborted:
            self.transposition_table.put(state_hash, {
                'scores': best_scores,
                'depth': depth
            })

        return best_scores

    # ------------------------------------------------------------------
    # Ply-depth search (RINGRIFT_MAXN_COMPLETED_DEPTH on): depth N = N plies.
    # ------------------------------------------------------------------

    def _ply_eval(self, state: MutableGameState) -> dict[int, float]:
        """Leaf / ordering evaluation, cached by state hash within one decision."""
        if not self.ply_cache_on:
            return self._evaluate_all_players(state)
        key = tt_key(state, state.zobrist_hash)
        hit = self._ply_cache.get(key)
        if hit is not None:
            self.ply_cache_hits += 1
            return hit
        scores = self._evaluate_all_players(state)
        self._ply_cache[key] = scores
        return scores

    def _ply_static_eval(self, state: MutableGameState) -> dict[int, float]:
        """One-ply static evaluation used only to rank moves at interior nodes."""
        self.ply_static_evals += 1
        return self._ply_eval(state)

    def _maxn_search_ply(self, state: MutableGameState, depth: int) -> dict[int, float]:
        """Max-N where every move costs one ply of depth.

        Forced single moves (NO_LINE_ACTION etc.) are still free (capped chain).
        At nodes with >=2 plies left only the top ply_interior_k moves, ranked by a
        one-ply static evaluation for the mover, are searched.
        """
        check_search_cancelled()
        self.nodes_visited += 1

        self._ply_line = ()
        if self.nodes_visited % 500 == 0 and time.time() - self.start_time > self.time_limit:
            self._time_aborted = True
            return self._ply_eval(state)

        if state.is_game_over() or depth <= 0:
            return self._ply_eval(state)

        state_hash = tt_key(state, state.zobrist_hash)
        entry = self.transposition_table.get(state_hash)
        if entry is not None and entry.get('depth', 0) >= depth:
            # line stored by the search that filled the entry, clipped to `depth` plies
            line = []
            plies = 0
            for item in entry.get('line', ()):
                if plies == depth:
                    break
                line.append(item)
                if not item[1]:
                    plies += 1
            self._ply_line = tuple(line)
            return entry['scores']

        current_player = state.current_player
        immutable = state.to_immutable()
        valid_moves = self.rules_engine.get_valid_moves(immutable, current_player)
        if not valid_moves:
            return self._ply_eval(state)

        if (
            self.forced_move_extension
            and len(valid_moves) == 1
            and getattr(self, "_forced_ext_chain", 0) < MAX_FORCED_EXTENSIONS
        ):
            forced_mover = getattr(valid_moves[0], 'player', current_player)
            undo = state.make_move(valid_moves[0])
            self._forced_ext_chain = getattr(self, "_forced_ext_chain", 0) + 1
            try:
                result = self._maxn_search_ply(state, depth)
            finally:
                self._forced_ext_chain -= 1
                state.unmake_move(undo)
            self._ply_line = ((forced_mover, True),) + self._ply_line
            return result

        if (
            self.max_branching_factor is not None
            and self.max_branching_factor > 0
            and len(valid_moves) > self.max_branching_factor
        ):
            valid_moves = self._order_moves_for_branching(valid_moves, self.max_branching_factor)

        k = self.ply_interior_k
        if depth >= 2 and k > 0 and len(valid_moves) > k:
            ranked = []
            for i, mv in enumerate(valid_moves):
                check_search_cancelled()
                if time.time() - self.start_time > self.time_limit:
                    self._time_aborted = True
                    break
                u = state.make_move(mv)
                try:
                    sc = self._ply_static_eval(state).get(current_player, 0.0)
                finally:
                    state.unmake_move(u)
                ranked.append((-sc if math.isfinite(sc) else float('inf'), i))
            if self._time_aborted:
                self._ply_line = ()
                return self._ply_eval(state)
            ranked.sort()
            valid_moves = [valid_moves[i] for _, i in ranked[:k]]

        best_scores: dict[int, float] | None = None
        best_my_score = float('-inf')
        best_move = None
        best_line: tuple = ()
        for move in valid_moves:
            check_search_cancelled()
            if time.time() - self.start_time > self.time_limit:
                self._time_aborted = True
                break
            undo = state.make_move(move)
            try:
                child_scores = self._maxn_search_ply(state, depth - 1)
            finally:
                state.unmake_move(undo)
            my_score = child_scores.get(current_player, 0.0)
            if math.isfinite(my_score) and my_score > best_my_score:
                best_my_score = my_score
                best_scores = child_scores
                best_move = move
                best_line = ((getattr(move, 'player', current_player), False),) + self._ply_line

        if best_scores is None:
            self._ply_line = ()
            return self._ply_eval(state)

        self._ply_line = best_line
        if not self._time_aborted:
            self.transposition_table.put(state_hash, {
                'scores': best_scores, 'depth': depth, 'move': best_move, 'line': best_line,
            })
        return best_scores

    def _ply_pv_stats(self, line: tuple) -> dict[str, Any]:
        """Diagnostics of a principal variation recorded during the search.

        `line` is the sequence of (mover, is_free_forced_move) actually traversed along the
        best line of one completed depth (root move first); nothing is rebuilt from the
        transposition table and no move beyond the searched leaf is added.
        """
        return {
            'pv_len': len(line),
            'pv_has_opp': any(pl != self.player_number for pl, _free in line),
            'pv_players': [pl for pl, _free in line],
            'pv_free': [free for _pl, free in line],
        }

    def _order_moves_for_branching(self, moves: list, limit: int) -> list:
        """Order moves by heuristic priority and return top N for sampling.

        Args:
            moves: List of valid moves
            limit: Maximum moves to return

        Returns:
            Top N moves ordered by priority (captures > attacks > placements)

        Dec 2025: Handles extremely high branching factor scenarios
        (100,000+ chain capture sequences on large boards).
        """
        from app.models.core import MoveType

        # Score moves by type priority
        scored_moves = []
        for move in moves:
            score = 0.0
            move_type = move.get('type') if isinstance(move, dict) else getattr(move, 'type', None)

            # Prioritize captures (most impactful moves)
            if move_type in (MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT,
                            'OVERTAKING_CAPTURE', 'CONTINUE_CAPTURE_SEGMENT'):
                score = 100.0
            # Then attacks/movements
            elif move_type in (MoveType.MOVE_STACK, 'MOVE_STACK'):
                score = 50.0
            # Then placements
            elif move_type in (MoveType.PLACE_RING, 'PLACE_RING'):
                score = 25.0
            # Everything else
            else:
                score = 10.0

            scored_moves.append((score, move))

        # Sort by score descending and take top N
        scored_moves.sort(key=lambda x: x[0], reverse=True)
        return [move for _, move in scored_moves[:limit]]

    def _evaluate_all_players(self, state: MutableGameState) -> dict[int, float]:
        """Evaluate position for ALL players.

        Returns a score vector where each player's score reflects
        how good the position is for them.

        Evaluation priority (Dec 2025):
            1. Neural network (Full NN or NNUE) if use_neural_net=True
            2. GPU heuristic batch evaluation if available
            3. CPU heuristic fallback

        GPU Acceleration:
            When GPU is available, positions are buffered and batch-evaluated
            for 10-50x speedup. Results are cached in transposition table.
            Falls back to CPU evaluation if GPU unavailable.
        """
        # Check for terminal state (always CPU - fast path)
        if state.is_game_over():
            winner = state.get_winner()
            scores = {}
            for p in range(1, (self._num_players or 2) + 1):
                if winner == p:
                    scores[p] = 100000.0
                elif winner is not None:
                    scores[p] = -100000.0
                else:
                    scores[p] = 0.0
            return scores

        state_hash = tt_key(state, state.zobrist_hash)

        # Check if we already have cached GPU results
        if state_hash in self._leaf_results:
            return self._leaf_results[state_hash]

        # Neural network path (Dec 2025 - Phase 2)
        if self.use_neural_net:
            nn_result = self._evaluate_all_players_nn(state)
            if nn_result is not None:
                return nn_result
            if self.require_trained_network:
                raise NetworkRequiredError(
                    f"{type(self).__name__}: the network gave no usable value for a position"
                )
            # Fall through to heuristic if NN unavailable

        # GPU path: buffer for batch evaluation
        if self._gpu_available and not uses_multiplier_scoring(state):
            # Convert to immutable BEFORE adding to buffer (avoid mutation during search)
            immutable_state = state.to_immutable()
            self._leaf_buffer.append((immutable_state, state_hash))

            # If buffer is full, flush to GPU now
            if len(self._leaf_buffer) >= self._gpu_batch_size:
                self._flush_leaf_buffer()
                # Check if result is now available
                if state_hash in self._leaf_results:
                    return self._leaf_results[state_hash]

            # Buffer not full yet - use quick CPU estimate
            # This ensures we always return a valid score
            return self._evaluate_all_players_cpu(state)

        # CPU fallback path
        return self._evaluate_all_players_cpu(state)


class BRSAI(_SeatValues, HeuristicAI):
    """AI using Best-Reply Search (BRS) for multiplayer games.

    BRS is a simplified multi-player search where each player
    plays their greedy best reply. It's essentially multi-player
    1-ply lookahead iterated for a few rounds.

    Much faster than Max-N but less accurate for deep tactical play.

    Neural Network Evaluation (optional, Dec 2025):
        - Set use_neural_net=True in AIConfig to enable
        - Uses Full NN or NNUE for position evaluation
        - Stops with NetworkRequiredError if the network is unavailable; only the
          live service plays on without it (require_trained_network = False)
        - Control: RINGRIFT_BRS_USE_NEURAL_NET=1 to force enable
    """

    # A player that asks for a network gets trained weights or stops. The live
    # service alone switches this off (app.main._create_ai_for_request).
    require_trained_network: bool = True

    def __init__(self, player_number: int, config: AIConfig) -> None:
        super().__init__(player_number, config)
        self.start_time: float = 0.0
        self.time_limit: float = 0.0
        self.nodes_visited: int = 0
        self._num_players: int | None = None
        self._board_type: BoardType | None = None

        # Neural network evaluation support (Dec 2025 - Phase 2)
        nn_env = os.environ.get("RINGRIFT_BRS_USE_NEURAL_NET", "").lower() in (
            "1", "true", "yes", "on"
        )
        self.use_neural_net: bool = getattr(config, 'use_neural_net', False) or nn_env
        self._neural_net: Any | None = None  # NeuralNetAI (lazy loaded)
        self._nnue_evaluator: Any | None = None  # RingRiftNNUEWithPolicy (lazy loaded)
        self._multi_player_nnue: Any | None = None  # MultiPlayerNNUE (lazy loaded)
        self._nn_initialized: bool = False

        # Turn-based depth and branching optimization (Dec 2025)
        # BRS already uses "rounds" which is conceptually turn-based
        # Max moves to consider when finding best reply (None = all moves)
        self.max_branching_factor: int | None = getattr(config, 'max_branching_factor', None)
        # Skip search for single-move positions (forced moves)
        self.forced_move_extension: bool = getattr(config, 'forced_move_extension', True)

        logger.debug(
            f"BRSAI(player={player_number}, difficulty={config.difficulty}, "
            f"use_neural_net={self.use_neural_net}, "
            f"max_branching_factor={self.max_branching_factor})"
        )

    def _get_lookahead_rounds(self) -> int:
        """Get number of BRS rounds based on difficulty."""
        if self.config.difficulty >= 7:
            return 3
        elif self.config.difficulty >= 4:
            return 2
        else:
            return 1

    def _ensure_nn_initialized(self) -> bool:
        """Lazily initialize neural network resources. Returns True if NN available."""
        if self._nn_initialized:
            return (
                self._neural_net is not None
                or self._nnue_evaluator is not None
                or self._multi_player_nnue is not None
            )

        self._nn_initialized = True

        if not self.use_neural_net:
            return False

        num_players = self._num_players or 2
        if self.require_trained_network:
            try:
                self._multi_player_nnue, self._neural_net = _load_trained_network(
                    self.player_number, self.config, self._board_type, num_players
                )
            except NetworkRequiredError:
                self._nn_initialized = False  # the next move must stop as well
                raise
            return True

        load_trained_nnue = os.environ.get("RINGRIFT_MAXN_LOAD_TRAINED_NNUE") == "1"

        # For multiplayer (3+), prefer MultiPlayerNNUE for true per-player scores
        if num_players >= 3 and self._board_type is not None:
            try:
                from .nnue import MultiPlayerNNUE, get_nnue_model_path
                if load_trained_nnue:
                    model_path = get_nnue_model_path(self._board_type, num_players)
                    if not model_path.exists():
                        raise FileNotFoundError(
                            f"Trained MultiPlayerNNUE checkpoint not found: {model_path}"
                        )
                    loaded = MultiPlayerNNUE.from_checkpoint(
                        str(model_path),
                        board_type=self._board_type,
                        num_players=num_players,
                    )
                    if loaded.num_players != num_players:
                        raise ValueError(
                            f"Checkpoint {model_path} has {loaded.num_players} outputs, "
                            f"expected {num_players}"
                        )
                    self._multi_player_nnue = loaded
                    logger.info(
                        f"BRSAI: Loaded trained MultiPlayerNNUE from {model_path} "
                        f"for {num_players}p board_type={self._board_type.value}"
                    )
                    return True
                self._multi_player_nnue = MultiPlayerNNUE(
                    num_players=num_players,
                    board_type=self._board_type,
                    hidden_dim=256,
                    num_hidden_layers=2,
                )
                logger.info(
                    f"BRSAI: Loaded MultiPlayerNNUE for {num_players}p "
                    f"board_type={self._board_type.value}"
                )
                return True
            except (ImportError, ModuleNotFoundError, RuntimeError, FileNotFoundError, OSError, ValueError) as e:
                logger.debug(f"BRSAI: Could not load MultiPlayerNNUE: {e}")

        # Try to load Full NN
        try:
            from .neural_net import NeuralNetAI
            self._neural_net = NeuralNetAI(self.player_number, self.config)
            logger.info(
                f"BRSAI: Loaded Full NN for player {self.player_number}"
            )
            return True
        except (ImportError, ModuleNotFoundError, RuntimeError, FileNotFoundError, OSError) as e:
            logger.debug(f"BRSAI: Could not load Full NN: {e}")

        # Fall back to NNUE (scalar output, will be converted to per-player).
        # Under RINGRIFT_MAXN_LOAD_TRAINED_NNUE=1, do not construct random untrained weights.
        if not load_trained_nnue:
            try:
                from .nnue_policy import RingRiftNNUEWithPolicy
                if self._board_type is not None:
                    self._nnue_evaluator = RingRiftNNUEWithPolicy(
                        board_type=self._board_type,
                        hidden_dim=128,
                        num_hidden_layers=2,
                    )
                    logger.info(
                        f"BRSAI: Loaded NNUE for board_type={self._board_type.value}"
                    )
                    return True
            except (ImportError, ModuleNotFoundError, RuntimeError, FileNotFoundError, OSError) as e:
                logger.debug(f"BRSAI: Could not load NNUE: {e}")

        logger.warning("BRSAI: Neural network requested but not available, using heuristic")
        return False

    def _evaluate_for_me_nn(self, state: MutableGameState) -> float | None:
        """Evaluate position using neural network. Returns None if unavailable.

        Evaluation priority:
            1. MultiPlayerNNUE - asked for this seat
            2. Full NN - per-player value head
            3. NNUE - single value (current player perspective)
        """
        if not self._ensure_nn_initialized():
            return None

        immutable = state.to_immutable()

        if self._multi_player_nnue is not None:
            try:
                if self.require_trained_network:
                    scores = self._nnue_seat_values(immutable, [self.player_number])
                    return None if scores is None else scores[self.player_number]
                # Live service only: hands out one pass for the player to move
                from .nnue import extract_features_from_gamestate
                features = extract_features_from_gamestate(immutable, state.current_player)
                # Use evaluate_for_player to get this player's score directly
                score = float(self._multi_player_nnue.evaluate_for_player(features, self.player_number))
                if not math.isfinite(score):
                    return None
                # Scale from [-1, 1] to heuristic range [-100, 100]
                return score * 100.0
            except (RuntimeError, ValueError, TypeError, AttributeError) as e:
                if self.require_trained_network:
                    raise NetworkRequiredError(f"BRSAI: the network failed on a position: {e}") from e
                logger.debug(f"BRSAI: MultiPlayerNNUE evaluation failed: {e}")
                # Fall through to other NN types

        if self._neural_net is not None:
            try:
                if self.require_trained_network and self._has_seat_values():
                    return self._seat_values(immutable, [self.player_number])[self.player_number]
                values, _ = self._neural_net.evaluate_batch([immutable])
                if values is not None and len(values) > 0:
                    val = values[0]
                    # For multiplayer 1D+ vectors, extract this player's value
                    if _is_non_scalar_sequence(val):
                        idx = self.player_number - 1
                        if 0 <= idx < len(val):
                            v = float(val[idx])
                            if not math.isfinite(v):
                                return None
                            return v * 100.0
                        return None
                    # Scalar value (including 0-d tensor) is from state.current_player's perspective
                    v = float(val.item() if hasattr(val, "item") else val)
                    if not math.isfinite(v):
                        return None
                    if state.current_player == self.player_number:
                        return v * 100.0
                    num_players = self._num_players or 2
                    return -v * 100.0 / max(1, num_players - 1)
            except (RuntimeError, ValueError, TypeError, AttributeError) as e:
                if self.require_trained_network:
                    raise NetworkRequiredError(f"BRSAI: the network failed on a position: {e}") from e
                logger.debug(f"BRSAI: NN evaluation failed: {e}")
                return None

        if self._nnue_evaluator is not None:
            try:
                val = self._nnue_evaluator.evaluate(immutable)
                if val is None:
                    return None
                # NNUE evaluates from state.current_player's perspective
                v = float(val.item() if hasattr(val, "item") else val)
                if not math.isfinite(v):
                    return None
                if state.current_player == self.player_number:
                    return v * 100.0
                num_players = self._num_players or 2
                return -v * 100.0 / max(1, num_players - 1)
            except (RuntimeError, ValueError, TypeError, AttributeError) as e:
                logger.debug(f"BRSAI: NNUE evaluation failed: {e}")
                return None

        return None

    def select_move(self, game_state: GameState) -> Move | None:
        """Select the best move using Best-Reply Search.

        For each candidate move, simulates future rounds where each
        player plays their greedy best response.
        """
        check_search_cancelled()
        valid_moves = self.get_valid_moves(game_state)
        if not valid_moves:
            return None

        if len(valid_moves) == 1:
            return valid_moves[0]

        # Detect number of players and board type
        if self._num_players is None:
            self._num_players = len(game_state.players)
        if self._board_type is None:
            self._board_type = getattr(game_state, 'board_type', None) or getattr(
                game_state.board, 'type', None
            )

        # Before the clock starts, and before any move is chosen.
        if self.use_neural_net and self.require_trained_network:
            self._ensure_nn_initialized()

        # Initialize search parameters
        self.start_time = time.time()
        if self.config.think_time is not None and self.config.think_time > 0:
            self.time_limit = self.config.think_time / 1000.0
        else:
            self.time_limit = 0.2 + (self.config.difficulty * 0.1)
        self.nodes_visited = 0

        rounds = self._get_lookahead_rounds()
        mutable_state = RulesSearchState.from_immutable(game_state, self.rules_engine)

        best_move = valid_moves[0]
        best_score = float('-inf')

        for move in valid_moves:
            check_search_cancelled()
            if time.time() - self.start_time > self.time_limit:
                break

            # Apply my move
            undo = mutable_state.make_move(move)
            try:
                # Simulate future rounds with greedy best replies
                final_score = self._simulate_brs_rounds(mutable_state, rounds - 1)
            finally:
                mutable_state.unmake_move(undo)

            if math.isfinite(final_score) and final_score > best_score:
                best_score = final_score
                best_move = move

        return best_move

    def _simulate_brs_rounds(
        self,
        state: MutableGameState,
        remaining_rounds: int
    ) -> float:
        """Simulate BRS rounds with greedy best replies.

        Args:
            state: Current game state (mutable)
            remaining_rounds: Number of rounds to simulate

        Returns:
            Evaluation score for original player after simulation

        Dec 2025 optimizations for high branching factor:
        - Forced move extension: single-move positions don't consume a round
        - Max branching factor: limit moves evaluated when finding best reply
        - Turn-based round counting: only decrement when player changes
        """
        check_search_cancelled()
        self.nodes_visited += 1

        if remaining_rounds <= 0 or state.is_game_over():
            return self._evaluate_for_me(state)

        # Each player plays their best reply in turn order
        current_player = state.current_player
        immutable = state.to_immutable()
        valid_moves = self.rules_engine.get_valid_moves(immutable, current_player)

        if not valid_moves:
            return self._evaluate_for_me(state)

        # Forced move extension (Dec 2025): If only one legal move, play it
        # without consuming a round. This accelerates forced phase sequences.
        if (
            self.forced_move_extension
            and len(valid_moves) == 1
            and getattr(self, "_forced_ext_chain", 0) < MAX_FORCED_EXTENSIONS
        ):
            move = valid_moves[0]
            undo = state.make_move(move)
            player_after = state.current_player
            # Don't decrement round if player didn't change (still same player's turn)
            next_rounds = remaining_rounds if player_after == current_player else remaining_rounds - 1
            self._forced_ext_chain = getattr(self, "_forced_ext_chain", 0) + 1
            try:
                result = self._simulate_brs_rounds(state, next_rounds)
            finally:
                self._forced_ext_chain -= 1
                state.unmake_move(undo)
            return result

        # Apply max branching factor limit (Dec 2025)
        # On large boards with chain captures, there can be 100,000+ moves.
        # We sample the most promising moves based on quick heuristic ordering.
        moves_to_evaluate = valid_moves
        if (
            self.max_branching_factor is not None
            and self.max_branching_factor > 0
            and len(valid_moves) > self.max_branching_factor
        ):
            # Order moves by quick heuristic (captures first, then by type)
            moves_to_evaluate = self._order_moves_for_sampling(
                valid_moves, state, self.max_branching_factor
            )

        # Find greedy best move for current player
        best_move = None
        best_score = float('-inf')

        for move in moves_to_evaluate:
            check_search_cancelled()
            if time.time() - self.start_time > self.time_limit:
                break

            undo = state.make_move(move)

            # Evaluate from current player's perspective (always restore state & player_number)
            temp_player = self.player_number
            try:
                self.player_number = current_player
                score = self._evaluate_for_me(state)
            finally:
                self.player_number = temp_player
                state.unmake_move(undo)

            if math.isfinite(score) and score > best_score:
                best_score = score
                best_move = move

        if best_move is None:
            return self._evaluate_for_me(state)

        # Apply best reply and continue (cap same-player extensions against RecursionError)
        undo = state.make_move(best_move)
        player_after = state.current_player
        same_player_extended = False
        if (
            player_after == current_player
            and getattr(self, "_same_player_ext_chain", 0) < MAX_SAME_PLAYER_EXTENSIONS
        ):
            next_rounds = remaining_rounds
            same_player_extended = True
            self._same_player_ext_chain = getattr(self, "_same_player_ext_chain", 0) + 1
        else:
            next_rounds = remaining_rounds - 1
        try:
            result = self._simulate_brs_rounds(state, next_rounds)
        finally:
            if same_player_extended:
                self._same_player_ext_chain -= 1
            state.unmake_move(undo)

        return result

    def _order_moves_for_sampling(
        self,
        moves: list,
        state: MutableGameState,
        limit: int
    ) -> list:
        """Order moves by heuristic priority and return top N for sampling.

        Args:
            moves: List of valid moves
            state: Current game state
            limit: Maximum moves to return

        Returns:
            Top N moves ordered by priority (captures > attacks > placements)
        """
        from app.models.core import MoveType

        # Score moves by type priority
        scored_moves = []
        for move in moves:
            score = 0.0
            move_type = move.get('type') if isinstance(move, dict) else getattr(move, 'type', None)

            # Prioritize captures (most impactful moves)
            if move_type in (MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT,
                            'OVERTAKING_CAPTURE', 'CONTINUE_CAPTURE_SEGMENT'):
                score = 100.0
            # Then attacks/movements
            elif move_type in (MoveType.MOVE_STACK, 'MOVE_STACK'):
                score = 50.0
            # Then placements
            elif move_type in (MoveType.PLACE_RING, 'PLACE_RING'):
                score = 25.0
            # Everything else
            else:
                score = 10.0

            scored_moves.append((score, move))

        # Sort by score descending and take top N
        scored_moves.sort(key=lambda x: x[0], reverse=True)
        return [move for _, move in scored_moves[:limit]]

    def _evaluate_for_me(self, state: MutableGameState) -> float:
        """Evaluate position from this AI's perspective.

        Evaluation priority (Dec 2025):
            1. Neural network (Full NN or NNUE) if use_neural_net=True
            2. Heuristic evaluation fallback
        """
        if state.is_game_over():
            winner = state.get_winner()
            if winner == self.player_number:
                return 100000.0
            elif winner is not None:
                return -100000.0
            return 0.0

        # Neural network path (Dec 2025 - Phase 2)
        if self.use_neural_net:
            nn_result = self._evaluate_for_me_nn(state)
            if nn_result is not None:
                return nn_result
            if self.require_trained_network:
                raise NetworkRequiredError(
                    f"{type(self).__name__}: the network gave no usable value for a position"
                )
            # Fall through to heuristic if NN unavailable

        immutable = state.to_immutable()
        return self.evaluate_position(immutable)
