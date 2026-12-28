"""MCTS AI implementation for RingRift.

This module implements a Monte Carlo Tree Search (MCTS) agent used by the
Python AI service. It supports both immutable (legacy) and mutable
make/unmake search modes, gated by ``config.use_incremental_search``.

When incremental search is enabled (default: off, since the make/unmake
phase model is simplified and lost 21-36 at level 7), :class:`MCTSAI` operates
on :class:`MutableGameState` and a lightweight node representation to
reduce allocation overhead. The legacy path uses full :class:`GameState`
clones for backwards‑compatible behaviour and debugging.

Device selection:
    - Full-rules search uses CPU rules and optional neural inference.
    - Only incremental square-board rollouts call the GPU heuristic.
    - RINGRIFT_GPU_MCTS_DISABLE disables that heuristic. Use
      RINGRIFT_FORCE_CPU for CPU-only inference comparisons.
"""

from __future__ import annotations

import logging
import math
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import psutil  # Backward-compatible test patch target.

from .inference_evidence import checked_values, record_cnn_forward, record_fallback, record_no_search
from .legal_priors import (
    MIN_LEGAL_POLICY_MASS as _MIN_LEGAL_POLICY_MASS,
    PolicyError,
    checked_policy,
    project_policy,
)
from .mcts_work import current_work
from .turn_budget import active_deadline, decision_expired
from ..models import AIConfig, BoardType, GameState, Move, MoveType
from ..rules.legacy.move_type_aliases import convert_legacy_move_type
from ..rules.multiplier_scoring import uses_multiplier_scoring
from ..rules.mutable_state import MoveUndo, MutableGameState
from ..utils.memory_config import MemoryConfig
from ..utils.torch_utils import ModelCorruptionError
from .bounded_transposition_table import MCTS_TABLES, SharedLimitTable
from .finished_trees import tree_cleaner
from .game_state_utils import infer_num_players
from .multiplayer_value import mover_value_reference, root_value_from_mover_value
from .heuristic_ai import RACE_VALUE_SCALE, HeuristicAI
from .position_history import begin_search, earlier_frames, search_key, time_left
from .tt_key import tt_key
from .mcts_tree import (
    MCTSNode,
    MCTSNodeLite,
    MCTSSearchSupportMixin,
    _EvalBatchIncremental,
    _EvalBatchLegacy,
    _get_cached_nnue_policy,
    _move_key,
    _moves_match,
    _pos_key,
    _pos_seq_key,
)

# Lazy imports for neural network components to avoid loading torch when not needed
# These are only imported when difficulty >= 6 (neural MCTS tiers)
if TYPE_CHECKING:
    from .nnue_policy import RingRiftNNUEWithPolicy

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore

logger = logging.getLogger(__name__)

# Heuristic scores -> [-1, 1] via tanh(score / scale); same scale as
# gumbel_mcts_ai._HEURISTIC_NORMALIZATION_SCALE. Env override for A/B runs.
_HEURISTIC_VALUE_SCALE = float(
    os.environ.get("RINGRIFT_MCTS_HEURISTIC_VALUE_SCALE", "1000") or "1000"
)

# GPU acceleration environment variable controls
_GPU_MCTS_DISABLE = os.environ.get("RINGRIFT_GPU_MCTS_DISABLE", "").lower() in (
    "1", "true", "yes", "on"
)
_GPU_MCTS_SHADOW_VALIDATE = os.environ.get("RINGRIFT_GPU_MCTS_SHADOW_VALIDATE", "").lower() in (
    "1", "true", "yes", "on"
)


class DynamicBatchSizer:
    """Dynamically adjusts MCTS batch size based on available memory.

    This compatibility-local definition keeps existing test patch targets at
    ``app.ai.mcts_ai.psutil`` and ``app.ai.mcts_ai.MemoryConfig`` stable while
    the tree/search helpers live in ``mcts_tree.py``.
    """

    def __init__(
        self,
        memory_config: MemoryConfig | None = None,
        batch_size_min: int = 100,
        batch_size_max: int = 1600,
        memory_safety_margin: float = 0.8,
        node_size_estimate: int = 500,
    ) -> None:
        self.memory_config = memory_config or MemoryConfig.from_env()
        self.batch_size_min = batch_size_min
        self.batch_size_max = batch_size_max
        self.memory_safety_margin = memory_safety_margin
        self.node_size_estimate = node_size_estimate
        self._memory_samples: list[tuple[int, int]] = []
        self._last_batch_size = batch_size_max
        self._adjustment_count = 0

    def get_optimal_batch_size(self, current_node_count: int = 0) -> int:
        """Calculate optimal batch size based on available memory."""
        mem_info = psutil.virtual_memory()
        available_bytes = mem_info.available
        inference_budget = self.memory_config.get_inference_limit_bytes()
        safe_budget = int(inference_budget * self.memory_safety_margin)
        usable_memory = min(available_bytes, safe_budget)
        current_tree_memory = current_node_count * self.node_size_estimate
        remaining_memory = max(0, usable_memory - current_tree_memory)
        max_new_nodes = remaining_memory // self.node_size_estimate

        optimal = max(self.batch_size_min, min(self.batch_size_max, max_new_nodes))
        if abs(optimal - self._last_batch_size) >= self.batch_size_min // 2:
            self._adjustment_count += 1
            logger.info(
                "Dynamic batch size adjusted: %d -> %d (available=%.2fMB, budget=%.2fMB, tree_nodes=%d, adjustments=%d)",
                self._last_batch_size,
                optimal,
                available_bytes / (1024**2),
                safe_budget / (1024**2),
                current_node_count,
                self._adjustment_count,
            )
            self._last_batch_size = optimal

        return optimal

    def record_memory_sample(self, node_count: int) -> None:
        """Record a memory sample to refine node size estimates."""
        process = psutil.Process()
        memory_bytes = process.memory_info().rss
        self._memory_samples.append((node_count, memory_bytes))
        if len(self._memory_samples) > 100:
            self._memory_samples = self._memory_samples[-100:]
        if len(self._memory_samples) >= 10:
            self._refine_node_size_estimate()

    def _refine_node_size_estimate(self) -> None:
        """Refine node size estimate based on recent memory samples."""
        if len(self._memory_samples) < 2:
            return

        samples = sorted(self._memory_samples, key=lambda sample: sample[0])
        deltas = []
        for index in range(1, len(samples)):
            node_delta = samples[index][0] - samples[index - 1][0]
            mem_delta = samples[index][1] - samples[index - 1][1]
            if node_delta > 0:
                deltas.append(mem_delta / node_delta)

        if not deltas:
            return

        deltas.sort()
        estimated = int(deltas[len(deltas) // 2])
        if 100 <= estimated <= 2000:
            old_estimate = self.node_size_estimate
            self.node_size_estimate = estimated
            if abs(self.node_size_estimate - old_estimate) > 50:
                logger.debug(
                    "Refined MCTS node size estimate: %d -> %d bytes",
                    old_estimate,
                    self.node_size_estimate,
                )

    def stats(self) -> dict[str, Any]:
        """Return current dynamic-batching statistics."""
        return {
            "current_batch_size": self._last_batch_size,
            "node_size_estimate": self.node_size_estimate,
            "batch_size_min": self.batch_size_min,
            "batch_size_max": self.batch_size_max,
            "memory_safety_margin": self.memory_safety_margin,
            "adjustment_count": self._adjustment_count,
            "sample_count": len(self._memory_samples),
        }


class MCTSAI(MCTSSearchSupportMixin, HeuristicAI):
    """Monte Carlo Tree Search AI with neural network evaluation.

    MCTSAI combines MCTS with neural network value/policy estimates for
    stronger play. It supports both legacy (immutable) and incremental
    (mutable) search modes and reuses parts of :class:`HeuristicAI` for
    rollout policies.

    Configuration overview (:class:`AIConfig` / related fields):

    - ``use_incremental_search``: When ``True`` (default False), uses the
      :class:`MutableGameState` make/unmake MCTS path
      (:meth:`_search_incremental`); when ``False``, uses the legacy
      immutable path (:meth:`_search_legacy`).
    - ``think_time``: Per‑move wall‑clock budget in milliseconds. When
      positive, both legacy and incremental searches treat this strictly
      as a search‑time limit; otherwise a difficulty‑scaled default
      (roughly 1.0s–5.5s) is used. No additional UX delay is added.
    - ``randomness``: Routed through :meth:`BaseAI.should_pick_random_move`
      to allow occasional random move selection before invoking MCTS.
    - ``nn_model_id`` / related NN config: Passed into
      :class:`NeuralNetAI` to select which checkpoint and architecture
      are used for value/policy heads. When no model is available,
      the agent falls back to heuristic rollouts.

    Memory and batching:
        Transposition tables for value/policy caches are sized using
        :class:`MemoryConfig` (either injected via ``memory_config`` or
        derived from the environment). Optional dynamic batch sizing for
        leaf evaluation is controlled by ``enable_dynamic_batching`` and
        an optional :class:`DynamicBatchSizer` instance, allowing MCTS to
        adapt its batch sizes to available memory.
    """

    def __init__(
        self,
        player_number: int,
        config: AIConfig,
        memory_config: MemoryConfig | None = None,
        dynamic_sizer: DynamicBatchSizer | None = None,
        enable_dynamic_batching: bool = False,
    ):
        """Initialize a new MCTS AI instance.

        Args:
            player_number: The player number (1 or 2).
            config: AI configuration for this instance.
            memory_config: Memory configuration for bounded structures.
            dynamic_sizer: Optional dynamic batch sizer for memory‑aware
                batching.
            enable_dynamic_batching: Enable dynamic batching (default:
                ``False`` for backward compatibility). If ``True`` and
                ``dynamic_sizer`` is ``None``, a default :class:`DynamicBatchSizer`
                will be created.
        """
        super().__init__(player_number, config)

        # Configuration option for incremental search (make/unmake pattern)
        # Unset -> real rules (apply_move). make/unmake plays a simplified
        # game and lost equal-time matches (hex8, Dec 2026).
        _incremental = getattr(config, 'use_incremental_search', None)
        self.use_incremental_search: bool = (
            False if _incremental is None else bool(_incremental)
        )

        # Neural network evaluation gating (D6+ when enabled)
        # Priority:
        # - Explicit AIConfig.use_neural_net when provided
        # - RINGRIFT_DISABLE_NEURAL_NET env var can globally disable NN usage
        # - Default: enabled for difficulty >= 6 (D6+ are neural MCTS tiers)
        disable_nn_env = os.environ.get("RINGRIFT_DISABLE_NEURAL_NET", "").lower() in {
            "1", "true", "yes", "on",
        }
        self.require_neural_net = os.environ.get("RINGRIFT_REQUIRE_NEURAL_NET", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        use_nn_config = getattr(config, "use_neural_net", None)
        # Neural MCTS is enabled at D6+ by default, can be explicitly disabled
        should_use_neural = (
            config.difficulty >= 6 and
            (use_nn_config if use_nn_config is not None else True) and
            not disable_nn_env
        )
        # Also allow explicit opt-in at any difficulty via use_neural_net=True
        if use_nn_config is True and not disable_nn_env:
            should_use_neural = True

        # Try to load neural net for evaluation when enabled
        self.neural_net: NeuralNetAI | None = None
        if should_use_neural:
            try:
                from .neural_net import NeuralNetAI  # Lazy import
                self.neural_net = NeuralNetAI(player_number, config, board_type=config.board_type)
                logger.info(
                    f"MCTSAI(player={player_number}, difficulty={config.difficulty}): "
                    "neural evaluation enabled"
                )
            except ModelCorruptionError:
                # Never play on as if the wrong file were only missing.
                raise
            except Exception as e:
                if self.require_neural_net:
                    raise
                logger.warning(f"Failed to load neural net for MCTS: {e}")
                self.neural_net = None
        else:
            logger.debug(
                f"MCTSAI(player={player_number}, difficulty={config.difficulty}): "
                "using heuristic evaluation (neural disabled)"
            )

        # Thread-safe NN batcher (also used for async leaf evaluation).
        self.nn_batcher: AsyncNeuralBatcher | None = None
        if self.neural_net is not None:
            from .async_nn_eval import AsyncNeuralBatcher  # Lazy import
            self.nn_batcher = AsyncNeuralBatcher(self.neural_net)

        # Optional vector value-head selection for multi-player search.
        # When enabled, callers can request a specific NeuralNetAI value head
        # (e.g. per-player utility) instead of always using head 0.
        vector_env = os.environ.get("RINGRIFT_VECTOR_VALUE_HEAD", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.use_vector_value_head: bool = bool(
            getattr(config, "use_vector_value_head", False)
        ) or vector_env

        # Optional async NN leaf evaluation to overlap CPU tree traversal with
        # GPU inference. Enabled via env var and only when a non-CPU device is used.
        async_env = os.environ.get("RINGRIFT_MCTS_ASYNC_NN_EVAL", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.enable_async_nn_eval: bool = False
        self._hex_eval_executor: ThreadPoolExecutor | None = None
        if async_env and self.neural_net is not None:
            dev = getattr(self.neural_net, "device", "cpu")
            dev_type = (
                dev if isinstance(dev, str) else getattr(dev, "type", "cpu")
            )
            if dev_type != "cpu":
                self.enable_async_nn_eval = True
                self._hex_eval_executor = ThreadPoolExecutor(max_workers=1)

        # Optional hex-specific encoder and network (used for hex boards).
        self.hex_encoder: ActionEncoderHex | None = None
        self.hex_model: HexNeuralNet_v2 | None = None
        # Track expected channels for encoder selection (Jan 2026 fix)
        self._hex_encoder_channels: int = 40  # Default to V2
        if self.neural_net is not None:
            try:
                # Lazy imports for hex-specific components
                from .neural_net import (
                    ActionEncoderHex,
                    HexNeuralNet_v2,
                    HexNeuralNet_v2_Lite,
                )
                from .neural_net.architecture_registry import get_expected_channels_from_model

                self.hex_encoder = ActionEncoderHex()

                # Use the loaded model from neural_net if available
                # Architecture-agnostic: detect expected channels from model weights
                nn_model = getattr(self.neural_net, 'model', None)
                if nn_model is not None:
                    # Detect expected channels from the model's conv1 weight
                    expected_channels = get_expected_channels_from_model(nn_model)
                    if expected_channels is not None:
                        self._hex_encoder_channels = expected_channels
                        self.hex_model = nn_model
                        logger.debug(
                            "MCTS using loaded hex model (in_channels=%d, detected from weights)",
                            expected_channels
                        )
                    else:
                        # Fallback to attribute or isinstance check
                        if hasattr(nn_model, 'in_channels'):
                            self._hex_encoder_channels = nn_model.in_channels
                            self.hex_model = nn_model
                            logger.debug(
                                "MCTS using loaded hex model (in_channels=%d, from attribute)",
                                nn_model.in_channels
                            )
                        elif isinstance(nn_model, (HexNeuralNet_v2, HexNeuralNet_v2_Lite)):
                            self._hex_encoder_channels = 40
                            self.hex_model = nn_model
                            logger.debug("MCTS using V2 hex model (40 channels)")
                        else:
                            # Unknown model type - try to use it anyway
                            self.hex_model = nn_model
                            logger.warning(
                                "MCTS: Could not detect model channels, using default 40"
                            )
                else:
                    # No model yet: the network is loaded on first use (the
                    # AI was built without a board type). Leave hex_model
                    # unset so evaluation goes through neural_net, which loads
                    # the right checkpoint for the board it sees. Building a
                    # fresh model here searched with random weights and then
                    # failed on every move (no hex encoder was ever set up).
                    self.hex_model = None
            except (ImportError, ModuleNotFoundError):
                self.hex_encoder = None
                self.hex_model = None

        # Memory configuration for bounded structures
        self.memory_config = memory_config or MemoryConfig.from_env()

        # Transposition table to cache neural network evaluations
        # Key: state_hash, Value: (value, policy)
        # A policy covers every move the board can have (27 KB on square8 with
        # 4 players), so the limits count what the entries really take: one for
        # this player and one for all MCTS players of the process.
        self.transposition_table = SharedLimitTable(
            self.memory_config.get_transposition_table_limit_bytes(), MCTS_TABLES,
        )

        # Dynamic batch sizing (optional)
        self.enable_dynamic_batching = enable_dynamic_batching
        if enable_dynamic_batching:
            self.dynamic_sizer = dynamic_sizer or DynamicBatchSizer(
                memory_config=self.memory_config
            )
        else:
            self.dynamic_sizer = dynamic_sizer

        # The branch of the move played, per search mode: the next move can go on from it
        self.last_root: MCTSNode | None = None
        self.last_root_lite: MCTSNodeLite | None = None
        self._search_session: tuple | None = None

        # Store the search root BEFORE selecting best child (for training)
        # This allows extraction of visit count distributions for soft policy targets
        self._training_root: MCTSNode | None = None
        self._training_root_lite: MCTSNodeLite | None = None
        # False only in the live service, where nothing reads the finished tree
        # (get_visit_distribution and get_last_search_root then find none).
        self.keep_finished_tree: bool = True

        # Self-play exploration controls (AlphaZero-style).
        # These are enabled only when AIConfig.self_play is True.
        self.self_play: bool = bool(getattr(config, "self_play", False))
        self.root_dirichlet_alpha: float | None = getattr(
            config, "root_dirichlet_alpha", None
        )
        _root_noise_fraction = getattr(config, "root_noise_fraction", None)
        self.root_noise_fraction: float = (
            0.25 if _root_noise_fraction is None else float(_root_noise_fraction)
        )
        self.temperature_override: float | None = getattr(
            config, "temperature", None
        )
        self.temperature_cutoff_moves: int | None = getattr(
            config, "temperature_cutoff_moves", None
        )
        self._dirichlet_applied_this_search: bool = False

        # NNUE policy model for move priors (used when no neural net or as fallback)
        # Similar to MinimaxAI's policy ordering but integrated into MCTS priors
        self.nnue_policy_model: RingRiftNNUEWithPolicy | None = None
        self._pending_nnue_policy_init: bool = False
        # Its file name, once looked for and found unusable.
        self.optional_network_missing: str | None = None

        # Policy temperature for NNUE priors - higher values flatten the distribution
        # to reduce the influence of low-confidence policy predictions.
        # Tuned via A/B testing: temp=1.5 with mix=0.5 gives 57% vs 30% baseline.
        self.policy_temperature: float = getattr(config, "policy_temperature", 1.5)

        # Prior uniform mix - blends policy priors with uniform distribution.
        # 0.0 = pure policy, 1.0 = pure uniform, 0.5 = 50% policy + 50% uniform.
        # Helps when policy accuracy is low (< 20%). Tuned via grid search.
        _mix = getattr(config, "prior_uniform_mix", None)
        self.prior_uniform_mix: float = _mix if _mix is not None else 0.5

        # Enable NNUE policy priors by default when no neural net is available
        # or explicitly via use_nnue_policy_priors config
        use_nnue_policy_config = getattr(config, "use_nnue_policy_priors", None)
        if use_nnue_policy_config is True:
            self._pending_nnue_policy_init = True
        elif use_nnue_policy_config is None and self.neural_net is None:
            # Auto-enable NNUE policy as fallback when no neural net
            self._pending_nnue_policy_init = True

        if self._pending_nnue_policy_init:
            logger.debug(
                f"MCTSAI(player={player_number}): "
                "NNUE policy priors will be initialized on first move"
            )

        # GPU acceleration for rollout evaluation (default enabled)
        # Uses GPU heuristic evaluator for batch position evaluation
        self._gpu_enabled: bool = not _GPU_MCTS_DISABLE
        self._gpu_available: bool | None = None  # None = not yet checked
        self._gpu_device: torch.device | None = None
        self._gpu_evaluator: Any | None = None  # GPUHeuristicEvaluator
        self._board_size: int | None = None
        self._board_type_cached: BoardType | None = None
        self._num_players_cached: int | None = None

        # 3-4 player value conversion (see multiplayer_value.py): the root
        # player's network value at the search root and the player count.
        self._mp_value_ref: float = 0.0
        self._mp_num_players: int | None = None
        self._mp_reuse_ok: bool = True
        self._history_seconds: float = 0.0  # of this move, spent before the search

    def get_last_search_root(self) -> MCTSNode | None:
        """Return the root node from the most recent legacy search.

        This is useful for extracting MCTS visit count distributions
        as soft policy targets during training data generation.

        Returns:
            The MCTSNode root from the last legacy search, or None if
            incremental search was used or no search has been performed.
        """
        return self._training_root

    def get_last_search_root_lite(self) -> MCTSNodeLite | None:
        """Return the root node from the most recent incremental search.

        This is useful for extracting MCTS visit count distributions
        as soft policy targets during training data generation.

        Returns:
            The MCTSNodeLite root from the last incremental search, or None if
            legacy search was used or no search has been performed.
        """
        return self._training_root_lite

    def get_visit_distribution(
        self,
    ) -> tuple[list[Move], list[float]]:
        """Extract normalized visit count distribution from the last search.

        Returns a tuple of (moves, visit_probabilities) representing the
        MCTS policy based on visit counts. This can be used as soft policy
        targets during training for richer learning signal.

        Returns:
            Tuple of (list of moves, list of visit probabilities) where
            probabilities sum to 1.0. Returns ([], []) if no search has
            been performed or the root has no children.
        """
        # Try incremental root first (default search mode)
        if self._training_root_lite is not None:
            return self._extract_visit_dist_lite(self._training_root_lite)

        # Fall back to legacy root
        if self._training_root is not None:
            return self._extract_visit_dist_legacy(self._training_root)

        return [], []

    # ------------------------------------------------------------------
    # NNUE Policy Model Support
    # ------------------------------------------------------------------

    def _init_nnue_policy_model(self, board_type: BoardType, num_players: int) -> None:
        """Initialize NNUE policy model for move priors.

        This provides policy priors when no neural network is available,
        or can be used as a faster alternative for early MCTS expansions.

        Uses module-level cache to avoid reloading the model for each MCTSAI instance.
        """
        if not self._pending_nnue_policy_init:
            return

        self._pending_nnue_policy_init = False

        # Use cached model loading to avoid repeated disk I/O
        self.nnue_policy_model = _get_cached_nnue_policy(board_type, num_players)
        if self.nnue_policy_model is None:
            self.optional_network_missing = f"nnue_policy_{board_type.value}_{num_players}p.pt"

    def _compute_nnue_policy(
        self,
        moves: list[Move],
        state: GameState,
    ) -> dict[str, float]:
        """Compute policy priors using NNUE policy model.

        Returns a dict mapping move string -> probability (normalized).
        """
        import torch  # Lazy import

        from .nnue import extract_features_from_gamestate, get_board_size
        from .nnue_policy import pos_to_flat_index

        if not moves or self.nnue_policy_model is None:
            return {}

        # Extract features from state
        board_type = state.board.type
        board_size = get_board_size(board_type)
        current_player = state.current_player or self.player_number

        features = extract_features_from_gamestate(state, current_player)
        features_tensor = torch.from_numpy(features[None, ...]).float()
        try:
            model_device = next(self.nnue_policy_model.parameters()).device
            features_tensor = features_tensor.to(model_device)
        except (AttributeError, StopIteration):
            pass

        # Get policy logits
        with torch.no_grad():
            _, from_logits, to_logits = self.nnue_policy_model(features_tensor, return_policy=True)
            from_logits = from_logits[0].detach().cpu().numpy()  # Shape: (H*W,)
            to_logits = to_logits[0].detach().cpu().numpy()  # Shape: (H*W,)

        # Score each move
        center = board_size // 2
        center_idx = center * board_size + center
        move_scores: dict[str, float] = {}
        max_score = float('-inf')

        for move in moves:
            from_pos = getattr(move, 'from_pos', None)
            if from_pos is None:
                from_idx = center_idx
            else:
                from_idx = pos_to_flat_index(from_pos, board_size, board_type)

            to_pos = getattr(move, 'to', None)
            if to_pos is None:
                to_pos = from_pos
            if to_pos is None:
                to_idx = center_idx
            else:
                to_idx = pos_to_flat_index(to_pos, board_size, board_type)

            score = float(from_logits[from_idx]) + float(to_logits[to_idx])
            move_scores[str(move)] = score
            if score > max_score:
                max_score = score

        # Convert to probabilities using softmax with temperature
        if not move_scores:
            return {}

        # Apply temperature: higher temp -> flatter distribution
        # This reduces the influence of low-confidence policy predictions
        temperature = self.policy_temperature

        exp_scores: dict[str, float] = {}
        if temperature <= 0:
            best_keys = [k for k, s in move_scores.items() if s == max_score]
            share = 1.0 / len(best_keys)
            for key in move_scores:
                exp_scores[key] = share if key in best_keys else 0.0
        else:
            # Subtract max for numerical stability then softmax with temperature
            total_exp = 0.0
            for key, score in move_scores.items():
                exp_val = math.exp((score - max_score) / temperature)
                exp_scores[key] = exp_val
                total_exp += exp_val

            # Normalize
            if total_exp > 0:
                for key in exp_scores:
                    exp_scores[key] /= total_exp

        # Mix with uniform distribution to hedge against low-accuracy policy
        mix = self.prior_uniform_mix
        if mix > 0 and len(exp_scores) > 0:
            uniform = 1.0 / len(exp_scores)
            for key in exp_scores:
                exp_scores[key] = (1.0 - mix) * exp_scores[key] + mix * uniform

        return exp_scores

    def clear_search_tree(self) -> None:
        """Clear cached search tree nodes to free memory.

        Call this between games during self-play or soak tests to prevent
        memory accumulation from retained MCTS trees. The training roots
        and incremental roots are cleared, allowing garbage collection
        of the full tree structures.
        """
        self._training_root = None
        self._training_root_lite = None
        self.last_root = None
        self.last_root_lite = None
        self._search_session = None

    def clear_tree(self) -> None:
        """Release both search implementations for older callers."""
        self.clear_search_tree()

    @staticmethod
    def _session_key(state: GameState) -> tuple:
        """A swap exchanges seat identities while leaving material untouched."""
        return (
            state.id, state.board_type, state.board.type, state.board.size,
            state.rng_seed, state.max_players,
            tuple(sorted((p.player_number, p.id) for p in state.players)),
        )

    def select_move(self, game_state: GameState) -> Move | None:
        """Select the best move using MCTS."""
        if self.keep_finished_tree:
            move, _ = self.select_move_and_policy(game_state)
            return move
        before = [self.last_root, self.last_root_lite]
        move, _ = self.select_move_and_policy(game_state)
        self._release_finished_tree(before)
        return move

    def _release_finished_tree(self, before: list[Any]) -> None:
        """Free all but the branch that the next move can go on from.

        ``before``: what the search just done could go on from. Its other
        branches are of no use any more either.
        """
        finished = [*before, self._training_root, self._training_root_lite]
        self._training_root = self._training_root_lite = None
        if any(root is not None for root in finished):
            tree_cleaner.add(finished, [self.last_root, self.last_root_lite])

    def select_move_and_policy(
        self,
        game_state: GameState,
    ) -> tuple[Move | None, dict[str, float] | None]:
        """Select the best move using MCTS and return the policy distribution.

        Returns a tuple of (Best move, Policy distribution).

        Routes to incremental (make/unmake) or legacy (immutable) search
        based on the use_incremental_search configuration.
        """
        # A forced reply or swap can bypass search. Drop both cached roots
        # before any such early return when a service instance changes games.
        session = self._session_key(game_state)
        if session != self._search_session:
            self.clear_search_tree()
            self._search_session = session

        # Get all valid moves for this AI player via the rules engine
        valid_moves = self.get_valid_moves(game_state)

        if not valid_moves:
            return None, None

        # Initialize NNUE policy model on first move (lazy initialization)
        if self._pending_nnue_policy_init:
            num_players = infer_num_players(game_state)
            self._init_nnue_policy_model(game_state.board.type, num_players)

        swap_move = self.maybe_select_swap_move(game_state, valid_moves)
        if swap_move is not None:
            self.clear_search_tree()
            policy = {str(swap_move): 1.0}
            return swap_move, policy

        valid_moves = [
            m for m in valid_moves if m.type != MoveType.SWAP_SIDES
        ]

        # One legal move (often a forced no_*_action step): nothing to decide.
        # Searching it used the whole think time (7-14 s on large boards).
        if len(valid_moves) == 1:
            record_no_search("only move")
            self._training_root = None
            self._training_root_lite = None
            self.move_count += 1
            return valid_moves[0], {str(valid_moves[0]): 1.0}

        # Check if should pick random move based on randomness setting
        if self.should_pick_random_move():
            self._training_root = None
            self._training_root_lite = None
            selected = self.get_random_element(valid_moves)
            policy = {
                str(m): (1.0 if m == selected else 0.0) for m in valid_moves
            }
            self.move_count += 1
            return selected, policy

        self._mp_reuse_ok = self._begin_mp_search(game_state)

        # Route to incremental or legacy search based on config
        if self.use_incremental_search:
            if self._gpu_enabled:
                self._ensure_gpu_initialized(game_state)
            return self._search_incremental(game_state, valid_moves)
        else:
            return self._search_legacy(game_state, valid_moves)

    def _begin_mp_search(self, game_state: GameState) -> bool:
        """Set the 3-4 player value reference for this search.

        Returns False when the reference changed, because node values of a
        reused subtree are relative to the old one. Two-player searches are
        untouched (always True).
        """
        num_players = infer_num_players(game_state)
        self._mp_num_players = num_players
        self._history_seconds = begin_search(self.neural_net, game_state)
        if num_players <= 2 or self.neural_net is None:
            return True
        use_hex_nn = (
            self.hex_model is not None
            and self.hex_encoder is not None
            and game_state.board.type in (BoardType.HEXAGONAL, BoardType.HEX8)
        )
        evaluate = (
            self._evaluate_hex_batch if use_hex_nn else self.neural_net.evaluate_batch
        )
        ref = mover_value_reference(evaluate, game_state)
        unchanged = ref == self._mp_value_ref
        self._mp_value_ref = ref
        return unchanged

    def _nn_leaf_side_value(self, raw_val: float, state: Any) -> float:
        """Network value at a leaf -> value for the leaf's side (root or coalition).

        ``raw_val`` is the value for ``state.current_player``. It is turned
        into the root player's value (multiplayer_value.py), then into the
        root-vs-coalition frame the tree stores. Two players: ``raw_val``.
        """
        mover_is_root = state.current_player == self.player_number
        num_players = self._mp_num_players or infer_num_players(state)
        root_val = root_value_from_mover_value(
            raw_val, mover_is_root, num_players, self._mp_value_ref
        )
        return root_val if mover_is_root else -root_val

    # =========================================================================
    # Legacy Search Methods (Immutable State)
    # =========================================================================

    def _search_legacy(
        self,
        game_state: GameState,
        valid_moves: list[Move],
    ) -> tuple[Move | None, dict[str, float] | None]:
        """Legacy MCTS search using immutable state cloning via apply_move().

        This is the original implementation preserved for backward
        compatibility and A/B testing against the new incremental search.
        """
        # MCTS parameters - time limit based on difficulty
        if self.config.think_time is not None and self.config.think_time > 0:
            time_limit = self.config.think_time / 1000.0
        else:
            time_limit = 1.0 + (self.config.difficulty * 0.5)

        # Reset self-play root noise flag for this search.
        self._dirichlet_applied_this_search = False

        # Tree Reuse: continue from the subtree of the current position, if
        # the previous search's tree contains it.
        root: MCTSNode | None = None
        if self._mp_reuse_ok:
            root = self._reusable_root_legacy(game_state)
        self.last_root = None

        # CRITICAL: Validate reused subtree is compatible with current phase.
        # Phase transitions (e.g., line_processing → territory_processing)
        # happen atomically during apply_move, so a reused subtree may have
        # children/untried_moves from a different phase. If the valid_moves
        # don't match what the reused tree expects, discard it and start fresh.
        if root is not None:
            valid_move_types = {m.type for m in valid_moves}
            child_move_types = {c.move.type for c in root.children if c.move is not None}
            untried_move_types = {m.type for m in root.untried_moves}
            tree_move_types = child_move_types | untried_move_types

            # If the tree's move types don't overlap with valid moves,
            # the tree is stale (phase transition occurred) - discard it.
            if tree_move_types and not (tree_move_types & valid_move_types):
                root = None  # Discard stale tree

        if root is None:
            root = MCTSNode(game_state)
            root.untried_moves = list(valid_moves)
        else:
            # CRITICAL: When reusing a subtree, the cached children/untried moves
            # may be stale. Filter both lists against the current valid moves to
            # prevent illegal actions from surviving a phase transition.
            valid_move_keys = {_move_key(m) for m in valid_moves}
            valid_move_strings = {str(m) for m in valid_moves}

            root.children = [
                child
                for child in root.children
                if child.move is not None
                and _move_key(child.move) in valid_move_keys
            ]
            root.untried_moves = [
                m
                for m in root.untried_moves
                if _move_key(m) in valid_move_keys
            ]
            if root.policy_map:
                root.policy_map = {
                    k: v for k, v in root.policy_map.items()
                    if k in valid_move_strings
                }

            if not root.children and not root.untried_moves:
                root = None

        if root is None:
            root = MCTSNode(game_state)
            root.untried_moves = list(valid_moves)

        # Progressive widening on large boards benefits from NN priors at the root.
        # Seed them once up-front so early expansions focus on top-prior moves.
        self._maybe_seed_root_priors(root, game_state)
        # Seeding re-reads the legal moves (incl. swap_sides, filtered above)
        # and, on a reused root, may list moves that already have children.
        root_move_keys = {_move_key(m) for m in valid_moves}
        expanded_keys = {_move_key(c.move) for c in root.children if c.move is not None}
        root.untried_moves = [
            m
            for m in root.untried_moves
            if _move_key(m) in root_move_keys and _move_key(m) not in expanded_keys
        ]
        root.to_move_is_root = game_state.current_player == self.player_number

        board_type = game_state.board.type
        end_time = time.monotonic() + time_left(time_limit, self._history_seconds)
        cutoff = active_deadline()
        if cutoff is not None:
            end_time = min(end_time, cutoff)
        default_batch_size = self._default_leaf_batch_size()
        node_count = 1
        work = current_work.get()
        if work is not None:
            work.begin(root, "legacy")

        pending_batch: _EvalBatchLegacy | None = None
        pending_future: Future | None = None

        # MCTS implementation with PUCT
        while time.monotonic() < end_time and not decision_expired():
            # If a previous async NN evaluation finished, incorporate it now.
            if pending_future is not None and pending_future.done():
                assert pending_batch is not None
                self._finish_leaf_evaluation_legacy(pending_batch, pending_future)
                pending_batch = None
                pending_future = None

            if self.enable_dynamic_batching and self.dynamic_sizer is not None:
                batch_size = self.dynamic_sizer.get_optimal_batch_size(
                    node_count
                )
            else:
                batch_size = default_batch_size

            leaves: list[tuple[MCTSNode, GameState, list[Move]]] = []
            # Virtual loss: each selection in the batch makes its path look
            # worse to the following ones, and a leaf already in the batch is
            # not queued again (its stats do not change until the batch is
            # evaluated, so it was re-selected and evaluated repeatedly).
            virtual_losses: list[tuple[MCTSNode, float]] = []
            leaf_ids: set[int] = set()

            for _ in range(batch_size):
                node = root
                # CRITICAL: Use current game_state, NOT the stale state stored in tree.
                # Phase transitions occur atomically during apply_move, so a reused
                # tree's stored game_state may be from a different phase than the
                # actual current state. Using the current state ensures we start
                # from the correct phase.
                state = game_state
                played_moves: list[Move] = []

                # Selection
                while node.children and (
                    (not node.untried_moves)
                    or (not self._can_expand_node(node, board_type))
                ):
                    node.to_move_is_root = state.current_player == self.player_number
                    c_puct, _rave_k, fpu_red = self._puct_params_for_node(
                        node,
                        state.current_phase,
                    )
                    # No RAVE here: backprop credits each node's AMAF with its
                    # own move (always on the path), so AMAF just copies Q
                    # for visited children, is 0 for unvisited ones (undoing
                    # first-play reduction) and ignores virtual loss.
                    node = node.uct_select_child(
                        c_puct=c_puct,
                        rave_k=0.0,
                        fpu_reduction=fpu_red,
                    )
                    if node.move is not None:
                        state = self.rules_engine.apply_move(state, node.move)
                        played_moves.append(node.move)

                # Expansion
                if node.untried_moves and self._can_expand_node(node, board_type):
                    m = self._select_untried_move(node, board_type)
                    state = self.rules_engine.apply_move(state, m)

                    prior = None
                    m_key = str(m)
                    if m_key in node.policy_map:
                        prior = node.policy_map[m_key]

                    child = node.add_child(m, state, prior=prior)
                    child.to_move_is_root = state.current_player == self.player_number
                    node = child
                    node_count += 1
                    played_moves.append(m)

                if id(node) not in leaf_ids:
                    leaf_ids.add(id(node))
                    leaves.append((node, state, played_moves))
                    if work is not None:
                        work.path(played_moves, self.player_number, node.to_move_is_root, state.game_status)
                self._add_virtual_loss_legacy(node, virtual_losses)

                if time.monotonic() >= end_time or decision_expired():
                    break

            for vl_node, vl_delta in virtual_losses:
                vl_node.visits -= 1
                vl_node.wins -= vl_delta

            if not leaves:
                break

            if (
                self.enable_async_nn_eval
                and self.neural_net is not None
            ):
                # Avoid overlapping model usage: finish any pending batch first.
                if pending_future is not None:
                    assert pending_batch is not None
                    self._finish_leaf_evaluation_legacy(pending_batch, pending_future)
                    pending_batch = None
                pending_future = None

                pending_batch, pending_future = self._prepare_leaf_evaluation_legacy(leaves)
                if pending_future is None:
                    self._finish_leaf_evaluation_legacy(pending_batch, None)
                    pending_batch = None
            else:
                # Synchronous evaluation Phase
                self._evaluate_leaves_legacy(leaves, root)

        # Ensure any pending eval is incorporated before selecting best move.
        if pending_future is not None and pending_batch is not None:
            self._finish_leaf_evaluation_legacy(pending_batch, pending_future)

        # Record memory sample if dynamic batching is enabled
        if self.enable_dynamic_batching and self.dynamic_sizer is not None:
            self.dynamic_sizer.record_memory_sample(node_count)

        if work is not None:
            work.finish(root, node_count - 1)
        self._log_stats()

        # Store root for training (visit count extraction) BEFORE selecting best child
        self._training_root = root
        self._training_root_lite = None  # Clear incremental root

        # Select best move based on visits
        return self._select_best_move_legacy(root, valid_moves, game_state)

    @staticmethod
    def _add_virtual_loss_legacy(
        node: MCTSNode,
        virtual_losses: list[tuple[MCTSNode, float]],
    ) -> None:
        """Add one virtual lost visit to every node on the path above ``node``.

        Node values are stored for the node's side to move; the loss is for
        the side choosing it (the parent's), so it flips when the sides
        differ. The root is left alone. Undone before the batch is evaluated.
        """
        curr = node
        while curr.parent is not None:
            same_side = curr.to_move_is_root == curr.parent.to_move_is_root
            delta = -1.0 if same_side else 1.0
            curr.visits += 1
            curr.wins += delta
            virtual_losses.append((curr, delta))
            curr = curr.parent

    def _init_leaf_moves_legacy(self, node: MCTSNode, state: GameState) -> None:
        """Give a heuristic-evaluated leaf its legal moves so it can expand.

        On the network path ``_update_node_policy_legacy`` does this; without
        a network nothing did, so the tree never grew below the root's
        children.
        """
        if node.children or node.untried_moves:
            return
        if state.game_status == "completed":
            return
        node.untried_moves = list(
            self.rules_engine.get_valid_moves(state, state.current_player)
        )

    @staticmethod
    def _same_position(a: GameState, b: GameState) -> bool:
        """True when ``a`` and ``b`` are the same position (timestamps aside).

        Compares everything the legal moves and the result depend on: side
        and phase to move, the board, the players' rings and territory, and
        pending turn obligations.
        """
        if MCTSAI._session_key(a) != MCTSAI._session_key(b):
            return False
        if (
            (a.rules_options, a.turn_points) != (b.rules_options, b.turn_points)
            or a.pending_line_reward_elimination != b.pending_line_reward_elimination
            or a.lps_rounds_required != b.lps_rounds_required
            or a.victory_threshold != b.victory_threshold
            or a.territory_victory_threshold != b.territory_victory_threshold
            or a.territory_victory_minimum != b.territory_victory_minimum
            or (a.total_rings_eliminated, a.total_rings_in_play) != (b.total_rings_eliminated, b.total_rings_in_play)
            or a.winner != b.winner
            or len(a.move_history) != len(b.move_history)
        ):
            return False
        if (
            a.current_player != b.current_player
            or a.current_phase != b.current_phase
            or a.game_status != b.game_status
            or a.must_move_from_stack_key != b.must_move_from_stack_key
        ):
            return False
        if (
            a.zobrist_hash is not None
            and b.zobrist_hash is not None
            and a.zobrist_hash != b.zobrist_hash
        ):
            return False
        ba, bb = a.board, b.board
        if (
            ba.stacks != bb.stacks
            or ba.markers != bb.markers
            or ba.collapsed_spaces != bb.collapsed_spaces
            or ba.eliminated_rings != bb.eliminated_rings
            or ba.formed_lines != bb.formed_lines
            or ba.territories != bb.territories
        ):
            return False

        def players(state: GameState) -> list[tuple[int, int, int, int]]:
            return sorted(
                (p.player_number, p.rings_in_hand, p.eliminated_rings, p.territory_spaces)
                for p in state.players
            )

        if players(a) != players(b):
            return False
        ca, cb = a.chain_capture_state, b.chain_capture_state
        if (ca is None) != (cb is None):
            return False
        if ca is not None and cb is not None and (
            ca.player_number != cb.player_number
            or ca.start_position != cb.start_position
            or ca.current_position != cb.current_position
            or ca.segments != cb.segments
            or ca.visited_positions != cb.visited_positions
        ):
            return False
        lps_fields = (
            "lps_round_index",
            "lps_current_round_actor_mask",
            "lps_exclusive_player_for_completed_round",
            "lps_current_round_first_player",
            "lps_consecutive_exclusive_rounds",
            "lps_consecutive_exclusive_player",
            "lps_counts",
        )
        if any(getattr(a, f) != getattr(b, f) for f in lps_fields):
            return False
        # Pie eligibility and forced processing can consult the trail even
        # when material is unchanged. Ignore only non-action metadata.
        return all(_moves_match(x, y) for x, y in zip(a.move_history, b.move_history, strict=True))

    def _reusable_root_legacy(self, game_state: GameState) -> MCTSNode | None:
        """The previous search's node for the current position, if any.

        ``last_root`` is the node after our own move. It is reused as is when
        we are to move again from that position; otherwise the moves played
        since (from ``game_state.move_history``) are followed through its
        children. The node is only reused if its stored position equals the
        current one: a wrong reuse would search the wrong position.
        """
        last = getattr(self, "last_root", None)
        if last is None:
            return None
        node: MCTSNode | None = last
        if not self._same_position(last.game_state, game_state):
            base = len(last.game_state.move_history)
            history = game_state.move_history
            if base == 0 or len(history) <= base:
                return None
            for played in history[base:]:
                node = next(
                    (
                        c
                        for c in node.children
                        if c.move is not None and _moves_match(c.move, played)
                    ),
                    None,
                )
                if node is None:
                    return None
            if not self._same_position(node.game_state, game_state):
                return None
        node.parent = None
        return node

    def _backprop_leaf_value_legacy(
        self,
        node: MCTSNode,
        state: GameState,
        played_moves: list[Move],
        current_val: float,
    ) -> None:
        """Back up ``current_val`` (for the leaf's side) from ``node`` to the root.

        The sign flips whenever the side (root player vs coalition) changes
        between a node and its parent, as in the network/rollout paths.
        """
        side_is_root_by_depth = [m.player == self.player_number for m in played_moves]
        side_is_root_by_depth.append(state.current_player == self.player_number)
        depth_idx = len(played_moves)
        curr_node: MCTSNode | None = node
        while curr_node is not None:
            curr_node.update(current_val, played_moves)
            parent = curr_node.parent
            if parent is None:
                break
            parent_depth = depth_idx - 1
            if side_is_root_by_depth[depth_idx] != side_is_root_by_depth[parent_depth]:
                current_val = -current_val
            curr_node = parent
            depth_idx = parent_depth

    def _terminal_leaf_side_value(
        self, state: GameState, use_vector_head: bool
    ) -> float | None:
        """Exact value of a finished position for the leaf's side, else None.

        The game result for the root player is +1 (win), -1 (loss) or 0 (no
        winner). Network values are converted onto that same [-1, 1] scale
        (multiplayer_value.py), so the result is used as it is. It used to be
        centred like a network value, which put a 3-4 player win below
        ordinary positions (0.3 on square8 3p).
        """
        if state.game_status != "completed":
            return None
        winner = state.winner
        if winner is None:
            root_result = 0.0
        elif winner == self.player_number:
            root_result = 1.0
        else:
            root_result = -1.0
        del use_vector_head  # the result is on the same scale either way
        root_val = root_result
        return root_val if state.current_player == self.player_number else -root_val

    def _backprop_terminal_leaves_legacy(
        self,
        leaves: list[tuple[MCTSNode, GameState, list[Move]]],
    ) -> list[tuple[MCTSNode, GameState, list[Move]]]:
        """Back up the game result for finished leaves; return the others.

        The network was asked to evaluate finished positions, so a move that
        wins at once was valued at the network's guess instead of a win.
        """
        if not leaves:
            return leaves
        first = leaves[0][1]
        use_hex_nn = (
            self.hex_model is not None
            and self.hex_encoder is not None
            and first.board.type in (BoardType.HEXAGONAL, BoardType.HEX8)
        )
        use_vector_head = (
            self.use_vector_value_head
            and not use_hex_nn
            and infer_num_players(first) > 2
        )
        remaining: list[tuple[MCTSNode, GameState, list[Move]]] = []
        for node, state, played_moves in leaves:
            value = self._terminal_leaf_side_value(state, bool(use_vector_head))
            if value is None:
                remaining.append((node, state, played_moves))
            else:
                self._backprop_leaf_value_legacy(node, state, played_moves, value)
        return remaining

    def _accept_leaf_batch(
        self, states: list[GameState], indices: list[int], prediction: Any,
        values: list[float], policies: list[Any],
    ) -> None:
        """Validate every row before changing a leaf, visit count or cache.

        Both direct and deferred evaluators use this boundary. A missing row
        must not leave another game's result at the wrong batch offset.
        """
        try:
            raw_values, raw_rows = prediction
            scores = checked_values(raw_values, len(states))
            rows = [
                checked_policy(row, state.board, self.neural_net)[0].copy()
                for state, row in zip(states, raw_rows, strict=True)
            ]
        except (TypeError, ValueError, AttributeError, OverflowError) as exc:
            if isinstance(exc, PolicyError):
                record_fallback(str(exc))
            raise RuntimeError("invalid MCTS neural batch") from exc

        for state, index, value, policy in zip(states, indices, scores, rows, strict=True):
            values[index], policies[index] = value, policy
            self.transposition_table.put(self._search_key(state), (value, policy))

    def _evaluate_leaves_legacy(
        self,
        leaves: list[tuple[MCTSNode, GameState, list[Move]]],
        root: MCTSNode,
    ) -> None:
        """Evaluate leaf nodes using neural network or heuristic rollout."""
        if self.neural_net:
            leaves = self._backprop_terminal_leaves_legacy(leaves)
            if not leaves:
                return
            try:
                states = [leaf[1] for leaf in leaves]

                cached_results: list[tuple[int, float, Any]] = []
                uncached_indices: list[int] = []
                uncached_states: list[GameState] = []

                for i, state in enumerate(states):
                    state_hash = self._search_key(state)
                    cached = self.transposition_table.get(state_hash)
                    if cached is not None:
                        cached_results.append((i, cached[0], cached[1]))
                    else:
                        uncached_indices.append(i)
                        uncached_states.append(state)

                values: list[float] = [0.0] * len(states)
                policies: list[Any] = [None] * len(states)

                for idx, val, pol in cached_results:
                    values[idx] = val
                    policies[idx] = pol

                use_hex_nn = (
                    self.hex_model is not None
                    and self.hex_encoder is not None
                    and states
                    and states[0].board.type in (BoardType.HEXAGONAL, BoardType.HEX8)
                )
                use_vector_head = (
                    self.use_vector_value_head
                    and not use_hex_nn
                    and bool(states)
                    and infer_num_players(states[0]) > 2
                )
                value_head = (self.player_number - 1) if use_vector_head else None

                if uncached_states:
                    if use_hex_nn:
                        prediction = self._evaluate_hex_batch(
                            uncached_states
                        )
                    else:
                        prediction = (
                            self.nn_batcher.evaluate(
                                uncached_states,
                                value_head=value_head,
                            )
                            if self.nn_batcher is not None
                            else self.neural_net.evaluate_batch(
                                uncached_states,
                                value_head=value_head,
                            )
                        )

                    self._accept_leaf_batch(
                        uncached_states, uncached_indices, prediction, values, policies
                    )

                # Process results
                for i in range(len(leaves)):
                    value = values[i]
                    policy = policies[i]
                    node, state, played_moves = leaves[i]

                    if policy is None:
                        continue

                    self._update_node_policy_legacy(
                        node, state, policy, bool(use_hex_nn)
                    )

                    # Backpropagation: store values from the perspective of the
                    # side-to-move at each node (root player vs opponent coalition).
                    #
                    # For 2p this reduces to standard negamax; for 3p/4p we only
                    # flip sign when the turn switches between the root player
                    # and any opponent (coalition), not on every ply.
                    players_by_depth = [m.player for m in played_moves]
                    players_by_depth.append(state.current_player)
                    side_is_root_by_depth = [
                        (p == self.player_number) for p in players_by_depth
                    ]

                    raw_val = float(value) if value is not None else 0.0
                    if use_vector_head:
                        current_val = (
                            raw_val
                            if state.current_player == self.player_number
                            else -raw_val
                        )
                    else:
                        current_val = self._nn_leaf_side_value(raw_val, state)
                    depth_idx = len(played_moves)
                    curr_node: MCTSNode | None = node

                    while curr_node is not None:
                        curr_node.update(current_val, played_moves)
                        parent = curr_node.parent
                        if parent is None:
                            break
                        parent_depth = depth_idx - 1
                        if (
                            side_is_root_by_depth[depth_idx]
                            != side_is_root_by_depth[parent_depth]
                        ):
                            current_val = -current_val
                        curr_node = parent
                        depth_idx = parent_depth

                return

            except RuntimeError:
                record_fallback()
                # Common causes: missing/incompatible NN checkpoints. Degrade
                # to heuristic rollouts instead of failing the whole request.
                if self.require_neural_net:
                    logger.error(
                        "MCTS neural evaluation failed with RINGRIFT_REQUIRE_NEURAL_NET=1; "
                        "raising instead of falling back to heuristic rollouts",
                        exc_info=True,
                    )
                    raise
                logger.warning(
                    "MCTS neural evaluation failed; falling back to heuristic rollouts",
                    exc_info=True,
                )
                self.neural_net = None

        # Fallback to Heuristic Rollout
        for node, state, played_moves in leaves:
            self._init_leaf_moves_legacy(node, state)
            result = self._heuristic_rollout_legacy(state)
            players_by_depth = [m.player for m in played_moves]
            players_by_depth.append(state.current_player)
            side_is_root_by_depth = [
                (p == self.player_number) for p in players_by_depth
            ]

            # Rollout evaluation returns a root-perspective value; convert it
            # to the leaf side-to-move (root vs coalition).
            current_val = (
                float(result)
                if state.current_player == self.player_number
                else -float(result)
            )
            depth_idx = len(played_moves)
            curr_node: MCTSNode | None = node
            while curr_node is not None:
                curr_node.update(current_val, played_moves)
                parent = curr_node.parent
                if parent is None:
                    break
                parent_depth = depth_idx - 1
                if (
                    side_is_root_by_depth[depth_idx]
                    != side_is_root_by_depth[parent_depth]
                ):
                    current_val = -current_val
                curr_node = parent
                depth_idx = parent_depth

    def _prepare_leaf_evaluation_legacy(
        self,
        leaves: list[tuple[MCTSNode, GameState, list[Move]]],
    ) -> tuple[_EvalBatchLegacy, Future | None]:
        leaves = self._backprop_terminal_leaves_legacy(leaves)
        states = [leaf[1] for leaf in leaves]

        cached_results: list[tuple[int, float, Any]] = []
        uncached_indices: list[int] = []
        uncached_states: list[GameState] = []

        for i, state in enumerate(states):
            state_hash = self._search_key(state)
            cached = self.transposition_table.get(state_hash)
            if cached is not None:
                cached_results.append((i, cached[0], cached[1]))
            else:
                uncached_indices.append(i)
                uncached_states.append(state)

        use_hex_nn = (
            self.hex_model is not None
            and self.hex_encoder is not None
            and states
            and states[0].board.type in (BoardType.HEXAGONAL, BoardType.HEX8)
        )
        use_vector_head = (
            self.use_vector_value_head
            and not use_hex_nn
            and bool(states)
            and infer_num_players(states[0]) > 2
        )
        value_head = (self.player_number - 1) if use_vector_head else None

        future: Future | None = None
        if uncached_states:
            if use_hex_nn:
                if self._hex_eval_executor is not None:
                    future = self._hex_eval_executor.submit(
                        self._evaluate_hex_batch, uncached_states
                    )
                else:
                    fut: Future = Future()
                    fut.set_result(self._evaluate_hex_batch(uncached_states))
                    future = fut
            else:
                if self.nn_batcher is not None:
                    future = self.nn_batcher.submit(
                        uncached_states,
                        value_head=value_head,
                    )
                else:
                    fut = Future()
                    fut.set_result(
                        self.neural_net.evaluate_batch(  # type: ignore[union-attr]
                            uncached_states,
                            value_head=value_head,
                        )
                    )
                    future = fut

        batch = _EvalBatchLegacy(
            leaves=leaves,
            states=states,
            cached_results=cached_results,
            uncached_indices=uncached_indices,
            uncached_states=uncached_states,
            use_hex_nn=bool(use_hex_nn),
        )
        return batch, future

    def _finish_leaf_evaluation_legacy(
        self,
        batch: _EvalBatchLegacy,
        future: Future | None,
    ) -> None:
        states = batch.states
        use_vector_head = (
            self.use_vector_value_head
            and not batch.use_hex_nn
            and bool(states)
            and infer_num_players(states[0]) > 2
        )
        values: list[float] = [0.0] * len(states)
        policies: list[Any] = [None] * len(states)

        for idx, val, pol in batch.cached_results:
            values[idx] = val
            policies[idx] = pol

        try:
            if future is not None:
                prediction = future.result()
                self._accept_leaf_batch(
                    batch.uncached_states, batch.uncached_indices, prediction, values, policies
                )

            for i in range(len(batch.leaves)):
                value = values[i]
                policy = policies[i]
                node, state, played_moves = batch.leaves[i]

                if policy is None:
                    continue

                self._update_node_policy_legacy(
                    node, state, policy, bool(batch.use_hex_nn)
                )

                players_by_depth = [m.player for m in played_moves]
                players_by_depth.append(state.current_player)
                side_is_root_by_depth = [
                    (p == self.player_number) for p in players_by_depth
                ]

                raw_val = float(value) if value is not None else 0.0
                if use_vector_head:
                    current_val = (
                        raw_val
                        if state.current_player == self.player_number
                        else -raw_val
                    )
                else:
                    current_val = self._nn_leaf_side_value(raw_val, state)
                depth_idx = len(played_moves)
                curr_node: MCTSNode | None = node

                while curr_node is not None:
                    curr_node.update(current_val, played_moves)
                    parent = curr_node.parent
                    if parent is None:
                        break
                    parent_depth = depth_idx - 1
                    if (
                        side_is_root_by_depth[depth_idx]
                        != side_is_root_by_depth[parent_depth]
                    ):
                        current_val = -current_val
                    curr_node = parent
                    depth_idx = parent_depth
        except RuntimeError:
            record_fallback()
            if self.require_neural_net:
                logger.error(
                    "Async MCTS neural evaluation failed with RINGRIFT_REQUIRE_NEURAL_NET=1; "
                    "raising instead of falling back to heuristic rollouts",
                    exc_info=True,
                )
                raise
            logger.warning(
                "Async MCTS neural evaluation failed; falling back to heuristic rollouts",
                exc_info=True,
            )
            self.neural_net = None
            for node, state, played_moves in batch.leaves:
                self._init_leaf_moves_legacy(node, state)
                result = self._heuristic_rollout_legacy(state)
                players_by_depth = [m.player for m in played_moves]
                players_by_depth.append(state.current_player)
                side_is_root_by_depth = [
                    (p == self.player_number) for p in players_by_depth
                ]

                current_val = (
                    float(result)
                    if state.current_player == self.player_number
                    else -float(result)
                )
                depth_idx = len(played_moves)
                curr_node: MCTSNode | None = node
                while curr_node is not None:
                    curr_node.update(current_val, played_moves)
                    parent = curr_node.parent
                    if parent is None:
                        break
                    parent_depth = depth_idx - 1
                    if (
                        side_is_root_by_depth[depth_idx]
                        != side_is_root_by_depth[parent_depth]
                    ):
                        current_val = -current_val
                    curr_node = parent
                    depth_idx = parent_depth

    def _prepare_leaf_evaluation_incremental(
        self,
        leaves: list[tuple[MCTSNodeLite, list[MoveUndo], list[Move]]],
        mutable_state: MutableGameState,
    ) -> tuple[_EvalBatchIncremental, Future | None]:
        states: list[GameState] = []
        for _node, path_undos, _played_moves in leaves:
            for undo in path_undos:
                mutable_state.make_move(undo.move)
            immutable = mutable_state.to_immutable()
            states.append(immutable)
            for undo in reversed(path_undos):
                mutable_state.unmake_move(undo)

        cached_results: list[tuple[int, float, Any]] = []
        uncached_indices: list[int] = []
        uncached_states: list[GameState] = []

        for i, state in enumerate(states):
            state_hash = self._search_key(state)
            cached = self.transposition_table.get(state_hash)
            if cached is not None:
                cached_results.append((i, cached[0], cached[1]))
            else:
                uncached_indices.append(i)
                uncached_states.append(state)

        use_hex_nn = (
            self.hex_model is not None
            and self.hex_encoder is not None
            and states
            and states[0].board.type in (BoardType.HEXAGONAL, BoardType.HEX8)
        )
        use_vector_head = (
            self.use_vector_value_head
            and not use_hex_nn
            and bool(states)
            and infer_num_players(states[0]) > 2
        )
        value_head = (self.player_number - 1) if use_vector_head else None

        future: Future | None = None
        if uncached_states:
            if use_hex_nn:
                if self._hex_eval_executor is not None:
                    future = self._hex_eval_executor.submit(
                        self._evaluate_hex_batch, uncached_states
                    )
                else:
                    fut: Future = Future()
                    fut.set_result(self._evaluate_hex_batch(uncached_states))
                    future = fut
            else:
                if self.nn_batcher is not None:
                    future = self.nn_batcher.submit(
                        uncached_states,
                        value_head=value_head,
                    )
                else:
                    fut = Future()
                    fut.set_result(
                        self.neural_net.evaluate_batch(  # type: ignore[union-attr]
                            uncached_states,
                            value_head=value_head,
                        )
                    )
                    future = fut

        batch = _EvalBatchIncremental(
            leaves=leaves,
            states=states,
            cached_results=cached_results,
            uncached_indices=uncached_indices,
            uncached_states=uncached_states,
            use_hex_nn=bool(use_hex_nn),
        )
        return batch, future

    def _finish_leaf_evaluation_incremental(
        self,
        batch: _EvalBatchIncremental,
        future: Future | None,
        mutable_state: MutableGameState,
    ) -> None:
        states = batch.states
        use_vector_head = (
            self.use_vector_value_head
            and not batch.use_hex_nn
            and bool(states)
            and infer_num_players(states[0]) > 2
        )
        values: list[float] = [0.0] * len(states)
        policies: list[Any] = [None] * len(states)

        for idx, val, pol in batch.cached_results:
            values[idx] = val
            policies[idx] = pol

        try:
            if future is not None:
                prediction = future.result()
                self._accept_leaf_batch(
                    batch.uncached_states, batch.uncached_indices, prediction, values, policies
                )

            for i, (node, path_undos, played_moves) in enumerate(batch.leaves):
                value = values[i]
                policy = policies[i]
                state = states[i]

                if policy is not None:
                    self._update_node_policy_lite(
                        node, state, policy, bool(batch.use_hex_nn)
                    )

                players_by_depth = [u.prev_player for u in path_undos]
                players_by_depth.append(state.current_player)
                side_is_root_by_depth = [
                    (p == self.player_number) for p in players_by_depth
                ]

                raw_val = float(value) if value is not None else 0.0
                if use_vector_head:
                    current_val = (
                        raw_val
                        if state.current_player == self.player_number
                        else -raw_val
                    )
                else:
                    current_val = self._nn_leaf_side_value(raw_val, state)
                depth_idx = len(path_undos)
                curr_node: MCTSNodeLite | None = node

                while curr_node is not None:
                    curr_node.update(current_val, played_moves)
                    parent = curr_node.parent
                    if parent is None:
                        break
                    parent_depth = depth_idx - 1
                    if (
                        side_is_root_by_depth[depth_idx]
                        != side_is_root_by_depth[parent_depth]
                    ):
                        current_val = -current_val
                    curr_node = parent
                    depth_idx = parent_depth
        except RuntimeError:
            record_fallback()
            if self.require_neural_net:
                logger.error(
                    "Async MCTS neural evaluation failed with RINGRIFT_REQUIRE_NEURAL_NET=1; "
                    "raising instead of falling back to heuristic rollouts",
                    exc_info=True,
                )
                raise
            logger.warning(
                "Async MCTS neural evaluation failed; falling back to heuristic rollouts",
                exc_info=True,
            )
            self.neural_net = None
            for node, path_undos, played_moves in batch.leaves:
                for undo in path_undos:
                    mutable_state.make_move(undo.move)
                state = mutable_state.to_immutable()
                for undo in reversed(path_undos):
                    mutable_state.unmake_move(undo)

                result = self._heuristic_rollout_legacy(state)
                players_by_depth = [m.player for m in played_moves]
                players_by_depth.append(state.current_player)
                side_is_root_by_depth = [
                    (p == self.player_number) for p in players_by_depth
                ]

                current_val = (
                    float(result)
                    if state.current_player == self.player_number
                    else -float(result)
                )
                depth_idx = len(played_moves)
                curr_node: MCTSNodeLite | None = node
                while curr_node is not None:
                    curr_node.update(current_val, played_moves)
                    parent = curr_node.parent
                    if parent is None:
                        break
                    parent_depth = depth_idx - 1
                    if (
                        side_is_root_by_depth[depth_idx]
                        != side_is_root_by_depth[parent_depth]
                    ):
                        current_val = -current_val
                    curr_node = parent
                    depth_idx = parent_depth

    def _search_key(self, state: GameState) -> int:
        """``tt_key``, plus the earlier positions when the network is given them."""
        return search_key(self.neural_net, state, tt_key(state, state.zobrist_hash or 0))

    def _evaluate_hex_batch(
        self, states: list[GameState]
    ) -> tuple[list[float], list[Any]]:
        """Evaluate a batch of hex board states.

        The network's own wrapper builds the inputs, so they always have the
        feature version the checkpoint was trained with.
        """
        import torch  # Lazy import

        from .neural_net import HexNeuralNet_v2  # Lazy import for cast

        nn = self.neural_net
        assert nn is not None
        feature_batches = []
        globals_batches = []
        for s in states:
            # with_frame_stacking=True to produce model-expected channel count
            feats, globs = nn._extract_features(s, with_frame_stacking=True)
            feature_batches.append(feats)
            globals_batches.append(globs)

        # The encoder repeats the position now in the earlier frames.
        frames = getattr(self.neural_net, "history_length", 3) + 1
        for i, s in enumerate(states):
            now = np.array(feature_batches[i][: feature_batches[i].shape[0] // frames])
            earlier = earlier_frames(self.neural_net, s, now)
            if earlier is not None:
                feature_batches[i] = np.concatenate([now, *earlier], axis=0)

        hex_model = cast(HexNeuralNet_v2, self.hex_model)
        # Inputs must match the model's device and dtype: production hex models
        # sit on MPS (hexagonal) or in half precision (hex8), and CPU float32
        # inputs raised on every call, which nulled the network for the rest
        # of the game (hex8) or failed the request (hexagonal).
        param = next(hex_model.parameters())
        tensor_input = torch.as_tensor(np.array(feature_batches), dtype=param.dtype, device=param.device)
        globals_input = torch.as_tensor(np.array(globals_batches), dtype=param.dtype, device=param.device)

        with torch.no_grad():
            values_tensor, policy_logits = hex_model(
                tensor_input, globals_input, hex_mask=None
            )
            policy_probs = torch.softmax(policy_logits, dim=1)

        values_np = values_tensor.detach().float().cpu().numpy()
        if values_np.ndim == 2:
            eval_values = values_np[:, 0].astype(np.float32).tolist()
        else:
            eval_values = values_np.reshape(values_np.shape[0]).astype(np.float32).tolist()
        eval_policies = policy_probs.float().cpu().numpy()

        if (len(eval_values) != len(states) or len(eval_policies) != len(states)
                or not np.isfinite(eval_values).all() or not np.isfinite(eval_policies).all()):
            raise ValueError("invalid hex inference batch")
        # This path calls the hex model directly, bypassing NeuralNetAI.
        record_cnn_forward(len(eval_values))
        return eval_values, list(eval_policies)

    def _extract_global_features(self, state: GameState) -> np.ndarray:
        """Extract global features from game state (fallback when encoder doesn't provide them)."""
        # Basic global features (20 dimensions)
        features = np.zeros(20, dtype=np.float32)
        try:
            num_players = infer_num_players(state)
            # Rings in hand per player (read from state.players if available)
            players = getattr(state, "players", None) or []
            if players:
                for p in players:
                    idx = getattr(p, "player_number", 0) - 1
                    if 0 <= idx < min(num_players, 4):
                        features[idx] = getattr(p, "rings_in_hand", 0) / 10.0
            elif hasattr(state, 'rings_in_hand'):
                for i in range(min(num_players, 4)):
                    if i < len(state.rings_in_hand):
                        features[i] = state.rings_in_hand[i] / 10.0
            # Current player indicator (normalized to [0, 1] from 1-indexed seat)
            features[16] = (
                (state.current_player - 1) / (num_players - 1)
                if num_players > 1
                else 0.0
            )
        except Exception:
            pass
        return features

    def _update_node_policy_legacy(
        self,
        node: MCTSNode,
        state: GameState,
        policy: Any,
        use_hex_nn: bool,
    ) -> None:
        """Update node policy priors from neural network output."""
        self._update_node_policy(node, state, policy, use_hex_nn)

    def _update_node_policy(
        self,
        node: MCTSNode | MCTSNodeLite,
        state: GameState,
        policy: Any,
        use_hex_nn: bool,
    ) -> None:
        """Use the same legal-move mask for full and incremental search."""
        valid_moves_state = self.rules_engine.get_valid_moves(
            state,
            state.current_player,
        )
        if not valid_moves_state:
            return

        existing_child_keys = (
            {_move_key(c.move) for c in node.children if c.move is not None}
            if node.children
            else set()
        )
        node.policy_map = {}

        can_defer_leaf = (
            isinstance(node, MCTSNodeLite)
            and node.parent is not None
            and not node.children
        )

        prior = None
        if use_hex_nn or self.neural_net is not None:
            prior = project_policy(
                policy, valid_moves_state, state.board, self.neural_net,
                minimum=getattr(self, "min_legal_policy_mass", _MIN_LEGAL_POLICY_MASS),
                hex_encoder=use_hex_nn,
            )
        if prior is not None and prior.source == "network":
            if can_defer_leaf:
                node.defer_priors(
                    valid_moves_state,
                    [float(p) for p in prior.probabilities],
                )
                return
            node.policy_map = {
                str(move): float(prob)
                for move, prob in zip(valid_moves_state, prior.probabilities, strict=True)
            }
        elif self.nnue_policy_model is not None:
            # Fallback to NNUE policy when neural network policy unavailable
            nnue_policy = self._compute_nnue_policy(valid_moves_state, state)
            if nnue_policy:
                node.policy_map = nnue_policy
            elif can_defer_leaf:
                uniform = 1.0 / len(valid_moves_state)
                node.defer_priors(valid_moves_state, [uniform] * len(valid_moves_state))
                return
            else:
                uniform = 1.0 / len(valid_moves_state)
                for move in valid_moves_state:
                    node.policy_map[str(move)] = uniform
        elif can_defer_leaf:
            uniform = 1.0 / len(valid_moves_state)
            node.defer_priors(valid_moves_state, [uniform] * len(valid_moves_state))
            return
        else:
            uniform = 1.0 / len(valid_moves_state)
            for move in valid_moves_state:
                node.policy_map[str(move)] = uniform

        # Keep untried moves disjoint from already-expanded children (important
        # for root prior seeding + tree reuse, and for move types where
        # (type,to) is not unique, e.g. multi-ring placements or choose-line
        # segments).
        node.untried_moves = [
            m for m in valid_moves_state if _move_key(m) not in existing_child_keys
        ]

        # Apply Dirichlet noise only at root during self-play.
        self._maybe_apply_root_dirichlet_noise(node, state.board.type)

        # Order untried moves by priors when policy_map is available.
        # For progressive widening this focuses on top-prior moves; for other
        # boards it still benefits from policy guidance during expansion.
        if node.policy_map:
            node.untried_moves.sort(
                key=lambda m: node.policy_map.get(str(m), 0.0),
                reverse=True,
            )

    def _heuristic_rollout_legacy(self, state: GameState) -> float:
        """Perform heuristic-guided rollout simulation."""
        rollout_depth = 3
        rollout_state = state

        for _ in range(rollout_depth):
            if rollout_state.game_status == "completed":
                break

            moves = self.rules_engine.get_valid_moves(
                rollout_state,
                rollout_state.current_player,
            )
            if not moves:
                break

            weights = self._compute_move_weights(moves, rollout_state)
            selected_move = self.rng.choices(moves, weights=weights, k=1)[0]
            rollout_state = self.rules_engine.apply_move(
                rollout_state,
                selected_move,
            )

        # Squash into [-1, 1] like the network value: the raw evaluation
        # (hundreds, +-100000 at game end) swamped the exploration term.
        return self._squashed(self.evaluate_position(rollout_state))

    def _squashed(self, score: float) -> float:
        """A position score in [-1, 1]. Log-odds become twice the winning chance less one."""
        in_log_odds = self.config.race_scoring and not getattr(self, "_race_warned", False)
        return math.tanh(score / (2 * RACE_VALUE_SCALE if in_log_odds else _HEURISTIC_VALUE_SCALE))

    def _compute_move_weights(
        self, moves: list[Move], state: GameState
    ) -> list[float]:
        """Compute weights for move selection in rollout."""
        weights = []
        for m in moves:
            w = 1.0
            raw_type = m.type.value if hasattr(m.type, "value") else str(m.type)
            move_type = convert_legacy_move_type(raw_type, warn=False)
            if move_type in ("choose_territory_option", "eliminate_rings_from_stack"):
                w = 100.0
            elif move_type in ("process_line", "choose_line_option"):
                w = 50.0
            elif move_type == "continue_capture_segment":
                w = 20.0
            elif move_type == "overtaking_capture":
                w = 10.0
            elif move_type == "move_stack":
                to_key = m.to.to_key()
                if to_key in state.board.stacks:
                    w = 5.0
                else:
                    w = 2.0
            elif move_type == "place_ring":
                w = 1.5
            weights.append(w)
        return weights

    def _immediate_win_child_legacy(
        self,
        children: list[MCTSNode],
        game_state: GameState,
    ) -> MCTSNode | None:
        """Prefer a proven finish, including mandatory payments and no-ops.

        A reused path is only a nomination. A single *expanded* child can
        hide alternatives, so verify each forced step on the current board.
        Never assume an opponent will cooperate or change the visit policy.
        """
        for child in sorted(children, key=lambda c: c.visits, reverse=True):
            if child.move is None:
                continue
            end = child
            for _ in range(8):
                if (end.game_state.game_status != "active" or end.game_state.current_player != self.player_number
                        or len(end.children) != 1 or end.untried_moves):
                    break
                end = end.children[0]
            if end.game_state.game_status != "completed" or end.game_state.winner != self.player_number:
                continue
            after = self.rules_engine.apply_move(game_state, child.move)
            for _ in range(8):
                if after.game_status != "active" or after.current_player != self.player_number:
                    break
                options = self.rules_engine.get_valid_moves(after, self.player_number)
                if len(options) != 1:
                    break
                after = self.rules_engine.apply_move(after, options[0])
            if after.game_status == "completed" and after.winner == self.player_number:
                return child
        return None

    def _select_best_move_legacy(
        self,
        root: MCTSNode,
        valid_moves: list[Move],
        game_state: GameState,
    ) -> tuple[Move | None, dict[str, float] | None]:
        """Select best move from legacy tree based on visit counts."""
        # Build a set of valid move signatures for efficient lookup.
        # Include player attribute to catch stale moves from tree reuse where
        # the acting player or their resources (e.g., rings_in_hand) changed.
        valid_moves_set = {_move_key(m) for m in valid_moves}

        # Filter children to only those with currently valid moves.
        # This is critical for tree reuse scenarios where children were
        # expanded when a different player had the turn or when player
        # resources have changed (e.g., rings_in_hand depleted).
        valid_children = [
            c for c in root.children
            if c.move is not None and _move_key(c.move) in valid_moves_set
        ]

        if valid_children:
            # Children of a reused tree carry moves from an earlier search
            # (other timestamps): report and play the current legal objects.
            legal_by_key = {_move_key(m): m for m in valid_moves}

            def legal(child: MCTSNode) -> Move:
                return legal_by_key[_move_key(cast(Move, child.move))]

            total_visits = sum(c.visits for c in valid_children)
            if not total_visits:
                record_fallback("search_incomplete")
            policy: dict[str, float] = {}
            if total_visits > 0:
                for child in valid_children:
                    policy[str(legal(child))] = child.visits / total_visits
            else:
                uniform = 1.0 / len(valid_children)
                for child in valid_children:
                    policy[str(legal(child))] = uniform

            best_child = max(valid_children, key=lambda c: c.visits)
            if not self.self_play:
                # A move that wins at once ties with near-certain wins on
                # value, so visits alone may pick a slower line.
                winning_child = self._immediate_win_child_legacy(
                    valid_children, game_state
                )
                if winning_child is not None:
                    best_child = winning_child
            selected_child = best_child
            if self.self_play:
                temperature = self._get_selfplay_temperature(game_state)
                selected_child = self._sample_child_by_temperature(
                    valid_children, temperature
                )
            selected = legal(selected_child)

            self.last_root = selected_child
            self.last_root.parent = None

            # Extra validation: ensure selected move matches a valid move.
            # This should always pass given the filtering above, but we keep
            # it as a safety net.
            if selected is not None:
                is_valid = _move_key(selected) in valid_moves_set
                if not is_valid:
                    logger.warning(
                        "MCTS legacy selected invalid move %s "
                        "(not in valid_moves), falling back to random",
                        selected.type if selected else None,
                    )
                    record_fallback("search_incomplete")
                    selected = self.get_random_element(valid_moves)
                    policy = {
                        str(m): (1.0 if m == selected else 0.0)
                        for m in valid_moves
                    }
                    self.last_root = None  # Discard stale tree
        else:
            record_fallback("search_incomplete")
            self.last_root = None
            selected = self.get_random_element(valid_moves)
            policy = {
                str(m): (1.0 if m == selected else 0.0)
                for m in valid_moves
            }

        self.move_count += 1
        return selected, policy

    # =========================================================================
    # Incremental Search Methods (Make/Unmake Pattern)
    # =========================================================================

    def _search_incremental(
        self,
        game_state: GameState,
        valid_moves: list[Move],
    ) -> tuple[Move | None, dict[str, float] | None]:
        """Incremental MCTS search using make/unmake on MutableGameState.

        This provides significant speedup by avoiding object allocation
        overhead during tree search. State is modified in-place and restored
        using MoveUndo tokens.
        """
        # MCTS parameters - time limit based on difficulty
        if self.config.think_time is not None and self.config.think_time > 0:
            time_limit = self.config.think_time / 1000.0
        else:
            time_limit = 1.0 + (self.config.difficulty * 0.5)

        # Reset self-play root noise flag for this search.
        self._dirichlet_applied_this_search = False

        # Create mutable state once for the entire search
        mutable_state = MutableGameState.from_immutable(game_state)
        board_type = mutable_state.board_type

        # Tree Reuse: Check if we have a subtree for the current state
        root: MCTSNodeLite | None = None
        if self._mp_reuse_ok and self.last_root_lite is not None and game_state.move_history:
            last_move = game_state.move_history[-1]
            for child in self.last_root_lite.children:
                if child.move is not None and _moves_match(child.move, last_move):
                    root = child
                    root.parent = None
                    break

        # CRITICAL: Validate reused subtree is compatible with current phase.
        # Phase transitions (e.g., line_processing → territory_processing)
        # happen atomically during apply_move, so a reused subtree may have
        # children/untried_moves from a different phase. If the valid_moves
        # don't match what the reused tree expects, discard it and start fresh.
        if root is not None:
            # Check if any child moves match the current valid_moves
            valid_move_types = {m.type for m in valid_moves}
            child_move_types = {c.move.type for c in root.children if c.move is not None}
            untried_move_types = {m.type for m in root.untried_moves}
            tree_move_types = child_move_types | untried_move_types

            # If the tree's move types don't overlap with valid moves,
            # the tree is stale (phase transition occurred) - discard it.
            if tree_move_types and not (tree_move_types & valid_move_types):
                root = None  # Discard stale tree

        if root is None:
            root = MCTSNodeLite()
            root.untried_moves = list(valid_moves)
        else:
            # CRITICAL: When reusing a subtree, prune stale children and untried
            # moves against the current valid move set.
            valid_move_keys = {_move_key(m) for m in valid_moves}
            valid_move_strings = {str(m) for m in valid_moves}

            root.children = [
                child
                for child in root.children
                if child.move is not None
                and _move_key(child.move) in valid_move_keys
            ]
            root.untried_moves = [
                m
                for m in root.untried_moves
                if _move_key(m) in valid_move_keys
            ]
            if root.policy_map:
                root.policy_map = {
                    k: v for k, v in root.policy_map.items()
                    if k in valid_move_strings
                }

            if not root.children and not root.untried_moves:
                root = None

        if root is None:
            root = MCTSNodeLite()
            root.untried_moves = list(valid_moves)

        # Seed NN priors at root for large boards to align with progressive widening.
        self._maybe_seed_root_priors(root, game_state)
        root.to_move_is_root = game_state.current_player == self.player_number

        end_time = time.monotonic() + time_left(time_limit, self._history_seconds)
        cutoff = active_deadline()
        if cutoff is not None:
            end_time = min(end_time, cutoff)
        default_batch_size = self._default_leaf_batch_size()
        node_count = 1
        work = current_work.get()
        if work is not None:
            work.begin(root, "incremental")

        pending_batch: _EvalBatchIncremental | None = None
        pending_future: Future | None = None

        # MCTS implementation with PUCT using make/unmake
        while time.monotonic() < end_time and not decision_expired():
            if pending_future is not None and pending_future.done():
                assert pending_batch is not None
                self._finish_leaf_evaluation_incremental(
                    pending_batch, pending_future, mutable_state
                )
                pending_batch = None
                pending_future = None

            if self.enable_dynamic_batching and self.dynamic_sizer is not None:
                batch_size = self.dynamic_sizer.get_optimal_batch_size(
                    node_count
                )
            else:
                batch_size = default_batch_size

            # Collect leaves for batch evaluation
            leaves: list[tuple[MCTSNodeLite, list[MoveUndo], list[Move]]] = []

            for _ in range(batch_size):
                # Selection phase with make_move tracking
                node, path_undos, played_moves = self._select_with_mutable(
                    root, mutable_state
                )

                # Expansion phase
                if node.untried_moves and self._can_expand_node(node, board_type):
                    m = self._select_untried_move(node, board_type)
                    undo = mutable_state.make_move(m)
                    path_undos.append(undo)

                    prior = node.policy_map.get(str(m))
                    child = node.add_child(
                        m,
                        prior=prior,
                        to_move_is_root=(
                            mutable_state.current_player == self.player_number
                        ),
                    )
                    node = child
                    node_count += 1
                    played_moves.append(m)

                leaves.append((node, path_undos, played_moves))
                if work is not None:
                    work.path(played_moves, self.player_number, node.to_move_is_root, mutable_state.game_status)

                # Restore state for next iteration in batch
                for undo in reversed(path_undos):
                    mutable_state.unmake_move(undo)

                if time.monotonic() >= end_time or decision_expired():
                    break

            if not leaves:
                break

            if (
                self.enable_async_nn_eval
                and self.neural_net is not None
            ):
                if pending_future is not None:
                    assert pending_batch is not None
                    self._finish_leaf_evaluation_incremental(
                        pending_batch, pending_future, mutable_state
                    )
                    pending_batch = None
                    pending_future = None

                pending_batch, pending_future = (
                    self._prepare_leaf_evaluation_incremental(
                        leaves, mutable_state
                    )
                )
                if pending_future is None:
                    self._finish_leaf_evaluation_incremental(
                        pending_batch, None, mutable_state
                    )
                    pending_batch = None
            else:
                # Evaluation Phase - replay paths and evaluate
                self._evaluate_leaves_incremental(
                    leaves, mutable_state, root
                )

        # Ensure any pending eval is incorporated before final stats/policy.
        if pending_future is not None and pending_batch is not None:
            self._finish_leaf_evaluation_incremental(
                pending_batch, pending_future, mutable_state
            )
            pending_batch = None
            pending_future = None

        # Record memory sample if dynamic batching is enabled
        if self.enable_dynamic_batching and self.dynamic_sizer is not None:
            self.dynamic_sizer.record_memory_sample(node_count)

        if work is not None:
            work.finish(root, node_count - 1)
        self._log_stats()

        # Store root for training (visit count extraction) BEFORE selecting best child
        self._training_root_lite = root
        self._training_root = None  # Clear legacy root

        # Select best move based on visits
        return self._select_best_move_incremental(root, valid_moves, game_state)

    def _select_with_mutable(
        self,
        node: MCTSNodeLite,
        mutable_state: MutableGameState,
    ) -> tuple[MCTSNodeLite, list[MoveUndo], list[Move]]:
        """Traverse tree using make_move, tracking path for unmake.

        Returns:
            Tuple of (selected node, undo tokens, played moves)
        """
        path_undos: list[MoveUndo] = []
        played_moves: list[Move] = []
        board_type = mutable_state.board_type

        # Selection - traverse to leaf
        while node.children and (
            not node.untried_moves
            or not self._can_expand_node(node, board_type)
        ):
            node.to_move_is_root = mutable_state.current_player == self.player_number
            c_puct, rave_k, fpu_red = self._puct_params_for_node(
                node,
                mutable_state.current_phase,
            )
            node = node.uct_select_child(
                c_puct=c_puct,
                rave_k=rave_k,
                fpu_reduction=fpu_red,
            )
            if node.move is not None:
                undo = mutable_state.make_move(node.move)
                path_undos.append(undo)
                played_moves.append(node.move)

        return node, path_undos, played_moves

    def _evaluate_leaves_incremental(
        self,
        leaves: list[tuple[MCTSNodeLite, list[MoveUndo], list[Move]]],
        mutable_state: MutableGameState,
        root: MCTSNodeLite,
    ) -> None:
        """Evaluate leaf nodes using make/unmake pattern.

        For each leaf, we replay the path to reach that state,
        evaluate, then unmake to return to root.
        """
        if self.neural_net:
            try:
                # Batch evaluation - collect states
                states: list[GameState] = []
                for _node, path_undos, _played_moves in leaves:
                    # Replay path to reach this leaf
                    for undo in path_undos:
                        mutable_state.make_move(undo.move)

                    # Convert to immutable for evaluation
                    immutable = mutable_state.to_immutable()
                    states.append(immutable)

                    # Unmake to return to root
                    for undo in reversed(path_undos):
                        mutable_state.unmake_move(undo)

                # Check transposition table
                cached_results: list[tuple[int, float, Any]] = []
                uncached_indices: list[int] = []
                uncached_states: list[GameState] = []

                for i, state in enumerate(states):
                    state_hash = self._search_key(state)
                    cached = self.transposition_table.get(state_hash)
                    if cached is not None:
                        cached_results.append((i, cached[0], cached[1]))
                    else:
                        uncached_indices.append(i)
                        uncached_states.append(state)

                values: list[float] = [0.0] * len(states)
                policies: list[Any] = [None] * len(states)

                for idx, val, pol in cached_results:
                    values[idx] = val
                    policies[idx] = pol

                use_hex_nn = (
                    self.hex_model is not None
                    and self.hex_encoder is not None
                    and states
                    and states[0].board.type in (BoardType.HEXAGONAL, BoardType.HEX8)
                )
                use_vector_head = (
                    self.use_vector_value_head
                    and not use_hex_nn
                    and bool(states)
                    and infer_num_players(states[0]) > 2
                )
                value_head = (self.player_number - 1) if use_vector_head else None

                if uncached_states:
                    if use_hex_nn:
                        prediction = self._evaluate_hex_batch(
                            uncached_states
                        )
                    else:
                        prediction = (
                            self.nn_batcher.evaluate(
                                uncached_states,
                                value_head=value_head,
                            )
                            if self.nn_batcher is not None
                            else self.neural_net.evaluate_batch(
                                uncached_states,
                                value_head=value_head,
                            )
                        )

                    self._accept_leaf_batch(
                        uncached_states, uncached_indices, prediction, values, policies
                    )

                # Process results and backpropagate
                for i, (node, path_undos, played_moves) in enumerate(leaves):
                    value = values[i]
                    policy = policies[i]
                    state = states[i]

                    if policy is not None:
                        self._update_node_policy_lite(
                            node, state, policy, bool(use_hex_nn)
                        )

                    # Backpropagation: store values from the perspective of the
                    # side-to-move at each node (root player vs opponent coalition).
                    players_by_depth = [u.prev_player for u in path_undos]
                    players_by_depth.append(state.current_player)
                    side_is_root_by_depth = [
                        (p == self.player_number) for p in players_by_depth
                    ]

                    raw_val = float(value) if value is not None else 0.0
                    if use_vector_head:
                        current_val = (
                            raw_val
                            if state.current_player == self.player_number
                            else -raw_val
                        )
                    else:
                        current_val = self._nn_leaf_side_value(raw_val, state)
                    depth_idx = len(path_undos)
                    curr_node: MCTSNodeLite | None = node

                    while curr_node is not None:
                        curr_node.update(current_val, played_moves)
                        parent = curr_node.parent
                        if parent is None:
                            break
                        parent_depth = depth_idx - 1
                        if (
                            side_is_root_by_depth[depth_idx]
                            != side_is_root_by_depth[parent_depth]
                        ):
                            current_val = -current_val
                        curr_node = parent
                        depth_idx = parent_depth

                return

            except RuntimeError:
                record_fallback()
                logger.warning(
                    "MCTS neural evaluation failed; falling back to heuristic rollouts",
                    exc_info=True,
                )
                if self.require_neural_net:
                    logger.error(
                        "RINGRIFT_REQUIRE_NEURAL_NET=1 set; raising instead of falling back",
                        exc_info=True,
                    )
                    raise
                self.neural_net = None

        # Fallback to Heuristic Rollout with make/unmake
        for node, path_undos, played_moves in leaves:
            # Replay path to reach this leaf
            for undo in path_undos:
                mutable_state.make_move(undo.move)

            leaf_player = mutable_state.current_player

            # Perform rollout
            result = self._heuristic_rollout_mutable(mutable_state)

            # Unmake to return to root
            for undo in reversed(path_undos):
                mutable_state.unmake_move(undo)

            # Convert the resulting root-perspective rollout value into the
            # leaf side-to-move (root vs coalition) perspective.
            players_by_depth = [u.prev_player for u in path_undos]
            players_by_depth.append(leaf_player)
            side_is_root_by_depth = [
                (p == self.player_number) for p in players_by_depth
            ]

            current_val = (
                float(result)
                if leaf_player == self.player_number
                else -float(result)
            )
            depth_idx = len(path_undos)
            curr_node: MCTSNodeLite | None = node
            while curr_node is not None:
                curr_node.update(current_val, played_moves)
                parent = curr_node.parent
                if parent is None:
                    break
                parent_depth = depth_idx - 1
                if (
                    side_is_root_by_depth[depth_idx]
                    != side_is_root_by_depth[parent_depth]
                ):
                    current_val = -current_val
                curr_node = parent
                depth_idx = parent_depth

    def _heuristic_rollout_mutable(
        self, mutable_state: MutableGameState
    ) -> float:
        """Perform heuristic-guided rollout simulation using make/unmake.

        All rollout moves are made and then unmade to preserve state.
        """
        rollout_depth = 3
        rollout_undos: list[MoveUndo] = []

        for _ in range(rollout_depth):
            if mutable_state.is_game_over():
                break

            # Get valid moves from immutable conversion
            immutable = mutable_state.to_immutable()
            moves = self.rules_engine.get_valid_moves(
                immutable,
                mutable_state.current_player,
            )
            if not moves:
                break

            weights = self._compute_move_weights_mutable(moves, mutable_state)
            selected_move = self.rng.choices(moves, weights=weights, k=1)[0]
            undo = mutable_state.make_move(selected_move)
            rollout_undos.append(undo)

        # Evaluate at rollout end
        result = self._evaluate_mutable(mutable_state)

        # Unmake all rollout moves
        for undo in reversed(rollout_undos):
            mutable_state.unmake_move(undo)

        # Same [-1, 1] scale as _heuristic_rollout_legacy.
        return self._squashed(result)

    def _compute_move_weights_mutable(
        self, moves: list[Move], state: MutableGameState
    ) -> list[float]:
        """Compute weights for move selection in mutable rollout."""
        weights = []
        for m in moves:
            w = 1.0
            raw_type = m.type.value if hasattr(m.type, "value") else str(m.type)
            move_type = convert_legacy_move_type(raw_type, warn=False)
            if move_type in ("choose_territory_option", "eliminate_rings_from_stack"):
                w = 100.0
            elif move_type in ("process_line", "choose_line_option"):
                w = 50.0
            elif move_type == "continue_capture_segment":
                w = 20.0
            elif move_type == "overtaking_capture":
                w = 10.0
            elif move_type == "move_stack":
                to_key = m.to.to_key()
                if to_key in state.stacks:
                    w = 5.0
                else:
                    w = 2.0
            elif move_type == "place_ring":
                w = 1.5
            weights.append(w)
        return weights

    def _ensure_gpu_initialized(self, game_state: GameState | None = None) -> bool:
        """Initialize the incremental rollout evaluator for this board and seat count."""
        if game_state is None:
            return bool(self._gpu_available)
        board_type = game_state.board.type
        players = len(game_state.players)
        if (board_type, players) != (self._board_type_cached, self._num_players_cached):
            self._board_type_cached = board_type
            self._num_players_cached = players
            self._board_size = game_state.board.size
            self._gpu_available = None
            self._gpu_evaluator = None

        if self._gpu_available is not None:
            return self._gpu_available

        # hybrid_gpu uses y * size + x on square arrays. Negative hex coordinates
        # can alias other cells. Neural hex inference has its own encoder.
        if not self._gpu_enabled or board_type not in (BoardType.SQUARE8, BoardType.SQUARE19):
            self._gpu_available = False
            return False

        try:
            from .gpu_batch import GPUHeuristicEvaluator, get_device

            self._gpu_device = get_device(prefer_gpu=True)
            self._gpu_available = self._gpu_device.type in ("cuda", "mps")

            if self._gpu_available:
                self._gpu_evaluator = GPUHeuristicEvaluator(
                    device=self._gpu_device,
                    board_size=self._board_size,
                    num_players=self._num_players_cached,
                )
                logger.info(
                    f"MCTSAI: incremental rollout evaluator initialized on {self._gpu_device} "
                    f"(board={self._board_size}x{self._board_size})"
                )
            else:
                logger.info(
                    f"MCTSAI: No GPU available (device={self._gpu_device.type}), "
                    "using CPU evaluation"
                )
        except Exception as e:
            logger.warning(f"MCTSAI: GPU initialization failed, using CPU: {e}")
            self._gpu_available = False

        return self._gpu_available

    def _evaluate_mutable(self, state: MutableGameState) -> float:
        """Evaluate MutableGameState for MCTS rollout.

        GPU Acceleration:
            When GPU is available, uses GPU heuristic evaluator for faster
            position evaluation. Falls back to CPU when GPU unavailable.
            Control via RINGRIFT_GPU_MCTS_DISABLE=1 environment variable.
        """
        if state.is_game_over():
            winner = state.get_winner()
            if winner == self.player_number:
                return 100000.0
            elif winner is not None:
                return -100000.0
            else:
                return 0.0

        immutable = state.to_immutable()

        # GPU evaluation path
        if self._gpu_available and self._gpu_evaluator is not None and not uses_multiplier_scoring(state):
            try:
                from .hybrid_gpu import batch_game_states_to_gpu

                # Single-state batch evaluation
                gpu_state = batch_game_states_to_gpu(
                    [immutable],
                    self._gpu_device,
                    self._board_size or 8,
                )
                scores_tensor = self._gpu_evaluator.evaluate_batch(
                    gpu_state, self.player_number
                )
                return float(scores_tensor[0].cpu().item())
            except Exception as e:
                # Fall back to CPU on GPU error
                logger.debug(f"MCTSAI: GPU eval failed, using CPU: {e}")

        # CPU fallback
        return self.evaluate_position(immutable)

    def _update_node_policy_lite(
        self,
        node: MCTSNodeLite,
        state: GameState,
        policy: Any,
        use_hex_nn: bool,
    ) -> None:
        """Update lite node policy priors from neural network output."""
        self._update_node_policy(node, state, policy, use_hex_nn)

    def _select_best_move_incremental(
        self,
        root: MCTSNodeLite,
        valid_moves: list[Move],
        game_state: GameState,
    ) -> tuple[Move | None, dict[str, float] | None]:
        """Select best move from incremental tree based on visit counts."""
        # Build a set of valid move signatures for efficient lookup.
        # Include player attribute to catch stale moves from tree reuse where
        # the acting player or their resources (e.g., rings_in_hand) changed.
        valid_moves_set = {_move_key(m) for m in valid_moves}

        # Filter children to only those with currently valid moves.
        # This is critical for tree reuse scenarios where children were
        # expanded when a different player had the turn or when player
        # resources have changed (e.g., rings_in_hand depleted).
        valid_children = [
            c for c in root.children
            if c.move is not None and _move_key(c.move) in valid_moves_set
        ]

        if valid_children:
            legal_by_key = {_move_key(m): m for m in valid_moves}

            def legal(child: MCTSNodeLite) -> Move:
                return legal_by_key[_move_key(cast(Move, child.move))]

            total_visits = sum(c.visits for c in valid_children)
            if not total_visits:
                record_fallback("search_incomplete")
            policy: dict[str, float] = {}
            if total_visits > 0:
                for child in valid_children:
                    if child.move is not None:
                        policy[str(legal(child))] = child.visits / total_visits
            else:
                uniform = 1.0 / len(valid_children)
                for child in valid_children:
                    if child.move is not None:
                        policy[str(legal(child))] = uniform

            best_child = max(valid_children, key=lambda c: c.visits)
            selected_child = best_child
            if self.self_play:
                temperature = self._get_selfplay_temperature(game_state)
                selected_child = self._sample_child_by_temperature(
                    valid_children, temperature
                )
            selected = legal(selected_child)

            self.last_root_lite = selected_child
            self.last_root_lite.parent = None

            # Extra validation: ensure selected move matches a valid move.
            # This should always pass given the filtering above, but we keep
            # it as a safety net.
            if selected is not None:
                is_valid = _move_key(selected) in valid_moves_set
                if not is_valid:
                    logger.warning(
                        "MCTS incremental selected invalid move %s "
                        "(not in valid_moves), falling back to random",
                        selected.type if selected else None,
                    )
                    record_fallback("search_incomplete")
                    selected = self.get_random_element(valid_moves)
                    policy = {
                        str(m): (1.0 if m == selected else 0.0)
                        for m in valid_moves
                    }
                    self.last_root_lite = None  # Discard stale tree
        else:
            record_fallback("search_incomplete")
            self.last_root_lite = None
            selected = self.get_random_element(valid_moves)
            policy = {
                str(m): (1.0 if m == selected else 0.0)
                for m in valid_moves
            }

        self.move_count += 1
        return selected, policy
