"""
Descent AI implementation for RingRift.

This agent implements a Descent / UBFM‑style tree search (inspired by
“A Simple AlphaZero” – arXiv:2008.01188v4) over a shared rules engine.

When ``config.use_incremental_search`` is True (default: False, since the
make/unmake phase model is simplified and lost 6-15 at level 6), DescentAI uses
the make/unmake pattern on ``MutableGameState`` for faster search by
avoiding repeated object allocation. When False, it falls back to the
legacy immutable state cloning via ``apply_move()``. Both modes are kept
for A/B testing and for backwards‑compatible behaviour.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import time
from enum import Enum
from typing import Any

from .inference_evidence import checked_values, record_fallback, record_no_search
from .legal_priors import project_policy, uniform_prior
from ..models import AIConfig, BoardType, GamePhase, GameState, Move, MoveType
from ..rules.multiplier_scoring import uses_multiplier_scoring
from ..rules.mutable_state import MutableGameState
from ..utils.memory_config import MemoryConfig
from .base import BaseAI
from .mcts_tree import _move_key as _semantic_move_key
from .position_history import begin_search, search_key, time_left
from .tt_key import tt_key
from .turn_budget import check_search_cancelled
from .bounded_transposition_table import BoundedTranspositionTable
from .game_state_utils import infer_num_players, victory_progress_for_player
from .multiplayer_value import mover_value_reference, root_value_from_mover_value

# Lazy imports for neural network components to avoid loading torch when not needed

# Optional GPU heuristic evaluation - try but don't fail if unavailable
GPU_HEURISTIC_AVAILABLE = False
GPUHeuristicEvaluator = None  # type: ignore
GPUBoardState = None  # type: ignore

logger = logging.getLogger(__name__)

# Maximum search depth to prevent stack overflow in degenerate cases (e.g.,
# transposition table cycles or extremely long game sequences). When this
# depth is reached, we return a heuristic evaluation instead of continuing
# the descent.
MAX_SEARCH_DEPTH = 500
# Scoring that may not fit the time left looks at the clock about this often.
SECONDS_BETWEEN_CLOCK_CHECKS = 0.3
# Scoring that ends this soon after the deadline is finished, because the time
# already spent on a dropped position is lost.
SCORING_GRACE_SECONDS = 1.0

# Calls with fewer positions than this say too little about the pace of a large one.
# square19 scores only 8 at a time, so it must stay below that.
MIN_POSITIONS_FOR_PACE = 4


def _env_on(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


# Whole-turn tactics (turn_tactics.py), both off by default. TURN_WIN plays
# a win that needs the rest of this turn before searching; TURN_SAFETY
# swaps a move that ends the turn for the next-ranked one when the
# opponent could then win in its next turn. TURN_TACTICS_SHARE is the part
# of the think time kept for them. On 18 Dec 2026 (square8 2p, fair
# timing) the win search alone at a 10% share was the best setting; the
# safety check rarely finishes in time and lost strength, so the ladder
# switch (AIConfig.turn_tactics) turns on the win search only.
TURN_WIN_SEARCH = _env_on("RINGRIFT_DESCENT_TURN_WIN", "0")
TURN_SAFETY_CHECK = _env_on("RINGRIFT_DESCENT_TURN_SAFETY", "0")
TURN_TACTICS_SHARE = float(os.environ.get("RINGRIFT_DESCENT_TURN_TACTICS_SHARE", "0.1"))
TURN_SAFETY_CANDIDATES = int(os.environ.get("RINGRIFT_DESCENT_TURN_SAFETY_CANDIDATES", "4"))
# Part of the move time held for the safety check (20 Dec 2026). Defaults to
# the tactics share, so the check keeps the time it had before.
TURN_SAFETY_SHARE = float(os.environ.get("RINGRIFT_DESCENT_TURN_SAFETY_SHARE", str(TURN_TACTICS_SHARE)))


class NodeStatus(Enum):
    HEURISTIC = 0
    PROVEN_WIN = 1
    PROVEN_LOSS = 2
    DRAW = 3


def _backed_value(best: float, *, maximizing: bool, complete: bool) -> tuple[float, NodeStatus]:
    """Only propagate a forced outcome when the visited children prove it.

    One winning move suffices for the actor. A loss needs every legal reply
    covered. The tail of the widening queue can be truncated, so an empty
    queue alone is not evidence. Ancestors also use +/-1 as proof markers.
    """
    if best == 1.0 and (maximizing or complete):
        return best, NodeStatus.PROVEN_WIN
    if best == -1.0 and (not maximizing or complete):
        return best, NodeStatus.PROVEN_LOSS
    return max(-0.99, min(0.99, best)), NodeStatus.HEURISTIC


def _matching_legal_move(move: Move, valid_moves: list[Move]) -> Move | None:
    """The legal move that is the same move as ``move``, else None.

    Moves carry a timestamp, so ``move in valid_moves`` (pydantic equality)
    missed a stored move whenever the position was reached at another time.
    """
    key = _semantic_move_key(move)
    for legal in valid_moves:
        if _semantic_move_key(legal) == key:
            return legal
    return None


class DescentAI(BaseAI):
    """AI that uses a Descent / UBFM‑style tree search.

    DescentAI incrementally extends the most promising sequence of actions
    towards terminal states, using bounded transposition tables and an
    optional neural network backend for value/policy estimates. It supports
    both immutable (legacy) and mutable (make/unmake) search modes, gated
    by ``config.use_incremental_search``.

    Configuration overview (:class:`AIConfig` / related fields):

    - ``use_incremental_search``: When ``True`` (default False), uses the
      :class:`MutableGameState` make/unmake path; when ``False``, falls
      back to the legacy immutable path.
    - ``think_time``: Per‑move wall‑clock budget in milliseconds. When
      set to a positive value, both legacy and incremental paths treat
      this purely as a **search time limit**; when unset or non‑positive,
      a difficulty‑scaled default is used (roughly 0.1s–2.0s).
    - ``randomness``: Passed through to :meth:`BaseAI.should_pick_random_move`
      for occasional random move selection before entering the Descent
      loop.
    - ``nn_model_id`` / related NN config: Threaded into
      :class:`NeuralNetAI` to control which checkpoint and architecture
      are used for value/policy estimates when available. When no model
      can be loaded, the agent safely degrades to purely heuristic search.

    Memory configuration:
        Transposition table sizing is controlled by :class:`MemoryConfig`,
        which is either provided explicitly via ``memory_config`` or
        derived from the environment. This determines the effective cap on
        stored nodes and thus memory usage during deep searches.
    """

    def __init__(
        self,
        player_number: int,
        config: AIConfig,
        memory_config: MemoryConfig | None = None,
    ):
        super().__init__(player_number, config)

        # Determine whether neural-network-backed evaluation should be used.
        # Priority:
        # - Explicit AIConfig.use_neural_net when provided.
        # - RINGRIFT_DISABLE_NEURAL_NET env var can globally disable NN usage.
        disable_nn_env = os.environ.get("RINGRIFT_DISABLE_NEURAL_NET", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.require_neural_net = os.environ.get("RINGRIFT_REQUIRE_NEURAL_NET", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        use_nn_config = getattr(config, "use_neural_net", None)
        # Default to True (preserve existing behaviour) when unset.
        self.use_neural_net: bool = bool(
            (use_nn_config if use_nn_config is not None else True)
            and not disable_nn_env
            and not config.race_scoring
        )

        # Try to load neural net for evaluation when enabled.
        # NeuralNetAI now uses lazy initialization to select the correct
        # board-specific model (RingRiftCNN_MPS for square, HexNeuralNet for hex)
        # when it first sees a game state.
        self.neural_net: NeuralNetAI | None = None
        self.hex_encoder: ActionEncoderHex | None = None

        if self.use_neural_net:
            try:
                from .neural_net import NeuralNetAI  # Lazy import
                self.neural_net = NeuralNetAI(player_number, config)
            except (ImportError, ModuleNotFoundError, RuntimeError, FileNotFoundError, OSError):
                if self.require_neural_net:
                    raise
                # On any failure, degrade gracefully to heuristic-only search.
                logger.warning(
                    "DescentAI failed to initialize NeuralNetAI; "
                    "falling back to heuristic-only search",
                    exc_info=True,
                )
                self.neural_net = None
                self.use_neural_net = False

        # Hex-specific action encoder (used for move index calculation on hex boards)
        if self.neural_net is not None:
            from .neural_net import ActionEncoderHex  # Lazy import
            self.hex_encoder = ActionEncoderHex()
        # Per-instance neural batcher for safe, synchronous batched evaluation.
        self.nn_batcher: AsyncNeuralBatcher | None = None
        if self.neural_net is not None:
            from .async_nn_eval import AsyncNeuralBatcher  # Lazy import
            self.nn_batcher = AsyncNeuralBatcher(self.neural_net)
        # Optional async NN evaluation to overlap CPU expansion with background
        # inference. Enabled via env var and only when a non-CPU device is used.
        async_env = os.environ.get("RINGRIFT_DESCENT_ASYNC_NN_EVAL", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.enable_async_nn_eval: bool = False
        if async_env and self.neural_net is not None:
            dev = getattr(self.neural_net, "device", "cpu")
            dev_type = dev if isinstance(dev, str) else getattr(dev, "type", "cpu")
            if dev_type != "cpu":
                self.enable_async_nn_eval = True

        # Memory configuration for bounded structures
        self.memory_config = memory_config or MemoryConfig.from_env()

        # GPU heuristic evaluator for batch fallback (when NN unavailable)
        self.gpu_heuristic: GPUHeuristicEvaluator | None = None
        self.use_gpu_heuristic = os.environ.get("RINGRIFT_DESCENT_GPU_HEURISTIC", "").lower() in {
            "1", "true", "yes", "on"
        }
        if self.use_gpu_heuristic and GPU_HEURISTIC_AVAILABLE and not self.neural_net and not config.race_scoring:
            try:
                from .gpu_batch import get_device
                self.gpu_heuristic = GPUHeuristicEvaluator(device=get_device())
                logger.info("DescentAI initialized with GPU heuristic evaluator")
            except (ImportError, RuntimeError):
                logger.warning("Failed to initialize GPU heuristic evaluator", exc_info=True)
                self.gpu_heuristic = None

        # FastGeometry-backed heuristic evaluator for single-position fallback
        # (when neural net is unavailable). Uses pre-computed geometry tables
        # for ~3-5x faster evaluation than naive implementations.
        self._heuristic_evaluator: HeuristicEvaluator | None = None
        self._use_heuristic_fallback = os.environ.get(
            "RINGRIFT_DESCENT_HEURISTIC_FALLBACK", "true"
        ).lower() in {"1", "true", "yes", "on"}
        if self._use_heuristic_fallback and not self.neural_net:
            try:
                from .evaluation_provider import EvaluatorConfig, HeuristicEvaluator
                eval_config = EvaluatorConfig(
                    eval_mode="light",  # Use light mode for fast Descent fallback
                    difficulty=config.difficulty,
                )
                self._heuristic_evaluator = HeuristicEvaluator(
                    player_number=player_number,
                    config=eval_config,
                )
                logger.info("DescentAI initialized with FastGeometry heuristic evaluator")
            except (ImportError, RuntimeError, ValueError):
                logger.warning(
                    "Failed to initialize heuristic evaluator; "
                    "falling back to simple material difference",
                    exc_info=True,
                )
                self._heuristic_evaluator = None

        # Transposition table to store values with bounded memory
        # Key: state_hash, Value: (value, children_values, status)
        # Entry size estimate: ~10000 bytes per entry.
        # Chain captures create many children per node, each storing
        # (Move, value) tuples. Conservative estimate to prevent OOM.
        tt_limit = self.memory_config.get_transposition_table_limit_bytes()
        self.transposition_table = BoundedTranspositionTable.from_memory_limit(
            tt_limit,
            entry_size_estimate=10000,
        )

        # Track last root state key for visit distribution extraction
        self._last_root_state_key: int | None = None

        # Whole-turn tactics (see TURN_WIN_SEARCH above) and the search
        # time left after them for this move (None: the configured time).
        self.turn_win_search: bool = TURN_WIN_SEARCH
        self.turn_safety_check: bool = TURN_SAFETY_CHECK
        self.turn_tactics_share: float = TURN_TACTICS_SHARE
        self.turn_safety_candidates: int = TURN_SAFETY_CANDIDATES
        self.turn_safety_share: float = TURN_SAFETY_SHARE
        # Ways of finishing our own turn judged per candidate (None: all,
        # a proof; 1: the first one only, a likely loss). See turn_end_verdict.
        self.turn_safety_judge: int | None = None
        # A placement never ends the turn (the placed stack must still
        # move), so the safety check has nothing to judge there and its
        # time goes to the search. True keeps the reserve on every move.
        self.turn_safety_reserve_in_placement: bool = False
        configured = getattr(config, "turn_tactics", None)
        if configured is not None:
            self.turn_win_search = bool(configured)
        self._search_time_limit: float | None = None
        self._seconds_per_child = 0.0  # pace of the last scoring call

        # 3-4 player value conversion (see multiplayer_value.py): the root
        # player's network value at the search root, the player count, and
        # whether a search is running (outside a search no reference applies).
        self._mp_value_ref: float = 0.0
        self._mp_num_players: int | None = None
        self._mp_search_active: bool = False
        self._history_seconds: float = 0.0  # of this move, spent before the search

        # Progressive widening parameters for large boards. We store only a
        # bounded tail of unexpanded moves to keep TT entries small.
        self._pw_max_remaining_store: int = 512

        # Search log for Tree Learning
        # List of (features, value)
        # Only populated when collect_training_data is True to prevent
        # memory leaks in inference-only scenarios.
        self.collect_training_data: bool = False
        self.search_log: list[tuple[Any, float]] = []

        # Configuration option for incremental search (make/unmake pattern)
        # Unset -> real rules (apply_move). make/unmake plays a simplified
        # game and lost equal-time matches (hex8, Dec 2026).
        _incremental = getattr(config, 'use_incremental_search', None)
        self.use_incremental_search: bool = (
            False if _incremental is None else bool(_incremental)
        )

        # Optional vector value-head selection for multi-player evaluation.
        # When enabled, Descent can request a specific NeuralNetAI value head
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

        # Optional uncertainty-aware child selection (UCB-style) for Descent.
        # This encourages exploration of under-visited children in deep search.
        ucb_env = os.environ.get("RINGRIFT_DESCENT_UCB", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.use_uncertainty_selection: bool = bool(
            getattr(config, "use_uncertainty_selection", False)
        ) or ucb_env
        self.uncertainty_ucb_c: float = 0.25
        cfg_c = getattr(config, "uncertainty_ucb_c", None)
        if cfg_c is not None:
            with contextlib.suppress(Exception):
                self.uncertainty_ucb_c = float(cfg_c)
        env_c = os.environ.get("RINGRIFT_DESCENT_UCB_C", "").strip()
        if env_c:
            with contextlib.suppress(Exception):
                self.uncertainty_ucb_c = float(env_c)
        if self.uncertainty_ucb_c <= 0:
            self.use_uncertainty_selection = False

        # Opt-in search efficiency switches (all default-off so shipped
        # difficulty tiers and baseline behaviour stay bit-for-bit unchanged).
        self.use_tt_leaf_reuse: bool = bool(
            getattr(config, "use_tt_leaf_reuse", False)
        ) or _env_on("RINGRIFT_DESCENT_TT_LEAF_REUSE", "0")
        self.skip_unused_policy_eval: bool = bool(
            getattr(config, "skip_unused_policy_eval", False)
        ) or _env_on("RINGRIFT_DESCENT_SKIP_UNUSED_POLICY", "0")
        self.use_small_board_pw: bool = bool(
            getattr(config, "use_small_board_pw", False)
        ) or _env_on("RINGRIFT_DESCENT_SMALL_BOARD_PW", "0")
        self.small_board_pw_min_children: int = 12
        cfg_pw_k = getattr(config, "small_board_pw_min_children", None)
        if cfg_pw_k is not None:
            with contextlib.suppress(Exception):
                self.small_board_pw_min_children = max(1, int(cfg_pw_k))
        env_pw_k = os.environ.get("RINGRIFT_DESCENT_SMALL_BOARD_PW_K", "").strip()
        if env_pw_k:
            with contextlib.suppress(Exception):
                self.small_board_pw_min_children = max(1, int(env_pw_k))
        self.use_transition_cache: bool = bool(
            getattr(config, "use_transition_cache", False)
        ) or _env_on("RINGRIFT_DESCENT_TRANSITION_CACHE", "0")

        # Per-search bounded caches (cleared at start/end of select_move so no
        # state or memory is retained across moves or games).
        self._leaf_eval_cache: dict[Any, float] = {}
        self._leaf_eval_cache_max: int = 16384
        self._transition_cache: dict[tuple[Any, str], GameState] = {}
        self._transition_cache_max: int = 512
        self.last_search_stats: dict[str, int] = self._new_search_stats()

    @staticmethod
    def _new_search_stats() -> dict[str, int]:
        return {
            "iterations": 0,
            "nodes_expanded": 0,
            "tt_leaf_hits": 0,
            "leaf_cache_hits": 0,
            "policy_evals_skipped": 0,
            "transition_cache_hits": 0,
            "max_depth_reached": 0,
        }

    def _reset_search_stats(self) -> None:
        self.last_search_stats = self._new_search_stats()

    def _should_skip_policy_eval(self, use_pw: bool, num_moves: int) -> bool:
        if not self.skip_unused_policy_eval:
            return False
        if num_moves <= 1:
            return True
        return not use_pw and not self.use_uncertainty_selection

    def _default_nn_batch_size(self) -> int:
        """Default NN batch size for Descent leaf evaluation.

        Callers can override via RINGRIFT_DESCENT_LEAF_BATCH_SIZE.
        """
        env_val = os.environ.get("RINGRIFT_DESCENT_LEAF_BATCH_SIZE")
        if env_val:
            try:
                parsed = int(env_val)
                if parsed > 0:
                    return parsed
            except ValueError:
                pass

        if not self.neural_net:
            return 8

        device = getattr(self.neural_net, "device", "cpu")
        dev_str = device if isinstance(device, str) else getattr(device, "type", "cpu")
        if dev_str == "cuda":
            return 32
        if dev_str == "mps":
            return 16
        if dev_str == "cpu":
            return 8
        return 16

    # ------------------------------------------------------------------
    # Progressive widening helpers (large boards by default; small boards
    # opt-in via ``use_small_board_pw``).
    # ------------------------------------------------------------------

    def _use_progressive_widening(self, board_type: BoardType) -> bool:
        if board_type in (BoardType.SQUARE19, BoardType.HEXAGONAL):
            return True
        return self.use_small_board_pw and board_type in (
            BoardType.SQUARE8,
            BoardType.HEX8,
        )

    def _max_children_allowed(self, visits: int, board_type: BoardType) -> int:
        if not self._use_progressive_widening(board_type):
            return 1_000_000_000
        if board_type in (BoardType.SQUARE8, BoardType.HEX8):
            min_children = max(1, int(self.small_board_pw_min_children))
        else:
            min_children = 8 if board_type == BoardType.SQUARE19 else 10
        c = 2.0
        alpha = 0.5
        v = max(1, int(visits))
        return max(min_children, int(c * (v**alpha)))

    def _select_child_key(
        self,
        children_values: dict[str, Any],
        *,
        parent_visits: int,
        maximizing: bool,
    ) -> str:
        """Select a child move key to descend into.

        Default behaviour matches the legacy greedy selection:
        - maximize (root-to-move): pick highest value, tie-break by policy prob.
        - minimize (opponent-to-move): pick lowest value.

        When ``self.use_uncertainty_selection`` is enabled, use an
        optimism/pessimism bound similar to UCB:
        - maximize: value + c * sqrt(log(N) / (n + 1))
        - minimize: value - c * sqrt(log(N) / (n + 1))
        where n is per-child visit count tracked in the TT entry.
        """
        if not children_values:
            raise ValueError("No children to select from")

        def _prob(data: Any) -> float:
            if isinstance(data, tuple) and len(data) > 2:
                try:
                    return float(data[2])
                except (ValueError, TypeError, IndexError):
                    return 0.0
            return 0.0

        def _visits(data: Any) -> int:
            if isinstance(data, tuple) and len(data) > 3:
                try:
                    return int(data[3])
                except (ValueError, TypeError, IndexError):
                    return 0
            return 0

        if not self.use_uncertainty_selection:
            if maximizing:
                return max(
                    children_values.items(),
                    key=lambda item: (float(item[1][1]), _prob(item[1])),
                )[0]
            return min(
                children_values.items(),
                key=lambda item: (float(item[1][1]), -_prob(item[1])),
            )[0]

        log_term = math.log(max(2.0, float(parent_visits) + 1.0))
        c = float(self.uncertainty_ucb_c)

        def _score(item: tuple[str, Any]) -> tuple[float, float]:
            _key, data = item
            try:
                mean = float(data[1])
            except (ValueError, TypeError, IndexError):
                mean = 0.0
            bonus = c * math.sqrt(log_term / float(_visits(data) + 1))
            if maximizing:
                return (mean + bonus, _prob(data))
            return (mean - bonus, -_prob(data))

        if maximizing:
            return max(children_values.items(), key=_score)[0]
        return min(children_values.items(), key=_score)[0]

    def _unpack_tt_entry(
        self, entry: Any
    ) -> tuple[float, dict[str, Any], NodeStatus, list[tuple[Move, float]], int]:
        """Normalize TT entries across legacy/progressive formats."""
        current_val = float(entry[0])
        children_values: dict[str, Any] = entry[1]
        status = entry[2] if len(entry) >= 3 else NodeStatus.HEURISTIC
        remaining_moves: list[tuple[Move, float]] = (
            entry[3] if len(entry) >= 4 else []
        )
        visits = int(entry[4]) if len(entry) >= 5 else 0
        return current_val, children_values, status, remaining_moves, visits

    def get_search_data(self) -> list[tuple[Any, float]]:
        """Retrieve and clear the accumulated search log.

        Note:
            For training, set ``collect_training_data=True`` (or call
            :meth:`enable_training_data_collection`) before running
            :meth:`select_move` to enable search‑data collection.
        """
        data = self.search_log
        self.search_log = []
        return data

    def enable_training_data_collection(self, enabled: bool = True) -> None:
        """Enable or disable search‑data collection for training.

        When disabled (the default), :attr:`search_log` is not populated,
        preventing memory accumulation in inference‑only scenarios.

        Args:
            enabled: Whether to collect training data during search.
        """
        self.collect_training_data = enabled
        if not enabled:
            # Clear any existing data when disabling
            self.search_log.clear()

    def select_move(self, game_state: GameState) -> Move | None:
        """
        Select the best move using Descent search.

        Routes to incremental (make/unmake) or legacy (immutable) search
        based on the use_incremental_search configuration.
        """
        # Swap, forced, random and immediate tactical moves can skip search.
        # Do not expose an earlier root as this decision's training target.
        self._last_root_state_key = None

        # Get all valid moves for this AI player via the rules engine
        check_search_cancelled()
        valid_moves = self.get_valid_moves(game_state)
        if not valid_moves:
            return None

        swap_move = self.maybe_select_swap_move(game_state, valid_moves)
        if swap_move is not None:
            self.move_count += 1
            return swap_move

        valid_moves = [
            m for m in valid_moves if m.type != MoveType.SWAP_SIDES
        ]

        # One legal move (often a forced no_*_action step): nothing to decide.
        # Searching it used the whole think time (7-14 s on large boards).
        if len(valid_moves) == 1 and not self.collect_training_data:
            record_no_search("only move")
            self.move_count += 1
            return valid_moves[0]

        if self.should_pick_random_move():
            selected = self.get_random_element(valid_moves)
            # get_random_element only returns None when the list is empty, but
            # we guard for type-checkers even though we already checked above.
            if selected is None:
                return None
            return selected

        tactics = self.turn_win_search or self.turn_safety_check
        started = time.time()
        total = self._think_time_seconds()
        # The whole move (win search, search, safety check) ends here.
        move_deadline = started + total
        if tactics:
            tactics_end = started + total * self.turn_tactics_share
            if self.turn_win_search:
                from .turn_tactics import find_turn_win

                win = find_turn_win(game_state, self.player_number, tactics_end)
                if win is not None:
                    legal_win = _matching_legal_move(win, valid_moves)
                    if legal_win is not None:
                        record_no_search("win")
                        return legal_win
            used = time.time() - started
            reserve = total * self.turn_safety_share if self._turn_safety_applies(game_state) else used
            self._search_time_limit = max(0.05, total - max(used, reserve))

        self._warm_network(game_state)
        self._begin_mp_search(game_state)
        self._leaf_eval_cache.clear()
        self._transition_cache.clear()
        self._reset_search_stats()

        # Route to incremental or legacy search based on config
        try:
            if self.use_incremental_search:
                move = self._select_move_incremental(game_state, valid_moves)
            else:
                move = self._select_move_legacy(game_state, valid_moves)
        finally:
            self._leaf_eval_cache.clear()
            self._transition_cache.clear()
            self._mp_search_active = False
            self._search_time_limit = None
        if move is not None and self._turn_safety_applies(game_state):
            move = self._turn_safe_move(game_state, move, valid_moves, move_deadline)
        return move

    def _turn_safety_applies(self, game_state: GameState) -> bool:
        """Whether the safety check runs (and keeps its time) for this move."""
        if not self.turn_safety_check:
            return False
        return self.turn_safety_reserve_in_placement or game_state.current_phase != GamePhase.RING_PLACEMENT

    def _think_time_seconds(self) -> float:
        """Configured time for one move, in seconds."""
        if self.config.think_time is not None and self.config.think_time > 0:
            return self.config.think_time / 1000.0
        return 0.1 + (self.config.difficulty * 0.2)

    def _ranked_root_moves(self, valid_moves: list[Move]) -> list[Move]:
        """Legal root moves, best search value first; unsearched ones last."""
        ranked: list[Move] = []
        entry = (
            self.transposition_table.get(self._last_root_state_key)
            if self._last_root_state_key is not None
            else None
        )
        if entry is not None:
            _, children_values, _, _, _ = self._unpack_tt_entry(entry)
            for stored, _val, *_rest in sorted(
                children_values.values(), key=lambda v: v[1], reverse=True
            ):
                legal = _matching_legal_move(stored, valid_moves)
                if legal is not None and legal not in ranked:
                    ranked.append(legal)
        return ranked

    def _turn_safe_move(
        self,
        game_state: GameState,
        move: Move,
        valid_moves: list[Move],
        deadline: float,
    ) -> Move:
        """``move``, or another move when ``move`` hands the opponent a win.

        Each candidate is judged with turn_tactics.turn_end_verdict, which
        also finishes our own turn when the candidate leaves it open. Two
        thirds of the time left judge ``move``; only when the opponent then has a
        win are alternatives tried, best search value first and then the
        unsearched legal moves, at most ``turn_safety_candidates`` of them,
        each with an even share of the time left over at most four. The
        first alternative known safe is played; failing that the first one
        whose check found no win in its time; failing that ``move`` stands.
        """
        from .turn_tactics import turn_end_verdict

        def verdict(candidate: Move, until: float) -> bool | None:
            check_search_cancelled()
            try:
                after = self.rules_engine.apply_move(game_state, candidate)
            except TimeoutError:
                raise
            except Exception:  # noqa: BLE001 - keep the searched move
                return None
            return turn_end_verdict(after, self.player_number, until, judge=self.turn_safety_judge)

        now = time.time()
        if verdict(move, now + max(0.0, deadline - now) * 2 / 3) is not True:
            return move
        key = _semantic_move_key(move)
        ranked = self._ranked_root_moves(valid_moves)
        seen = {_semantic_move_key(m) for m in ranked}
        order = ranked + [m for m in valid_moves if _semantic_move_key(m) not in seen]
        alternatives = [m for m in order if m is not move and _semantic_move_key(m) != key]
        alternatives = alternatives[: max(0, self.turn_safety_candidates)]
        fallback: Move | None = None
        for i, alt in enumerate(alternatives):
            now = time.time()
            if now > deadline:
                break
            share = (deadline - now) / min(4, len(alternatives) - i)
            result = verdict(alt, now + share)
            if result is False:
                return alt
            if result is None and fallback is None:
                fallback = alt
        return fallback if fallback is not None else move

    def _begin_mp_search(self, game_state: GameState) -> None:
        """Set the 3-4 player value reference for this search.

        Values stored in the transposition table are relative to the
        reference, so the table is cleared when the reference changes.
        Two-player searches are untouched.
        """
        num_players = infer_num_players(game_state)
        self._mp_num_players = num_players
        self._history_seconds = begin_search(self.neural_net, game_state)
        if num_players <= 2 or not self.neural_net:
            return
        ref = mover_value_reference(self.neural_net.evaluate_batch, game_state)
        if ref != self._mp_value_ref:
            self._mp_value_ref = ref
            self.transposition_table.clear()
        self._mp_search_active = True

    def _root_value(self, value: float, state: GameState) -> float:
        """Side-to-move network value of ``state`` -> this player's value."""
        mover_is_root = state.current_player == self.player_number
        if self._mp_search_active and self._mp_num_players:
            return root_value_from_mover_value(
                value, mover_is_root, self._mp_num_players, self._mp_value_ref
            )
        # Outside a search (the evaluation the service reports): the plain
        # side-to-move value, negated when an opponent is to move.
        return value if mover_is_root else -value

    def _close_nn_batcher(self) -> None:
        batcher = self.nn_batcher
        self.nn_batcher = None
        if batcher is not None:
            try:
                batcher.shutdown()
            except Exception:  # noqa: BLE001
                logger.debug("DescentAI failed to shut down nn_batcher", exc_info=True)

    def _warm_network(self, game_state: GameState) -> None:
        """Load the network before the move clock starts.

        The network loads lazily on its first evaluation. On large boards
        that took most of the think time, so the root was never expanded
        and the first move of a fresh instance (every server request) was
        a uniform random fallback.
        """
        if self.neural_net is None or getattr(self, "_network_warm", False):
            return
        self._network_warm = True
        try:
            self.neural_net.evaluate_batch([game_state])
        except TimeoutError:
            raise
        except (FileNotFoundError, OSError):
            if self.require_neural_net:
                raise
            logger.warning(
                "DescentAI neural checkpoint unavailable; falling back to heuristic evaluation",
                exc_info=True,
            )
            self.neural_net = None
            self.hex_encoder = None
            self._close_nn_batcher()
            self.use_neural_net = False
        except Exception:  # noqa: BLE001 - the search path handles failures
            logger.debug("DescentAI network warm-up failed", exc_info=True)

    def _allowed_at(self, depth: int, moves: list[Move]) -> list[Move]:
        """``moves``, or at the root only those that ``root_choice`` allows."""
        if depth != 0 or self.root_choice is None:
            return moves
        allowed = {_semantic_move_key(m) for m in self.root_choice[1]}
        return [m for m in moves if _semantic_move_key(m) in allowed]

    def _limit_kept_root(self, state_key: int) -> None:
        """Drop the moves ``root_choice`` rules out from a root kept from an earlier search.

        The search would otherwise go on into them, and pick one that the
        final check then swaps for a random legal move.
        """
        entry = self.transposition_table.get(state_key) if self.root_choice is not None else None
        if entry is None:
            return
        value, children, _, remaining, visits = self._unpack_tt_entry(entry)
        allowed = {_semantic_move_key(m) for m in self.root_choice[1]}
        children = {k: v for k, v in children.items() if _semantic_move_key(v[0]) in allowed}
        remaining = [r for r in remaining if _semantic_move_key(r[0]) in allowed]
        if len(children) + len(remaining) < len(allowed):
            self.transposition_table.discard(state_key)  # expand it afresh
            return
        value = max((v[1] for v in children.values()), default=value)
        self.transposition_table.put(
            state_key,
            (value, children, NodeStatus.HEURISTIC, remaining, visits, len(allowed)),
        )

    def _select_move_legacy(
        self, game_state: GameState, valid_moves: list[Move]
    ) -> Move | None:
        """Legacy search using immutable state cloning via apply_move().

        This is the original implementation preserved for backward
        compatibility and A/B testing against the new incremental search.
        """
        # Descent parameters
        if self._search_time_limit is not None:
            # Time left after whole-turn tactics (select_move).
            time_limit = self._search_time_limit
        elif self.config.think_time is not None and self.config.think_time > 0:
            time_limit = self.config.think_time / 1000.0
        else:
            # Default time limit based on difficulty
            # Difficulty 1: 0.1s, Difficulty 10: 2.0s
            time_limit = 0.1 + (self.config.difficulty * 0.2)

        end_time = time.time() + time_left(time_limit, self._history_seconds)

        self._limit_kept_root(self._get_state_key(game_state))

        # Run Descent iterations until the deadline or until the root is
        # proven solved.
        iterations = 0
        while time.time() < end_time:
            self._descent_iteration(
                game_state,
                depth=0,
                deadline=end_time,
            )
            iterations += 1

            # Completion: Stop if root is solved
            state_key = self._get_state_key(game_state)
            entry = self.transposition_table.get(state_key)
            if entry is not None:
                _, _, status, _, _ = self._unpack_tt_entry(entry)
                if status in (
                    NodeStatus.PROVEN_WIN,
                    NodeStatus.PROVEN_LOSS,
                ):
                    break

        self.last_search_stats["iterations"] = iterations

        # Select best move from root
        state_key = self._get_state_key(game_state)
        # Store root key for visit distribution extraction
        self._last_root_state_key = state_key
        entry = self.transposition_table.get(state_key)
        if entry is not None:
            _, children_values, _, _, _ = self._unpack_tt_entry(entry)

            if children_values:
                if game_state.current_player == self.player_number:
                    best_move_key = max(
                        children_values.items(),
                        key=lambda x: x[1][1],
                    )[0]
                else:
                    best_move_key = min(
                        children_values.items(),
                        key=lambda x: x[1][1],
                    )[0]
                best_move = children_values[best_move_key][0]
                # Validate the move is still legal for the current state.
                # The transposition table may contain stale moves from hash
                # collisions or previous games. Match by move identity: the
                # stored move's timestamp differs from the legal move's.
                legal_move = _matching_legal_move(best_move, valid_moves)
                if legal_move is not None:
                    return legal_move
                # Fall through to random fallback if TT move is invalid

        # Log transposition table stats at end of search
        if logger.isEnabledFor(logging.DEBUG):
            stats = self.transposition_table.stats()
            logger.debug(
                "Descent search completed: iterations=%d, tt_entries=%d, "
                "tt_hits=%d, tt_misses=%d, tt_evictions=%d, hit_rate=%.2f%%",
                iterations,
                stats["entries"],
                stats["hits"],
                stats["misses"],
                stats["evictions"],
                stats["hit_rate"] * 100,
            )

        # Fallback if something went wrong or no search happened. Use the
        # per-instance RNG for reproducible behaviour under a fixed seed.
        record_fallback("search_incomplete")
        fallback = self.get_random_element(valid_moves)
        if fallback is None:
            return None
        return fallback

    def _select_move_incremental(
        self, game_state: GameState, valid_moves: list[Move]
    ) -> Move | None:
        """Incremental search using make/unmake on MutableGameState.

        This provides significant speedup by avoiding object allocation
        overhead during tree search. State is modified in-place and restored
        using MoveUndo tokens.
        """
        # Descent parameters
        if self._search_time_limit is not None:
            # Time left after whole-turn tactics (select_move).
            time_limit = self._search_time_limit
        elif self.config.think_time is not None and self.config.think_time > 0:
            time_limit = self.config.think_time / 1000.0
        else:
            # Default time limit based on difficulty
            # Difficulty 1: 0.1s, Difficulty 10: 2.0s
            time_limit = 0.1 + (self.config.difficulty * 0.2)

        end_time = time.time() + time_left(time_limit, self._history_seconds)

        # Create mutable state once for the entire search
        mutable_state = MutableGameState.from_immutable(game_state)

        self._limit_kept_root(self._search_key(mutable_state, mutable_state.zobrist_hash))

        # Run Descent iterations until the deadline or until the root is
        # proven solved.
        iterations = 0
        while time.time() < end_time:
            self._descent_iteration_mutable(
                mutable_state,
                depth=0,
                deadline=end_time,
            )
            iterations += 1

            # Completion: Stop if root is solved
            state_key = self._search_key(mutable_state, mutable_state.zobrist_hash)
            entry = self.transposition_table.get(state_key)
            if entry is not None:
                _, _, status, _, _ = self._unpack_tt_entry(entry)
                if status in (
                    NodeStatus.PROVEN_WIN,
                    NodeStatus.PROVEN_LOSS,
                ):
                    break

        self.last_search_stats["iterations"] = iterations

        # Select best move from root
        state_key = self._search_key(mutable_state, mutable_state.zobrist_hash)
        # Store root key for visit distribution extraction
        self._last_root_state_key = state_key
        entry = self.transposition_table.get(state_key)
        if entry is not None:
            _, children_values, _, _, _ = self._unpack_tt_entry(entry)

            if children_values:
                if mutable_state.current_player == self.player_number:
                    best_move_key = max(
                        children_values.items(),
                        key=lambda x: x[1][1],
                    )[0]
                else:
                    best_move_key = min(
                        children_values.items(),
                        key=lambda x: x[1][1],
                    )[0]
                best_move = children_values[best_move_key][0]
                # Validate the move is still legal for the current state.
                # The transposition table may contain stale moves from hash
                # collisions or previous games. Match by move identity: the
                # stored move's timestamp differs from the legal move's.
                legal_move = _matching_legal_move(best_move, valid_moves)
                if legal_move is not None:
                    return legal_move
                # Fall through to random fallback if TT move is invalid

        # Log transposition table stats at end of search
        if logger.isEnabledFor(logging.DEBUG):
            stats = self.transposition_table.stats()
            logger.debug(
                "Descent search (incremental) completed: iterations=%d, "
                "tt_entries=%d, tt_hits=%d, tt_misses=%d, tt_evictions=%d, "
                "hit_rate=%.2f%%",
                iterations,
                stats["entries"],
                stats["hits"],
                stats["misses"],
                stats["evictions"],
                stats["hit_rate"] * 100,
            )

        # Fallback if something went wrong or no search happened. Use the
        # per-instance RNG for reproducible behaviour under a fixed seed.
        record_fallback("search_incomplete")
        fallback = self.get_random_element(valid_moves)
        if fallback is None:
            return None
        return fallback

    def _move_probabilities(self, state: GameState, moves: list[Move]) -> dict[str, float]:
        """Project only a valid single policy. Split mass shared by several moves."""
        network = self.neural_net
        if network is None:
            return {}
        try:
            values, rows = (
                self.nn_batcher.evaluate([state])
                if self.nn_batcher is not None
                else network.evaluate_batch([state])
            )
            checked_values(values, 1)
            if rows is None or len(rows) != 1:
                raise ValueError("policy_shape_mismatch")
            prior = project_policy(rows[0], moves, state.board, network)
            if self.require_neural_net and prior.source in ("neural_inference_failed", "policy_shape_mismatch"):
                raise ValueError(prior.source)
        except TimeoutError:
            raise
        except Exception as exc:
            record_fallback("policy_shape_mismatch" if str(exc) == "policy_shape_mismatch" else "neural_inference_failed")
            if self.require_neural_net:
                raise
            logger.debug("NN prior evaluation failed, using uniform: %s", exc)
            prior = uniform_prior(len(moves))
        return {str(m): float(prob) for m, prob in zip(moves, prior.probabilities, strict=True)}

    def _descent_iteration(
        self,
        state: GameState,
        depth: int = 0,
        deadline: float | None = None,
    ) -> float:
        """
        Perform one iteration of Descent search.

        Recursively selects the best child until a terminal position or
        timeout is reached, then backpropagates values to the root.
        """
        check_search_cancelled()
        if depth > self.last_search_stats["max_depth_reached"]:
            self.last_search_stats["max_depth_reached"] = depth
        # Global time budget: if we have reached or exceeded the deadline,
        # return a heuristic value for the current node without further
        # descent or expansion.
        if deadline is not None and time.time() >= deadline:
            if state.game_status == "completed":
                return self._calculate_terminal_value(state, depth)
            return self.evaluate_position(state)

        # Check if terminal
        if state.game_status == "completed":
            return self._calculate_terminal_value(state, depth)

        # Depth guard to prevent stack overflow in degenerate cases
        if depth >= MAX_SEARCH_DEPTH:
            return self.evaluate_position(state)

        state_key = self._get_state_key(state)

        # Check if state is in transposition table
        entry = self.transposition_table.get(state_key)
        if entry is not None:
            current_val, children_values, status, remaining_moves, visits = (
                self._unpack_tt_entry(entry)
            )
            visits += 1

            # If proven, stop searching this branch
            if status != NodeStatus.HEURISTIC:
                return current_val

            # Progressive widening: expand one additional child on large boards.
            if (
                self._use_progressive_widening(state.board.type)
                and remaining_moves
                and len(children_values)
                < self._max_children_allowed(visits, state.board.type)
            ) and (deadline is None or time.time() < deadline):
                next_move, next_prob = remaining_moves.pop(0)
                next_state = self.rules_engine.apply_move(state, next_move)
                if next_state.game_status == "completed":
                    if next_state.winner == self.player_number:
                        next_val = 1.0
                    elif next_state.winner is not None:
                        next_val = -1.0
                    else:
                        next_val = 0.0
                else:
                    next_val = self.evaluate_position(next_state)

                children_values[str(next_move)] = (
                    next_move,
                    next_val,
                    float(next_prob),
                    0,
                )
                # Refresh current value after widening.
                if state.current_player == self.player_number:
                    current_val = max(v[1] for v in children_values.values())
                else:
                    current_val = min(v[1] for v in children_values.values())

            # Select best child to descend
            if not children_values:
                return current_val
            maximizing = state.current_player == self.player_number
            best_move_key = self._select_child_key(
                children_values,
                parent_visits=visits,
                maximizing=maximizing,
            )

            best_move = children_values[best_move_key][0]

            # Descend using the canonical rules engine. A stored move that no
            # longer applies (key collision) is dropped instead of failing the
            # whole request.
            t_key = (state_key, best_move_key)
            cached_next = (
                self._transition_cache.get(t_key)
                if self.use_transition_cache
                else None
            )
            if cached_next is not None:
                next_state = cached_next
                self.last_search_stats["transition_cache_hits"] += 1
            else:
                try:
                    next_state = self.rules_engine.apply_move(state, best_move)
                except (ValueError, RuntimeError) as exc:
                    logger.warning("Descent: dropping stale child %s: %s", best_move_key, exc)
                    children_values.pop(best_move_key, None)
                    return current_val
                if (
                    self.use_transition_cache
                    and len(self._transition_cache) < self._transition_cache_max
                ):
                    self._transition_cache[t_key] = next_state
            val = self._descent_iteration(
                next_state,
                depth + 1,
                deadline=deadline,
            )

            # Update child value and per-child visit count.
            old_data = children_values[best_move_key]
            prob = 0.0
            child_visits = 0
            if isinstance(old_data, tuple):
                if len(old_data) > 2:
                    try:
                        prob = float(old_data[2])
                    except (ValueError, TypeError, IndexError):
                        prob = 0.0
                if len(old_data) > 3:
                    try:
                        child_visits = int(old_data[3])
                    except (ValueError, TypeError, IndexError):
                        child_visits = 0
            children_values[best_move_key] = (best_move, val, prob, child_visits + 1)

            # Update current node value and status
            # Older entries lack a legal count and cannot prove an all-moves outcome.
            legal_count = entry[5] if len(entry) >= 6 else None
            choose = max if maximizing else min
            new_best_val, new_status = _backed_value(
                choose(v[1] for v in children_values.values()),
                maximizing=maximizing,
                complete=len(children_values) == legal_count,
            )
            self.transposition_table.put(
                state_key,
                (new_best_val, children_values, new_status, remaining_moves, visits, legal_count),
            )

            # Log update (only if collecting training data)
            if self.collect_training_data and self.neural_net:
                features, _ = self.neural_net._extract_features(state)
                self.search_log.append((features, new_best_val))

            return new_best_val

        else:
            # Expand node using host-level move generation (includes
            # bookkeeping moves when required).
            valid_moves = self._allowed_at(
                depth,
                self.rules_engine.get_valid_moves(
                    state,
                    state.current_player,
                ),
            )

            if not valid_moves:
                return 0.0

            self.last_search_stats["nodes_expanded"] += 1

            # Progressive widening: on large boards (or small boards when
            # opted in), only expand top-K moves by prior initially and store
            # the rest for later widening.
            use_pw = self._use_progressive_widening(state.board.type)

            # Get policy if available and needed
            if self._should_skip_policy_eval(use_pw, len(valid_moves)):
                move_probs: dict[str, float] = {}
                self.last_search_stats["policy_evals_skipped"] += 1
            else:
                move_probs = self._move_probabilities(state, valid_moves)

            ordered_moves = list(valid_moves)
            remaining_moves: list[tuple[Move, float]] = []
            if use_pw and move_probs:
                ordered_moves.sort(
                    key=lambda m: move_probs.get(str(m), 0.0),
                    reverse=True,
                )

            initial_k = (
                min(
                    self._max_children_allowed(1, state.board.type),
                    len(ordered_moves),
                )
                if use_pw
                else len(ordered_moves)
            )
            expand_moves = ordered_moves[:initial_k]
            if use_pw:
                tail = ordered_moves[initial_k:initial_k + self._pw_max_remaining_store]
                remaining_moves = [
                    (m, float(move_probs.get(str(m), 0.0))) for m in tail
                ]

            children_values = {}
            if state.current_player == self.player_number:
                best_val = float("-inf")
            else:
                best_val = float("inf")
            # Set when the deadline cuts the expansion short. Such a node is
            # neither stored nor scored from its partial children: storing it
            # would drop its unexpanded moves for good, and with no child
            # expanded best_val is still the +/-inf sentinel, which used to
            # climb through single-move turn steps to the root as a fake
            # forced win and decide the move.
            timed_out = False

            expanded_children: list[tuple[Move, float, float | None, int | None]] = []
            non_terminal_states: list[GameState] = []
            batch_key_to_idx: dict[Any, int] = {}

            for move in expand_moves:
                check_search_cancelled()
                next_state = self.rules_engine.apply_move(state, move)

                # Out of time: stop expanding (handled after the loop).
                if deadline is not None and time.time() >= deadline:
                    timed_out = True
                    break

                move_key = str(move)
                if (
                    self.use_transition_cache
                    and len(self._transition_cache) < self._transition_cache_max
                ):
                    self._transition_cache[(state_key, move_key)] = next_state
                prob = move_probs.get(move_key, 0.0)

                # Evaluate leaf (batch non-terminal children).
                if next_state.game_status == "completed":
                    if next_state.winner == self.player_number:
                        val = 1.0
                    elif next_state.winner is not None:
                        val = -1.0
                    else:
                        val = 0.0
                    expanded_children.append((move, prob, val, None))
                else:
                    reused_val: float | None = None
                    child_key: Any = None
                    if self.use_tt_leaf_reuse:
                        child_key = self._get_state_key(next_state)
                        tt_child = self.transposition_table.get(child_key)
                        if tt_child is not None:
                            reused_val = float(self._unpack_tt_entry(tt_child)[0])
                            self.last_search_stats["tt_leaf_hits"] += 1
                        elif child_key in self._leaf_eval_cache:
                            reused_val = self._leaf_eval_cache[child_key]
                            self.last_search_stats["leaf_cache_hits"] += 1

                    if reused_val is not None:
                        expanded_children.append((move, prob, reused_val, None))
                    elif (
                        self.use_tt_leaf_reuse
                        and child_key is not None
                        and child_key in batch_key_to_idx
                    ):
                        self.last_search_stats["leaf_cache_hits"] += 1
                        expanded_children.append(
                            (move, prob, None, batch_key_to_idx[child_key])
                        )
                    else:
                        batch_idx = len(non_terminal_states)
                        if self.use_tt_leaf_reuse and child_key is not None:
                            batch_key_to_idx[child_key] = batch_idx
                        expanded_children.append((move, prob, None, batch_idx))
                        non_terminal_states.append(next_state)

            if timed_out:
                return self.evaluate_position(state)

            non_terminal_values = self._score_children(non_terminal_states, depth, deadline)
            if non_terminal_values is None:
                return self.evaluate_position(state)
            if self.use_tt_leaf_reuse and batch_key_to_idx:
                for c_key, b_idx in batch_key_to_idx.items():
                    if (
                        b_idx < len(non_terminal_values)
                        and len(self._leaf_eval_cache) < self._leaf_eval_cache_max
                    ):
                        self._leaf_eval_cache[c_key] = non_terminal_values[b_idx]

            for move, prob, val, batch_idx in expanded_children:
                if val is None and batch_idx is not None:
                    if batch_idx < len(non_terminal_values):
                        val = non_terminal_values[batch_idx]
                    else:
                        # Defensive fallback: evaluate individually.
                        val = self.evaluate_position(non_terminal_states[batch_idx])

                move_key = str(move)
                children_values[move_key] = (move, val, prob, 0)

                if state.current_player == self.player_number:
                    best_val = max(best_val, val)
                else:
                    best_val = min(best_val, val)

            # Determine status
            best_val, status = _backed_value(
                best_val,
                maximizing=state.current_player == self.player_number,
                complete=len(children_values) == len(valid_moves),
            )
            self.transposition_table.put(
                state_key,
                (best_val, children_values, status, remaining_moves, 1, len(valid_moves)),
            )

            # Log initial visit (only if collecting training data)
            if self.collect_training_data and self.neural_net:
                features, _ = self.neural_net._extract_features(state)
                self.search_log.append((features, best_val))

            return best_val

    # =========================================================================
    # Incremental Search Methods (Make/Unmake Pattern)
    # =========================================================================

    def _descent_iteration_mutable(
        self,
        state: MutableGameState,
        depth: int = 0,
        deadline: float | None = None,
    ) -> float:
        """
        Perform one iteration of Descent search using make/unmake pattern.

        This is the incremental version that avoids object allocation by
        modifying MutableGameState in-place and using MoveUndo tokens.
        """
        check_search_cancelled()
        if depth > self.last_search_stats["max_depth_reached"]:
            self.last_search_stats["max_depth_reached"] = depth
        # Global time budget: if we have reached or exceeded the deadline,
        # return a heuristic value for the current node without further
        # descent or expansion.
        if deadline is not None and time.time() >= deadline:
            if state.is_game_over():
                return self._calculate_terminal_value_mutable(state, depth)
            return self._evaluate_mutable(state)

        # Check if terminal
        if state.is_game_over():
            return self._calculate_terminal_value_mutable(state, depth)

        # Depth guard to prevent stack overflow in degenerate cases
        if depth >= MAX_SEARCH_DEPTH:
            return self._evaluate_mutable(state)

        state_key = self._search_key(state, state.zobrist_hash)

        # Check if state is in transposition table
        entry = self.transposition_table.get(state_key)
        if entry is not None:
            current_val, children_values, status, remaining_moves, visits = (
                self._unpack_tt_entry(entry)
            )
            visits += 1

            # If proven, stop searching this branch
            if status != NodeStatus.HEURISTIC:
                return current_val

            # Progressive widening: expand one additional child on large boards.
            if (
                self._use_progressive_widening(state.board_type)
                and remaining_moves
                and len(children_values)
                < self._max_children_allowed(visits, state.board_type)
            ) and (deadline is None or time.time() < deadline):
                next_move, next_prob = remaining_moves.pop(0)
                undo_pw = state.make_move(next_move)
                if state.is_game_over():
                    winner = state.get_winner()
                    if winner == self.player_number:
                        next_val = 1.0
                    elif winner is not None:
                        next_val = -1.0
                    else:
                        next_val = 0.0
                else:
                    next_val = self._evaluate_mutable(state)
                state.unmake_move(undo_pw)

                children_values[str(next_move)] = (
                    next_move,
                    next_val,
                    float(next_prob),
                    0,
                )
                if state.current_player == self.player_number:
                    current_val = max(v[1] for v in children_values.values())
                else:
                    current_val = min(v[1] for v in children_values.values())

            # Select best child to descend
            if not children_values:
                return current_val
            maximizing = state.current_player == self.player_number
            best_move_key = self._select_child_key(
                children_values,
                parent_visits=visits,
                maximizing=maximizing,
            )

            best_move = children_values[best_move_key][0]

            # Descend using make/unmake pattern
            undo = state.make_move(best_move)
            val = self._descent_iteration_mutable(
                state,
                depth + 1,
                deadline=deadline,
            )
            state.unmake_move(undo)

            # Update child value and per-child visit count.
            old_data = children_values[best_move_key]
            prob = 0.0
            child_visits = 0
            if isinstance(old_data, tuple):
                if len(old_data) > 2:
                    try:
                        prob = float(old_data[2])
                    except (ValueError, TypeError, IndexError):
                        prob = 0.0
                if len(old_data) > 3:
                    try:
                        child_visits = int(old_data[3])
                    except (ValueError, TypeError, IndexError):
                        child_visits = 0
            children_values[best_move_key] = (best_move, val, prob, child_visits + 1)

            # Update current node value and status
            # Older entries lack a legal count and cannot prove an all-moves outcome.
            legal_count = entry[5] if len(entry) >= 6 else None
            choose = max if maximizing else min
            new_best_val, new_status = _backed_value(
                choose(v[1] for v in children_values.values()),
                maximizing=maximizing,
                complete=len(children_values) == legal_count,
            )
            self.transposition_table.put(
                state_key,
                (new_best_val, children_values, new_status, remaining_moves, visits, legal_count),
            )

            # Log update (only if collecting training data)
            if self.collect_training_data and self.neural_net:
                immutable = state.to_immutable()
                features, _ = self.neural_net._extract_features(immutable)
                self.search_log.append((features, new_best_val))

            return new_best_val

        else:
            # Expand node - get valid moves via conversion to immutable
            immutable = state.to_immutable()
            valid_moves = self._allowed_at(
                depth,
                self.rules_engine.get_valid_moves(
                    immutable,
                    state.current_player,
                ),
            )

            if not valid_moves:
                return 0.0

            self.last_search_stats["nodes_expanded"] += 1

            # Progressive widening on large boards (or small boards when opted in).
            use_pw = self._use_progressive_widening(state.board_type)

            # Get policy if available and needed
            if self._should_skip_policy_eval(use_pw, len(valid_moves)):
                move_probs = {}
                self.last_search_stats["policy_evals_skipped"] += 1
            else:
                move_probs = self._move_probabilities(immutable, valid_moves)
            ordered_moves = list(valid_moves)
            remaining_moves: list[tuple[Move, float]] = []
            if use_pw and move_probs:
                ordered_moves.sort(
                    key=lambda m: move_probs.get(str(m), 0.0),
                    reverse=True,
                )

            initial_k = (
                min(
                    self._max_children_allowed(1, state.board_type),
                    len(ordered_moves),
                )
                if use_pw
                else len(ordered_moves)
            )
            expand_moves = ordered_moves[:initial_k]
            if use_pw:
                tail = ordered_moves[initial_k:initial_k + self._pw_max_remaining_store]
                remaining_moves = [
                    (m, float(move_probs.get(str(m), 0.0))) for m in tail
                ]

            children_values = {}
            if state.current_player == self.player_number:
                best_val = float("-inf")
            else:
                best_val = float("inf")
            # Set when the deadline cuts the expansion short. Such a node is
            # neither stored nor scored from its partial children: storing it
            # would drop its unexpanded moves for good, and with no child
            # expanded best_val is still the +/-inf sentinel, which used to
            # climb through single-move turn steps to the root as a fake
            # forced win and decide the move.
            timed_out = False

            if not self.neural_net:
                # Preserve existing heuristic path when NN is unavailable.
                for move in expand_moves:
                    check_search_cancelled()
                    undo = state.make_move(move)

                    # Out of time: stop expanding (handled after the loop).
                    if deadline is not None and time.time() >= deadline:
                        state.unmake_move(undo)
                        timed_out = True
                        break

                    # Evaluate leaf
                    if state.is_game_over():
                        winner = state.get_winner()
                        if winner == self.player_number:
                            val = 1.0
                        elif winner is not None:
                            val = -1.0
                        else:
                            val = 0.0
                    else:
                        val = self._evaluate_mutable(state)

                    state.unmake_move(undo)

                    move_key = str(move)
                    prob = move_probs.get(move_key, 0.0)
                    children_values[move_key] = (move, val, prob, 0)

                    if state.current_player == self.player_number:
                        best_val = max(best_val, val)
                    else:
                        best_val = min(best_val, val)
            else:
                expanded_children: list[tuple[Move, float, float | None, int | None]] = []
                non_terminal_states: list[GameState] = []
                batch_key_to_idx: dict[Any, int] = {}

                for move in expand_moves:
                    check_search_cancelled()
                    undo = state.make_move(move)

                    # Out of time: stop expanding (handled after the loop).
                    if deadline is not None and time.time() >= deadline:
                        state.unmake_move(undo)
                        timed_out = True
                        break

                    move_key = str(move)
                    prob = move_probs.get(move_key, 0.0)

                    # Evaluate leaf (batch non-terminal children).
                    if state.is_game_over():
                        winner = state.get_winner()
                        if winner == self.player_number:
                            val = 1.0
                        elif winner is not None:
                            val = -1.0
                        else:
                            val = 0.0
                        expanded_children.append((move, prob, val, None))
                    else:
                        reused_val: float | None = None
                        child_key: Any = None
                        if self.use_tt_leaf_reuse:
                            child_key = self._search_key(state, state.zobrist_hash)
                            tt_child = self.transposition_table.get(child_key)
                            if tt_child is not None:
                                reused_val = float(self._unpack_tt_entry(tt_child)[0])
                                self.last_search_stats["tt_leaf_hits"] += 1
                            elif child_key in self._leaf_eval_cache:
                                reused_val = self._leaf_eval_cache[child_key]
                                self.last_search_stats["leaf_cache_hits"] += 1

                        if reused_val is not None:
                            expanded_children.append((move, prob, reused_val, None))
                        elif (
                            self.use_tt_leaf_reuse
                            and child_key is not None
                            and child_key in batch_key_to_idx
                        ):
                            self.last_search_stats["leaf_cache_hits"] += 1
                            expanded_children.append(
                                (move, prob, None, batch_key_to_idx[child_key])
                            )
                        else:
                            batch_idx = len(non_terminal_states)
                            if self.use_tt_leaf_reuse and child_key is not None:
                                batch_key_to_idx[child_key] = batch_idx
                            immutable_child = state.to_immutable()
                            expanded_children.append((move, prob, None, batch_idx))
                            non_terminal_states.append(immutable_child)

                    state.unmake_move(undo)

                if timed_out:
                    return self._evaluate_mutable(state)

                non_terminal_values = self._score_children(non_terminal_states, depth, deadline)
                if non_terminal_values is None:
                    return self._evaluate_mutable(state)
                if self.use_tt_leaf_reuse and batch_key_to_idx:
                    for c_key, b_idx in batch_key_to_idx.items():
                        if (
                            b_idx < len(non_terminal_values)
                            and len(self._leaf_eval_cache) < self._leaf_eval_cache_max
                        ):
                            self._leaf_eval_cache[c_key] = non_terminal_values[b_idx]

                for move, prob, val, batch_idx in expanded_children:
                    if val is None and batch_idx is not None:
                        if batch_idx < len(non_terminal_values):
                            val = non_terminal_values[batch_idx]
                        else:
                            val = self.evaluate_position(non_terminal_states[batch_idx])

                    move_key = str(move)
                    children_values[move_key] = (move, val, prob, 0)

                    if state.current_player == self.player_number:
                        best_val = max(best_val, val)
                    else:
                        best_val = min(best_val, val)

            if timed_out:
                return self._evaluate_mutable(state)

            # Determine status
            best_val, status = _backed_value(
                best_val,
                maximizing=state.current_player == self.player_number,
                complete=len(children_values) == len(valid_moves),
            )
            self.transposition_table.put(
                state_key,
                (best_val, children_values, status, remaining_moves, 1, len(valid_moves)),
            )

            # Log initial visit (only if collecting training data)
            if self.collect_training_data and self.neural_net:
                features, _ = self.neural_net._extract_features(immutable)
                self.search_log.append((features, best_val))

            return best_val

    def _calculate_terminal_value_mutable(
        self, state: MutableGameState, depth: int
    ) -> float:
        """Calculate terminal value for mutable state.

        Includes bonuses and discount for tie-breaking.
        """
        base_val = 0.0
        winner = state.get_winner()
        if winner == self.player_number:
            base_val = 1.0
        elif winner is not None:
            base_val = -1.0
        else:
            # Draw
            return 0.0

        # Bonuses for tie-breaking metrics (Territory, Eliminated, Markers)
        # Territory
        territory_count = 0
        for p_id in state.collapsed_spaces.values():
            if p_id == self.player_number:
                territory_count += 1

        # Eliminated
        player_state = state.players.get(self.player_number)
        eliminated_count = player_state.eliminated_rings if player_state else 0

        # Markers
        marker_count = 0
        for m in state.markers.values():
            if m.player == self.player_number:
                marker_count += 1

        # Normalize bonuses to be small (max ~0.05 total). This ensures they
        # act as tie-breakers and don't override the win/loss signal.
        bonus = (
            (territory_count * 0.001)
            + (eliminated_count * 0.001)
            + (marker_count * 0.0001)
        )

        if base_val > 0:
            val = base_val + bonus
        else:
            # If losing, we still prefer having more territory/rings as
            # tie-breakers.
            val = base_val + bonus

        # Discount for depth (fewest moves to win).
        # Win fast (val > 0): val * gamma^depth decreases with depth.
        # Lose slow (val < 0): val * gamma^depth increases (towards 0)
        # with depth.
        gamma = 0.99
        discounted_val = val * (gamma ** depth)

        # Ensure we don't exceed bounds or flip sign.
        if base_val > 0:
            return max(0.001, min(1.0, discounted_val))
        elif base_val < 0:
            return max(-1.0, min(-0.001, discounted_val))
        return 0.0

    def _evaluate_mutable(self, state: MutableGameState) -> float:
        """Evaluate MutableGameState using neural net or heuristic.

        Converts to immutable for neural net evaluation, or uses
        FastGeometry-backed heuristic when available.
        """
        val = 0.0
        num_players = len(state.players)
        if self.neural_net:
            immutable = state.to_immutable()
            val = self.evaluate_position(immutable)
        elif self._heuristic_evaluator is not None:
            # Use FastGeometry-backed heuristic evaluator (requires immutable state)
            try:
                immutable = state.to_immutable()
                val = self._heuristic_fallback_eval(immutable)
            except (RuntimeError, ValueError, AttributeError):
                # Fall through to simple heuristic
                val = self._simple_mutable_eval(state, num_players)
        else:
            # Simple material difference fallback for MutableGameState
            val = self._simple_mutable_eval(state, num_players)

        # Clamp value to (-0.99, 0.99) to reserve 1.0/-1.0 for proven
        # terminal states.
        return max(-0.99, min(0.99, val))

    def _simple_mutable_eval(self, state: MutableGameState, num_players: int) -> float:
        """Simple material evaluation directly on MutableGameState."""
        player_state = state.players.get(self.player_number)
        my_elim = player_state.eliminated_rings if player_state else 0

        opp_elims = [
            ps.eliminated_rings
            for pid, ps in state.players.items()
            if pid != self.player_number
        ]
        if num_players <= 2 and not uses_multiplier_scoring(state):
            opp_elim = sum(opp_elims)
            return (my_elim - opp_elim) * 0.05
        else:
            # Multi-player Paranoid reduction: compare victory progress
            # (max of territory/elimination/LPS proximity) against the
            # leading opponent.
            my_prog = victory_progress_for_player(state, self.player_number)
            opp_prog = max(
                (
                    victory_progress_for_player(state, pid)
                    for pid in state.players
                    if pid != self.player_number
                ),
                default=0.0,
            )
            return my_prog - opp_prog

    def _score_children(
        self, states: list[GameState], depth: int, deadline: float | None
    ) -> list[float] | None:
        """Score a new node's children, or None when the time runs out first.

        One network call for all of them took about 3 s on hex8 without a GPU,
        and it could start just before the deadline. So positions are scored in
        small groups, stopping at the deadline, until the rest would end at most
        SCORING_GRACE_SECONDS late in one call. That is usually true at once.
        The root always gets its scores: without them there is no move.

        The hexagonal board keeps the single call, and so its old play. It scores
        only 10 positions at first, so groups saved little time there, but they
        changed many moves, and nobody has tested whether those are better.
        """
        if states and states[0].board.type == BoardType.HEXAGONAL:
            return self._batch_evaluate_positions(states)
        values: list[float] = []
        while len(values) < len(states):
            started = time.time()
            size = len(states) - len(values)
            pace = self._seconds_per_child
            if (
                depth > 0
                and deadline is not None
                and started + pace * size > deadline + SCORING_GRACE_SECONDS
            ):
                if started >= deadline:
                    return None
                size = min(size, max(1, int(SECONDS_BETWEEN_CLOCK_CHECKS / pace)))
            values += self._batch_evaluate_positions(states[len(values):len(values) + size])
            measured = (time.time() - started) / size
            # A small call costs more for each position, so it can only lower the pace.
            if size >= MIN_POSITIONS_FOR_PACE or measured < pace or not pace:
                self._seconds_per_child = measured
        return values

    def _batch_evaluate_positions(
        self, game_states: list[GameState]
    ) -> list[float]:
        """Batch-evaluate immutable states with NN when available.

        Returns values in this agent's fixed perspective. NeuralNetAI's
        value is for each state's ``current_player``; ``_root_value`` converts
        it (negation in 2-player games; for 3-4 players see
        multiplayer_value.py).
        """
        check_search_cancelled()
        if not game_states:
            return []

        if not self.neural_net:
            # Try GPU batch heuristic if available
            if self.gpu_heuristic is not None and len(game_states) >= 4 and not uses_multiplier_scoring(game_states[0]):
                try:
                    return self._gpu_batch_heuristic_eval(game_states)
                except (RuntimeError, ValueError, AttributeError):
                    logger.warning("GPU heuristic batch eval failed, falling back to CPU", exc_info=True)
            scores = []
            for position in game_states:
                check_search_cancelled()
                scores.append(self.evaluate_position(position))
            return scores

        try:
            use_vector_head = (
                self.use_vector_value_head
                and bool(game_states)
                and infer_num_players(game_states[0]) > 2
            )
            value_head = (self.player_number - 1) if use_vector_head else None

            if self.nn_batcher and self.enable_async_nn_eval:
                batch_size = int(self._default_nn_batch_size())
                step = max(1, batch_size)
                max_pending = 2

                adjusted: list[float] = []
                pending: list[tuple[list[GameState], Any]] = []

                def _drain_one() -> None:
                    chunk, fut = pending.pop(0)
                    values, _policy = fut.result()
                    for val, st in zip(checked_values(values, len(chunk)), chunk, strict=True):
                        v = float(val)
                        if not use_vector_head:
                            v = self._root_value(v, st)
                        adjusted.append(max(-0.99, min(0.99, v)))

                for i in range(0, len(game_states), step):
                    check_search_cancelled()
                    chunk = game_states[i:i + step]
                    pending.append(
                        (
                            chunk,
                            self.nn_batcher.submit(chunk, value_head=value_head),
                        )
                    )
                    if len(pending) >= max_pending:
                        _drain_one()

                while pending:
                    _drain_one()

                return adjusted

            if self.nn_batcher:
                values, _ = self.nn_batcher.evaluate(
                    game_states,
                    value_head=value_head,
                )
            else:
                values, _ = self.neural_net.evaluate_batch(
                    game_states,
                    value_head=value_head,
                )

            adjusted: list[float] = []
            for val, st in zip(checked_values(values, len(game_states)), game_states, strict=True):
                v = float(val)
                if not use_vector_head:
                    v = self._root_value(v, st)
                adjusted.append(max(-0.99, min(0.99, v)))
            return adjusted
        except TimeoutError:
            raise
        except (
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            IndexError,
            OverflowError,
            FileNotFoundError,
            OSError,
        ) as exc:
            record_fallback(
                "requested_neural_net_unavailable"
                if isinstance(exc, FileNotFoundError)
                else "neural_inference_failed"
            )
            if self.require_neural_net:
                logger.error(
                    "DescentAI neural batch evaluation failed with RINGRIFT_REQUIRE_NEURAL_NET=1; "
                    "raising instead of falling back to heuristic evaluation",
                    exc_info=True,
                )
                raise
            logger.warning(
                "DescentAI neural batch evaluation failed; falling back to heuristic evaluation",
                exc_info=True,
            )
            self.neural_net = None
            self.hex_encoder = None
            self._close_nn_batcher()
            self.use_neural_net = False
            scores = []
            for position in game_states:
                check_search_cancelled()
                scores.append(self.evaluate_position(position))
            return scores

    def _gpu_batch_heuristic_eval(self, game_states: list[GameState]) -> list[float]:
        """Batch-evaluate positions using full-parity GPU heuristic.

        Uses the 49-feature evaluate_positions_batch for CPU heuristic parity,
        rather than the simplified GPUHeuristicEvaluator.

        Converts game states to BatchGameState format and evaluates in parallel.
        Returns values adjusted to this agent's perspective.
        """
        # Import here to avoid circular deps at module load
        from .gpu_batch import get_device
        from .gpu_batch_state import BatchGameState
        from .gpu_heuristic import evaluate_positions_batch
        from .heuristic_weights import get_weights_for_player_count

        # Convert states to BatchGameState for full-parity evaluation
        device = get_device() if self.gpu_heuristic is None else self.gpu_heuristic.device
        batch_state = BatchGameState.from_game_states(game_states, device=device)

        # Get weights for current player count
        num_players = len(game_states[0].players) if game_states else 2
        weights = get_weights_for_player_count(num_players)

        # Full 49-feature GPU evaluation - returns (batch_size, num_players+1) tensor
        scores_tensor = evaluate_positions_batch(batch_state, weights)

        # Convert to list and adjust perspective
        adjusted: list[float] = []
        for i, st in enumerate(game_states):
            # Get score for this player from the batch result
            val = float(scores_tensor[i, self.player_number].item())
            # Column self.player_number is already this player's own score.
            # The 2-player path keeps its historical negation for opponent-to-
            # move states; 3-4 player searches use the score as is.
            if num_players <= 2 and st.current_player != self.player_number:
                val = -val
            # Clamp to avoid extreme values
            adjusted.append(max(-0.99, min(0.99, val / 100.0)))  # Normalize heuristic range

        return adjusted

    # =========================================================================
    # Legacy Search Methods (Immutable State)
    # =========================================================================

    def _get_state_key(self, state: GameState) -> int:
        """Transposition-table key: the Zobrist hash plus the fields it omits.

        The hash alone leaves out rings in hand, eliminated rings, territory
        owners and pending turn obligations, so positions differing only in
        those shared an entry and its stored moves (a level-6 search tried to
        place a ring the player no longer had).
        """
        h = state.zobrist_hash
        if h is None:
            # Fallback if hash is missing (shouldn't happen with updated engine)
            from ..core.zobrist import ZobristHash
            h = ZobristHash().compute_initial_hash(state)
        return self._search_key(state, h)

    def _search_key(self, state: Any, zobrist_hash: int) -> int:
        """``tt_key``, plus the earlier positions when the network is given them."""
        return search_key(self.neural_net, state, tt_key(state, zobrist_hash))

    def _calculate_terminal_value(self, state: GameState, depth: int) -> float:
        """Calculate terminal value with bonuses and discount"""
        base_val = 0.0
        if state.winner == self.player_number:
            base_val = 1.0
        elif state.winner is not None:
            base_val = -1.0
        else:
            # Draw
            return 0.0

        # Bonuses for tie-breaking metrics (Territory, Eliminated, Markers)
        # Bonuses for tie-breaking metrics (Territory, Eliminated, Markers)
        # Territory
        territory_count = 0
        for p_id in state.board.collapsed_spaces.values():
            if p_id == self.player_number:
                territory_count += 1

        # Eliminated
        eliminated_count = state.board.eliminated_rings.get(
            str(self.player_number),
            0,
        )

        # Markers
        marker_count = 0
        for m in state.board.markers.values():
            if m.player == self.player_number:
                marker_count += 1

        # Normalize bonuses to be small (max ~0.05 total). This ensures they
        # act as tie-breakers and don't override the win/loss signal.
        bonus = (
            (territory_count * 0.001)
            + (eliminated_count * 0.001)
            + (marker_count * 0.0001)
        )

        if base_val > 0:
            val = base_val + bonus
        else:
            # If losing, we still prefer having more territory/rings as
            # tie-breakers.
            val = base_val + bonus

        # Discount for depth (fewest moves to win).
        # Win fast (val > 0): val * gamma^depth decreases with depth.
        # Lose slow (val < 0): val * gamma^depth increases (towards 0)
        # with depth.
        gamma = 0.99
        discounted_val = val * (gamma ** depth)

        # Ensure we don't exceed bounds or flip sign.
        if base_val > 0:
            return max(0.001, min(1.0, discounted_val))
        elif base_val < 0:
            return max(-1.0, min(-0.001, discounted_val))
        return 0.0

    def evaluate_position(self, game_state: GameState) -> float:
        """Evaluate position using neural net or heuristic"""
        val = 0.0
        if self.neural_net:
            try:
                use_vector_head = (
                    self.use_vector_value_head
                    and infer_num_players(game_state) > 2
                )
                value_head = (self.player_number - 1) if use_vector_head else None

                if self.nn_batcher:
                    values, _ = self.nn_batcher.evaluate(
                        [game_state],
                        value_head=value_head,
                    )
                else:
                    values, _ = self.neural_net.evaluate_batch(
                        [game_state],
                        value_head=value_head,
                    )

                # Default path: column 0 is the value for the state's
                # current_player; convert it to this agent's value (negation
                # in 2-player games, see multiplayer_value.py for 3-4 players).
                #
                # When using a vector value head we assume the selected head already
                # represents this agent's utility, so no conversion is applied.
                val = checked_values(values, 1)[0]
                if not use_vector_head:
                    val = self._root_value(val, game_state)
            except TimeoutError:
                raise
            except (
                RuntimeError,
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
                IndexError,
                OverflowError,
                FileNotFoundError,
                OSError,
            ) as exc:
                record_fallback(
                    "requested_neural_net_unavailable"
                    if isinstance(exc, FileNotFoundError)
                    else "neural_inference_failed"
                )
                if self.require_neural_net:
                    logger.error(
                        "DescentAI neural evaluation failed with RINGRIFT_REQUIRE_NEURAL_NET=1; "
                        "raising instead of falling back to heuristic evaluation",
                        exc_info=True,
                    )
                    raise
                logger.warning(
                    "DescentAI neural evaluation failed; falling back to heuristic evaluation",
                    exc_info=True,
                )
                self.neural_net = None
                self.hex_encoder = None
                self._close_nn_batcher()
                self.use_neural_net = False
                # Fall through to the heuristic evaluation below.
                val = self._heuristic_fallback_eval(game_state)
        else:
            # Heuristic fallback using FastGeometry-backed evaluator when available
            val = self._heuristic_fallback_eval(game_state)

        # Clamp value to (-0.99, 0.99) to reserve 1.0/-1.0 for proven
        # terminal states.
        return max(-0.99, min(0.99, val))

    def _heuristic_fallback_eval(self, game_state: GameState) -> float:
        """Evaluate position using FastGeometry-backed heuristic or simple material diff.

        Uses HeuristicEvaluator when available (with FastGeometry for pre-computed
        geometry tables), otherwise falls back to simple eliminated rings difference.

        Returns:
            Evaluation score in range (-1.0, 1.0), positive favoring this player.
        """
        if self.config.race_scoring:
            from .turn_race import scored_value

            value = scored_value(self, game_state)
            if value is not None:
                return 0.99 * math.tanh(value / 2)

        # Use FastGeometry-backed evaluator when available
        if self._heuristic_evaluator is not None:
            try:
                # HeuristicEvaluator.evaluate returns a score in heuristic units
                # Normalize to (-1, 1) range for tree search compatibility
                raw_score = self._heuristic_evaluator.evaluate(game_state)
                # Clamp and normalize: typical heuristic scores range ~(-100, 100)
                return max(-0.99, min(0.99, raw_score / 100.0))
            except TimeoutError:
                raise
            except Exception as e:
                # Fall through to simple heuristic on any failure
                logger.debug("Heuristic evaluation failed, using simple fallback: %s", e)

        # Simple material difference fallback
        if uses_multiplier_scoring(game_state):
            others = [p.player_number for p in game_state.players if p.player_number != self.player_number]
            return victory_progress_for_player(game_state, self.player_number) - max(
                (victory_progress_for_player(game_state, pid) for pid in others), default=0.0
            )
        my_elim = game_state.board.eliminated_rings.get(
            str(self.player_number),
            0,
        )

        opp_elim = 0
        for pid, count in game_state.board.eliminated_rings.items():
            if int(pid) != self.player_number:
                opp_elim += count

        return (my_elim - opp_elim) * 0.05

    def get_visit_distribution(self) -> tuple[list[Move], list[float]]:
        """Extract normalized visit count distribution from the last Descent search.

        Returns a tuple of (moves, visit_probabilities) representing the
        search policy based on child visit counts stored in the transposition
        table. This can be used as soft policy targets during training.

        Note: Descent stores visits per-child in TT entries as (move, value, prob, visits).

        Returns:
            Tuple of (list of moves, list of visit probabilities) where
            probabilities sum to 1.0. Returns ([], []) if no search has
            been performed or the root has no children with visits.
        """
        if self._last_root_state_key is None:
            return [], []

        entry = self.transposition_table.get(self._last_root_state_key)
        if entry is None:
            return [], []

        _, children_values, _, _, _ = self._unpack_tt_entry(entry)

        if not children_values:
            return [], []

        # Extract moves and visit counts from children
        # Each child is (move, value, prob, child_visits)
        moves: list[Move] = []
        visits: list[int] = []

        for _move_key, child_data in children_values.items():
            if not isinstance(child_data, tuple) or len(child_data) < 4:
                continue
            move = child_data[0]
            child_visits = int(child_data[3]) if len(child_data) > 3 else 0
            if child_visits > 0:
                moves.append(move)
                visits.append(child_visits)

        if not moves:
            return [], []

        # Normalize to probabilities
        total_visits = sum(visits)
        if total_visits == 0:
            return [], []

        probs = [v / total_visits for v in visits]
        return moves, probs
