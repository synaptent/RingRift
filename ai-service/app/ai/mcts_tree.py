"""Shared MCTS tree structures and search-support helpers.

This module holds the reusable tree-node representations plus the tuning,
self-play, and root-prior helpers that were previously embedded directly in
``mcts_ai.py``. ``MCTSAI`` remains the public AI wrapper while importing and
re-exporting these internals for backward compatibility with tests and helper
scripts.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from ..models import BoardType, GamePhase, GameState, Move
from ..rules.mutable_state import MoveUndo
from .game_state_utils import infer_num_players
from .heuristic_ai import RACE_VALUE_SCALE
from .inference_evidence import record_fallback

logger = logging.getLogger("app.ai.mcts_ai")

# Heuristic scores -> [-1, 1] via tanh(score / scale); same scale as
# gumbel_mcts_ai._HEURISTIC_NORMALIZATION_SCALE. Env override for A/B runs.
_HEURISTIC_VALUE_SCALE = float(
    os.environ.get("RINGRIFT_MCTS_HEURISTIC_VALUE_SCALE", "1000") or "1000"
)

# Module-level cache for NNUE policy models to avoid reloading per MCTSAI
# instance. Key: (board_type.value, num_players) -> RingRiftNNUEWithPolicy model.
_NNUE_POLICY_CACHE: dict[tuple[str, int], Any] = {}
_NNUE_POLICY_CACHE_LOCK = threading.Lock()


def _get_cached_nnue_policy(board_type: BoardType, num_players: int) -> Any | None:
    """Get cached NNUE policy model or load and cache it."""
    board_type_value = (
        board_type.value if hasattr(board_type, "value") else str(board_type).lower()
    )
    cache_key = (board_type_value, num_players)

    if cache_key in _NNUE_POLICY_CACHE:
        return _NNUE_POLICY_CACHE[cache_key]

    with _NNUE_POLICY_CACHE_LOCK:
        if cache_key in _NNUE_POLICY_CACHE:
            return _NNUE_POLICY_CACHE[cache_key]

        try:
            from .nnue_policy import RingRiftNNUEWithPolicy, prepare_policy_checkpoint

            model_path = os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "models",
                "nnue",
                f"nnue_policy_{board_type_value}_{num_players}p.pt",
            )
            model_path = os.path.normpath(model_path)

            if os.path.exists(model_path):
                from app.utils.torch_utils import safe_load_checkpoint

                checkpoint = safe_load_checkpoint(
                    model_path,
                    map_location="cpu",
                    warn_on_unsafe=False,
                )
                state_dict, hidden_dim, num_hidden_layers = prepare_policy_checkpoint(
                    checkpoint,
                    board_type,
                )

                model = RingRiftNNUEWithPolicy(
                    board_type=board_type,
                    hidden_dim=hidden_dim,
                    num_hidden_layers=num_hidden_layers,
                )
                model.load_state_dict(state_dict)
                model.eval()

                _NNUE_POLICY_CACHE[cache_key] = model
                logger.info(
                    "NNUE Policy Cache: Loaded model for %s_%sp (hidden=%s, layers=%s)",
                    board_type_value,
                    num_players,
                    hidden_dim,
                    num_hidden_layers,
                )
                return model

            _NNUE_POLICY_CACHE[cache_key] = None
            logger.debug("NNUE Policy Cache: No model at %s", model_path)
            return None
        except Exception as exc:
            logger.warning("NNUE Policy Cache: Failed to load model: %s", exc)
            _NNUE_POLICY_CACHE[cache_key] = None
            return None


def _pos_key(pos: Any | None) -> str | None:
    """Convert a position object to a hashable string key for caching."""
    if pos is None:
        return None
    to_key = getattr(pos, "to_key", None)
    if callable(to_key):
        return cast(str, to_key())
    x = getattr(pos, "x", None)
    y = getattr(pos, "y", None)
    z = getattr(pos, "z", None)
    if x is None or y is None:
        return None
    return f"{x},{y},{z}" if z is not None else f"{x},{y}"


def _pos_seq_key(seq: tuple[Any, ...] | None) -> tuple[str, ...] | None:
    """Convert a sequence of positions to a hashable tuple of string keys."""
    if not seq:
        return None
    return tuple(k for k in (_pos_key(p) for p in seq) if k is not None)


def _regions_key(regions: Any) -> tuple:
    """Order of region cells can vary with flood fill and serialization."""
    return tuple(sorted(
        (region.controlling_player, region.is_disconnected,
         tuple(sorted(p.to_key() for p in region.spaces)))
        for region in (regions or ())
    ))


def _move_key(move: Move) -> tuple:
    """Return a stable, hashable key for comparing AI moves."""
    move_type = move.type.value if hasattr(move.type, "value") else str(move.type)
    return (
        move_type,
        int(move.player),
        _pos_key(getattr(move, "from_pos", None)),
        _pos_key(getattr(move, "to", None)),
        _pos_key(getattr(move, "capture_target", None)),
        getattr(move, "leaves", None),
        getattr(move, "placement_count", None),
        getattr(move, "placed_on_stack", None),
        *_decision_fields(move),
    )


def _decision_fields(move: Move) -> tuple:
    """Shared in this order by the tree and the stored policy suffix."""
    return (
        getattr(move, "line_index", None),
        _pos_seq_key(getattr(move, "collapsed_markers", None)),
        _pos_seq_key(getattr(move, "collapse_positions", None)),
        tuple(getattr(move, "extraction_stacks", None) or ()),
        getattr(move, "recovery_option", None),
        getattr(move, "recovery_mode", None),
        getattr(move, "elimination_context", None),
        _pos_seq_key(getattr(move, "capture_chain", None)),
        tuple(getattr(move, "overtaken_rings", None) or ()),
        _regions_key(getattr(move, "disconnected_regions", None)),
        tuple(
            (line.player, line.length, _pos_key(line.direction), _pos_seq_key(line.positions))
            for line in (getattr(move, "formed_lines", None) or ())
        ),
        tuple(
            tuple(sorted(payment.items()))
            for payment in (getattr(move, "eliminated_rings", None) or ())
        ),
    )


def _moves_match(m1: Move, m2: Move) -> bool:
    """Check if two moves match by semantic identity, not timing metadata."""
    return _move_key(m1) == _move_key(m2)


def policy_move_key(move: Move, *, shifted_fields: bool = False) -> str:
    """Share policy keys across search, statistics and self-play export.

    Keep the familiar keys for simple moves. Endpoints alone cannot identify
    a particular line, recovery payment or territory region. A deterministic
    suffix retains the decision without including IDs or timestamps.
    """
    if not hasattr(move, "type") or not hasattr(move, "to"):
        return move.id if getattr(move, "id", "simulated") != "simulated" else str(move)
    move_type = move.type.value if hasattr(move.type, "value") else str(move.type)
    src = f"{move.from_pos.x},{move.from_pos.y}" if move.from_pos else "none"
    dst = f"{move.to.x},{move.to.y}" if move.to else "none"
    count = f"_{move.placement_count}" if getattr(move, "placement_count", None) else ""
    key = f"{move_type}_{src}_{dst}{count}"
    if isinstance(move, Move):
        # The persisted fields are independent of offsets in the tree's key.
        target = _pos_key(getattr(move, "capture_target", None))
        choices = _decision_fields(move)
        # The first leaveRing writer skipped leaves and included placed_on_stack
        # instead. Reconstruct that layout only when reading existing exports.
        if shifted_fields:
            details = (target, getattr(move, "placed_on_stack", None), *choices)
        else:
            # Keep the previous field order for every ordinary move.
            details = (target, *choices)
            leaves = getattr(move, "leaves", None)
            if leaves is not None:
                details += (leaves,)
        if any(field is not None and field != () for field in details):
            key += "|" + json.dumps(details, separators=(",", ":"))
    return key


class MCTSNode:
    """MCTS tree node for legacy (immutable) search."""

    def __init__(
        self,
        game_state: GameState,
        parent: MCTSNode | None = None,
        move: Move | None = None,
    ) -> None:
        self.game_state: GameState = game_state
        self.parent: MCTSNode | None = parent
        self.move: Move | None = move
        self.children: list[MCTSNode] = []
        self.wins = 0
        self.visits = 0
        self.amaf_wins = 0
        self.amaf_visits = 0
        self.untried_moves: list[Move] = []
        self.prior = 0.0
        self.policy_map: dict[str, float] = {}
        self.to_move_is_root: bool = True

    def uct_select_child(
        self,
        *,
        c_puct: float = 1.0,
        rave_k: float = 1000.0,
        fpu_reduction: float = 0.0,
    ) -> MCTSNode:
        """Select child using PUCT formula with RAVE."""
        if not self.children:
            raise ValueError("Cannot select child from node with no children")

        def puct_value(child: MCTSNode) -> float:
            parent_is_root = bool(getattr(self, "to_move_is_root", True))
            child_is_root = bool(getattr(child, "to_move_is_root", parent_is_root))
            flip = parent_is_root != child_is_root

            parent_q = self.wins / self.visits if self.visits > 0 else 0.0
            if child.visits == 0:
                q_value = parent_q - float(fpu_reduction)
            else:
                q_value = child.wins / child.visits
                if flip:
                    q_value = -q_value

            if child.amaf_visits == 0:
                amaf_value = 0.0
            else:
                amaf_value = child.amaf_wins / child.amaf_visits
                if flip:
                    amaf_value = -amaf_value

            beta = 0.0
            if rave_k > 0:
                beta = math.sqrt(float(rave_k) / (3 * self.visits + float(rave_k)))

            combined_value = (1 - beta) * q_value + beta * amaf_value
            # A child without a prior (no policy for this node) counts as
            # uniform. ``prior`` defaults to 0.0, and the old getattr fallback
            # never fired, so such children got no exploration term at all.
            prior = child.prior if child.prior > 0 else 1.0 / len(self.children)
            u_value = c_puct * prior * math.sqrt(self.visits) / (1 + child.visits)
            return combined_value + u_value

        return max(self.children, key=puct_value)

    def add_child(
        self,
        move: Move,
        game_state: GameState,
        prior: float | None = None,
    ) -> MCTSNode:
        """Add a new child node."""
        child = MCTSNode(game_state, parent=self, move=move)
        if prior is not None:
            child.prior = prior
        self.untried_moves.remove(move)
        self.children.append(child)
        return child

    def update(self, result: float, played_moves: list[Move] | None = None) -> None:
        """Update node stats."""
        self.visits += 1
        self.wins += result

        if played_moves and self.move:
            for move in played_moves:
                if _moves_match(move, self.move):
                    self.amaf_visits += 1
                    self.amaf_wins += result
                    break


class MCTSNodeLite:
    """Lightweight MCTS tree node for incremental (mutable) search."""

    __slots__ = [
        "_policy_map",
        "amaf_visits",
        "amaf_wins",
        "children",
        "move",
        "parent",
        "prior",
        "to_move_is_root",
        "untried_moves",
        "visits",
        "wins",
    ]

    def __init__(
        self,
        parent: MCTSNodeLite | None = None,
        move: Move | None = None,
        to_move_is_root: bool = True,
    ) -> None:
        self.parent: MCTSNodeLite | None = parent
        self.move: Move | None = move
        self.children: list[MCTSNodeLite] = []
        self.wins = 0.0
        self.visits = 0
        self.amaf_wins = 0.0
        self.amaf_visits = 0
        self.untried_moves: list[Move] = []
        self.prior = 0.0
        self._policy_map: dict[str, float] | tuple[list[Move], list[float]] = {}
        self.to_move_is_root: bool = bool(to_move_is_root)

    @property
    def policy_map(self) -> dict[str, float]:
        # Most evaluated leaves never expand. Materialize full string move
        # keys only on first dict access (e.g. expansion or tree reuse as root).
        if isinstance(self._policy_map, tuple):
            moves, priors = self._policy_map
            self._policy_map = {str(m): p for m, p in zip(moves, priors, strict=True)}
        return self._policy_map

    @policy_map.setter
    def policy_map(self, value: dict[str, float]) -> None:
        self._policy_map = value

    def defer_priors(self, moves: list[Move], priors: list[float]) -> None:
        """Store ordered moves and aligned priors without building string keys."""
        ordered_moves = list(moves)
        raw_priors = list(priors)
        if len(ordered_moves) != len(raw_priors):
            raise ValueError(
                f"moves and priors must have equal length, got {len(ordered_moves)} and {len(raw_priors)}"
            )
        ordered_priors = [
            float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(float(p)) else 0.0
            for p in raw_priors
        ]
        self._policy_map = (ordered_moves, ordered_priors)
        # Preserve exact stable descending-prior order without calling str(m).
        order = sorted(
            range(len(ordered_moves)),
            key=ordered_priors.__getitem__,
            reverse=True,
        )
        self.untried_moves = [ordered_moves[i] for i in order]

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def is_fully_expanded(self) -> bool:
        return len(self.untried_moves) == 0

    def uct_select_child(
        self,
        *,
        c_puct: float = 1.0,
        rave_k: float = 1000.0,
        fpu_reduction: float = 0.0,
    ) -> MCTSNodeLite:
        """Select child using PUCT formula with RAVE."""
        if not self.children:
            raise ValueError("Cannot select child from node with no children")

        def puct_value(child: MCTSNodeLite) -> float:
            parent_is_root = bool(getattr(self, "to_move_is_root", True))
            child_is_root = bool(getattr(child, "to_move_is_root", parent_is_root))
            flip = parent_is_root != child_is_root

            parent_q = self.wins / self.visits if self.visits > 0 else 0.0
            if child.visits == 0:
                q_value = parent_q - float(fpu_reduction)
            else:
                q_value = child.wins / child.visits
                if flip:
                    q_value = -q_value

            if child.amaf_visits == 0:
                amaf_value = 0.0
            else:
                amaf_value = child.amaf_wins / child.amaf_visits
                if flip:
                    amaf_value = -amaf_value

            beta = 0.0
            if rave_k > 0:
                beta = math.sqrt(float(rave_k) / (3 * self.visits + float(rave_k)))
            combined_value = (1 - beta) * q_value + beta * amaf_value

            num_children = max(1, len(self.children))
            prior = child.prior if child.prior > 0 else 1.0 / num_children
            sqrt_visits = math.sqrt(self.visits)
            u_value = c_puct * prior * sqrt_visits / (1 + child.visits)
            return combined_value + u_value

        return max(self.children, key=puct_value)

    def add_child(
        self,
        move: Move,
        prior: float | None = None,
        to_move_is_root: bool | None = None,
    ) -> MCTSNodeLite:
        """Add a new child node."""
        child = MCTSNodeLite(
            parent=self,
            move=move,
            to_move_is_root=(
                bool(to_move_is_root)
                if to_move_is_root is not None
                else bool(getattr(self, "to_move_is_root", True))
            ),
        )
        if prior is not None:
            child.prior = prior
        if move in self.untried_moves:
            self.untried_moves.remove(move)
        self.children.append(child)
        return child

    def update(self, result: float, played_moves: list[Move] | None = None) -> None:
        """Update node stats."""
        self.visits += 1
        self.wins += result

        if played_moves and self.move:
            for move in played_moves:
                if _moves_match(move, self.move):
                    self.amaf_visits += 1
                    self.amaf_wins += result
                    break


@dataclass
class _EvalBatchLegacy:
    """Batch evaluation state for legacy (immutable) MCTS search."""

    leaves: list[tuple[MCTSNode, GameState, list[Move]]]
    states: list[GameState]
    cached_results: list[tuple[int, float, Any]]
    uncached_indices: list[int]
    uncached_states: list[GameState]
    use_hex_nn: bool


@dataclass
class _EvalBatchIncremental:
    """Batch evaluation state for incremental (mutable) MCTS search."""

    leaves: list[tuple[MCTSNodeLite, list[MoveUndo], list[Move]]]
    states: list[GameState]
    cached_results: list[tuple[int, float, Any]]
    uncached_indices: list[int]
    uncached_states: list[GameState]
    use_hex_nn: bool


class MCTSSearchSupportMixin:
    """Shared search-support helpers used by MCTSAI."""

    def _squashed(self, score: float) -> float:
        """A position score in [-1, 1]. Log-odds become twice the winning chance less one."""
        in_log_odds = self.config.race_scoring and not getattr(self, "_race_warned", False)
        return math.tanh(score / (2 * RACE_VALUE_SCALE if in_log_odds else _HEURISTIC_VALUE_SCALE))

    def _extract_visit_dist_legacy(
        self,
        root: MCTSNode,
    ) -> tuple[list[Move], list[float]]:
        if not root.children:
            return [], []

        valid_children = [
            child for child in root.children if child.move is not None and child.visits > 0
        ]
        total_visits = sum(child.visits for child in valid_children)
        if total_visits == 0:
            return [], []

        moves: list[Move] = []
        probs: list[float] = []
        for child in valid_children:
            assert child.move is not None
            moves.append(child.move)
            probs.append(child.visits / total_visits)
        return moves, probs

    def _extract_visit_dist_lite(
        self,
        root: MCTSNodeLite,
    ) -> tuple[list[Move], list[float]]:
        if not root.children:
            return [], []

        valid_children = [
            child for child in root.children if child.move is not None and child.visits > 0
        ]
        total_visits = sum(child.visits for child in valid_children)
        if total_visits == 0:
            return [], []

        moves: list[Move] = []
        probs: list[float] = []
        for child in valid_children:
            assert child.move is not None
            moves.append(child.move)
            probs.append(child.visits / total_visits)
        return moves, probs

    def _normalized_entropy(self, priors: list[float]) -> float:
        if not priors:
            return 0.0
        positive_priors = [
            float(p)
            for p in priors
            if isinstance(p, (int, float))
            and not isinstance(p, bool)
            and math.isfinite(float(p))
            and float(p) > 0.0
        ]
        total = float(sum(positive_priors))
        if total <= 0.0:
            return 1.0
        if len(priors) <= 1:
            return 0.0
        inv_total = 1.0 / total
        ent = 0.0
        for prior in positive_priors:
            normalized_prior = prior * inv_total
            ent -= normalized_prior * math.log(normalized_prior)
        denom = math.log(len(priors))
        if denom <= 0.0:
            return 0.0
        return max(0.0, min(1.0, ent / denom))

    def _dynamic_c_puct(self, parent_visits: int, priors: list[float]) -> float:
        entropy = self._normalized_entropy(priors)
        visit_term = min(1.0, math.log1p(max(0, int(parent_visits))) / 6.0)
        cpuct = 1.0 + 0.8 * entropy + 0.4 * visit_term
        return float(max(0.25, min(4.0, cpuct)))

    def _rave_k_for_node(self, parent_visits: int, priors: list[float]) -> float:
        entropy = self._normalized_entropy(priors)
        difficulty = int(getattr(self.config, "difficulty", 5))
        difficulty_scale = max(0.2, 1.0 - 0.12 * max(0, difficulty - 5))
        visit_scale = 1.0 / (1.0 + max(0, int(parent_visits)) / 200.0)
        entropy_scale = 0.5 + 0.5 * entropy
        base_k = 1000.0
        return float(max(0.0, base_k * difficulty_scale * visit_scale * entropy_scale))

    def _fpu_reduction_for_phase(self, phase: GamePhase) -> float:
        phase_map = {
            GamePhase.RING_PLACEMENT: 0.05,
            GamePhase.MOVEMENT: 0.10,
            GamePhase.CAPTURE: 0.12,
            GamePhase.CHAIN_CAPTURE: 0.12,
            GamePhase.LINE_PROCESSING: 0.16,
            GamePhase.TERRITORY_PROCESSING: 0.20,
            GamePhase.FORCED_ELIMINATION: 0.22,
        }
        return float(phase_map.get(phase, 0.10))

    def _puct_params_for_node(
        self,
        node: Any,
        phase: GamePhase,
    ) -> tuple[float, float, float]:
        children = getattr(node, "children", None) or []
        if not children:
            priors: list[float] = []
        else:
            uniform = 1.0 / max(1, len(children))
            priors = [
                float(getattr(child, "prior", 0.0) or 0.0) or uniform
                for child in children
            ]

        visits = int(getattr(node, "visits", 0) or 0)
        c_puct = self._dynamic_c_puct(visits, priors)
        rave_k = self._rave_k_for_node(visits, priors)
        fpu_reduction = self._fpu_reduction_for_phase(phase)
        return c_puct, rave_k, fpu_reduction

    def _default_dirichlet_alpha(self, board_type: BoardType) -> float:
        if board_type == BoardType.SQUARE8:
            return 0.3
        return 0.15

    def _maybe_apply_root_dirichlet_noise(
        self,
        node: Any,
        board_type: BoardType,
    ) -> None:
        if not self.self_play or self._dirichlet_applied_this_search:
            return
        if getattr(node, "parent", None) is not None:
            return
        if not getattr(node, "policy_map", None):
            return

        keys = list(node.policy_map.keys())
        if len(keys) <= 1 or self.root_noise_fraction <= 0:
            self._dirichlet_applied_this_search = True
            return

        raw_alpha = self.root_dirichlet_alpha
        if raw_alpha is None or not math.isfinite(float(raw_alpha)) or float(raw_alpha) <= 0.0:
            alpha = self._default_dirichlet_alpha(board_type)
        else:
            alpha = float(raw_alpha)
        raw_eps = float(self.root_noise_fraction)
        epsilon = max(0.0, min(1.0, raw_eps)) if math.isfinite(raw_eps) else 0.0
        seed = int(self.rng.randrange(0, 2**32 - 1))
        rng = np.random.default_rng(seed)
        noise = rng.dirichlet([alpha] * len(keys))

        for index, key in enumerate(keys):
            raw_prior = float(node.policy_map[key])
            prior = raw_prior if math.isfinite(raw_prior) and raw_prior > 0.0 else 0.0
            node.policy_map[key] = (1.0 - epsilon) * prior + epsilon * float(noise[index])

        total = float(sum(node.policy_map.values()))
        if total > 0:
            for key in node.policy_map:
                node.policy_map[key] /= total

        self._dirichlet_applied_this_search = True

    def _get_selfplay_temperature(self, game_state: GameState) -> float:
        if self.temperature_override is not None:
            return float(self.temperature_override)

        board_type = game_state.board.type
        cutoff = self.temperature_cutoff_moves
        if cutoff is None:
            cutoff = 24 if board_type == BoardType.SQUARE8 else 40

        move_index = len(game_state.move_history)
        if move_index < cutoff:
            return 1.0
        if move_index < cutoff * 2:
            return 0.5
        return 0.1

    def _default_leaf_batch_size(self) -> int:
        env_val = os.environ.get("RINGRIFT_MCTS_LEAF_BATCH_SIZE")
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

    def _maybe_seed_root_priors(self, root: Any, game_state: GameState) -> None:
        board_type = game_state.board.type
        use_progressive = self._use_progressive_widening(board_type)
        # Legacy search (MCTSNode) never evaluates a fresh root, so without
        # seeding its children get no network prior on square8/hex8 either.
        seed_with_nn = bool(self.neural_net) and (
            use_progressive or isinstance(root, MCTSNode)
        )
        if not seed_with_nn and (self.neural_net or self.nnue_policy_model is None):
            return

        existing_map = getattr(root, "policy_map", None)
        if isinstance(existing_map, dict) and existing_map:
            return

        if not self.neural_net:
            if self.nnue_policy_model is not None:
                try:
                    valid_moves = self.rules_engine.get_valid_moves(
                        game_state,
                        game_state.current_player,
                    )
                    nnue_policy = self._compute_nnue_policy(valid_moves, game_state)
                    if nnue_policy:
                        root.policy_map = nnue_policy
                        root.untried_moves = list(valid_moves)
                        root.untried_moves.sort(
                            key=lambda move: root.policy_map.get(str(move), 0.0),
                            reverse=True,
                        )
                        for child in getattr(root, "children", []):
                            move = getattr(child, "move", None)
                            if move is None:
                                continue
                            prior = root.policy_map.get(str(move))
                            if prior is not None:
                                child.prior = float(prior)
                        max_p = max(nnue_policy.values()) if nnue_policy else 0.0
                        min_p = min(nnue_policy.values()) if nnue_policy else 0.0
                        logger.debug(
                            "Seeded NNUE root priors for %s: %d moves, temp=%.1f, max_prior=%.3f, min_prior=%.4f",
                            board_type.value,
                            len(nnue_policy),
                            self.policy_temperature,
                            max_p,
                            min_p,
                        )
                except (ValueError, TypeError, KeyError, AttributeError):
                    logger.debug("Failed to seed NNUE root priors", exc_info=True)
            return

        try:
            use_hex_nn = (
                self.hex_model is not None
                and self.hex_encoder is not None
                and board_type in (BoardType.HEXAGONAL, BoardType.HEX8)
            )
            use_vector_head = (
                self.use_vector_value_head
                and not use_hex_nn
                and infer_num_players(game_state) > 2
            )
            value_head = (self.player_number - 1) if use_vector_head else None

            if use_hex_nn:
                eval_values, eval_policies = self._evaluate_hex_batch([game_state])
                policy_vec = eval_policies[0]
                value = float(eval_values[0]) if eval_values else 0.0
            else:
                eval_values, policy_batch = (
                    self.nn_batcher.evaluate([game_state], value_head=value_head)
                    if self.nn_batcher is not None
                    else self.neural_net.evaluate_batch([game_state], value_head=value_head)
                )
                policy_vec = policy_batch[0]
                value = float(eval_values[0]) if eval_values else 0.0

            if isinstance(root, MCTSNode):
                self._update_node_policy_legacy(
                    root,
                    game_state,
                    policy_vec,
                    bool(use_hex_nn),
                )
            else:
                self._update_node_policy_lite(
                    cast(MCTSNodeLite, root),
                    game_state,
                    policy_vec,
                    bool(use_hex_nn),
                )

            for child in getattr(root, "children", []):
                move = getattr(child, "move", None)
                if move is None:
                    continue
                prior = getattr(root, "policy_map", {}).get(str(move))
                if prior is not None:
                    child.prior = float(prior)

            state_hash = game_state.zobrist_hash or 0
            if self.transposition_table.get(state_hash) is None:
                # A copy: the row can be a view that keeps its whole batch in memory.
                self.transposition_table.put(state_hash, (value, np.array(policy_vec)))
        except (ValueError, TypeError, KeyError, AttributeError, IndexError):
            record_fallback()
            logger.debug("Failed to seed root priors", exc_info=True)

    def _sample_child_by_temperature(
        self,
        children: list[Any],
        temperature: float,
    ) -> Any:
        if not children:
            raise ValueError("Cannot sample from empty children list")
        temp = float(temperature)
        if not math.isfinite(temp) or temp <= 0.0 or len(children) == 1:
            return max(children, key=lambda child: child.visits)

        visits = np.array(
            [max(0.0, float(child.visits)) for child in children],
            dtype=np.float64,
        )
        max_visits = float(visits.max())
        if max_visits <= 0.0:
            probs = np.ones_like(visits) / len(visits)
        elif temp != 1.0:
            # Divide by max_visits before exponentiation so the highest-visit
            # child stays 1.0 and tiny temperatures never underflow to all-zero.
            scaled = visits / max_visits
            probs = scaled ** (1.0 / temp)
            prob_sum = float(probs.sum())
            if prob_sum > 0.0 and math.isfinite(prob_sum):
                probs /= prob_sum
            else:
                return max(children, key=lambda child: child.visits)
        else:
            probs = visits / float(visits.sum())

        index = self.rng.choices(
            list(range(len(children))),
            weights=probs.tolist(),
            k=1,
        )[0]
        return children[index]

    def _use_progressive_widening(self, board_type: BoardType) -> bool:
        return board_type in (BoardType.SQUARE19, BoardType.HEXAGONAL)

    def _max_children_allowed(self, visits: int, board_type: BoardType) -> int:
        if not self._use_progressive_widening(board_type):
            return 1_000_000_000

        min_children = 8 if board_type == BoardType.SQUARE19 else 10
        return max(min_children, int(2.0 * (max(1, int(visits)) ** 0.5)))

    def _can_expand_node(self, node: Any, board_type: BoardType) -> bool:
        if not self._use_progressive_widening(board_type):
            return True
        visits = int(getattr(node, "visits", 0))
        children = getattr(node, "children", [])
        return len(children) < self._max_children_allowed(visits, board_type)

    def _select_untried_move(self, node: Any, board_type: BoardType) -> Move:
        del board_type
        moves: list[Move] = list(getattr(node, "untried_moves", []))
        if not moves:
            raise ValueError("No untried moves to select")
        policy_map = getattr(node, "policy_map", None)
        if isinstance(policy_map, dict) and policy_map:
            return max(moves, key=lambda move: policy_map.get(str(move), 0.0))
        return cast(Move, self.get_random_element(moves))

    def _log_stats(self) -> None:
        if not logger.isEnabledFor(logging.DEBUG):
            return

        tt_stats = self.transposition_table.stats()
        logger.debug(
            "MCTS transposition table stats: entries=%d/%d, hits=%d, misses=%d, hit_rate=%.2f%%, evictions=%d, est_memory=%.2fMB",
            tt_stats["entries"],
            tt_stats["max_entries"],
            tt_stats["hits"],
            tt_stats["misses"],
            tt_stats["hit_rate"] * 100,
            tt_stats["evictions"],
            tt_stats["estimated_memory_mb"],
        )

        if self.enable_dynamic_batching and self.dynamic_sizer is not None:
            ds_stats = self.dynamic_sizer.stats()
            logger.debug(
                "MCTS dynamic batch sizer stats: batch_size=%d, node_estimate=%d bytes, adjustments=%d",
                ds_stats["current_batch_size"],
                ds_stats["node_size_estimate"],
                ds_stats["adjustment_count"],
            )

    def clear_tree(self) -> None:
        """Clear the cached legacy tree root to free memory."""
        if hasattr(self, "last_root"):
            self.last_root = None


__all__ = [
    "MCTSNode",
    "MCTSNodeLite",
    "MCTSSearchSupportMixin",
    "_EvalBatchIncremental",
    "_EvalBatchLegacy",
    "_get_cached_nnue_policy",
    "_move_key",
    "_moves_match",
    "_pos_key",
    "_pos_seq_key",
    "policy_move_key",
]
