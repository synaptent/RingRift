"""Concrete harness implementations.

This module contains the actual harness classes that wrap the underlying
AI implementations and adapt them to the unified AIHarness interface.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from .base_harness import AIHarness, HarnessConfig, ModelType

if TYPE_CHECKING:
    from ...models import GameState, Move

logger = logging.getLogger(__name__)

_MIN_GUMBEL_BUDGET = 10
_MAX_GUMBEL_BUDGET = 5000


def _build_ai_config(
    config: HarnessConfig,
    *,
    include_think_time: bool = True,
    include_gumbel_budget: bool = False,
    use_neural_net: bool | None = None,
    nn_model_id: str | None = None,
) -> Any:
    """Build AIConfig from HarnessConfig without keyword-collision crashes.

    Merges `config.extra` over harness defaults so caller overrides in `extra`
    never raise `TypeError: got multiple values for keyword argument`, and maps
    `config.simulations` to `AIConfig.gumbel_simulation_budget` (which was
    previously silently dropped as unknown kwarg `simulations`).
    """
    from ...models import AIConfig

    kwargs: dict[str, Any] = {
        "difficulty": config.difficulty,
        "num_players": config.num_players,
    }
    if config.board_type is not None:
        kwargs["board_type"] = (
            config.board_type.value
            if hasattr(config.board_type, "value")
            else str(config.board_type)
        )
    if include_think_time:
        kwargs["think_time"] = config.think_time_ms
    if include_gumbel_budget and config.simulations is not None:
        kwargs["gumbel_simulation_budget"] = max(
            _MIN_GUMBEL_BUDGET, min(_MAX_GUMBEL_BUDGET, int(config.simulations))
        )
    if use_neural_net is not None:
        kwargs["use_neural_net"] = use_neural_net
    if nn_model_id is not None:
        kwargs["nn_model_id"] = nn_model_id

    if config.extra:
        kwargs.update(config.extra)

    return AIConfig(**kwargs)


class GumbelMCTSHarness(AIHarness):
    """Harness for Gumbel MCTS with Sequential Halving."""

    supports_nn = True
    supports_nnue = False
    requires_policy_head = True

    def _create_underlying_ai(self, player_number: int) -> Any:
        from ..gumbel_mcts_ai import GumbelMCTSAI

        ai_config = _build_ai_config(
            self.config,
            include_think_time=True,
            include_gumbel_budget=True,
            nn_model_id=self.config.model_path,
        )
        kwargs: dict[str, Any] = {}
        if self.config.board_type is not None:
            kwargs["board_type"] = self.config.board_type
        ai = GumbelMCTSAI(player_number, ai_config, **kwargs)
        return ai

    def _select_move_impl(
        self,
        game_state: GameState,
        player_number: int,
    ) -> tuple[Move | None, dict[str, Any]]:
        # Ensure AI is for correct player
        if self._underlying_ai.player_number != player_number:
            self._underlying_ai = self._create_underlying_ai(player_number)

        move = self._underlying_ai.select_move(game_state)

        # Extract visit distribution from tree
        self._last_visit_distribution = self._extract_visit_distribution()
        self._last_policy_distribution = self._extract_policy_distribution()

        metadata = {
            "value_estimate": getattr(self._underlying_ai, '_last_value', 0.0),
            "nodes_visited": getattr(self._underlying_ai, 'nodes_visited', 0),
            "search_depth": getattr(self._underlying_ai, 'max_depth_reached', None),
            "simulations": self.config.simulations,
        }
        return move, metadata

    def _extract_visit_distribution(self) -> dict[str, float] | None:
        """Extract visit distribution from Gumbel MCTS tree."""
        if not hasattr(self._underlying_ai, '_root_visits'):
            return None
        root_visits = getattr(self._underlying_ai, '_root_visits', None)
        if root_visits is None:
            return None
        return {str(k): float(v) for k, v in root_visits.items()}

    def _extract_policy_distribution(self) -> dict[str, float] | None:
        """Extract policy distribution from neural network."""
        if not hasattr(self._underlying_ai, '_root_policy'):
            return None
        root_policy = getattr(self._underlying_ai, '_root_policy', None)
        if root_policy is None:
            return None
        return {str(k): float(v) for k, v in root_policy.items()}


class GPUGumbelHarness(AIHarness):
    """Harness for GPU-accelerated Gumbel MCTS.

    Uses tensor_gumbel_tree.GPUGumbelMCTS for GPU-accelerated tree search.
    The search runs on GPU with batched rollouts and GPU-accelerated game simulation.

    Jan 2026 fix: Updated to match GPUGumbelMCTS interface which takes a config
    object and requires neural_net passed to search() method.
    """

    supports_nn = True
    supports_nnue = False
    requires_policy_head = True

    def __init__(self, config: HarnessConfig) -> None:
        """Initialize GPU Gumbel harness.

        Args:
            config: Harness configuration.
        """
        super().__init__(config)
        self._neural_net: Any = None  # Cached neural net for search()

    def _create_underlying_ai(self, player_number: int) -> Any:
        from ..tensor_gumbel_tree import GPUGumbelMCTS, GPUGumbelMCTSConfig

        # Create neural net for evaluation (cached for search calls)
        ai_config = _build_ai_config(
            self.config,
            include_think_time=True,
            include_gumbel_budget=True,
            nn_model_id=self.config.model_path,
        )
        from ..neural_net import NeuralNetAI
        self._neural_net = NeuralNetAI(
            player_number,
            ai_config,
            board_type=self.config.board_type,
            num_players=self.config.num_players,
        )

        # Create GPU MCTS config
        gpu_config = GPUGumbelMCTSConfig(
            simulation_budget=self.config.simulations,
            num_sampled_actions=self.config.extra.get("num_sampled_actions", 16),
            max_nodes=self.config.extra.get("max_nodes", 1024),
            device=self.config.extra.get("device", "cuda"),
            eval_mode=self.config.extra.get("eval_mode", "heuristic"),
        )

        return GPUGumbelMCTS(gpu_config)

    def _select_move_impl(
        self,
        game_state: GameState,
        player_number: int,
    ) -> tuple[Move | None, dict[str, Any]]:
        # Ensure neural net is created for this player
        if self._neural_net is None or self._neural_net.player_number != player_number:
            self._underlying_ai = self._create_underlying_ai(player_number)

        # GPUGumbelMCTS.search() returns (move, policy_dict) or (move, policy_dict, stats)
        # depending on code path (early exit vs full search)
        result = self._underlying_ai.search(game_state, self._neural_net)

        if len(result) == 3:
            move, policy_dict, stats = result
        else:
            move, policy_dict = result
            stats = None

        # Store visit distribution from returned policy
        if policy_dict:
            self._last_visit_distribution = {
                str(k): float(v) for k, v in policy_dict.items()
            }

        # Extract stats from SearchStats dataclass (if available)
        metadata = {
            "value_estimate": getattr(stats, 'root_value', 0.0) if stats else 0.0,
            "nodes_visited": getattr(stats, 'nodes_explored', 0) if stats else 0,
            "search_depth": getattr(stats, 'search_depth', None) if stats else None,
            "simulations": getattr(stats, 'total_simulations', self.config.simulations) if stats else 1,
            "extra": {
                "uncertainty": getattr(stats, 'uncertainty', 0.0) if stats else 0.0,
                "q_values": getattr(stats, 'q_values', {}) if stats else {},
            },
        }
        return move, metadata


class MinimaxHarness(AIHarness):
    """Harness for Minimax with alpha-beta pruning and Paranoid extension.

    For 2-player games: Standard alpha-beta minimax.
    For 3-4 player games: Paranoid algorithm where all opponents are treated
    as a minimizing coalition against the maximizing player.

    The underlying MinimaxAI handles both cases automatically.
    """

    supports_nn = True
    supports_nnue = True
    requires_policy_head = False

    # Supports 2-4 players (Paranoid algorithm for 3-4p)
    min_players = 2
    max_players = 4

    def _create_underlying_ai(self, player_number: int) -> Any:
        from ..minimax_ai import MinimaxAI

        use_nn = self.config.model_type in (ModelType.NEURAL_NET, ModelType.NNUE)
        nn_model_ref = (self.config.model_path or self.config.model_id or None) if use_nn else None
        ai_config = _build_ai_config(
            self.config,
            include_think_time=True,
            use_neural_net=use_nn,
            nn_model_id=nn_model_ref,
        )
        ai = MinimaxAI(player_number, ai_config)
        return ai

    def _select_move_impl(
        self,
        game_state: GameState,
        player_number: int,
    ) -> tuple[Move | None, dict[str, Any]]:
        if self._underlying_ai.player_number != player_number:
            self._underlying_ai = self._create_underlying_ai(player_number)

        move = self._underlying_ai.select_move(game_state)

        metadata = {
            "value_estimate": getattr(self._underlying_ai, '_last_eval', 0.0),
            "nodes_visited": self._underlying_ai.nodes_visited,
            "search_depth": self._underlying_ai._get_max_depth(),
        }
        return move, metadata


class MaxNHarness(AIHarness):
    """Harness for Max-N multiplayer search.

    Max-N search models each player as self-interested (maximizing their own
    score). Each node returns a score vector (one per player).

    Works for 2-4 players:
    - 2 players: Equivalent to minimax but without alpha-beta pruning
    - 3-4 players: True multiplayer Max-N with score vectors

    For 2-player games, MinimaxHarness may be faster due to alpha-beta pruning.
    """

    supports_nn = True
    supports_nnue = True
    requires_policy_head = False

    # Supports 2-4 players (score vectors work for any count)
    min_players = 2
    max_players = 4

    def _create_underlying_ai(self, player_number: int) -> Any:
        from ..maxn_ai import MaxNAI

        use_nn = self.config.model_type in (ModelType.NEURAL_NET, ModelType.NNUE)
        nn_model_ref = (self.config.model_path or self.config.model_id or None) if use_nn else None
        ai_config = _build_ai_config(
            self.config,
            include_think_time=True,
            use_neural_net=use_nn,
            nn_model_id=nn_model_ref,
        )
        ai = MaxNAI(player_number, ai_config)
        return ai

    def _select_move_impl(
        self,
        game_state: GameState,
        player_number: int,
    ) -> tuple[Move | None, dict[str, Any]]:
        if self._underlying_ai.player_number != player_number:
            self._underlying_ai = self._create_underlying_ai(player_number)

        move = self._underlying_ai.select_move(game_state)

        metadata = {
            "value_estimate": 0.0,  # Max-N returns score vectors
            "nodes_visited": self._underlying_ai.nodes_visited,
            "search_depth": self._underlying_ai._get_max_depth(),
        }
        return move, metadata


class BRSHarness(AIHarness):
    """Harness for Best-Reply Search (BRS).

    BRS is a fast approximation to Max-N. It assumes opponents play greedily
    against the maximizing player, reducing the branching factor significantly.

    Works for 2-4 players:
    - 2 players: Similar to minimax with greedy opponent modeling
    - 3-4 players: Fast multiplayer search via best-reply approximation

    BRS is generally faster than Max-N due to reduced search space.
    """

    supports_nn = True
    supports_nnue = True
    requires_policy_head = False

    # Supports 2-4 players (best-reply works for any count)
    min_players = 2
    max_players = 4

    def _create_underlying_ai(self, player_number: int) -> Any:
        from ..maxn_ai import BRSAI

        use_nn = self.config.model_type in (ModelType.NEURAL_NET, ModelType.NNUE)
        nn_model_ref = (self.config.model_path or self.config.model_id or None) if use_nn else None
        ai_config = _build_ai_config(
            self.config,
            include_think_time=True,
            use_neural_net=use_nn,
            nn_model_id=nn_model_ref,
        )
        ai = BRSAI(player_number, ai_config)
        return ai

    def _select_move_impl(
        self,
        game_state: GameState,
        player_number: int,
    ) -> tuple[Move | None, dict[str, Any]]:
        if self._underlying_ai.player_number != player_number:
            self._underlying_ai = self._create_underlying_ai(player_number)

        move = self._underlying_ai.select_move(game_state)

        metadata = {
            "value_estimate": 0.0,
            "nodes_visited": self._underlying_ai.nodes_visited,
            "search_depth": self._underlying_ai._get_lookahead_rounds(),
        }
        return move, metadata


class PolicyOnlyHarness(AIHarness):
    """Harness for direct policy sampling (no search)."""

    supports_nn = True
    supports_nnue = True  # If NNUE has policy head
    requires_policy_head = True

    def _create_underlying_ai(self, player_number: int) -> Any:
        from ..policy_only_ai import PolicyOnlyAI

        ai_config = _build_ai_config(
            self.config,
            include_think_time=False,
            nn_model_id=self.config.model_path,
        )
        kwargs: dict[str, Any] = {}
        if self.config.board_type is not None:
            kwargs["board_type"] = self.config.board_type
        ai = PolicyOnlyAI(player_number, ai_config, **kwargs)
        return ai

    def _select_move_impl(
        self,
        game_state: GameState,
        player_number: int,
    ) -> tuple[Move | None, dict[str, Any]]:
        if self._underlying_ai.player_number != player_number:
            self._underlying_ai = self._create_underlying_ai(player_number)

        move = self._underlying_ai.select_move(game_state)

        # Get policy distribution
        policy = getattr(self._underlying_ai, '_last_policy', None)
        if policy is not None:
            self._last_policy_distribution = {
                str(k): float(v) for k, v in policy.items()
            }

        metadata = {
            "value_estimate": getattr(self._underlying_ai, '_last_value', 0.0),
            "nodes_visited": 1,  # Single evaluation
        }
        return move, metadata


class DescentHarness(AIHarness):
    """Harness for gradient descent move selection."""

    supports_nn = True
    supports_nnue = False
    requires_policy_head = True

    def _create_underlying_ai(self, player_number: int) -> Any:
        from ..descent_ai import DescentAI

        # DescentAI accepts (player_number, config, memory_config=None) —
        # board_type is supplied via AIConfig rather than a constructor kwarg.
        ai_config = _build_ai_config(
            self.config,
            include_think_time=True,
            nn_model_id=self.config.model_path,
        )
        ai = DescentAI(player_number, ai_config)
        return ai

    def _select_move_impl(
        self,
        game_state: GameState,
        player_number: int,
    ) -> tuple[Move | None, dict[str, Any]]:
        if self._underlying_ai.player_number != player_number:
            self._underlying_ai = self._create_underlying_ai(player_number)

        move = self._underlying_ai.select_move(game_state)

        metadata = {
            "value_estimate": getattr(self._underlying_ai, '_last_value', 0.0),
            "nodes_visited": getattr(self._underlying_ai, 'iterations', 1),
        }
        return move, metadata


class HeuristicHarness(AIHarness):
    """Harness for pure heuristic evaluation (no neural network)."""

    supports_nn = False
    supports_nnue = False
    requires_policy_head = False

    def _create_underlying_ai(self, player_number: int) -> Any:
        from ..heuristic_ai import HeuristicAI

        ai_config = _build_ai_config(
            self.config,
            include_think_time=True,
        )
        ai = HeuristicAI(player_number, ai_config)
        return ai

    def _select_move_impl(
        self,
        game_state: GameState,
        player_number: int,
    ) -> tuple[Move | None, dict[str, Any]]:
        if self._underlying_ai.player_number != player_number:
            self._underlying_ai = self._create_underlying_ai(player_number)

        move = self._underlying_ai.select_move(game_state)

        metadata = {
            "value_estimate": getattr(self._underlying_ai, '_last_eval', 0.0),
            "nodes_visited": 1,
        }
        return move, metadata


class RandomHarness(AIHarness):
    """Harness that selects moves randomly (uniform distribution).

    Useful for:
    - Baseline comparison in gauntlets/evaluations
    - Training data diversity (playing against random opponent)
    - Sanity checking that models beat random
    """

    supports_nn = False
    supports_nnue = False
    requires_policy_head = False

    def _create_underlying_ai(self, player_number: int) -> Any:
        """No underlying AI needed - we just select randomly."""
        return None

    def _select_move_impl(
        self,
        game_state: GameState,
        player_number: int,
    ) -> tuple[Move | None, dict[str, Any]]:
        import random
        from ...game_engine import GameEngine

        valid_moves = GameEngine.get_valid_moves(game_state, player_number)
        if not valid_moves:
            return None, {"value_estimate": 0.0, "nodes_visited": 0}

        move = random.choice(valid_moves)
        metadata = {
            "value_estimate": 0.0,  # Random has no value estimate
            "nodes_visited": 0,  # No search performed
        }
        return move, metadata
