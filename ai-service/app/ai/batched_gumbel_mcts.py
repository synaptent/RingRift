"""Move-only interface to the same real-rules search used by tensor batches.

The current seat is a property of each position. A supplied network drives
both policy and value. Without one the worker uses its batched heuristic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..models import BoardType, GameState, Move
from .gumbel_mcts_ai import GumbelAction

if TYPE_CHECKING:
    from .neural_net import NeuralNetAI


@dataclass
class GameSearchState:
    """State of MCTS search for a single game."""

    game_idx: int
    game_state: GameState
    valid_moves: list[Move]
    actions: list[GumbelAction]  # Candidate actions after Gumbel-Top-K
    remaining_actions: list[GumbelAction]  # Actions still in contention
    best_move: Move | None = None
    is_complete: bool = False  # True when search is done


@dataclass
class BatchLeafEvalRequest:
    """Pending leaf evaluation for batch processing across games."""

    game_state: GameState
    is_opponent_perspective: bool
    game_idx: int  # Which game this belongs to
    action_idx: int  # Which action within the game
    simulation_idx: int


class BatchedGumbelMCTS:
    """Compatibility wrapper for callers that request moves without policies."""

    def __init__(
        self,
        board_type: BoardType,
        num_players: int,
        neural_net: NeuralNetAI | None = None,
        batch_size: int = 16,
        num_sampled_actions: int = 16,
        simulation_budget: int = 800,
        player_number: int = 1,
        device: str = "cpu",
    ):
        """Initialize batched Gumbel MCTS.

        Args:
            board_type: Type of board (SQUARE8, HEX8, etc.)
            num_players: Number of players (2, 3, or 4)
            neural_net: Neural network for evaluation (optional)
            batch_size: Maximum number of games to run in parallel
            num_sampled_actions: K for Gumbel-Top-K sampling
            simulation_budget: Total simulations per action selection (800+ for quality)
            player_number: Legacy hint. Each row uses its own current player.
            device: Tensor device for this batch.
        """
        self.board_type = board_type
        self.num_players = num_players
        self.neural_net = neural_net
        self.batch_size = batch_size
        self.num_sampled_actions = num_sampled_actions
        self.simulation_budget = simulation_budget
        # Retain this field for self-play callers that set it between batches.
        # A shared field cannot determine whose turn it is for mixed seats.
        self.player_number = player_number
        self.device = device

    def select_moves_batch(self, game_states: list[GameState]) -> list[Move | None]:
        """Return one result per game and avoid loading any implicit weights."""
        from .tensor_gumbel_tree import MultiTreeMCTS, MultiTreeMCTSConfig

        if not game_states:
            return []
        config = MultiTreeMCTSConfig(
            device=self.device, simulation_budget=self.simulation_budget,
            num_sampled_actions=self.num_sampled_actions,
            eval_mode="nn" if self.neural_net is not None else "heuristic",
        )
        moves, _ = MultiTreeMCTS(config).search_batch(game_states, self.neural_net)
        return moves


def create_batched_gumbel_mcts(
    board_type: str | BoardType,
    num_players: int = 2,
    batch_size: int = 16,
    num_sampled_actions: int = 16,
    simulation_budget: int = 800,
    neural_net: NeuralNetAI | None = None,
    player_number: int = 1,
    device: str = "cpu",
) -> BatchedGumbelMCTS:
    """Factory function to create a BatchedGumbelMCTS instance.

    Args:
        board_type: Board type string or enum.
        num_players: Number of players (2, 3, or 4).
        batch_size: Maximum number of games to run in parallel.
        num_sampled_actions: K for Gumbel-Top-K sampling.
        simulation_budget: Total simulations per action selection.
        neural_net: Neural network for evaluation.
        player_number: Player number this AI represents.
        device: Tensor device for batch execution.

    Returns:
        Configured BatchedGumbelMCTS instance.
    """
    if isinstance(board_type, str):
        board_type_map = {
            "square8": BoardType.SQUARE8,
            "square19": BoardType.SQUARE19,
            "hex8": BoardType.HEX8,
            "hex": BoardType.HEXAGONAL,
            "hexagonal": BoardType.HEXAGONAL,
        }
        normalized = board_type.strip().lower()
        if normalized not in board_type_map:
            raise ValueError(f"Unknown board type {board_type!r}")
        board_type = board_type_map[normalized]

    return BatchedGumbelMCTS(
        board_type=board_type,
        num_players=num_players,
        neural_net=neural_net,
        batch_size=batch_size,
        num_sampled_actions=num_sampled_actions,
        simulation_budget=simulation_budget,
        player_number=player_number,
        device=device,
    )
