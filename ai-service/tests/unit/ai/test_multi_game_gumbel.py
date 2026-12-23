"""Unit tests for MultiGameGumbelRunner correctness, batching, and replay fidelity."""

from __future__ import annotations

import numpy as np
import pytest

from app.ai.gumbel_common import GumbelAction
from app.ai.multi_game_gumbel import LeafRequest, MultiGameGumbelRunner
from app.models import BoardType, GamePhase, Move, MoveType, Position
from app.training.initial_state import create_initial_state


class _CountingStubNN:
    """Deterministic stub NN recording batch sizes passed to evaluate_batch."""

    def __init__(self, *, policy_size: int = 64, multiplayer: int | None = None):
        self.policy_size = policy_size
        self.multiplayer = multiplayer
        self.batch_sizes: list[int] = []

    def evaluate_batch(self, states, value_head=None):
        n = len(states)
        self.batch_sizes.append(n)
        if self.multiplayer is not None:
            values = np.tile(
                np.array([0.2, -0.5, 0.3][: self.multiplayer], dtype=np.float32),
                (n, 1),
            )
        else:
            values = np.full(n, 0.25, dtype=np.float32)
        policies = np.full((n, self.policy_size), 1.0 / self.policy_size, dtype=np.float32)
        return values, policies

    def encode_move(self, move, board) -> int:
        if move.to is not None:
            return (move.to.y * board.size + move.to.x) % self.policy_size
        return 0


class TestMultiGameGumbelCorrectness:
    """Regression tests for MultiGameGumbelRunner bugs."""

    def test_bookkeeping_phase_synthesizes_move_instead_of_aborting_game(self):
        """Empty legal_moves in a bookkeeping phase must synthesize RR-CANON-R075 move, not abort."""
        state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        # Entering line_processing with no formed lines requires NO_LINE_ACTION bookkeeping.
        bookkeeping_state = state.model_copy(update={"current_phase": GamePhase.LINE_PROCESSING})

        runner = MultiGameGumbelRunner(
            num_games=1,
            simulation_budget=4,
            num_sampled_actions=2,
            board_type=BoardType.SQUARE8,
            num_players=2,
            neural_net=_CountingStubNN(),
            device="cpu",
            max_moves_per_game=3,
            allow_early_cutoff=True,
        )
        results = runner.run_batch(num_games=1, initial_states=[bookkeeping_state])
        assert len(results) == 1
        assert results[0].move_count == 3
        assert results[0].moves[0]["type"] == MoveType.NO_LINE_ACTION.value

    def test_root_policy_evaluation_is_batched_across_all_active_games(self):
        """Root policy prior evaluation must batch all active games into 1 NN call (not N calls)."""
        nn = _CountingStubNN()
        runner = MultiGameGumbelRunner(
            num_games=6,
            simulation_budget=4,
            num_sampled_actions=2,
            board_type=BoardType.SQUARE8,
            num_players=2,
            neural_net=nn,
            device="cpu",
            max_moves_per_game=1,
        )
        games = runner._create_initial_states(6)
        runner._run_synchronized_search(games)

        # First evaluate_batch call must be a single batched root-policy call of size 6
        assert nn.batch_sizes[0] == 6

    def test_batch_evaluate_leaves_handles_multiplayer_vector_values(self):
        """Multiplayer (N, num_players) value heads must extract the root player's seat value."""
        state = create_initial_state(board_type=BoardType.SQUARE8, num_players=3)
        nn = _CountingStubNN(multiplayer=3)
        runner = MultiGameGumbelRunner(
            num_games=1,
            simulation_budget=4,
            num_sampled_actions=2,
            board_type=BoardType.SQUARE8,
            num_players=3,
            neural_net=nn,
            device="cpu",
        )
        leaf = LeafRequest(
            game_idx=0,
            action_idx=0,
            simulation_idx=0,
            game_state=state,
            is_opponent_perspective=True,
            root_player=2,
        )
        vals = runner._batch_evaluate_leaves([leaf])
        # Seat 2 value is -0.5 (index 1 in [0.2, -0.5, 0.3]) — no TypeError, no wrong sign flip
        assert vals == pytest.approx([-0.5], abs=1e-6)

    def test_mcts_policy_preserves_hex_z_coord_and_single_forced_move_policy(self):
        """A forced hex placement retains its axial coordinates and count."""
        state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
        runner = MultiGameGumbelRunner(
            num_games=1,
            simulation_budget=4,
            num_sampled_actions=2,
            board_type=BoardType.HEX8,
            num_players=2,
            neural_net=None,
            device="cpu",
        )
        game = runner._init_game_search(0, state)
        hex_move = Move(
            id="place-hex",
            type=MoveType.PLACE_RING,
            player=1,
            to=Position(x=1, y=-2, z=1),
            placementCount=1,
            moveNumber=1,
        )
        action = GumbelAction.from_gumbel_score(hex_move, 0.0)
        game.actions = [action]
        game.forced_move = True
        game.remaining_actions = [action]

        runner._apply_best_move(game)
        assert len(game.moves_played) == 1
        policy = game.moves_played[0]["mcts_policy"]
        assert policy == {"place_ring_none_1,-2_1": pytest.approx(1.0)}

    def test_max_moves_cutoff_reports_timeout_status_not_completed(self):
        """Games stopped by max_moves_per_game must report status='timeout', not 'completed'."""
        runner = MultiGameGumbelRunner(
            num_games=1,
            simulation_budget=4,
            num_sampled_actions=2,
            board_type=BoardType.SQUARE8,
            num_players=2,
            neural_net=_CountingStubNN(),
            device="cpu",
            max_moves_per_game=2,
            allow_early_cutoff=True,
        )
        results = runner.run_batch(num_games=1)
        assert len(results) == 1
        assert results[0].move_count == 2
        assert results[0].status == "timeout"
