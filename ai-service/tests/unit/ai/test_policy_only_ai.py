"""Unit tests for PolicyOnlyAI correctness and NNUE/Full-NN policy scoring."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from app.ai.nnue_policy import RingRiftNNUEWithPolicy, pos_to_flat_index
from app.ai.policy_only_ai import PolicyOnlyAI
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


class TestPolicyOnlyAICorrectness:
    """Regression tests for PolicyOnlyAI temperature, NNUE policy, value eval, and reset."""

    def test_zero_policy_temperature_is_preserved_for_greedy_selection(self):
        """policy_temperature=0.0 must stay 0.0 (greedy argmax), not silently become 1.0."""
        config = AIConfig.model_construct(
            difficulty=5,
            policy_temperature=0.0,
            allow_fresh_weights=True,
            use_neural_net=False,
        )
        ai = PolicyOnlyAI(player_number=1, config=config, board_type=BoardType.SQUARE8)
        assert ai.temperature == 0.0

    def test_nnue_policy_scores_use_real_three_tuple_forward_and_player_perspective(self):
        """_get_nnue_policy_scores must pass player_number and unpack (value, from_logits, to_logits)."""
        state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        config = AIConfig(
            difficulty=5,
            policy_temperature=0.01,
            allow_fresh_weights=True,
        )
        ai = PolicyOnlyAI(player_number=1, config=config, board_type=BoardType.SQUARE8)
        valid_moves = ai.get_valid_moves(state)
        assert len(valid_moves) >= 3

        model = RingRiftNNUEWithPolicy(
            board_type=BoardType.SQUARE8,
            hidden_dim=32,
            num_hidden_layers=1,
        )
        # Zero out policy heads and strongly bias a distinct target cell (3, 3).
        target_moves = [
            (i, m) for i, m in enumerate(valid_moves)
            if m.to is not None and m.to.x == 3 and m.to.y == 3
        ]
        assert len(target_moves) >= 1
        target_indices = {i for i, _ in target_moves}
        target_move = target_moves[0][1]
        assert target_move.to is not None
        target_flat = pos_to_flat_index(target_move.to, state.board.size, BoardType.SQUARE8)
        with torch.no_grad():
            model.from_head.weight.zero_()
            model.from_head.bias.zero_()
            model.to_head.weight.zero_()
            model.to_head.bias.zero_()
            model.to_head.bias[target_flat] = 10.0
        model.eval()

        ai.nnue_policy = model
        ai.neural_net = None

        scores = ai._get_nnue_policy_scores(state, valid_moves)
        assert len(scores) == len(valid_moves)
        # Must NOT fall back to uniform all-ones!
        assert not np.allclose(scores, np.ones(len(valid_moves)))
        assert int(np.argmax(scores)) in target_indices
        chosen = ai.select_move(state)
        assert chosen is not None and chosen.to == target_move.to

    def test_evaluate_position_handles_numpy_scalar_and_multiplayer_value_arrays(self):
        """evaluate_position must handle numpy arrays without ValueError on array truthiness."""
        state = create_initial_state(board_type=BoardType.SQUARE8, num_players=3)
        config = AIConfig(difficulty=5, allow_fresh_weights=True)
        ai = PolicyOnlyAI(player_number=2, config=config, board_type=BoardType.SQUARE8)

        mock_nn = MagicMock()
        # Multiplayer (1, 3) numpy array previously raised ValueError in `if values`
        mock_nn.evaluate_batch.return_value = (
            np.array([[0.1, 0.75, -0.85]], dtype=np.float32),
            np.zeros((1, 64), dtype=np.float32),
        )
        ai.neural_net = mock_nn
        assert ai.evaluate_position(state) == pytest.approx(0.75, abs=1e-6)

        # Standard 1D numpy array shape (1,)
        mock_nn.evaluate_batch.return_value = (
            np.array([-0.4], dtype=np.float32),
            np.zeros((1, 64), dtype=np.float32),
        )
        assert ai.evaluate_position(state) == pytest.approx(-0.4, abs=1e-6)

    def test_evaluate_position_falls_back_to_nnue_policy_value_head(self):
        """When nnue_policy is active and neural_net is None, evaluate_position uses NNUE value head."""
        state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        config = AIConfig(difficulty=5, allow_fresh_weights=True)
        ai = PolicyOnlyAI(player_number=1, config=config, board_type=BoardType.SQUARE8)

        model = RingRiftNNUEWithPolicy(
            board_type=BoardType.SQUARE8,
            hidden_dim=32,
            num_hidden_layers=1,
        )
        with torch.no_grad():
            model.value_head.weight.zero_()
            model.value_head.bias.fill_(0.5)
        model.eval()
        ai.nnue_policy = model
        ai.neural_net = None

        expected = float(torch.tanh(torch.tensor(0.5)).item())
        assert ai.evaluate_position(state) == pytest.approx(expected, abs=1e-5)

    def test_reset_for_new_game_clears_neural_net_game_history(self):
        """reset_for_new_game must clear cached neural_net.game_history to avoid cross-game leakage."""
        config = AIConfig(difficulty=5, allow_fresh_weights=True)
        ai = PolicyOnlyAI(player_number=1, config=config, board_type=BoardType.SQUARE8)
        mock_nn = MagicMock()
        mock_nn.game_history = {"self-play": [np.zeros((4, 8, 8))]}
        ai.neural_net = mock_nn

        ai.reset_for_new_game(rng_seed=42)
        assert mock_nn.game_history == {}
