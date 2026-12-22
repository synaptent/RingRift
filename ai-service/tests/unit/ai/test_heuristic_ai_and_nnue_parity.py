"""RED->GREEN regression tests for heuristic_ai.py and nnue.py (Wave 55)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from app.ai.heuristic_ai import HeuristicAI
from app.ai.nnue import (
    FEATURE_DIMS,
    BatchNNUEEvaluator,
    MultiPlayerNNUE,
    RingRiftNNUE,
    StochasticDepthLayer,
    extract_features_from_gpu_batch_vectorized,
)
from app.models import AIConfig, BoardType, GameStatus, Move, MoveType, Position
from app.training.initial_state import create_initial_state

# =============================================================================
# heuristic_ai.py RED->GREEN tests
# =============================================================================


class TestHeuristicAIParity:
    def test_select_move_with_temperature_handles_nan_and_inf_scores_without_crashing(self):
        """NaN score in greedy mode previously crashed with IndexError; +inf in softmax fell back to uniform."""
        ai = HeuristicAI(player_number=1, config=AIConfig(difficulty=2, rng_seed=42))
        m1 = Move(id="m1", type=MoveType.PLACE_RING, player=1, to=Position(x=0, y=0))
        m2 = Move(id="m2", type=MoveType.PLACE_RING, player=1, to=Position(x=1, y=0))
        m3 = Move(id="m3", type=MoveType.PLACE_RING, player=1, to=Position(x=2, y=0))

        # Greedy mode (temp=0): NaN must not poison max() -> IndexError
        ai.MOVE_SELECTION_TEMPERATURE = 0.0
        chosen_greedy = ai._select_move_with_temperature(
            [(m1, float("nan")), (m2, 10.0), (m3, -5.0)],
            [m1, m2, m3],
        )
        assert chosen_greedy is m2

        # Softmax mode (temp > 0): NaN must be ignored, +inf must select winning move (not uniform)
        ai.MOVE_SELECTION_TEMPERATURE = 1.0
        chosen_nan_soft = ai._select_move_with_temperature(
            [(m1, float("nan")), (m2, 50.0)],
            [m1, m2],
        )
        assert chosen_nan_soft is m2

        chosen_inf_soft = ai._select_move_with_temperature(
            [(m1, -100.0), (m2, float("inf")), (m3, -50.0)],
            [m1, m2, m3],
        )
        assert chosen_inf_soft is m2

        # NaN temperature must fall back to greedy instead of uniform random
        ai.MOVE_SELECTION_TEMPERATURE = float("nan")
        chosen_nan_temp = ai._select_move_with_temperature(
            [(m1, -100.0), (m2, 999.0), (m3, -50.0)],
            [m1, m2, m3],
        )
        assert chosen_nan_temp is m2

    def test_get_evaluation_breakdown_matches_evaluate_position_on_completed_game(self):
        """Completed game terminal score (+/-100000.0) must match between evaluate_position and breakdown."""
        ai = HeuristicAI(player_number=1, config=AIConfig(difficulty=2, rng_seed=1))
        state = create_initial_state(BoardType.SQUARE8, 2)
        state.game_status = GameStatus.COMPLETED
        state.winner = 1

        eval_score = ai.evaluate_position(state)
        breakdown = ai.get_evaluation_breakdown(state)
        assert eval_score == 100000.0
        assert breakdown["total"] == eval_score

        state.winner = 2
        assert ai.get_evaluation_breakdown(state)["total"] == -100000.0

    def test_apply_weight_noise_ignores_inf_and_invalidates_cached_evaluators(self):
        """weight_noise=inf must not apply 100% noise; re-applying weights must reset cached evaluators."""
        ai = HeuristicAI(player_number=1, config=AIConfig(difficulty=2, rng_seed=7))
        orig_stack = ai.WEIGHT_STACK_CONTROL

        # Access material_evaluator so it gets cached
        mat_before = ai.material_evaluator
        assert mat_before is not None

        # Non-finite weight_noise (inf/nan) must be ignored cleanly
        ai.config = SimpleNamespace(difficulty=2, weight_noise=float("inf"), heuristic_profile_id=None)
        ai._apply_weight_noise()
        assert orig_stack == ai.WEIGHT_STACK_CONTROL

        # Valid weight noise must invalidate cached evaluator so new weights take effect
        ai.config = SimpleNamespace(difficulty=2, weight_noise=0.5, heuristic_profile_id=None)
        ai._apply_weight_noise()
        assert ai._material_evaluator is None

    def test_evaluate_moves_fast_restores_lightweight_state_on_exception(self):
        """If evaluate_position_light raises mid-loop, light_state.unmake_move must still be called."""
        ai = HeuristicAI(player_number=1, config=AIConfig(difficulty=2, rng_seed=3))
        state = create_initial_state(BoardType.SQUARE8, 2)
        m1 = Move(id="m1", type=MoveType.PLACE_RING, player=1, to=Position(x=3, y=3))

        unmake_calls = 0

        from app.ai.lightweight_state import LightweightState

        orig_unmake = LightweightState.unmake_move

        def counting_unmake(self, undo):
            nonlocal unmake_calls
            unmake_calls += 1
            return orig_unmake(self, undo)

        with (
            patch.object(LightweightState, "unmake_move", counting_unmake),
            patch("app.ai.heuristic_ai.evaluate_position_light", side_effect=RuntimeError("boom")),
            pytest.raises(RuntimeError, match="boom"),
        ):
            ai._evaluate_moves_fast(state, [m1])

        assert unmake_calls == 1


# =============================================================================
# nnue.py RED->GREEN tests
# =============================================================================


class TestNNUEParity:
    def test_batch_nnue_evaluator_and_gpu_vectorized_features_match_model_input_dim(self):
        """extract_features_from_gpu_batch_vectorized must match FEATURE_DIMS so BatchNNUEEvaluator works."""
        for board_type, size in [(BoardType.SQUARE8, 8), (BoardType.HEX8, 9)]:
            model = RingRiftNNUE(board_type=board_type, hidden_dim=32, num_hidden_layers=1)
            model.eval()
            evaluator = BatchNNUEEvaluator.__new__(BatchNNUEEvaluator)
            evaluator.board_type = board_type
            evaluator.num_players = 2
            evaluator.device = torch.device("cpu")
            evaluator.model = model
            evaluator.available = True

            B = 3
            stack_owner = torch.zeros((B, size, size), dtype=torch.int8)
            stack_height = torch.zeros((B, size, size), dtype=torch.int8)
            territory_owner = torch.zeros((B, size, size), dtype=torch.int8)
            current_player = torch.tensor([1, 2, 1], dtype=torch.int8)
            stack_owner[0, 1, 1] = 1
            stack_height[0, 1, 1] = 2

            feats = extract_features_from_gpu_batch_vectorized(
                stack_owner, stack_height, territory_owner, current_player, num_players=2
            )
            assert feats.shape == (B, FEATURE_DIMS[board_type])

            scores = evaluator.evaluate_batch(
                stack_owner, stack_height, territory_owner, current_player
            )
            assert scores.shape == (B,)
            assert torch.isfinite(scores).all()

    def test_ringrift_nnue_multihead_non_divisible_dims_and_zero_hidden_layers(self):
        """num_heads > 1 with non-divisible hidden_dim/input_dim and num_hidden_layers=0 must not crash."""
        # Non-divisible hidden_dim=256 with num_heads=3 AND non-divisible HEX8 input_dim=2138
        m_hex = RingRiftNNUE(board_type=BoardType.HEX8, hidden_dim=32, num_hidden_layers=1, num_heads=3)
        x_hex = torch.randn(2, FEATURE_DIMS[BoardType.HEX8])
        y_hex = m_hex(x_hex)
        y_hex2, h_hex = m_hex.forward_with_hidden(x_hex)
        assert y_hex.shape == (2, 1)
        assert y_hex2.shape == (2, 1)
        assert h_hex.shape == (2, 32)
        assert torch.isfinite(y_hex).all()

        # MultiPlayerNNUE with num_heads=3 and HEX8
        mp_hex = MultiPlayerNNUE(
            num_players=3, board_type=BoardType.HEX8, hidden_dim=32, num_hidden_layers=1, num_heads=3
        )
        y_mp = mp_hex(x_hex)
        assert y_mp.shape == (2, 3)

        # num_hidden_layers=0 must wire output layer to accumulator*2 dim instead of hardcoded 32
        m_zero = RingRiftNNUE(board_type=BoardType.SQUARE8, hidden_dim=16, num_hidden_layers=0)
        x_sq = torch.randn(2, FEATURE_DIMS[BoardType.SQUARE8])
        assert m_zero(x_sq).shape == (2, 1)

    def test_stochastic_depth_p_one_does_not_produce_nan_or_zero_div(self):
        """StochasticDepthLayer(p=1.0) in row mode previously computed 0.0 / 0.0 = NaN!"""
        x = torch.ones(4, 16)
        residual = torch.full((4, 16), 2.0)

        layer_row = StochasticDepthLayer(p=1.0, mode="row")
        layer_row.train()
        out_row = layer_row(x, residual)
        assert torch.isfinite(out_row).all()
        assert torch.allclose(out_row, x)

        layer_batch = StochasticDepthLayer(p=1.0, mode="batch")
        layer_batch.train()
        out_batch = layer_batch(x, residual)
        assert torch.isfinite(out_batch).all()
        assert torch.allclose(out_batch, x)

        with pytest.raises(ValueError, match="p"):
            StochasticDepthLayer(p=1.5)
        with pytest.raises(ValueError, match="p"):
            StochasticDepthLayer(p=float("nan"))

    def test_multiplayer_nnue_evaluate_batch_empty_and_length_mismatch(self):
        model = MultiPlayerNNUE(num_players=3, board_type=BoardType.SQUARE8, hidden_dim=16, num_hidden_layers=1)
        empty_out = model.evaluate_batch([])
        assert empty_out.shape == (0, 3)

        state = create_initial_state(BoardType.SQUARE8, 3)
        with pytest.raises(ValueError, match="player_numbers"):
            model.evaluate_batch([state, state], player_numbers=[1])

    def test_from_quantized_checkpoint_loads_real_quantized_state_dict(self, tmp_path):
        """from_quantized_checkpoint must quantize the target model before loading quantized_state_dict."""
        model = RingRiftNNUE(board_type=BoardType.SQUARE8, hidden_dim=32, num_hidden_layers=1)
        q_model = model.quantize_dynamic()
        ckpt_path = tmp_path / "q_nnue.pt"
        torch.save(
            {
                "hidden_dim": 32,
                "num_hidden_layers": 1,
                "quantized_state_dict": q_model.state_dict(),
            },
            ckpt_path,
        )

        loaded = RingRiftNNUE.from_quantized_checkpoint(str(ckpt_path), board_type=BoardType.SQUARE8)
        x = np.zeros(FEATURE_DIMS[BoardType.SQUARE8], dtype=np.float32)
        val = loaded.forward_single(x)
        assert math.isfinite(val)
        assert -1.0 <= val <= 1.0
