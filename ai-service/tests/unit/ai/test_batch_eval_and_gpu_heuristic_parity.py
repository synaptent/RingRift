"""Regression tests for batch_eval.py parity and integrity fixes."""

from __future__ import annotations

import numpy as np
import pytest

from app.ai.batch_eval import (
    BOARD_HEX,
    BOARD_SQUARE8,
    BoardArrays,
    BoardArraysPool,
    batch_evaluate_positions,
)
from app.ai.lightweight_state import LightweightState
from app.models import BoardType
from app.training.initial_state import create_initial_state


class TestBatchEvalParityFixes:
    """Regression tests covering live bugs in app/ai/batch_eval.py."""

    def test_opponent_place_ring_on_own_stack_updates_stack_and_center_deltas(self) -> None:
        """Opponent placing on our center stack must lower P1's score relative to a neutral placement."""
        arrays = BoardArrays(8, BOARD_SQUARE8)
        idx_center = arrays.position_to_idx["3,3"]
        idx_other = arrays.position_to_idx["0,0"]
        arrays.stack_owner[idx_center] = 1
        arrays.stack_height[idx_center] = 1
        arrays.stack_owner[idx_other] = 1
        arrays.stack_height[idx_other] = 1
        arrays.player_rings_in_hand[1] = 10
        arrays.player_rings_in_hand[2] = 10

        moves = [
            ("", "3,3", 2, 0),  # Opponent takes control of P1's center stack
            ("", "7,7", 2, 0),  # Opponent creates new non-center stack
        ]
        scores = batch_evaluate_positions(arrays, moves, player_number=1, weights={})
        # Opponent stealing P1's center stack is strictly worse for P1 than an empty edge placement
        assert scores[0] < scores[1]

    def test_opponent_move_stack_into_center_reduces_player_score(self) -> None:
        """Opponent moving a stack into center (and leaving a marker) must reduce P1's score."""
        arrays = BoardArrays(8, BOARD_SQUARE8)
        idx_from = arrays.position_to_idx["0,0"]
        arrays.stack_owner[idx_from] = 2
        arrays.stack_height[idx_from] = 2
        arrays.player_rings_in_hand[1] = 10
        arrays.player_rings_in_hand[2] = 10

        moves = [
            ("0,0", "3,3", 2, 1),  # Opponent moves edge -> center
            ("0,0", "0,1", 2, 1),  # Opponent moves edge -> edge
        ]
        scores = batch_evaluate_positions(arrays, moves, player_number=1, weights={})
        assert scores[0] < scores[1]

    def test_capture_updates_mover_center_control_and_opponent_capture_reduces_score(self) -> None:
        """Capture moves must update mover's center delta and handle opponent capturing our stack."""
        arrays = BoardArrays(8, BOARD_SQUARE8)
        idx_edge = arrays.position_to_idx["0,0"]
        idx_center = arrays.position_to_idx["3,3"]
        idx_opp_edge = arrays.position_to_idx["0,7"]
        arrays.stack_owner[idx_edge] = 1
        arrays.stack_height[idx_edge] = 2
        arrays.stack_owner[idx_center] = 1
        arrays.stack_height[idx_center] = 2
        arrays.stack_owner[idx_opp_edge] = 2
        arrays.stack_height[idx_opp_edge] = 2
        arrays.player_rings_in_hand[1] = 10
        arrays.player_rings_in_hand[2] = 10

        # P1 capturing from edge into center (3,4 is center) vs from center to edge (7,7)
        p1_captures = [
            ("0,0", "3,4", 1, 2, "0,7"),  # Edge -> center landing
            ("3,3", "7,7", 1, 2, "0,7"),  # Center -> edge landing
        ]
        p1_scores = batch_evaluate_positions(arrays, p1_captures, player_number=1, weights={})
        assert p1_scores[0] > p1_scores[1]

        # Opponent capturing P1's center stack must score strictly worse for P1 than no-op
        opp_moves = [
            ("0,7", "6,0", 2, 2, "3,3"),  # Opponent captures P1's center stack
            ("", "", 2, -1),       # No-op
        ]
        opp_scores = batch_evaluate_positions(arrays, opp_moves, player_number=1, weights={})
        assert opp_scores[0] < opp_scores[1]

    def test_batch_evaluate_positions_validates_player_number_and_sanitizes_weights(self) -> None:
        """Invalid player_number raises ValueError; None/NaN/Inf weights fall back to finite defaults."""
        arrays = BoardArrays(8, BOARD_SQUARE8)
        moves = [("", "3,3", 1, 0)]

        for bad_player in (0, -1, 5):
            with pytest.raises(ValueError, match="player_number"):
                batch_evaluate_positions(arrays, moves, player_number=bad_player, weights={})

        nan_weights = {
            "WEIGHT_STACK_CONTROL": float("nan"),
            "WEIGHT_CENTER_CONTROL": float("inf"),
            "WEIGHT_VICTORY_PROXIMITY": float("-inf"),
        }
        scores_nan = batch_evaluate_positions(arrays, moves, player_number=1, weights=nan_weights)
        assert np.all(np.isfinite(scores_nan))

        scores_none = batch_evaluate_positions(arrays, moves, player_number=1, weights=None)  # type: ignore[arg-type]
        assert np.all(np.isfinite(scores_none))

    def test_board_arrays_validates_board_size_and_hex_parity(self) -> None:
        """BoardArrays must reject non-positive board_size and even hex board_size."""
        with pytest.raises(ValueError, match="board_size"):
            BoardArrays(0, BOARD_SQUARE8)
        with pytest.raises(ValueError, match="board_size"):
            BoardArrays(-4, BOARD_SQUARE8)
        with pytest.raises(ValueError, match="board_size"):
            BoardArrays(8, BOARD_HEX)

    def test_board_arrays_pool_prevents_double_release_aliasing_and_geometry_mismatch(self) -> None:
        """Double release must not alias pool entries; wrong geometry and pool_size < 0 raise ValueError."""
        with pytest.raises(ValueError, match="pool_size"):
            BoardArraysPool(8, BOARD_SQUARE8, pool_size=-1)

        pool = BoardArraysPool(8, BOARD_SQUARE8, pool_size=2)
        a = pool.acquire()
        b = pool.acquire()
        pool.release(a)
        pool.release(a)  # Duplicate release must be idempotent

        c = pool.acquire()
        d = pool.acquire()
        assert c is not d

        wrong_geom = BoardArrays(9, BOARD_HEX)
        with pytest.raises(ValueError, match="geometry"):
            pool.release(wrong_geom)
        pool.release(b)
        pool.release(c)
        pool.release(d)

    def test_board_arrays_update_from_lightweight_state_rejects_mismatched_geometry(self) -> None:
        """update_from_lightweight_state must raise ValueError if state geometry mismatches BoardArrays."""
        arrays_sq8 = BoardArrays(8, BOARD_SQUARE8)
        hex_state = create_initial_state(BoardType.HEX8, num_players=2)
        lw_hex = LightweightState.from_game_state(hex_state)

        with pytest.raises(ValueError, match="geometry"):
            arrays_sq8.update_from_lightweight_state(lw_hex)

