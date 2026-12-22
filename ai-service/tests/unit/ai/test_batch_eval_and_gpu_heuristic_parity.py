"""Regression tests for batch_eval.py and gpu_heuristic.py parity and integrity fixes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from app.ai.batch_eval import (
    BOARD_HEX,
    BOARD_SQUARE8,
    BoardArrays,
    BoardArraysPool,
    batch_evaluate_positions,
)
from app.ai.gpu_heuristic import evaluate_positions_batch
from app.ai.lightweight_state import LightweightState
from app.models import BoardType
from app.training.initial_state import create_initial_state
from tests.unit.ai.test_gpu_heuristic import MockBatchGameState


def _zero_gpu_weights(**overrides: float) -> dict[str, float]:
    keys = [
        "WEIGHT_STACK_CONTROL", "WEIGHT_STACK_HEIGHT", "WEIGHT_CAP_HEIGHT",
        "WEIGHT_TERRITORY", "WEIGHT_RINGS_IN_HAND", "WEIGHT_CENTER_CONTROL",
        "WEIGHT_ADJACENCY", "WEIGHT_OPPONENT_THREAT", "WEIGHT_MOBILITY",
        "WEIGHT_ELIMINATED_RINGS", "WEIGHT_VULNERABILITY", "WEIGHT_TWO_IN_ROW",
        "WEIGHT_THREE_IN_ROW", "WEIGHT_FOUR_IN_ROW", "WEIGHT_LINE_POTENTIAL",
        "WEIGHT_VICTORY_PROXIMITY", "WEIGHT_RINGS_PROXIMITY_FACTOR",
        "WEIGHT_TERRITORY_PROXIMITY_FACTOR", "WEIGHT_CONNECTED_NEIGHBOR",
        "WEIGHT_GAP_POTENTIAL", "WEIGHT_MARKER_COUNT", "WEIGHT_OVERTAKE_POTENTIAL",
        "WEIGHT_TERRITORY_CLOSURE", "WEIGHT_LINE_CONNECTIVITY",
        "WEIGHT_TERRITORY_SAFETY", "WEIGHT_STACK_MOBILITY",
        "WEIGHT_OPPONENT_VICTORY_THREAT", "WEIGHT_FORCED_ELIMINATION_RISK",
        "WEIGHT_LPS_ACTION_ADVANTAGE", "WEIGHT_MULTI_LEADER_THREAT",
        "WEIGHT_NO_STACKS_PENALTY", "WEIGHT_SINGLE_STACK_PENALTY",
        "WEIGHT_STACK_DIVERSITY_BONUS", "WEIGHT_BLOCKED_STACK_PENALTY",
        "WEIGHT_VICTORY_THRESHOLD_BONUS", "defensive_weight",
        "WEIGHT_RECOVERY_POTENTIAL", "WEIGHT_RECOVERY_ELIGIBILITY",
        "WEIGHT_BURIED_RING_VALUE",
    ]
    w = dict.fromkeys(keys, 0.0)
    w.update(overrides)
    return w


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
            ("0,0", "3,4", 1, 2),  # Edge -> center landing
            ("3,3", "7,7", 1, 2),  # Center -> edge landing
        ]
        p1_scores = batch_evaluate_positions(arrays, p1_captures, player_number=1, weights={})
        assert p1_scores[0] > p1_scores[1]

        # Opponent capturing P1's center stack must score strictly worse for P1 than no-op
        opp_moves = [
            ("0,7", "3,3", 2, 2),  # Opponent captures P1's center stack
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


class TestGpuHeuristicParityFixes:
    """Regression tests covering live bugs in app/ai/gpu_heuristic.py."""

    def test_cap_height_feature_uses_actual_state_cap_height_not_stack_height(self) -> None:
        """WEIGHT_CAP_HEIGHT must use state.cap_height, not state.stack_height."""
        device = torch.device("cpu")
        state = MockBatchGameState(batch_size=1, board_size=8, device=device)
        # Same total height (4), but P1 has cap=4 (pure stack) vs P2 cap=1 (captured stack)
        state.place_stack(0, 2, 2, owner=1, height=4, cap=4)
        state.place_stack(0, 5, 5, owner=2, height=4, cap=1)

        weights = _zero_gpu_weights(WEIGHT_CAP_HEIGHT=10.0)
        scores = evaluate_positions_batch(state, weights)
        assert scores[0, 1].item() == pytest.approx(30.0, abs=1e-4)
        assert scores[0, 2].item() == pytest.approx(-30.0, abs=1e-4)

    def test_vulnerability_and_overtake_use_cap_height_per_rr_canon_r101(self) -> None:
        """Vulnerability and overtake_potential must compare cap_height per RR-CANON-R101."""
        device = torch.device("cpu")
        state = MockBatchGameState(batch_size=1, board_size=8, device=device)
        # P1 has tall captured stack (height=4, cap=1); adjacent P2 has (height=2, cap=2).
        # Per RR-CANON-R101, P2 (cap=2) can overtake P1 (cap=1), NOT vice versa!
        state.place_stack(0, 3, 3, owner=1, height=4, cap=1)
        state.place_stack(0, 3, 4, owner=2, height=2, cap=2)

        vuln_scores = evaluate_positions_batch(
            state, _zero_gpu_weights(WEIGHT_VULNERABILITY=10.0)
        )
        assert vuln_scores[0, 1].item() == pytest.approx(-10.0, abs=1e-4)
        assert vuln_scores[0, 2].item() == pytest.approx(0.0, abs=1e-4)

        over_scores = evaluate_positions_batch(
            state, _zero_gpu_weights(WEIGHT_OVERTAKE_POTENTIAL=10.0)
        )
        assert over_scores[0, 1].item() == pytest.approx(0.0, abs=1e-4)
        assert over_scores[0, 2].item() == pytest.approx(10.0, abs=1e-4)

    def test_equal_cap_height_adjacent_stacks_both_have_overtake_potential(self) -> None:
        """Per RR-CANON-R101 (cap_height >= target_cap_height), equal-cap adjacent stacks can overtake."""
        device = torch.device("cpu")
        state = MockBatchGameState(batch_size=1, board_size=8, device=device)
        state.place_stack(0, 3, 3, owner=1, height=2, cap=2)
        state.place_stack(0, 3, 4, owner=2, height=2, cap=2)

        scores = evaluate_positions_batch(
            state, _zero_gpu_weights(WEIGHT_OVERTAKE_POTENTIAL=10.0)
        )
        assert scores[0, 1].item() == pytest.approx(10.0, abs=1e-4)
        assert scores[0, 2].item() == pytest.approx(10.0, abs=1e-4)

    def test_evaluate_positions_batch_handles_none_and_non_finite_weights(self) -> None:
        """None or NaN/Inf weight values must fall back to defaults without poisoning scores."""
        device = torch.device("cpu")
        state = MockBatchGameState(batch_size=2, board_size=8, device=device)
        state.place_stack(0, 3, 3, owner=1, height=2)

        scores_none = evaluate_positions_batch(state, None)  # type: ignore[arg-type]
        assert scores_none.shape == (2, 3)
        assert torch.all(torch.isfinite(scores_none))

        scores_nan = evaluate_positions_batch(
            state,
            {"WEIGHT_STACK_CONTROL": float("nan"), "WEIGHT_TERRITORY": float("inf")},
        )
        assert scores_nan.shape == (2, 3)
        assert torch.all(torch.isfinite(scores_nan))

    def test_evaluate_positions_batch_handles_board_size_1_and_empty_batch_without_nan(self) -> None:
        """board_size=1 must not divide 0/0 to NaN; batch_size=0 must return empty (0, P+1) tensor."""
        device = torch.device("cpu")
        state_1 = MockBatchGameState(batch_size=1, board_size=1, device=device)
        state_1.place_stack(0, 0, 0, owner=1, height=1)
        scores_1 = evaluate_positions_batch(state_1, {})
        assert scores_1.shape == (1, 3)
        assert torch.all(torch.isfinite(scores_1))

        state_0 = MockBatchGameState(batch_size=0, board_size=8, device=device)
        scores_0 = evaluate_positions_batch(state_0, {})
        assert scores_0.shape == (0, 3)
        assert scores_0.dtype == torch.float32

    def test_evaluate_positions_batch_validates_board_size_and_num_players(self) -> None:
        """board_size <= 0 or num_players < 2 must raise ValueError cleanly."""
        device = torch.device("cpu")
        bad_board = MockBatchGameState(batch_size=1, board_size=0, device=device)
        with pytest.raises(ValueError, match="board_size"):
            evaluate_positions_batch(bad_board, {})

        bad_players = MockBatchGameState(
            batch_size=1,
            board_size=8,
            num_players=1,
            device=device,
            rings_in_hand=torch.zeros((1, 2), dtype=torch.int8, device=device),
        )
        with pytest.raises(ValueError, match="num_players"):
            evaluate_positions_batch(bad_players, {})

    def test_evaluate_positions_batch_respects_explicit_state_board_type(self) -> None:
        """If state exposes an explicit board_type attribute, use it for canonical victory thresholds."""
        device = torch.device("cpu")
        state = MockBatchGameState(batch_size=1, board_size=8, device=device)
        # Explicitly mark as HEXAGONAL (ring victory threshold 96 vs SQUARE8's 18)
        state.board_type = BoardType.HEXAGONAL  # type: ignore[attr-defined]
        state.eliminated_rings[0, 1] = 16  # >80% of 18 (SQUARE8) but 16.7% of 96 (HEXAGONAL)

        scores = evaluate_positions_batch(
            state, _zero_gpu_weights(WEIGHT_VICTORY_THRESHOLD_BONUS=1000.0)
        )
        assert scores[0, 1].item() == pytest.approx(0.0, abs=1e-4)
