"""Regression tests for parallel_eval.py, multi_opponent_fitness.py, and gpu_memory_profiler.py."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from app.ai.batch_eval import BOARD_HEX, BOARD_SQUARE8, BoardArrays
from app.ai.gpu_memory_profiler import MemoryProfiler, get_tensor_memory_usage
from app.ai.multi_opponent_fitness import (
    BASELINE_OPPONENTS,
    compute_aggregate_fitness,
    evaluate_multi_opponent,
    evaluate_multi_opponent_parallel,
    get_opponent_weights,
)
from app.ai.parallel_eval import (
    _reconstruct_board_arrays,
    evaluate_moves_parallel,
    evaluate_moves_threaded,
    serialize_state_for_parallel,
)


class TestParallelEvalCorrectness:
    @pytest.mark.parametrize(
        "board_size,board_type",
        [(8, BOARD_SQUARE8), (9, BOARD_HEX)],
    )
    def test_serialize_and_reconstruct_board_arrays_round_trip(self, board_size, board_type):
        """serialize_state_for_parallel / _reconstruct_board_arrays must match BoardArrays.__slots__."""
        arrays = BoardArrays(board_size=board_size, board_type=board_type)
        arrays.stack_owner[0] = 1
        arrays.stack_height[0] = 2
        arrays.stack_next_owner[0] = 2
        arrays.player_rings_in_hand[1] = 16

        data = serialize_state_for_parallel(arrays)
        rebuilt = _reconstruct_board_arrays(data)

        assert rebuilt.board_type == arrays.board_type
        assert rebuilt.board_size == arrays.board_size
        assert rebuilt.num_positions == arrays.num_positions
        assert np.array_equal(rebuilt.stack_owner, arrays.stack_owner)
        assert np.array_equal(rebuilt.stack_height, arrays.stack_height)
        assert np.array_equal(rebuilt.stack_next_owner, arrays.stack_next_owner)
        assert np.array_equal(rebuilt.neighbor_indices, arrays.neighbor_indices)
        assert np.array_equal(rebuilt.player_rings_in_hand, arrays.player_rings_in_hand)

    def test_evaluate_moves_parallel_returns_ndarray_on_small_or_empty_input(self):
        arrays = BoardArrays(board_size=8, board_type=BOARD_SQUARE8)
        arrays.player_rings_in_hand[1] = 18
        arrays.player_rings_in_hand[2] = 18
        state_data = serialize_state_for_parallel(arrays)

        # Small move list (below PARALLEL_THRESHOLD) must still return float64 np.ndarray
        moves = [(None, "3,3", 1, "place_ring"), (None, "0,0", 1, "place_ring")]
        scores = evaluate_moves_parallel(state_data, moves, player_number=1, weights={}, num_workers=1)
        assert isinstance(scores, np.ndarray)
        assert scores.dtype == np.float64
        assert scores.shape == (2,)

        # Empty move list
        empty = evaluate_moves_parallel(state_data, [], player_number=1, weights={}, num_workers=1)
        assert isinstance(empty, np.ndarray)
        assert empty.shape == (0,)

        empty_t = evaluate_moves_threaded(arrays, [], player_number=1, weights={}, num_threads=1)
        assert isinstance(empty_t, np.ndarray)
        assert empty_t.shape == (0,)


class TestMultiOpponentFitnessCorrectness:
    def test_evaluate_multi_opponent_handles_empty_opponents_without_min_crash(self):
        res = evaluate_multi_opponent(
            candidate_weights={"WEIGHT_STACK_CONTROL": 10.0},
            opponents={},
            include_self_play=False,
        )
        assert res.per_opponent == {}
        assert res.aggregate == 0.0
        assert res.games_played == 0

    def test_get_opponent_weights_returns_defensive_copy(self):
        orig = BASELINE_OPPONENTS["balanced"].copy()
        w = get_opponent_weights("balanced")
        assert w is not None
        w["WEIGHT_STACK_CONTROL"] = -999999.0
        assert BASELINE_OPPONENTS["balanced"] == orig

    def test_compute_aggregate_fitness_rejects_invalid_min_weight(self):
        with pytest.raises(ValueError, match="min_weight"):
            compute_aggregate_fitness([0.5, 0.7], min_weight=-0.1)
        with pytest.raises(ValueError, match="min_weight"):
            compute_aggregate_fitness([0.5, 0.7], min_weight=1.5)
        with pytest.raises(ValueError, match="min_weight"):
            compute_aggregate_fitness([0.5, 0.7], min_weight=float("nan"))

    def test_evaluate_multi_opponent_parallel_handles_empty_candidates_and_validates_workers(self):
        assert evaluate_multi_opponent_parallel([]) == []
        with pytest.raises(ValueError, match="max_workers"):
            evaluate_multi_opponent_parallel([{"WEIGHT_STACK_CONTROL": 1.0}], max_workers=0)


class TestGpuMemoryProfilerCorrectness:
    def test_memory_profiler_counts_tensors_on_unindexed_mps_and_cuda_devices(self, monkeypatch):
        """MemoryProfiler(device='mps') must match tensors on 'mps:0' (torch.device('mps') != 'mps:0')."""

        class _FakeTensor:
            def __init__(self, device_str: str, n: int = 16):
                self.device = torch.device(device_str)
                self.dtype = torch.float32
                self._n = n

            def numel(self) -> int:
                return self._n

            def element_size(self) -> int:
                return 4

            @property
            def shape(self):
                return (self._n,)

        fake_tensors = [
            _FakeTensor("mps:0", 64),
            _FakeTensor("cuda:0", 32),
            _FakeTensor("cuda:1", 128),
        ]
        monkeypatch.setattr("app.ai.gpu_memory_profiler.gc.get_objects", lambda: fake_tensors)
        monkeypatch.setattr("app.ai.gpu_memory_profiler.torch.is_tensor", lambda o: isinstance(o, _FakeTensor))
        monkeypatch.setattr("app.ai.gpu_memory_profiler.torch.cuda.synchronize", lambda: None)

        mps_prof = MemoryProfiler(device=torch.device("mps"))
        count_mps, sizes_mps = mps_prof._count_tensors()
        assert count_mps == 1
        assert sizes_mps["torch.float32"] == 64 * 4

        cuda_any_prof = MemoryProfiler(device=torch.device("cuda"))
        count_cuda_any, _ = cuda_any_prof._count_tensors()
        assert count_cuda_any == 2

        cuda1_usage = get_tensor_memory_usage(device=torch.device("cuda:1"))
        assert cuda1_usage["total_count"] == 1
        assert cuda1_usage["total_bytes"] == 128 * 4
