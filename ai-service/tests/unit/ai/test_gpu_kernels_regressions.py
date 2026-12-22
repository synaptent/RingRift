"""Regression tests for app/ai/gpu_kernels.py."""

from __future__ import annotations

import torch

from app.ai.gpu_kernels import (
    apply_movement_batch,
    apply_placement_batch,
    check_victory_conditions_kernel,
    detect_lines_kernel,
    evaluate_positions_kernel,
)


class TestGpuKernelsRegressions:
    def test_apply_placement_on_existing_stack_increments_height_instead_of_overwriting(self):
        """Placing a ring on an existing stack must add 1 to stack_height, not reset it to 1."""
        stack_owner = torch.zeros(1, 8, 8, dtype=torch.int32)
        stack_height = torch.zeros(1, 8, 8, dtype=torch.int32)
        rings_in_hand = torch.tensor([[0, 15, 18]], dtype=torch.int32)
        current_player = torch.tensor([1], dtype=torch.int32)

        # Existing height-3 stack owned by player 2 at (3, 4)
        stack_owner[0, 3, 4] = 2
        stack_height[0, 3, 4] = 3

        new_owner, new_height, new_rings = apply_placement_batch(
            stack_owner,
            stack_height,
            rings_in_hand,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            current_player,
        )

        assert int(new_owner[0, 3, 4]) == 1
        assert int(new_height[0, 3, 4]) == 4
        assert int(new_rings[0, 1]) == 14

    def test_hexagonal_25x25_uses_96_rings_victory_threshold_not_18(self):
        """board_size=25 (hexagonal) must use rings_per_player=96, not fallback 18."""
        eliminated = torch.zeros(1, 3, dtype=torch.int32)
        eliminated[0, 1] = 20  # >= 18 fallback, but far below 96
        rings_in_hand = torch.tensor([[0, 76, 96]], dtype=torch.int32)
        stack_owner = torch.zeros(1, 25, 25, dtype=torch.int32)
        buried = torch.zeros(1, 3, dtype=torch.int32)
        status = torch.zeros(1, dtype=torch.int32)

        winner, vtype, new_status = check_victory_conditions_kernel(
            eliminated, rings_in_hand, stack_owner, buried, status, num_players=2, board_size=25
        )

        assert int(winner[0]) == 0
        assert int(vtype[0]) == 0
        assert int(new_status[0]) == 0
        assert winner.dtype == torch.int32
        assert vtype.dtype == torch.int32
        assert new_status.dtype == torch.int32

    def test_check_victory_conditions_preserves_int32_dtypes_on_victory(self):
        eliminated = torch.tensor([[0, 18, 0]], dtype=torch.int32)
        rings_in_hand = torch.tensor([[0, 10, 10]], dtype=torch.int32)
        stack_owner = torch.zeros(1, 8, 8, dtype=torch.int32)
        buried = torch.zeros(1, 3, dtype=torch.int32)
        status = torch.zeros(1, dtype=torch.int32)

        winner, vtype, new_status = check_victory_conditions_kernel(
            eliminated, rings_in_hand, stack_owner, buried, status, num_players=2, board_size=8
        )

        assert int(winner[0]) == 1
        assert int(vtype[0]) == 1
        assert int(new_status[0]) == 1
        assert winner.dtype == torch.int32
        assert vtype.dtype == torch.int32
        assert new_status.dtype == torch.int32

    def test_detect_lines_does_not_report_duplicate_sublines_for_overlength_line(self):
        """A single 6-marker horizontal line must be reported once from its head, not 3 times."""
        markers = torch.zeros(1, 8, 8, dtype=torch.int32)
        for x in range(1, 7):
            markers[0, 3, x] = 1

        g_idx, players, start_y, start_x = detect_lines_kernel(markers, board_size=8, min_line_length=4)

        assert len(g_idx) == 1
        assert int(players[0]) == 1
        assert int(start_y[0]) == 3
        assert int(start_x[0]) == 1

    def test_evaluate_positions_kernel_does_not_produce_nan_on_board_size_1(self):
        """board_size=1 yields center=0; center_bonus must not divide 0/0 -> NaN."""
        zeros_b = torch.zeros(1, 1, 1, dtype=torch.int32)
        zeros_p = torch.zeros(1, 3, dtype=torch.int32)
        scores = evaluate_positions_kernel(
            stack_owner=zeros_b,
            stack_height=zeros_b,
            marker_owner=zeros_b,
            territory_owner=zeros_b,
            rings_in_hand=zeros_p,
            territory_count=zeros_p,
            eliminated_rings=zeros_p,
            buried_rings=zeros_p,
            current_player=torch.tensor([1], dtype=torch.int32),
            active_mask=torch.tensor([True]),
            weights={},
            board_size=1,
            num_players=2,
        )
        assert torch.isfinite(scores).all()

    def test_apply_movement_batch_sequential_moves_in_same_game_use_updated_height(self):
        """Two chained moves in the same game within one batch must not read stale stack_height_np."""
        stack_owner = torch.zeros(1, 8, 8, dtype=torch.int32)
        stack_height = torch.zeros(1, 8, 8, dtype=torch.int32)
        stack_owner[0, 0, 0] = 1
        stack_height[0, 0, 0] = 3

        # Move (0,0) -> (0,3), then (0,3) -> (3,3) in the same batch
        new_owner, new_height = apply_movement_batch(
            stack_owner,
            stack_height,
            game_idx=torch.tensor([0, 0], dtype=torch.int32),
            from_y=torch.tensor([0, 0], dtype=torch.int32),
            from_x=torch.tensor([0, 3], dtype=torch.int32),
            to_y=torch.tensor([0, 3], dtype=torch.int32),
            to_x=torch.tensor([3, 3], dtype=torch.int32),
            current_player=torch.tensor([1], dtype=torch.int32),
        )

        assert int(new_owner[0, 0, 0]) == 0
        assert int(new_owner[0, 0, 3]) == 0
        assert int(new_owner[0, 3, 3]) == 1
        assert int(new_height[0, 3, 3]) == 3

    def test_capture_uses_updated_source_on_detached_cpu_mirror(self, monkeypatch):
        from app.ai.gpu_kernels import apply_capture_batch

        # Exercise the separate-storage case with CPU tensors, without a device.
        monkeypatch.setattr(torch.Tensor, "cpu", lambda self: self.clone())
        owners = torch.tensor([[[1, 2, 2]]])
        heights = torch.tensor([[[3, 2, 1]]])
        markers = torch.zeros_like(owners)
        counts = torch.zeros((1, 3), dtype=torch.long)
        zeros = torch.tensor([0, 0])
        result = apply_capture_batch(
            owners,
            heights,
            markers,
            counts,
            counts.clone(),
            zeros,
            zeros,
            torch.tensor([0, 1]),
            zeros,
            torch.tensor([1, 2]),
            torch.tensor([1]),
        )
        assert result[0].tolist() == [[[0, 0, 1]]]
        assert result[1].tolist() == [[[0, 0, 4]]]
        assert heights.tolist() == [[[3, 2, 1]]]
