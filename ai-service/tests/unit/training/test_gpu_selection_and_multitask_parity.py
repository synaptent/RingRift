"""Regression tests for gpu_selection.py and multi_task_learning.py parity/integrity fixes."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_game_types import MoveType
from app.ai.gpu_move_generation import BatchMoves
from app.ai.gpu_selection import (
    PolicyData,
    select_moves_heuristic,
    select_moves_heuristic_with_policy,
    select_moves_vectorized,
)
from app.training.multi_task_learning import (
    GradNormWeighter,
    MultiTaskConfig,
    MultiTaskLoss,
    StateReconstructionHead,
    create_auxiliary_targets,
    integrate_multi_task_loss,
)


def _make_simple_moves(
    game_idx: list[int],
    to_y: list[int],
    to_x: list[int],
    batch_size: int,
    move_type: int = MoveType.PLACEMENT,
) -> BatchMoves:
    total = len(game_idx)
    moves_per_game = [0] * batch_size
    for g in game_idx:
        moves_per_game[g] += 1
    offsets = [0]
    for cnt in moves_per_game[:-1]:
        offsets.append(offsets[-1] + cnt)
    return BatchMoves(
        game_idx=torch.tensor(game_idx, dtype=torch.int32),
        move_type=torch.full((total,), move_type, dtype=torch.int8),
        from_y=torch.tensor(to_y, dtype=torch.int16),
        from_x=torch.tensor(to_x, dtype=torch.int16),
        to_y=torch.tensor(to_y, dtype=torch.int16),
        to_x=torch.tensor(to_x, dtype=torch.int16),
        moves_per_game=torch.tensor(moves_per_game, dtype=torch.int32),
        move_offsets=torch.tensor(offsets, dtype=torch.int32),
        total_moves=total,
        device=torch.device("cpu"),
    )


class TestGpuSelectionParityFixes:
    """Tests covering live bugs in app/ai/gpu_selection.py."""

    def test_select_moves_rejects_non_positive_or_nan_temperature(self) -> None:
        """All 3 selection functions must reject temperature <= 0 or NaN."""
        moves = _make_simple_moves([0, 0], [1, 4], [1, 4], batch_size=1)
        state = BatchGameState.create_batch(batch_size=1, board_size=8, num_players=2, device=torch.device("cpu"))
        state.current_player[0] = 1
        active = torch.tensor([True], dtype=torch.bool)

        for bad_temp in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="temperature"):
                select_moves_vectorized(moves, active, board_size=8, temperature=bad_temp)
            with pytest.raises(ValueError, match="temperature"):
                select_moves_heuristic(moves, state, active, temperature=bad_temp)
            with pytest.raises(ValueError, match="temperature"):
                select_moves_heuristic_with_policy(moves, state, active, temperature=bad_temp)

    def test_select_moves_unsorted_game_idx_returns_valid_local_indices(self) -> None:
        """Truly unsorted/interleaved game_idx must yield valid local indices in [0, moves_per_game)."""
        # Interleaved game_idx: game 1 at [0, 2], game 0 at [1, 3]
        moves = _make_simple_moves(
            game_idx=[1, 0, 1, 0],
            to_y=[1, 2, 3, 4],
            to_x=[1, 2, 3, 4],
            batch_size=2,
        )
        state = BatchGameState.create_batch(batch_size=2, board_size=8, num_players=2, device=torch.device("cpu"))
        state.current_player[:] = 1
        active = torch.tensor([True, True], dtype=torch.bool)

        torch.manual_seed(0)
        for _ in range(20):
            sel_v = select_moves_vectorized(moves, active, board_size=8, temperature=1.0)
            sel_h = select_moves_heuristic(moves, state, active, temperature=1.0)
            sel_p, _ = select_moves_heuristic_with_policy(moves, state, active, temperature=1.0)
            for sel in (sel_v, sel_h, sel_p):
                assert 0 <= int(sel[0].item()) < 2
                assert 0 <= int(sel[1].item()) < 2

    def test_select_moves_heuristic_validates_weights_list_and_sanitizes_nan(self) -> None:
        """Mismatched weights_list raises ValueError; NaN weights fall back to finite defaults."""
        moves = _make_simple_moves([0, 0, 1, 1], [1, 4, 2, 5], [1, 4, 2, 5], batch_size=2)
        state = BatchGameState.create_batch(batch_size=2, board_size=8, num_players=2, device=torch.device("cpu"))
        state.current_player[:] = 1
        active = torch.tensor([True, True], dtype=torch.bool)

        with pytest.raises(ValueError, match="weights_list"):
            select_moves_heuristic(moves, state, active, weights_list=[{"center": 1.0}])
        with pytest.raises(ValueError, match="weights_list"):
            select_moves_heuristic_with_policy(moves, state, active, weights_list=[{"center": 1.0}])

        nan_weights = [
            {"center": float("nan"), "capture_value": float("inf"), "noise": float("nan")},
            {"center": 2.0, "adjacency": float("-inf")},
        ]
        sel, policy = select_moves_heuristic_with_policy(
            moves, state, active, weights_list=nan_weights, temperature=1.0
        )
        assert 0 <= int(sel[0].item()) < 2
        assert 0 <= int(sel[1].item()) < 2
        assert torch.all(torch.isfinite(policy.scores))
        assert torch.all(torch.isfinite(policy.probabilities))

    def test_select_moves_vectorized_low_temperature_picks_best_without_nan_overflow(self) -> None:
        """Very small positive temperature must not overflow (score / T) to inf - inf = NaN."""
        # Index 0 is center (4, 4) (score 8.0); Index 1 is (3, 3) (score 6.0).
        # Dividing by tiny temperature before subtracting max overflows both to +inf -> NaN or tie!
        moves = _make_simple_moves([0, 0], [4, 3], [4, 3], batch_size=1)
        active = torch.tensor([True], dtype=torch.bool)

        torch.manual_seed(0)
        for _ in range(10):
            sel = select_moves_vectorized(moves, active, board_size=8, temperature=1e-39)
            assert int(sel[0].item()) == 0

    def test_select_moves_heuristic_handles_out_of_bounds_sentinel_coords(self) -> None:
        """Moves with sentinel coordinates (-1, -1) must not read wrapped corner stacks or crash."""
        moves = _make_simple_moves([0, 0], [-1, 0], [-1, 0], batch_size=1, move_type=MoveType.CAPTURE)
        state = BatchGameState.create_batch(batch_size=1, board_size=8, num_players=2, device=torch.device("cpu"))
        state.current_player[0] = 1
        # Put a tall opponent stack at wrapped corner (7, 7)
        state.stack_owner[0, 7, 7] = 2
        state.stack_height[0, 7, 7] = 9
        active = torch.tensor([True], dtype=torch.bool)

        weights = [{"center": 0.0, "capture_value": 5.0, "adjacency": 0.0, "line_potential": 0.0, "noise": 0.0}]
        _, policy = select_moves_heuristic_with_policy(
            moves, state, active, weights_list=weights, temperature=1.0
        )
        # Sentinel move at (-1, -1) must NOT inherit the capture score (45.0) from corner (7, 7)
        assert float(policy.scores[0].item()) == pytest.approx(0.0)

    def test_policy_data_extract_for_game_guards_out_of_bounds_game_idx(self) -> None:
        """extract_for_game and extract_batch must ignore negative/OOB sentinel game indices."""
        policy = PolicyData(
            game_idx=torch.tensor([0, -1, 1, 99], dtype=torch.int32),
            move_type=torch.tensor([0, 0, 0, 0], dtype=torch.int8),
            from_y=torch.tensor([1, 2, 3, 4], dtype=torch.int16),
            from_x=torch.tensor([1, 2, 3, 4], dtype=torch.int16),
            to_y=torch.tensor([1, 2, 3, 4], dtype=torch.int16),
            to_x=torch.tensor([1, 2, 3, 4], dtype=torch.int16),
            scores=torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32),
            probabilities=torch.tensor([1.0, 0.5, 1.0, 0.5], dtype=torch.float32),
            moves_per_game=torch.tensor([1, 1], dtype=torch.int32),
            move_offsets=torch.tensor([0, 2], dtype=torch.int32),
            selected_local_idx=torch.tensor([0, 0], dtype=torch.int64),
        )

        # Negative and OOB game_idx must never wrap into selected_local_idx[-1] or crash
        assert policy.extract_for_game(-1) == {"candidates": [], "selected_idx": -1}
        assert policy.extract_for_game(99) == {"candidates": [], "selected_idx": -1}

        # extract_batch must ignore sentinel -1 (not append to last game!) and OOB 99
        batch_out = policy.extract_batch(torch.tensor([True, True], dtype=torch.bool))
        assert len(batch_out) == 2
        assert batch_out[0] is not None and len(batch_out[0]["candidates"]) == 1
        assert batch_out[1] is not None and len(batch_out[1]["candidates"]) == 1

    def test_select_moves_heuristic_with_policy_none_weight_dict_entry(self) -> None:
        """weights_list containing None entries should gracefully use defaults and finite probs."""
        moves = _make_simple_moves([0, 0, 1, 1], [1, 4, 2, 5], [1, 4, 2, 5], batch_size=2)
        state = BatchGameState.create_batch(batch_size=2, board_size=8, num_players=2, device=torch.device("cpu"))
        state.current_player[:] = 1
        active = torch.tensor([True, True], dtype=torch.bool)

        sel, policy = select_moves_heuristic_with_policy(
            moves, state, active, weights_list=[None, {}], temperature=1.0
        )
        assert 0 <= int(sel[0].item()) < 2
        assert 0 <= int(sel[1].item()) < 2
        assert torch.all(torch.isfinite(policy.probabilities))
        assert float(policy.probabilities[:2].sum().item()) == pytest.approx(1.0, abs=1e-5)
        assert float(policy.probabilities[2:].sum().item()) == pytest.approx(1.0, abs=1e-5)


class TestMultiTaskLearningParityFixes:
    """Tests covering live bugs in app/training/multi_task_learning.py."""

    def test_create_auxiliary_targets_rounds_continuous_values_2d_and_multiclass(self) -> None:
        """Continuous value targets must map symmetrically to outcome classes, handle (B,1), NaN, and N classes."""
        # Continuous values: -0.8 -> loss(0), -0.1 & 0.1 -> draw(1), 0.9 -> win(2)
        batch = {"values": torch.tensor([-0.8, -0.1, 0.1, 0.9])}
        targets = create_auxiliary_targets(batch, num_classes=3)
        assert targets["outcome"].tolist() == [0, 1, 1, 2]

        # 2D (B, 1) values must squeeze to 1D (B,) for CrossEntropyLoss
        batch_2d = {"values": torch.tensor([[-1.0], [0.0], [1.0]])}
        targets_2d = create_auxiliary_targets(batch_2d, num_classes=3)
        assert targets_2d["outcome"].shape == (3,)
        assert targets_2d["outcome"].tolist() == [0, 1, 2]

        # num_classes=5 must span [0, 1, 2, 3, 4], not saturate at 2
        batch_5 = {"values": torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])}
        targets_5 = create_auxiliary_targets(batch_5, num_classes=5)
        assert targets_5["outcome"].tolist() == [0, 1, 2, 3, 4]

        # NaN values must not produce overflow int64 class indices
        batch_nan = {"values": torch.tensor([float("nan"), 1.0])}
        targets_nan = create_auxiliary_targets(batch_nan, num_classes=3)
        assert 0 <= int(targets_nan["outcome"][0].item()) <= 2

    def test_gradnorm_weighter_weights_numerically_stable(self) -> None:
        """Large log_weights must NOT overflow exp() to NaN weights."""
        weighter = GradNormWeighter(num_tasks=3)
        with torch.no_grad():
            weighter.log_weights.fill_(100.0)

        weights = weighter.weights
        assert torch.all(torch.isfinite(weights))
        assert torch.allclose(weights, torch.ones(3), atol=1e-5)

    def test_gradnorm_weighter_validates_num_tasks_and_initial_weights(self) -> None:
        """GradNormWeighter must reject num_tasks <= 0, wrong weight count, or non-positive/NaN weights."""
        with pytest.raises(ValueError, match="num_tasks"):
            GradNormWeighter(num_tasks=0)
        with pytest.raises(ValueError, match="initial_weights"):
            GradNormWeighter(num_tasks=3, initial_weights=[1.0, 2.0])
        with pytest.raises(ValueError, match="initial_weights"):
            GradNormWeighter(num_tasks=2, initial_weights=[0.0, 1.0])
        with pytest.raises(ValueError, match="initial_weights"):
            GradNormWeighter(num_tasks=2, initial_weights=[-1.0, 1.0])
        with pytest.raises(ValueError, match="initial_weights"):
            GradNormWeighter(num_tasks=2, initial_weights=[float("nan"), 1.0])

    def test_gradnorm_compute_loss_preserves_existing_shared_param_grad(self) -> None:
        """compute_grad_norm_loss must NOT zero out pre-existing shared_params.grad."""
        layer = nn.Linear(4, 4)
        x = torch.randn(2, 4)
        h = layer(x)
        loss1 = (h ** 2).mean()
        loss2 = ((h - 1.0) ** 2).mean()

        # Simulate pre-existing accumulated gradient on shared_params
        expected_grad = torch.full_like(layer.weight, 7.5)
        layer.weight.grad = expected_grad.clone()

        weighter = GradNormWeighter(num_tasks=2, alpha=1.5)
        gn_loss = weighter.compute_grad_norm_loss([loss1, loss2], layer.weight)
        assert torch.isfinite(gn_loss)
        assert layer.weight.grad is not None
        assert torch.allclose(layer.weight.grad, expected_grad)

    def test_gradnorm_compute_loss_handles_negative_loss_and_length_mismatch(self) -> None:
        """Negative losses must not produce NaN via fractional power; mismatched task count raises ValueError."""
        layer = nn.Linear(4, 4)
        x = torch.randn(2, 4)
        h = layer(x)
        pos_loss = (h ** 2).mean() + 1.0
        neg_loss = -(h ** 2).mean() - 0.5

        weighter = GradNormWeighter(num_tasks=2, alpha=1.5)
        weighter.initialize_losses(torch.tensor([1.0, 1.0]))
        gn_loss = weighter.compute_grad_norm_loss([pos_loss, neg_loss], layer.weight)
        assert torch.isfinite(gn_loss)

        with pytest.raises(ValueError, match="task_losses"):
            weighter.compute_grad_norm_loss([pos_loss], layer.weight)

    def test_uncertainty_weighting_clamps_extreme_log_vars_and_validates_length(self) -> None:
        """Extreme negative log_vars must not overflow exp() to inf/NaN; short log_vars raises ValueError."""
        cfg = MultiTaskConfig(task_weighting="uncertainty")
        loss_fn = MultiTaskLoss(config=cfg)
        outputs = {"outcome": torch.randn(4, 3)}
        targets = {"outcome": torch.randint(0, 3, (4,))}

        extreme_log_vars = torch.tensor([-200.0, -200.0, -200.0])
        aux_loss, _ = loss_fn(outputs, targets, log_vars=extreme_log_vars)
        assert torch.isfinite(aux_loss)

        total, _ = integrate_multi_task_loss(
            torch.tensor(1.0),
            torch.tensor(0.5),
            aux_loss,
            config=cfg,
            log_vars=extreme_log_vars,
        )
        assert torch.isfinite(total)

        with pytest.raises(ValueError, match="log_vars"):
            loss_fn(outputs, targets, log_vars=torch.empty(0))
        with pytest.raises(ValueError, match="log_vars"):
            integrate_multi_task_loss(
                torch.tensor(1.0),
                torch.tensor(0.5),
                torch.tensor(0.1),
                config=cfg,
                log_vars=torch.tensor([0.0]),
            )

    def test_state_reconstruction_head_and_multitask_config_validation(self) -> None:
        """StateReconstructionHead and MultiTaskConfig must reject invalid shapes/weighting/temp."""
        with pytest.raises(ValueError, match="state_shape"):
            StateReconstructionHead(input_dim=16, state_shape=())
        with pytest.raises(ValueError, match="state_shape"):
            StateReconstructionHead(input_dim=16, state_shape=(0, 8))
        with pytest.raises(ValueError, match="task_weighting"):
            MultiTaskConfig(task_weighting="unknown_strategy")
        with pytest.raises(ValueError, match="uncertainty_temp"):
            MultiTaskConfig(uncertainty_temp=0.0)
