"""Regression tests for the GPU runner, territory collapse and trained weight files.

Based on the bugs reported in PRs 308 and 310.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from app.ai import (
    gpu_parallel_games,
    heuristic_weights as hw,
)
from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_game_types import MAX_RING_STACK_DEPTH, GamePhase, MoveType
from app.ai.gpu_move_generation import BatchMoves
from app.ai.gpu_parallel_games import (
    GameRunnerConfig,
    ParallelGameRunner,
    evaluate_candidate_fitness_gpu,
)
from app.ai.gpu_territory import _is_color_disconnected, compute_territory_batch

CPU = torch.device("cpu")


@pytest.mark.parametrize("num_players", [2, 3])
def test_fitness_games_pit_the_candidate_against_the_opponent(num_players: int) -> None:
    """The candidate's weights choose moves for one seat only, seat 1 and seat 2 in turn."""
    candidate, opponent = {"center": 9.0}, {"center": 1.0}
    seen: set[tuple[int, int]] = set()
    select = gpu_parallel_games.select_moves_heuristic

    def spy(moves, state, active_mask, weights_list=None, **kwargs):
        for g in torch.where(active_mask & (moves.moves_per_game > 0))[0].tolist():
            player = int(state.current_player[g])
            assert weights_list[g] is (candidate if player == g % 2 + 1 else opponent)
            seen.add((g, player))
        return select(moves, state, active_mask, weights_list=weights_list, **kwargs)

    with patch.object(gpu_parallel_games, "select_moves_heuristic", spy):
        evaluate_candidate_fitness_gpu(
            candidate, opponent, num_games=2, num_players=num_players, max_moves=30, device=CPU
        )

    assert seen == {(g, p) for g in range(2) for p in range(1, num_players + 1)}


def test_fitness_needs_at_least_one_game() -> None:
    with pytest.raises(ValueError, match="num_games"):
        evaluate_candidate_fitness_gpu({}, {}, num_games=0, device=CPU)


@pytest.mark.parametrize(
    ("board_type", "size"), [("hex8", 9), ("square8", 8), ("square19", 19), ("hexagonal", 25), (None, 8)]
)
def test_board_size_follows_board_type(board_type: str | None, size: int) -> None:
    assert GameRunnerConfig(board_type=board_type).board_size == size
    runner = ParallelGameRunner(batch_size=1, board_type=board_type, device=CPU)
    assert runner.board_size == size
    assert runner.state.stack_owner.shape == (1, size, size)


def test_explicit_board_size_is_kept() -> None:
    assert GameRunnerConfig(board_size=19).board_size == 19


def test_reset_games_keeps_custom_last_player_standing_rounds() -> None:
    runner = ParallelGameRunner(batch_size=1, lps_victory_rounds=5, device=CPU)
    runner.reset_games()
    assert runner.state.lps_rounds_required == 5


def test_blocked_placement_is_recorded() -> None:
    """RR-CANON-R075: rings in hand but no legal cell is a no_placement_action."""
    runner = ParallelGameRunner(batch_size=1, device=CPU)
    # Only (0, 0) and (0, 1) are open. The single ring can step across, but a ring
    # added to either cell would leave a stack that cannot move.
    runner.state.is_collapsed[0] = True
    runner.state.is_collapsed[0, 0, :2] = False
    _put_stack(runner.state, 0, 0, [1])

    runner._step_placement_phase(torch.tensor([True]))

    assert int(runner.state.move_count[0]) == 1
    assert int(runner.state.move_history[0, 0, 0]) == MoveType.NO_PLACEMENT_ACTION
    assert int(runner.state.current_phase[0]) == GamePhase.MOVEMENT


def test_policy_selection_picks_a_move_when_the_draw_exceeds_the_total() -> None:
    """Probabilities can add up to slightly under 1, so a draw can land above them all."""

    class FlatPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, features: torch.Tensor, return_policy: bool = True):
            logits = torch.zeros((features.shape[0], 64))
            return torch.zeros((features.shape[0], 1)), logits, logits

    runner = ParallelGameRunner(batch_size=1, device=CPU)
    runner.policy_model = FlatPolicy()
    runner.use_policy_selection = True
    three = torch.tensor([3], dtype=torch.int8)
    moves = BatchMoves(
        game_idx=torch.tensor([0], dtype=torch.int32),
        move_type=torch.tensor([MoveType.PLACEMENT], dtype=torch.int8),
        from_y=three,
        from_x=three,
        to_y=three,
        to_x=three,
        moves_per_game=torch.tensor([1], dtype=torch.int32),
        move_offsets=torch.tensor([0], dtype=torch.int32),
        total_moves=1,
        device=CPU,
    )

    with (
        patch.object(runner, "_extract_features_batched", return_value=torch.zeros((1, 8))),
        patch("torch.rand", return_value=torch.tensor([1.0])),
    ):
        selected = runner._select_moves_policy(moves, torch.tensor([True]), temperature=1.0)

    assert selected.tolist() == [0]


def _put_stack(state: BatchGameState, y: int, x: int, rings: list[int]) -> None:
    """Put a stack on the board, rings listed bottom to top."""
    top = rings[-1]
    cap = next((i for i, r in enumerate(reversed(rings)) if r != top), len(rings))
    state.stack_owner[0, y, x] = top
    state.stack_height[0, y, x] = len(rings)
    state.cap_height[0, y, x] = cap
    depth = min(len(rings), MAX_RING_STACK_DEPTH)
    state.ring_stack[0, y, x, :depth] = torch.tensor(rings[:depth], dtype=state.ring_stack.dtype)


def _corner_region(num_players: int) -> BatchGameState:
    """Cell (0, 0) cut off by player 2's markers, with player 1 to move."""
    state = BatchGameState.create_batch(1, 8, num_players, device=CPU)
    state.current_player[0] = 1
    state.marker_owner[0, 0, 1] = 2
    state.marker_owner[0, 1, 0] = 2
    return state


def test_rings_lost_in_territory_count_for_their_own_players() -> None:
    state = _corner_region(3)
    _put_stack(state, 0, 0, [3, 2])
    _put_stack(state, 6, 6, [1, 1])
    _put_stack(state, 5, 5, [3])

    compute_territory_batch(state, current_player_only=True)

    assert bool(state.is_collapsed[0, 0, 0])
    assert int(state.eliminated_rings[0, 2]) == 1
    assert int(state.eliminated_rings[0, 3]) == 1


def test_territory_handles_stacks_taller_than_the_recorded_depth() -> None:
    tall = [1] * (MAX_RING_STACK_DEPTH + 2)
    state = _corner_region(2)
    _put_stack(state, 6, 6, tall)
    _put_stack(state, 5, 5, [2])

    assert _is_color_disconnected(state, 0, {(0, 0)}) is True
    compute_territory_batch(state, current_player_only=True)


@pytest.mark.parametrize(
    "payload",
    [
        [1, 2, 3],
        {"profiles": [1]},
        {"profiles": {"good": {"WEIGHT_STACK_CONTROL": 1.0}, "bad": {"WEIGHT_STACK_CONTROL": float("nan")}}},
        {"profiles": {"bad": {"WEIGHT_STACK_CONTROL": float("inf")}}},
        {"profiles": {"bad": {"WEIGHT_STACK_CONTROL": True}}},
        {"profiles": {"bad": {"WEIGHT_STACK_CONTROL": "ten"}}},
    ],
)
def test_bad_trained_weight_files_are_refused_whole(tmp_path: Path, payload: object) -> None:
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    before = dict(hw.HEURISTIC_WEIGHT_PROFILES)

    with patch.dict(hw.HEURISTIC_WEIGHT_PROFILES), pytest.raises(ValueError, match="profile"):
        try:
            hw.load_trained_profiles_if_available(str(path), mode="override")
        finally:
            assert dict(hw.HEURISTIC_WEIGHT_PROFILES) == before
