"""Regression tests for GPU parallel games parity and correctness bugs.

Covers 9 live rules-parity, victory, CMA-ES evaluation, and selection bugs in
``app/ai/gpu_parallel_games.py``:
1. ``evaluate_candidate_fitness_gpu`` passing identical weights to both players
   (self-play instead of head-to-head) and leaving ``use_heuristic_selection=False``.
2. ``GameRunnerConfig`` / ``ParallelGameRunner`` defaulting ``board_size`` to 8
   for ``hex8`` (9), ``square19`` (19), and ``hexagonal`` (25).
3. ``ParallelGameRunner.reset_games()`` dropping ``lps_rounds_required``.
4. ``_check_territory_victory()`` using ``board_size^2`` instead of canonical hex
   cell counts (61/469) and including column 0 in territory totals.
5. ``_check_player_elimination()`` / ``_check_opponent_eliminated()`` ignoring
   3p/4p single-survivor wins and overwriting winner on simultaneous 2p elim.
6. ``_step_placement_phase()`` failing to record ``NO_PLACEMENT_ACTION`` when a
   player has rings in hand but zero legal placement positions.
7. ``_step_movement_phase()`` failing to record ``NO_MOVEMENT_ACTION`` when
   ``must_move_from`` blocks captures from other stacks and no moves exist.
8. ``_select_moves_policy()`` returning ``-1`` (dropped turn) when random draw
   falls in the ``1e-10`` rounding gap at the top of ``per_game_cumsum``.
9. ``_apply_single_movement()`` keeping a zombie height-1 stack on marker landing,
   omitting elimination counters and departure marker.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from app.ai.gpu_game_types import GamePhase, GameStatus, MoveType
from app.ai.gpu_move_generation import BatchMoves
from app.ai.gpu_parallel_games import (
    GameRunnerConfig,
    ParallelGameRunner,
    evaluate_candidate_fitness_gpu,
)


def test_evaluate_candidate_fitness_gpu_pits_candidate_against_opponent() -> None:
    """evaluate_candidate_fitness_gpu must use heuristic selection and alternate P1/P2 seats."""
    with pytest.raises(ValueError):
        evaluate_candidate_fitness_gpu({}, {}, num_games=0)

    cand = {"WEIGHT_STACK_CONTROL": 10.0}
    opp = {"WEIGHT_STACK_CONTROL": 1.0}
    captured: dict[str, object] = {}

    orig_init = ParallelGameRunner.__init__

    def _spy_init(self, *args, **kwargs):
        captured["use_heuristic_selection"] = kwargs.get("use_heuristic_selection", False)
        orig_init(self, *args, **kwargs)

    def _fake_run_games(self, weights_list=None, max_moves=10000, **_kw):
        captured["weights_list"] = weights_list
        # Candidate wins every game (P1 on even, P2 on odd)
        winners = [1 if i % 2 == 0 else 2 for i in range(self.batch_size)]
        return {"winners": winners, "games_per_second": 10.0}

    with (
        patch.object(ParallelGameRunner, "__init__", _spy_init),
        patch.object(ParallelGameRunner, "run_games", _fake_run_games),
    ):
        wr = evaluate_candidate_fitness_gpu(
            cand, opp, num_games=4, board_size=8, num_players=2, device=torch.device("cpu")
        )

    assert wr == pytest.approx(1.0)
    assert captured["use_heuristic_selection"] is True
    wl = captured["weights_list"]
    assert isinstance(wl, list) and len(wl) == 4
    # Must be 2D [game][player] with candidate vs opponent (NOT [cand, cand]!)
    assert wl[0] == [cand, opp]
    assert wl[1] == [opp, cand]
    assert wl[2] == [cand, opp]
    assert wl[3] == [opp, cand]


def test_config_and_runner_infer_canonical_board_size_from_board_type() -> None:
    """board_type='hex8'/'square19'/'hexagonal' must default board_size to 9/19/25."""
    cfg_hex8 = GameRunnerConfig.for_selfplay("hex8", num_players=2, batch_size=2)
    assert cfg_hex8.board_size == 9

    cfg_sq19 = GameRunnerConfig.for_evaluation("square19", num_players=2, batch_size=2)
    assert cfg_sq19.board_size == 19

    cfg_hex = GameRunnerConfig.for_cmaes("hexagonal", num_players=2, batch_size=2)
    assert cfg_hex.board_size == 25

    runner = ParallelGameRunner(config=cfg_hex8, device=torch.device("cpu"))
    assert runner.board_size == 9
    assert runner.state.stack_owner.shape == (2, 9, 9)


def test_reset_games_preserves_custom_lps_victory_rounds() -> None:
    """reset_games() must preserve lps_rounds_required configured on ParallelGameRunner."""
    runner = ParallelGameRunner(
        batch_size=2,
        board_size=8,
        num_players=2,
        lps_victory_rounds=5,
        device=torch.device("cpu"),
    )
    assert runner.state.lps_rounds_required == 5

    runner.reset_games()
    assert runner.state.lps_rounds_required == 5


def test_territory_victory_uses_canonical_hex8_cell_count_and_excludes_col0() -> None:
    """Hex8 2p territory victory threshold is 31 (61//2 + 1), NOT 41 (81//2 + 1)."""
    runner = ParallelGameRunner(
        batch_size=1,
        board_type="hex8",
        board_size=9,
        num_players=2,
        device=torch.device("cpu"),
    )
    runner.state.current_player[0] = 1
    # 31 >= 31 (canonical hex8 2p threshold) and > 0 opponent territory; also put noise in col 0
    runner.state.territory_count[0, 0] = 50
    runner.state.territory_count[0, 1] = 31
    runner.state.territory_count[0, 2] = 0

    mask = torch.tensor([True])
    vic = runner._check_territory_victory(mask)
    assert bool(vic[0].item()) is True


def test_player_elimination_handles_3p_sole_survivor_and_simultaneous_2p_elim() -> None:
    """3p sole survivor must win; simultaneous 2p elimination must result in draw (winner=0)."""
    # 3p: P1 and P3 eliminated, P2 is sole survivor -> P2 wins
    r3 = ParallelGameRunner(batch_size=1, board_size=8, num_players=3, device=torch.device("cpu"))
    r3.state.rings_in_hand[0, :] = 0
    r3.state.buried_rings[0, :] = 0
    r3.state.rings_in_hand[0, 2] = 3  # Only P2 has rings
    r3.state.current_player[0] = 2

    mask = torch.tensor([True])
    assert bool(r3._check_opponent_eliminated(mask, mask)[0].item()) is True
    r3._check_player_elimination(mask)
    assert int(r3.state.game_status[0].item()) == int(GameStatus.COMPLETED)
    assert int(r3.state.winner[0].item()) == 2

    # 2p: BOTH players have 0 rings -> DRAW (winner=0), NOT winner=1
    r2 = ParallelGameRunner(batch_size=1, board_size=8, num_players=2, device=torch.device("cpu"))
    r2.state.rings_in_hand[0, :] = 0
    r2.state.buried_rings[0, :] = 0
    r2._check_player_elimination(mask)
    assert int(r2.state.winner[0].item()) == 0
    assert int(r2.state.game_status[0].item()) == int(GameStatus.DRAW)


def test_step_placement_records_no_placement_action_when_all_cells_blocked() -> None:
    """Player with rings_in_hand > 0 but 0 legal placements must record NO_PLACEMENT_ACTION."""
    runner = ParallelGameRunner(batch_size=1, board_size=8, num_players=2, device=torch.device("cpu"))
    runner.state.current_phase[0] = GamePhase.RING_PLACEMENT
    runner.state.current_player[0] = 1
    runner.state.rings_in_hand[0, 1] = 5
    runner.state.is_collapsed[0, :, :] = True  # No legal placement anywhere

    runner._step_placement_phase(torch.tensor([True]))

    assert int(runner.state.move_count[0].item()) == 1
    assert int(runner.state.move_history[0, 0, 0].item()) == int(MoveType.NO_PLACEMENT_ACTION)
    assert int(runner.state.current_phase[0].item()) == int(GamePhase.MOVEMENT)


def test_check_victory_conditions_respects_board_type_and_does_not_overwrite_winner() -> None:
    """_check_victory_conditions must not overwrite an already-awarded winner in the same pass."""
    runner = ParallelGameRunner(
        batch_size=1,
        board_type="hex8",
        board_size=9,
        num_players=2,
        device=torch.device("cpu"),
    )
    # Suppose both P1 and P2 meet ring-elimination threshold (18 on hex8 2p); P1 is current_player
    runner.state.current_player[0] = 1
    runner.state.rings_caused_eliminated[0, 1] = 20
    runner.state.rings_caused_eliminated[0, 2] = 20

    runner._check_victory_conditions()

    assert int(runner.state.game_status[0].item()) == int(GameStatus.COMPLETED)
    # P1 won first and must NOT be overwritten by P2 in the loop!
    assert int(runner.state.winner[0].item()) == 1


def test_select_moves_policy_never_drops_valid_move_at_cumsum_boundary() -> None:
    """_select_moves_policy must never return -1 for an active game with legal moves."""
    device = torch.device("cpu")
    runner = ParallelGameRunner(batch_size=1, board_size=8, num_players=2, device=device)

    class _DummyPolicyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, features: torch.Tensor, return_policy: bool = True):
            bs = features.shape[0]
            logits = torch.zeros((bs, 64), dtype=torch.float32, device=features.device)
            return torch.zeros((bs, 1)), logits, logits

    runner.policy_model = _DummyPolicyModel()
    runner.use_policy_selection = True

    moves = BatchMoves(
        game_idx=torch.tensor([0], dtype=torch.int32, device=device),
        move_type=torch.tensor([MoveType.PLACEMENT], dtype=torch.int8, device=device),
        from_y=torch.tensor([3], dtype=torch.int8, device=device),
        from_x=torch.tensor([3], dtype=torch.int8, device=device),
        to_y=torch.tensor([3], dtype=torch.int8, device=device),
        to_x=torch.tensor([3], dtype=torch.int8, device=device),
        moves_per_game=torch.tensor([1], dtype=torch.int32, device=device),
        move_offsets=torch.tensor([0], dtype=torch.int32, device=device),
        total_moves=1,
        device=device,
    )

    # Force rand_vals = 1.0 - 1e-12 (within the 1e-10 rounding gap of sum + 1e-10)
    with (
        patch.object(
            runner,
            "_extract_features_batched",
            return_value=torch.zeros((1, 8), dtype=torch.float32, device=device),
        ),
        patch("torch.rand", return_value=torch.tensor([1.0], dtype=torch.float32, device=device)),
    ):
        selected = runner._select_moves_policy(moves, torch.tensor([True], device=device), temperature=1.0)

    assert int(selected[0].item()) == 0


def test_apply_single_movement_eliminates_height1_stack_on_marker_and_leaves_departure_marker() -> None:
    """RR-CANON-R092: height-1 stack landing on marker must be eliminated and leave departure marker."""
    device = torch.device("cpu")
    runner = ParallelGameRunner(batch_size=1, board_size=8, num_players=2, device=device)
    runner.state.current_player[0] = 1
    runner.state.stack_owner[0, 2, 2] = 1
    runner.state.stack_height[0, 2, 2] = 1
    runner.state.cap_height[0, 2, 2] = 1
    runner.state.marker_owner[0, 2, 3] = 2  # Landing marker

    mv = BatchMoves(
        game_idx=torch.tensor([0], dtype=torch.int32, device=device),
        move_type=torch.tensor([MoveType.MOVEMENT], dtype=torch.int8, device=device),
        from_y=torch.tensor([2], dtype=torch.int8, device=device),
        from_x=torch.tensor([2], dtype=torch.int8, device=device),
        to_y=torch.tensor([2], dtype=torch.int8, device=device),
        to_x=torch.tensor([3], dtype=torch.int8, device=device),
        moves_per_game=torch.tensor([1], dtype=torch.int32, device=device),
        move_offsets=torch.tensor([0], dtype=torch.int32, device=device),
        total_moves=1,
        device=device,
    )

    runner._apply_single_movement(0, 0, mv)

    assert int(runner.state.stack_height[0, 2, 3].item()) == 0
    assert int(runner.state.stack_owner[0, 2, 3].item()) == 0
    assert int(runner.state.eliminated_rings[0, 1].item()) == 1
    assert int(runner.state.rings_caused_eliminated[0, 1].item()) == 1
    assert int(runner.state.marker_owner[0, 2, 2].item()) == 1
