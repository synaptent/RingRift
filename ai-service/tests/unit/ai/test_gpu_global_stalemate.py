"""GPU simulator: global stalemate (RR-CANON-R173) and move caps.

The GPU runner must end a bare-board game where nobody can place with exactly
one winner picked by the R173 ladder (no draws, no seat order), and must never cut a legal
game short with a move cap below the proven maximum game length.
"""

import pytest
import torch

from app.ai.gpu_batch_state import GPU_TURN_ACTIONS, BatchGameState
from app.ai.gpu_canonical_export import gpu_move_type_to_canonical
from app.ai.gpu_game_types import MoveType
from app.ai.gpu_parallel_games import GameStatus, ParallelGameRunner
from app.models import BoardType
from app.rules.core import get_max_game_moves
from app.utils.victory_type import STALEMATE_TURN_ACTIONS

DEVICE = torch.device("cpu")


def _bare_state(num_players: int = 3) -> BatchGameState:
    state = BatchGameState.create_batch(
        batch_size=1, board_size=8, num_players=num_players, device=DEVICE
    )
    state.rings_in_hand[:] = 0
    return state


def _record(state: BatchGameState, players: list[int]) -> None:
    for i, p in enumerate(players):
        state.move_history[0, i, 0] = 0
        state.move_history[0, i, 1] = p
    state.move_count[0] = len(players)


def _ladder(state: BatchGameState) -> tuple[int, str | None]:
    winner, rung = state.resolve_global_stalemate(torch.ones(1, dtype=torch.bool))
    index = int(rung[0])
    return int(winner[0]), BatchGameState.STALEMATE_RUNGS[index] if index >= 0 else None


def test_territory_leader_wins_outright() -> None:
    state = _bare_state()
    state.territory_count[0, 1:4] = torch.tensor([4, 6, 5], dtype=torch.int32)
    assert _ladder(state) == (2, "territory")


def test_player_behind_on_territory_cannot_win_on_eliminations() -> None:
    state = _bare_state()
    state.territory_count[0, 1:4] = torch.tensor([6, 6, 2], dtype=torch.int32)
    state.rings_caused_eliminated[0, 1:4] = torch.tensor([3, 5, 20], dtype=torch.int32)
    assert _ladder(state) == (2, "eliminations")


def test_rings_in_hand_count_as_eliminated() -> None:
    state = _bare_state(2)
    state.rings_caused_eliminated[0, 1:3] = torch.tensor([5, 4], dtype=torch.int32)
    state.rings_in_hand[0, 2] = 2
    assert _ladder(state) == (2, "eliminations")


def test_markers_only_among_tied_players() -> None:
    state = _bare_state()
    state.territory_count[0, 1:4] = torch.tensor([3, 3, 1], dtype=torch.int32)
    state.marker_owner[0, 0, :5] = 3  # player 3 has most markers but is out
    state.marker_owner[0, 1, 0] = 1
    state.marker_owner[0, 1, 1] = 2
    state.marker_owner[0, 1, 2] = 2
    assert _ladder(state) == (2, "markers")


def test_last_actor_among_tied_players() -> None:
    state = _bare_state()
    state.territory_count[0, 1:4] = torch.tensor([2, 2, 1], dtype=torch.int32)
    # Player 3 moved last but is behind on territory; of 1 and 2, 1 moved last.
    _record(state, [1, 2, 3, 1, 2, 1, 3])
    assert _ladder(state) == (1, "last_actor")


def test_two_player_full_tie_goes_to_last_mover() -> None:
    state = _bare_state(2)
    _record(state, [1, 2, 1, 2])
    assert _ladder(state) == (2, "last_actor")


def test_bookkeeping_records_do_not_count_as_acting() -> None:
    state = _bare_state(2)
    _record(state, [1, 2, 1, 1, 1])
    bookkeeping = (MoveType.NO_MOVEMENT_ACTION, MoveType.SKIP_PLACEMENT, MoveType.SKIP)
    for i, move_type in enumerate(bookkeeping, start=2):
        state.move_history[0, i, 0] = move_type
    assert _ladder(state) == (2, "last_actor")


def test_recovery_slide_counts_as_acting() -> None:
    state = _bare_state(2)
    _record(state, [2, 1, 2, 1])
    state.move_history[0, 2, 0] = MoveType.RECOVERY_SLIDE
    state.move_history[0, 3, 0] = MoveType.NO_PLACEMENT_ACTION
    assert _ladder(state) == (2, "last_actor")


def test_turn_action_types_match_the_rules_engine() -> None:
    canonical = {gpu_move_type_to_canonical(t) for t in GPU_TURN_ACTIONS}
    # The simulator has no separate record for the legacy territory alias.
    assert canonical == STALEMATE_TURN_ACTIONS - {"process_territory_region"}


def test_tie_without_a_recorded_actor_is_left_unresolved() -> None:
    """Neither a seat nor turn order may break the tie."""
    state = _bare_state()
    assert _ladder(state) == (0, None)
    _record(state, [1, 2, 3])
    state.territory_count[0, 1:4] = torch.tensor([2, 2, 1], dtype=torch.int32)
    state.move_history[0, :2, 0] = MoveType.NO_PLACEMENT_ACTION
    assert _ladder(state) == (0, None)


def test_overflowed_history_cannot_name_the_last_actor() -> None:
    state = _bare_state(2)
    _record(state, [1, 2])
    state.move_count[0] = state.max_history_moves + 1
    assert _ladder(state) == (0, None)
    state.territory_count[0, 1] = 1  # settled before the history is needed
    assert _ladder(state) == (1, "territory")


def test_tiebreaker_label_uses_ladder() -> None:
    state = _bare_state(2)
    state.winner[0] = 1
    state.game_status[0] = GameStatus.COMPLETED
    state.territory_count[0, 1:3] = torch.tensor([2, 2], dtype=torch.int32)
    state.rings_caused_eliminated[0, 1:3] = torch.tensor([7, 3], dtype=torch.int32)
    assert state.derive_victory_type(0, max_moves=10**6) == ("stalemate", "eliminations")
    assert state.derive_victory_types_batch(max_moves=10**6) == (["stalemate"], ["eliminations"])


def _runner(board_size: int = 8, num_players: int = 2, batch_size: int = 2) -> ParallelGameRunner:
    return ParallelGameRunner(
        batch_size=batch_size,
        board_size=board_size,
        num_players=num_players,
        device=DEVICE,
        shadow_validation=False,
        state_validation=False,
        swap_enabled=False,
    )


def test_runner_ends_bare_board_with_no_rings_as_stalemate() -> None:
    runner = _runner()
    state = runner.state
    state.rings_in_hand[:] = 0
    state.territory_count[0, 1:3] = torch.tensor([3, 5], dtype=torch.int32)
    # Game 1 is tied throughout and has no records: no winner may be made up.
    runner._maybe_apply_global_stalemate_at_turn_start(torch.ones(2, dtype=torch.bool))
    assert state.game_status[0].item() == GameStatus.COMPLETED
    assert state.winner[0].item() == 2
    assert state.game_status[1].item() == GameStatus.MAX_MOVES
    assert state.winner[1].item() == 0


def test_mutual_elimination_goes_to_the_ladder_not_seat_one() -> None:
    """Both players out of rings at once used to be a win for player 1."""
    runner = _runner(batch_size=1)
    state = runner.state
    state.rings_in_hand[:] = 0
    state.territory_count[0, 1:3] = torch.tensor([3, 5], dtype=torch.int32)
    mask = torch.ones(1, dtype=torch.bool)
    runner._check_victory_conditions(mask)
    assert state.game_status[0].item() == GameStatus.ACTIVE
    runner._maybe_apply_global_stalemate_at_turn_start(mask)
    assert state.game_status[0].item() == GameStatus.COMPLETED
    assert state.winner[0].item() == 2


def test_runner_does_not_end_game_when_someone_can_place() -> None:
    runner = _runner()
    state = runner.state  # fresh game: bare board, rings in hand
    runner._maybe_apply_global_stalemate_at_turn_start(torch.ones(2, dtype=torch.bool))
    assert (state.winner == 0).all()
    assert (state.game_status == GameStatus.ACTIVE).all()


def test_runner_does_not_end_game_with_stacks_on_board() -> None:
    runner = _runner()
    state = runner.state
    state.rings_in_hand[:] = 0
    state.stack_owner[:, 3, 3] = 1
    state.stack_height[:, 3, 3] = 1
    runner._maybe_apply_global_stalemate_at_turn_start(torch.ones(2, dtype=torch.bool))
    assert (state.game_status == GameStatus.ACTIVE).all()


@pytest.mark.parametrize(
    "board_type,board_size,num_players",
    [(BoardType.SQUARE8, 8, 2), (BoardType.HEX8, 9, 3)],
)
def test_bound_helper_matches_rules(board_type, board_size, num_players) -> None:
    runner = _runner(board_size=board_size, num_players=num_players, batch_size=1)
    assert runner._max_game_moves_bound() == get_max_game_moves(board_type, num_players)


def _cap_seen_by_run_games(monkeypatch, **kwargs) -> int:
    """Run ``run_games`` with every game ending at once; return the cap it used."""
    runner = _runner(batch_size=2)
    seen = {}

    def finish_all(weights_list) -> None:
        runner.state.winner[:] = 1
        runner.state.game_status[:] = GameStatus.COMPLETED

    original = BatchGameState.derive_victory_types_batch

    def spy(self, max_moves):
        seen["max_moves"] = max_moves
        return original(self, max_moves)

    monkeypatch.setattr(runner, "_step_games", finish_all)
    monkeypatch.setattr(BatchGameState, "derive_victory_types_batch", spy)
    runner.run_games(emit_events=False, **kwargs)
    return seen["max_moves"]


def test_low_max_moves_is_raised_to_the_bound(monkeypatch) -> None:
    bound = get_max_game_moves(BoardType.SQUARE8, 2)
    assert _cap_seen_by_run_games(monkeypatch, max_moves=5) == bound
    assert _cap_seen_by_run_games(monkeypatch, max_moves=bound + 7) == bound + 7


def test_early_cutoff_is_kept_when_requested(monkeypatch) -> None:
    assert _cap_seen_by_run_games(monkeypatch, max_moves=5, allow_early_cutoff=True) == 5


def test_selectors_pick_a_move_when_earlier_games_have_none() -> None:
    """Regression: the first game with moves must not be blocked when game 0 has none.

    The sampler looked up the running total before each game's first move at
    index ``start - 1``; for a game starting at 0 that wrapped to the last
    element, so the game could never select a move and froze until the cap.
    """
    from app.ai.gpu_move_generation import generate_placement_moves_batch
    from app.ai.gpu_selection import (
        select_moves_heuristic,
        select_moves_heuristic_with_policy,
        select_moves_vectorized,
    )

    state = BatchGameState.create_batch(batch_size=3, board_size=8, num_players=2, device=DEVICE)
    mask = torch.tensor([False, True, True])
    moves = generate_placement_moves_batch(state, mask)
    assert int(moves.moves_per_game[0]) == 0 and int(moves.moves_per_game[1]) > 0
    for _ in range(20):
        for selected in (
            select_moves_vectorized(moves, mask, board_size=8),
            select_moves_heuristic(moves, state, mask),
            select_moves_heuristic_with_policy(moves, state, mask)[0],
        ):
            assert int(selected[0]) == -1
            assert 0 <= int(selected[1]) < int(moves.moves_per_game[1])
            assert 0 <= int(selected[2]) < int(moves.moves_per_game[2])


def test_policy_sampler_picks_a_move_when_earlier_games_have_none(monkeypatch) -> None:
    """The same wrap, in the policy-network sampler."""
    from app.ai.gpu_move_generation import generate_placement_moves_batch

    class UniformPolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, features, return_policy=False):
            logits = torch.zeros(features.shape[0], 64)
            return torch.zeros(features.shape[0], 1), logits, logits

    runner = _runner(batch_size=3)
    runner.policy_model = UniformPolicy()
    mask = torch.tensor([False, True, True])
    moves = generate_placement_moves_batch(runner.state, mask)

    def no_fallback(*args, **kwargs):
        raise AssertionError("the policy sampler failed and fell back")

    monkeypatch.setattr("app.ai.gpu_parallel_games.select_moves_vectorized", no_fallback)
    monkeypatch.setattr(runner, "_select_best_moves", no_fallback)
    for _ in range(20):
        selected = runner._select_moves_policy(moves, mask)
        assert int(selected[0]) == -1
        assert 0 <= int(selected[1]) < int(moves.moves_per_game[1])
        assert 0 <= int(selected[2]) < int(moves.moves_per_game[2])


def test_runner_ends_game_when_rings_in_hand_cannot_be_placed() -> None:
    runner = _runner(batch_size=1)
    state = runner.state
    state.is_collapsed[:] = True  # bare board, rings in hand, nowhere to place
    state.territory_count[0, 1:3] = torch.tensor([30, 34], dtype=torch.int32)
    runner._maybe_apply_global_stalemate_at_turn_start(torch.ones(1, dtype=torch.bool))
    assert state.game_status[0].item() == GameStatus.COMPLETED
    assert state.winner[0].item() == 2


def test_history_holds_the_longest_legal_game(monkeypatch) -> None:
    bound = get_max_game_moves(BoardType.SQUARE8, 2)
    runner = _runner(batch_size=2)
    assert runner.state.max_history_moves >= bound

    def finish_all(weights_list) -> None:
        runner.state.winner[:] = 1
        runner.state.game_status[:] = GameStatus.COMPLETED

    monkeypatch.setattr(runner, "_step_games", finish_all)
    runner.run_games(max_moves=5, emit_events=False)
    assert runner.state.max_history_moves >= bound
    runner.run_games(max_moves=40, emit_events=False, allow_early_cutoff=True)
    assert 40 <= runner.state.max_history_moves < bound
