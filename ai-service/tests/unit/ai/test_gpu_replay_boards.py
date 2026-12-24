"""Replaying a simulated game through the rules engine must give the simulator's board.

Comparing winners is not enough: a replay can collapse another line or region than the
simulator did and still end with the same winner. Several lines, or several regions, can
share the cell that names them, so a record also says which one it means.
"""

import itertools

import pytest
import torch

import scripts.import_gpu_selfplay_to_db as importer
from app.ai.gpu_canonical_export import convert_gpu_history_to_canonical
from app.ai.gpu_game_types import GamePhase, MoveType
from app.ai.gpu_move_generation import refresh_stack_metadata
from app.ai.gpu_parallel_games import ParallelGameRunner
from app.game_engine import GameEngine
from app.models import (
    BoardType,
    GameState,
    Move,
    MoveType as RulesMoveType,
)
from app.training.initial_state import create_initial_state

GAME = torch.tensor([True])
WHEN = "2026-01-01T00:00:00"


def _runner(phase: GamePhase, stacks: dict, markers: dict, collapsed: dict | None = None) -> ParallelGameRunner:
    """One square8 game with player 1 to act. Keys are (row, column); rings go from bottom to top."""
    runner = ParallelGameRunner(batch_size=1, board_size=8, num_players=2, device=torch.device("cpu"))
    runner.reset_games()
    state = runner.state
    state.current_player[0] = 1
    state.current_phase[0] = phase
    for (y, x), rings in stacks.items():
        state.stack_height[0, y, x] = len(rings)
        state.ring_stack[0, y, x, : len(rings)] = torch.tensor(rings, dtype=state.ring_stack.dtype)
    for (y, x), owner in markers.items():
        state.marker_owner[0, y, x] = owner
    for (y, x), owner in (collapsed or {}).items():
        state.is_collapsed[0, y, x] = True
        state.territory_owner[0, y, x] = owner
    refresh_stack_metadata(state, torch.tensor([0]))
    state.turn_had_real_action[0] = True
    return runner


def _replay(records: list[dict], start, board: str = "square8") -> tuple[list[Move], GameState]:
    """Send a game's records through the importer."""
    moves = [importer.parse_move(record, n, WHEN, BoardType(board)) for n, record in enumerate(records, start=1)]
    return importer.expand_gpu_jsonl_moves_to_canonical([move for move in moves if move], start)


def _cells(state) -> dict[str, dict]:
    board = state.board
    return {
        "stacks": {key: tuple(stack.rings) for key, stack in board.stacks.items()},
        "markers": {key: marker.player for key, marker in board.markers.items()},
        "collapsed": dict(board.collapsed_spaces),
    }


def _assert_same_board(state, final, game: int = 0) -> None:
    assert _cells(final) == _cells(state.to_game_state(game)), f"game {game}"
    eliminated = state.rings_caused_eliminated[game, 1 : state.num_players + 1].tolist()
    assert [player.eliminated_rings for player in final.players] == eliminated, f"game {game}"


def _finish_turn(runner, recovered: bool = False) -> list[dict]:
    """Play the rest of player 1's turn, check that it replays, and return its records."""
    state = runner.state
    start = state.to_game_state(0)
    turn = (MoveType.NO_PLACEMENT_ACTION, MoveType.RECOVERY_SLIDE) if recovered else ()
    for index, kind in enumerate(turn):
        state.move_history[0, index, 0] = kind
        state.move_history[0, index, 1] = 1
    state.move_count[0] = len(turn)
    if recovered:
        slide = Move(id="slide", type=RulesMoveType.RECOVERY_SLIDE, player=1, timestamp=start.last_move_at)
        start = start.model_copy(update={"move_history": [slide]})

    steps = {
        GamePhase.LINE_PROCESSING: runner._step_line_phase,
        GamePhase.TERRITORY_PROCESSING: runner._step_territory_phase,
    }
    for _ in range(8):
        step = steps.get(int(state.current_phase[0]))
        if step:
            step(GAME)

    records = convert_gpu_history_to_canonical(state, 0, "square8")[len(turn) :]
    _assert_same_board(state, _replay(records, start)[1])
    return records


LINES_FROM_ONE_CELL = {
    "east": [(4, 2), (4, 3), (4, 4), (4, 5)],
    "south-east": [(4, 2), (5, 3), (6, 4), (7, 5)],
    "south": [(4, 2), (5, 2), (6, 2), (7, 2)],
    "north-east": [(4, 2), (3, 3), (2, 4), (1, 5)],
}


@pytest.mark.parametrize(("one", "other"), itertools.combinations(LINES_FROM_ONE_CELL, 2))
def test_the_recorded_line_is_replayed_when_two_start_at_one_cell(one, other):
    """Either line leaves the other too short, so taking the wrong one changes the board."""
    cells = {*LINES_FROM_ONE_CELL[one], *LINES_FROM_ONE_CELL[other]}
    runner = _runner(
        GamePhase.LINE_PROCESSING,
        stacks={(0, 0): [1], (0, 1): [1], (0, 7): [2]},
        markers=dict.fromkeys(cells, 1),
    )

    record = _finish_turn(runner)[0]

    raw = runner.state.extract_move_history(0)[0]
    assert "captureTarget" not in record
    assert "capture_target" not in raw
    parsed = [importer.parse_move(move, 1, WHEN, BoardType.SQUARE8) for move in (record, raw)]
    assert parsed[0].line_end is not None
    assert parsed[0].line_end == parsed[1].line_end
    assert "line_end" not in parsed[0].model_dump(), "stored moves keep their usual fields"


def test_the_recorded_region_is_replayed_when_two_start_at_one_cell():
    """The simulator claims the region inside player 1's markers and names it by x=1, y=0.

    That is also the only cell of a smaller region, inside player 2's markers. The engine
    offers both and gives the name to the smaller one.
    """
    runner = _runner(
        GamePhase.TERRITORY_PROCESSING,
        stacks={(5, 5): [1], (6, 6): [1], (5, 2): [2]},
        markers={(0, 2): 2, (1, 1): 2, (0, 3): 1, (1, 2): 1, (2, 1): 1, (2, 0): 1},
        collapsed={(0, 0): 2},
    )

    records = _finish_turn(runner)

    assert (records[0]["to"], records[0]["regionBorder"]) == ({"x": 1, "y": 0}, 1)
    assert runner.state.extract_move_history(0)[0]["region_border"] == 1
    assert int(runner.state.territory_count[0, 1]) == 8


@pytest.mark.parametrize("marker", [None, 1, 2])
def test_a_region_behind_collapsed_spaces_is_claimed(marker):
    """Collapsed spaces and edges close off a region without any markers (RR-CANON-R141)."""
    runner = _runner(
        GamePhase.TERRITORY_PROCESSING,
        stacks={(5, 5): [1], (6, 6): [2]},
        markers={(0, 0): marker} if marker else {},
        collapsed={(0, 1): 2, (1, 0): 2},
    )

    records = _finish_turn(runner)

    assert [record["type"] for record in records] == ["choose_territory_option", "eliminate_rings_from_stack"]
    assert records[0]["regionBorder"] == 0
    assert int(runner.state.territory_count[0, 1]) == 1


@pytest.mark.parametrize(
    ("recovered", "rings", "claimed", "left"),
    [
        pytest.param(True, [1, 2, 1, 2], True, [2, 1, 2], id="lowest-buried-ring"),
        pytest.param(True, [1, 1], True, [1], id="ring-below-their-own"),
        pytest.param(True, [1], False, [1], id="no-buried-ring-after-recovery"),
        pytest.param(False, [2, 1, 1], True, [2], id="cap-without-recovery"),
        pytest.param(False, [1, 2], False, [1, 2], id="buried-ring-without-recovery"),
    ],
)
def test_a_region_costs_a_buried_ring_after_a_recovery(recovered, rings, claimed, left):
    """RR-CANON-R114 and R145: then any stack holding the ring pays, whoever controls it."""
    runner = _runner(
        GamePhase.TERRITORY_PROCESSING,
        stacks={(5, 5): rings, (6, 6): [2]},
        markers={(0, 1): 2, (1, 0): 2},
    )

    records = _finish_turn(runner, recovered=recovered)

    state = runner.state
    assert records[0]["type"] == ("choose_territory_option" if claimed else "no_territory_action")
    height = int(state.stack_height[0, 5, 5])
    assert state.ring_stack[0, 5, 5, :height].tolist() == left
    assert int(state.stack_owner[0, 5, 5]) == left[-1]
    assert int(state.eliminated_rings[0, 1]) == len(rings) - len(left)


@pytest.mark.parametrize(
    ("board", "size", "num_players", "seed"),
    [("square8", 8, 3, 1), ("square8", 8, 4, 1), ("hex8", 9, 2, 3), ("hex8", 9, 4, 2)],
)
def test_whole_games_end_on_the_same_board(board, size, num_players, seed):
    """Each batch has a game that did not replay before records said which claim they mean."""
    torch.manual_seed(seed)
    games = 50
    runner = ParallelGameRunner(
        batch_size=games,
        board_size=size,
        num_players=num_players,
        device=torch.device("cpu"),
        swap_enabled=False,
        board_type=board,
    )
    runner.run_games(emit_events=False)

    for game in range(games):
        records = convert_gpu_history_to_canonical(runner.state, game, board)
        start = create_initial_state(board_type=BoardType(board), num_players=num_players)
        moves, final = _replay(records, start, board)
        assert final.winner == int(runner.state.winner[game]), f"game {game}"

        # The simulator stops at the record that wins, but the rules engine finishes the turn
        # first (RR-CANON-R170, R171), so compare its board right after that record.
        last = records[-1]["type"]
        if not last.startswith("no_"):
            same_kind = [index for index, move in enumerate(moves) if move.type.value == last]
            recorded = sum(record["type"] == last for record in records)
            final = start
            for move in moves[: same_kind[recorded - 1] + 1]:
                final = GameEngine.apply_move(final, move)
        _assert_same_board(runner.state, final, game)
