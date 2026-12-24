"""The GPU simulator's records must be moves the rules engine offers.

An exact-length line is only offered as process_line, every line is processed and
paid for on its own, and every territory region processed in a turn needs its own
record, including when the last one wins.
"""

import pytest
import torch

from app.ai.gpu_canonical_export import convert_gpu_history_to_canonical
from app.ai.gpu_game_types import GamePhase, GameStatus
from app.ai.gpu_parallel_games import ParallelGameRunner
from app.game_engine import GameEngine
from app.models import GamePhase as RulesPhase


def _runner() -> ParallelGameRunner:
    runner = ParallelGameRunner(batch_size=1, board_size=8, num_players=2, device=torch.device("cpu"))
    runner.reset_games()
    return runner


def _stack(state, y: int, x: int, owner: int) -> None:
    state.stack_owner[0, y, x] = owner
    state.stack_height[0, y, x] = 1
    state.cap_height[0, y, x] = 1
    state.ring_stack[0, y, x, 0] = owner


def _records(runner) -> list[tuple[str, int | None, int | None]]:
    moves = convert_gpu_history_to_canonical(runner.state, 0, "square8")
    return [(m["type"], (m.get("to") or {}).get("x"), (m.get("to") or {}).get("y")) for m in moves]


@pytest.mark.parametrize(("length", "expected"), [(4, "process_line"), (5, "choose_line_option")])
def test_line_record_uses_the_move_the_engine_offers(length, expected):
    runner = _runner()
    state = runner.state
    state.current_player[0] = 1
    state.current_phase[0] = GamePhase.LINE_PROCESSING
    for x in range(length):
        state.marker_owner[0, 2, x] = 1
    _stack(state, 6, 6, owner=1)
    _stack(state, 5, 1, owner=2)

    runner._step_line_phase(torch.tensor([True]))

    assert _records(runner) == [(expected, 0, 2), ("eliminate_rings_from_stack", 6, 6)]
    assert int(state.territory_count[0, 1]) == length


ROW_0 = [(0, x) for x in range(4)]
ROW_3 = [(3, x) for x in range(4)]
COLUMN_0 = [(y, 0) for y in range(4)]
LONG_COLUMN_0 = [(y, 0) for y in range(5)]


@pytest.mark.parametrize(
    ("markers", "own_stacks", "expected", "rings_paid", "collapsed"),
    [
        pytest.param([*ROW_0, *ROW_3], 3, ["line", "pay", "line", "pay"], 2, 8, id="two-lines-two-payments"),
        pytest.param([*ROW_0, *ROW_3], 1, ["line", "pay", "line"], 1, 8, id="second-line-free-without-stacks"),
        pytest.param([*ROW_0, *ROW_3], 0, ["line", "line"], 0, 8, id="both-free-without-stacks"),
        pytest.param([*ROW_0, *COLUMN_0], 3, ["line", "pay"], 1, 4, id="crossing-line-left-too-short"),
        pytest.param([*ROW_0, *LONG_COLUMN_0], 3, ["line", "pay", "line", "pay"], 2, 8, id="crossing-line-still-long-enough"),
    ],
)
def test_each_line_is_processed_and_paid_for_separately(markers, own_stacks, expected, rings_paid, collapsed):
    """RR-CANON-R121-R123, checked by replaying the records through the rules engine."""
    runner = _runner()
    state = runner.state
    state.current_player[0] = 1
    state.current_phase[0] = GamePhase.LINE_PROCESSING
    for y, x in markers:
        state.marker_owner[0, y, x] = 1
    for x in range(own_stacks):
        _stack(state, 7, 5 + x, owner=1)
    _stack(state, 5, 2, owner=2)
    rules_state = state.to_game_state(0)
    assert rules_state.current_phase == RulesPhase.LINE_PROCESSING

    for _ in range(len(expected) + 1):
        if int(state.current_phase[0]) != GamePhase.LINE_PROCESSING:
            break
        runner._step_line_phase(torch.tensor([True]))

    records = _records(runner)
    names = {"process_line": "line", "eliminate_rings_from_stack": "pay"}
    assert [names[r[0]] for r in records] == expected
    assert int(state.eliminated_rings[0, 1]) == rings_paid
    assert int(state.territory_count[0, 1]) == collapsed
    assert int(state.current_phase[0]) == GamePhase.TERRITORY_PROCESSING

    for kind, x, y in records:
        offered = [
            m
            for m in GameEngine.get_valid_moves(rules_state, 1)
            if m.type.value == kind and (x, y) in _cells(m)
        ]
        assert offered, f"the rules engine does not offer {kind} at {(x, y)}"
        rules_state = GameEngine.apply_move(rules_state, offered[0])
    player = rules_state.players[0]
    assert (player.eliminated_rings, player.territory_spaces) == (rings_paid, collapsed)
    left = [m.type.value for m in GameEngine.get_valid_moves(rules_state, 1)]
    assert not {"process_line", "choose_line_option", "eliminate_rings_from_stack"} & set(left)


def _cells(move) -> list[tuple[int, int]]:
    if move.formed_lines:
        first = min((p.x, p.y) for p in move.formed_lines[0].positions)
        return [first]
    return [(move.to.x, move.to.y)]


def test_winning_turn_records_every_region():
    """Two corner regions: the first is paid for, the second reaches 33 spaces and wins."""
    runner = _runner()
    state = runner.state
    state.current_player[0] = 1
    state.current_phase[0] = GamePhase.TERRITORY_PROCESSING
    for y, x in [(0, 1), (1, 0), (7, 6), (6, 7)]:
        state.marker_owner[0, y, x] = 2
    _stack(state, 4, 4, owner=1)
    _stack(state, 4, 2, owner=1)
    _stack(state, 3, 3, owner=2)
    state.territory_count[0, 1] = 28

    runner._step_territory_phase(torch.tensor([True]))

    records = _records(runner)
    assert [r[0] for r in records] == [
        "choose_territory_option",
        "eliminate_rings_from_stack",
        "choose_territory_option",
    ]
    assert {records[0][1:], records[2][1:]} == {(0, 0), (7, 7)}
    assert int(state.territory_count[0, 1]) == 34
    assert int(state.game_status[0]) == GameStatus.COMPLETED
    assert int(state.winner[0]) == 1
