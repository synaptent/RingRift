"""The GPU simulator's records must be moves the rules engine offers.

An exact-length line is only offered as process_line, and every territory region
processed in a turn needs its own record, including when the last one wins.
"""

import pytest
import torch

from app.ai.gpu_canonical_export import convert_gpu_history_to_canonical
from app.ai.gpu_game_types import GamePhase, GameStatus
from app.ai.gpu_parallel_games import ParallelGameRunner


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
