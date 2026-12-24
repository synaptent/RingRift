"""RR-CANON-R112/R115: a recovery slide that completes two or more lines at once.

The player chooses which line to collapse. The TypeScript engine reads the same
fixture in tests/unit/recoveryLineChoice.shared.test.ts.
"""

import json
from pathlib import Path

import pytest

from app.models import BoardType, GameState, Move, Position
from app.rules.mutable_state import MutableGameState
from app.rules.recovery import apply_recovery_slide, get_recovery_moves, validate_recovery_slide
from app.rules.serialization import deserialize_move, serialize_move
from tests.rules.test_recovery import add_marker, add_stack, create_test_state

FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/recovery-line-choices.json"
SHARED = json.loads(FIXTURE.read_text())
CASES = SHARED["cases"]
every_case = pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])


def at(cell: list[int]) -> Position:
    return Position(x=cell[0], y=cell[1], z=cell[2] if len(cell) > 2 else None)


def keys(cells: list[list[int]]) -> set[str]:
    return {at(cell).to_key() for cell in cells}


def board_for(case: dict) -> GameState:
    state = create_test_state(BoardType(case["board"]))
    if case["board"] == "hex8":
        state.board.size = 9
    # Stored bottom first: player 1 has one buried ring under player 2.
    add_stack(state, at(case["stack"]), [1, 2])
    cells = {tuple(cell) for line in case["lines"] for cell in line} - {tuple(case["to"])}
    for cell in [case["from"], *sorted(cells)]:
        add_marker(state, at(list(cell)), 1)
    return state


def slides(state: GameState, case: dict) -> list[Move]:
    ends = at(case["from"]).to_key(), at(case["to"]).to_key()
    return [m for m in get_recovery_moves(state, 1) if (m.from_pos.to_key(), m.to.to_key()) == ends]


def played(move: Move) -> set[str]:
    return {p.to_key() for p in move.collapse_positions or ()}


@every_case
def test_every_completed_line_is_offered(case: dict) -> None:
    moves = slides(board_for(case), case)
    offered = sorted((m.recovery_option, sorted(played(m))) for m in moves)
    assert offered == sorted((c["option"], sorted(keys(c["collapse"]))) for c in case["choices"])
    assert len({m.id for m in moves}) == len(moves)


@every_case
def test_only_the_chosen_line_collapses(case: dict) -> None:
    state = board_for(case)
    slid = {key for line in case["lines"] for key in keys(line)}
    moves = slides(state, case)
    assert len(moves) == len(case["choices"])
    for move in moves:
        # Play the choice as it is recorded, not just as it was offered.
        recorded = deserialize_move(serialize_move(move))
        assert played(recorded) == played(move)
        after = state.model_copy(deep=True)
        assert apply_recovery_slide(after, recorded).success
        # The search's own board must agree with the rules engine.
        searched = MutableGameState.from_immutable(state)
        searched.make_move(move)
        for board in (after.board, searched.to_immutable().board):
            assert set(board.collapsed_spaces) == played(move)
            assert set(board.markers) == slid - played(move)
            # Only the paid choice spends the buried ring.
            assert board.stacks[at(case["stack"]).to_key()].rings == ([2] if move.recovery_option == 1 else [1, 2])


def test_a_choice_that_is_not_a_completed_line_is_refused() -> None:
    case = CASES[0]
    state = board_for(case)
    paid = next(m for m in slides(state, case) if m.recovery_option == 1)
    bent = tuple(at(cell) for cell in [*case["lines"][0][:3], case["lines"][1][0]])
    result = validate_recovery_slide(state, paid.model_copy(update={"collapse_positions": bent}))
    assert not result.valid and "do not name one" in result.reason


def test_older_records_that_did_not_name_the_line_still_replay() -> None:
    """They collapsed the first completed line in direction order: the row of
    four here, although the column is longer."""
    case = CASES[0]
    state = board_for(case)
    paid = next(m for m in slides(state, case) if m.recovery_option == 1)
    assert apply_recovery_slide(state, paid.model_copy(update={"collapse_positions": None})).success
    assert set(state.board.collapsed_spaces) == keys(case["lines"][0])


def test_a_free_part_must_include_the_marker_that_moved() -> None:
    case = {**SHARED["freePart"], "lines": [SHARED["freePart"]["line"]]}
    state = board_for(case)
    free = [m for m in slides(state, case) if m.recovery_option == 2]
    assert [played(m) for m in free] == [keys(case["offered"])]
    assert validate_recovery_slide(state, free[0]).valid
    other = tuple(at(cell) for cell in case["refused"])
    result = validate_recovery_slide(state, free[0].model_copy(update={"collapse_positions": other}))
    assert not result.valid, "a part without the landing cell was accepted"
    assert "destination" in result.reason.lower()
