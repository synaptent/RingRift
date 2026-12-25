"""MutableGameState must collapse the line a paid recovery slide completes.

When a slide completes one line, a paid move does not name it (RR-CANON-R115).
The simplified board used to move the marker and take the ring, but leave the
line standing.
"""

import pytest

from app.rules.mutable_state import MutableGameState
from app.rules.recovery import apply_recovery_slide
from tests.test_recovery_crossing_lines import board_for, keys, slides

SQUARE = {"board": "square8", "from": [2, 2], "to": [3, 3], "stack": [7, 7]}
HEX = {"board": "hex8", "from": [0, 1, -1], "to": [0, 0, 0], "stack": [0, -4, 4]}
LINES = {
    "exactly four": {**SQUARE, "lines": [[[3, 1], [3, 2], [3, 3], [3, 4]]]},
    "five": {**SQUARE, "lines": [[[3, 1], [3, 2], [3, 3], [3, 4], [3, 5]]]},
    "four on a hex board": {**HEX, "lines": [[[-2, 0, 2], [-1, 0, 1], [0, 0, 0], [1, 0, -1]]]},
}


def summary(board, players) -> tuple:
    return (
        set(board.markers),
        dict(board.collapsed_spaces),
        {key: list(stack.rings) for key, stack in board.stacks.items()},
        [(p.player_number, p.eliminated_rings, p.territory_spaces) for p in players],
    )


@pytest.mark.parametrize("case", LINES.values(), ids=LINES.keys())
def test_a_paid_slide_collapses_its_line_and_can_be_taken_back(case: dict) -> None:
    state = board_for(case)
    paid = next(m for m in slides(state, case) if m.recovery_option == 1)
    assert paid.collapse_positions is None

    searched = MutableGameState.from_immutable(state)
    hash_before = searched.zobrist_hash
    undo = searched.make_move(paid)
    after = searched.to_immutable()
    assert set(after.board.collapsed_spaces) == keys(case["lines"][0])

    played = state.model_copy(deep=True)
    assert apply_recovery_slide(played, paid).success
    assert summary(after.board, after.players) == summary(played.board, played.players)

    searched.unmake_move(undo)
    before = searched.to_immutable()
    assert summary(before.board, before.players) == summary(state.board, state.players)
    assert searched.zobrist_hash == hash_before
