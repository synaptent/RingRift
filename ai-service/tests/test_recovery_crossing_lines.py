"""A recovery slide that completes two crossing lines at once."""

from app.models import Position
from app.rules.recovery import apply_recovery_slide, get_recovery_moves
from tests.rules.test_recovery import add_marker, add_stack, create_test_state


def test_slide_completing_two_crossing_lines_uses_the_longest() -> None:
    """Same board as the TS test: a row of four and a column of five through (3,3)."""
    state = create_test_state()
    add_stack(state, Position(x=7, y=7), [1, 2])
    for x, y in ((2, 2), (1, 3), (2, 3), (4, 3), (3, 1), (3, 2), (3, 4), (3, 5)):
        add_marker(state, Position(x=x, y=y), 1)
    moves = [
        m for m in get_recovery_moves(state, 1)
        if (m.from_pos.x, m.from_pos.y, m.to.x, m.to.y) == (2, 2, 3, 3)
    ]
    assert sorted(m.recovery_option for m in moves) == [1, 2, 2]
    column = {f"3,{y}" for y in range(1, 6)}
    free = sorted(sorted(p.to_key() for p in m.collapse_positions) for m in moves if m.recovery_option == 2)
    assert free == [["3,1", "3,2", "3,3", "3,4"], ["3,2", "3,3", "3,4", "3,5"]]
    for move in moves:
        after = state.model_copy(deep=True)
        assert apply_recovery_slide(after, move).success
        chosen = {p.to_key() for p in move.collapse_positions} if move.recovery_option == 2 else column
        assert set(after.board.collapsed_spaces) == chosen
        assert {"1,3", "2,3", "4,3"} <= set(after.board.markers)
        # Only the paid choice spends the buried ring.
        assert after.board.stacks["7,7"].rings == ([2] if move.recovery_option == 1 else [1, 2])
