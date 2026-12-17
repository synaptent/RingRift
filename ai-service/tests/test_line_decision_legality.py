"""R121-123. Compare each line and price with choices from the live board."""

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, MarkerInfo, MoveType, Position, RingStack
from app.training.initial_state import create_initial_state


@pytest.fixture(params=[BoardType.SQUARE8, BoardType.HEX8, BoardType.SQUARE19, BoardType.HEXAGONAL])
def line(request):
    state = create_initial_state(request.param)
    state.current_phase = GamePhase.LINE_PROCESSING

    def pos(x, y=0):
        if state.board.type.value.startswith("hex"):
            return Position(x=x - 2, y=y, z=2-x-y)
        return Position(x=x, y=y)

    for at, p in ((pos(1, 2), 1), (pos(3, 1), 2)):
        state.board.stacks[at.to_key()] = RingStack(
            position=at, rings=[p, p], stackHeight=2, capHeight=2, controllingPlayer=p,
        )
    for i in range(5):
        at = pos(i)
        state.board.markers[at.to_key()] = MarkerInfo(position=at, player=1, type="regular")
    moves = GameEngine.get_valid_moves(state, 1)
    full = next(m for m in moves if len(m.collapsed_markers or ()) == 5)
    part = next(m for m in moves if len(m.collapsed_markers or ()) == 4)
    return state, full, part, pos


def test_valid_options(line):
    state, full, part, _ = line
    partial = GameEngine.apply_move(state, part)
    assert len(partial.board.collapsed_spaces) == 4
    assert not partial.pending_line_reward_elimination
    pending = GameEngine.apply_move(state, full)
    assert len(pending.board.collapsed_spaces) == 5
    assert pending.pending_line_reward_elimination
    pay, = GameEngine.get_valid_moves(pending, 1)
    after = GameEngine.apply_move(pending, pay)
    assert after.players[0].eliminated_rings == 1
    assert not after.pending_line_reward_elimination


def test_no_forged_line_or_segment(line):
    state, full, part, pos = line
    declared, = full.formed_lines
    cells = declared.positions
    for update in (
        {"type": MoveType.NO_LINE_ACTION},
        {"formed_lines": ()},
        {"formed_lines": (declared, declared)},
        {"formed_lines": (declared.model_copy(update={"player": 2}),)},
        {"formed_lines": (declared.model_copy(update={"length": 6}),)},
        {"formed_lines": (declared.model_copy(update={"positions": [pos(3, 1), *cells[1:]]}),)},
        {"collapsed_markers": (*cells[:2], *cells[3:])},
        {"collapsed_markers": (cells[0], *cells[:3])},
        {"collapsed_markers": (pos(3, 1),)},
        {"collapsed_markers": ()},
        {"type": MoveType.PROCESS_LINE, "collapsed_markers": part.collapsed_markers},
        {"type": MoveType.ELIMINATE_RINGS_FROM_STACK, "to": pos(1, 2), "elimination_context": "line"},
    ):
        with pytest.raises(ValueError):
            GameEngine.apply_move(state, full.model_copy(update=update))
    assert not state.board.collapsed_spaces


def test_no_unpaid_or_incorrect_line_price(line):
    state, full, _, pos = line
    pending = GameEngine.apply_move(state, full)
    pay, = GameEngine.get_valid_moves(pending, 1)
    for update in (
        {"elimination_context": None},
        {"elimination_context": "territory"},
        {"elimination_context": "recovery"},
        {"eliminated_rings": ({"player": 1, "count": 2},)},
        {"eliminated_rings": ({"player": 2, "count": 1},)},
        {"to": pos(3, 1)},
        {"type": MoveType.NO_LINE_ACTION},
        {"type": MoveType.CHOOSE_LINE_OPTION, "formed_lines": full.formed_lines,
         "collapsed_markers": full.collapsed_markers},
    ):
        with pytest.raises(ValueError):
            GameEngine.apply_move(pending, pay.model_copy(update=update))
    assert pending.players[0].eliminated_rings == 0


def test_search_can_make_and_undo_a_one_ring_payment(line):
    from app.ai.tt_key import tt_key
    from app.rules.mutable_state import MutableGameState

    state, full, _, _ = line
    pending = GameEngine.apply_move(state, full)
    pay, = GameEngine.get_valid_moves(pending, 1)
    search = MutableGameState.from_immutable(pending)
    key = tt_key(search, search.zobrist_hash)
    undo = search.make_move(pay)
    paid = search.to_immutable()
    assert not paid.pending_line_reward_elimination
    assert paid.board.stacks[pay.to.to_key()].rings == [1]
    assert paid.players[0].eliminated_rings == 1
    search.unmake_move(undo)
    assert search.to_immutable().pending_line_reward_elimination
    assert tt_key(search, search.zobrist_hash) == key
