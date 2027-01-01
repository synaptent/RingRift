"""Recovery must use the same stored cells when enumerating, applying and undoing a slide."""

import pytest

from app.core.zobrist import ZobristHash
from app.game_engine import GameEngine
from app.models import BoardType, Position
from app.rules.mutable_state import MutableGameState
from app.rules.recovery import apply_recovery_slide, get_expanded_recovery_moves, validate_recovery_slide
from app.rules.serialization import deserialize_move, serialize_move
from tests.rules.test_recovery import add_marker, add_stack, create_test_state


def board_for(board_type):
    state = create_test_state(board_type)
    state.board.size = {BoardType.SQUARE8: 8, BoardType.HEX8: 9, BoardType.HEXAGONAL: 25}[board_type]
    return state


def snapshot(state):
    return (
        {k: (s.rings, s.controlling_player, s.cap_height, s.stack_height) for k, s in state.board.stacks.items()},
        {k: m.player for k, m in state.board.markers.items()},
        state.board.collapsed_spaces,
        state.board.eliminated_rings,
        state.total_rings_eliminated,
        [(p.eliminated_rings, p.territory_spaces) for p in state.players],
    )


def check_search_and_undo(state, move, expected):
    search = MutableGameState.from_immutable(state)
    undo = search.make_move(move)
    result = search.to_immutable()
    assert snapshot(result) == snapshot(expected)
    assert result.zobrist_hash == ZobristHash().compute_initial_hash(result)
    search.unmake_move(undo)
    restored = search.to_immutable()
    assert snapshot(restored) == snapshot(state)
    # Stack order chooses the default payment when replaying older records again.
    assert list(restored.board.stacks) == list(state.board.stacks)
    assert restored.zobrist_hash == ZobristHash().compute_initial_hash(state)


@pytest.mark.parametrize("board_type", [BoardType.HEX8, BoardType.HEXAGONAL])
@pytest.mark.parametrize("stored_cube", [False, True])
@pytest.mark.parametrize("same_stack", [False, True])
@pytest.mark.parametrize("trace", [True, False])
def test_hex_strike_on_the_other_key_form(board_type, stored_cube, same_stack, trace, monkeypatch):
    monkeypatch.setenv("RINGRIFT_RECOVERY_STACK_STRIKE_V1", "1")
    state = board_for(board_type)
    target = Position(x=1, y=0, z=-1 if stored_cube else None)
    add_marker(state, Position(x=0, y=0, z=0), 1)
    add_stack(state, target, [1, 2, 1, 2] if same_stack else [2])
    if not same_stack:
        add_stack(state, Position(x=-3, y=2), [1, 2])
    state.zobrist_hash = ZobristHash().compute_initial_hash(state)
    original = state.model_copy(deep=True)

    [strike] = [m for m in get_expanded_recovery_moves(state, 1) if m.recovery_mode == "stack_strike"]
    assert strike.to == Position(x=1, y=0, z=-1)
    # Old records can also name an axial destination on a cube-keyed board.
    if stored_cube:
        strike = strike.model_copy(update={"to": Position(x=1, y=0)})
    move = deserialize_move(serialize_move(strike))
    assert validate_recovery_slide(state, move).valid
    played = GameEngine.apply_move(state, move, trace_mode=trace)
    assert not played.board.markers
    assert played.total_rings_eliminated == played.players[0].eliminated_rings == 2
    assert played.board.eliminated_rings == {"1": 2}
    assert {k: s.rings for k, s in played.board.stacks.items()} == (
        {target.to_key(): [2, 1]} if same_stack else {"-3,2": [2]}
    )
    assert played.zobrist_hash == ZobristHash().compute_initial_hash(played)
    assert snapshot(state) == snapshot(original)
    check_search_and_undo(state, move, played)


@pytest.mark.parametrize("omit_payment", [True, False])
def test_strike_selects_payment_before_exposing_a_buried_ring(omit_payment, monkeypatch):
    monkeypatch.setenv("RINGRIFT_RECOVERY_STACK_STRIKE_V1", "1")
    state = board_for(BoardType.SQUARE8)
    add_marker(state, Position(x=1, y=1), 1)
    add_stack(state, Position(x=2, y=1), [1, 2])
    add_stack(state, Position(x=6, y=6), [1, 2])
    move = next(
        m
        for m in get_expanded_recovery_moves(state, 1)
        if m.recovery_mode == "stack_strike" and m.extraction_stacks[0] == "2,1"
    )
    if omit_payment:
        # Older records default to the first eligible stack on the pre-slide board.
        move = move.model_copy(update={"extraction_stacks": None})
    played = GameEngine.apply_move(state, move, trace_mode=True)
    assert set(played.board.stacks) == {"6,6"}
    assert played.board.stacks["6,6"].rings == [1, 2]
    assert played.total_rings_eliminated == 2
    check_search_and_undo(state, move, played)


@pytest.mark.parametrize("mode", ["line", "free", "fallback"])
@pytest.mark.parametrize("board_type", [BoardType.SQUARE8, BoardType.HEX8])
def test_search_matches_recovery_markers_and_board_counters(mode, board_type):
    state = board_for(board_type)
    add_stack(state, Position(x=3, y=1), [1, 2])
    row = 3 if board_type == BoardType.SQUARE8 else 0
    start = 3 if board_type == BoardType.SQUARE8 else 0
    add_marker(state, Position(x=start, y=row + 1), 1)
    if mode != "fallback":
        for dx in (-2, -1, 1, 2):
            add_marker(state, Position(x=start + dx, y=row), 1)
    move = next(
        m
        for m in get_expanded_recovery_moves(state, 1)
        if m.to
        and m.to.x == start
        and m.to.y == row
        and m.recovery_mode == ("fallback" if mode == "fallback" else "line")
        and (m.recovery_option == 2) == (mode == "free")
    )
    if board_type == BoardType.HEX8:
        move = move.model_copy(update={"from_pos": Position(x=0, y=1, z=-1)})
    played = state.model_copy(deep=True)
    assert apply_recovery_slide(played, move).success
    assert played.total_rings_eliminated == (0 if mode == "free" else 1)
    assert len(played.board.collapsed_spaces) == {"line": 5, "free": 4, "fallback": 0}[mode]
    check_search_and_undo(state, move, played)


@pytest.mark.parametrize("missing", ["marker", "target", "payment"])
def test_stale_search_strike_does_not_partially_apply(missing, monkeypatch):
    monkeypatch.setenv("RINGRIFT_RECOVERY_STACK_STRIKE_V1", "1")
    state = board_for(BoardType.SQUARE8)
    add_marker(state, Position(x=1, y=1), 1)
    add_stack(state, Position(x=2, y=1), [2])
    add_stack(state, Position(x=6, y=6), [1, 2])
    move = next(m for m in get_expanded_recovery_moves(state, 1) if m.recovery_mode == "stack_strike")
    if missing == "marker":
        state.board.markers.clear()
    else:
        del state.board.stacks["2,1" if missing == "target" else "6,6"]

    search = MutableGameState.from_immutable(state)
    before = search.to_immutable()
    with pytest.raises(ValueError):
        search.make_move(move)
    after = search.to_immutable()
    assert snapshot(after) == snapshot(before)
    assert after.zobrist_hash == before.zobrist_hash
    assert (after.current_player, after.current_phase) == (before.current_player, before.current_phase)


@pytest.mark.parametrize("board_type", [BoardType.HEX8, BoardType.HEXAGONAL])
def test_free_segment_can_name_a_cube_cell_by_its_axial_key(board_type):
    state = board_for(board_type)
    add_stack(state, Position(x=3, y=1, z=-4), [1, 2])
    add_marker(state, Position(x=0, y=1, z=-1), 1)
    for x in (-2, -1, 1, 2):
        add_marker(state, Position(x=x, y=0, z=-x), 1)
    move = next(
        m for m in get_expanded_recovery_moves(state, 1) if m.recovery_option == 2 and m.to == Position(x=0, y=0, z=0)
    )
    segment = tuple(Position(x=0, y=0) if p == move.to else p for p in move.collapse_positions)
    mixed = move.model_copy(update={"collapse_positions": segment})
    played = state.model_copy(deep=True)
    assert apply_recovery_slide(played, mixed).success
    assert set(played.board.collapsed_spaces) == {p.to_key() for p in segment}
    assert len(played.board.markers) == 1
    assert not played.total_rings_eliminated
    check_search_and_undo(state, mixed, played)

    # A contradictory cube or two spellings of the same cell cannot pay for four cells.
    wrong_cube = tuple(Position(x=0, y=0, z=1) if p.z is None else p for p in segment)
    other = next(p for p in segment if p.z is not None)
    duplicate = tuple(move.to if p == other else p for p in segment)
    for cells in (wrong_cube, duplicate):
        invalid = move.model_copy(update={"collapse_positions": cells})
        assert not validate_recovery_slide(state, invalid).valid
        with pytest.raises(ValueError):
            MutableGameState.from_immutable(state).make_move(invalid)
