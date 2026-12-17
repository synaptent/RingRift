"""R080-082. Never clamp a forged receipt or create an immobile stack."""

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, MarkerInfo, Move, MoveType, Position, RingStack
from app.training.initial_state import create_initial_state


@pytest.fixture(params=[BoardType.HEX8, BoardType.HEXAGONAL, BoardType.SQUARE8, BoardType.SQUARE19])
def opening(request):
    state = create_initial_state(request.param)
    hex_board = state.board.type.value.startswith("hex")

    def pos(x, y=0):
        return Position(x=x, y=y, z=-x-y if hex_board else None)

    move = Move(id="place", type=MoveType.PLACE_RING, player=1, to=pos(0), move_number=1)
    return state, move, pos, hex_board


@pytest.mark.parametrize("count", [None, 1, 2, 3])
def test_legal_opening(opening, count):
    state, move, *_ = opening
    result = GameEngine.apply_move(state, move.model_copy(update={"placement_count": count}))
    assert result.board.stacks[move.to.to_key()].stack_height == (count or 1)
    assert result.players[0].rings_in_hand == state.players[0].rings_in_hand - (count or 1)


@pytest.mark.parametrize("kind", [
    "zero", "negative", "large", "supply", "occupied", "collapsed", "marker",
    "off", "alias", "dead", "skip", "noop",
])
def test_illegal_placement(opening, kind):
    state, move, pos, hex_board = opening
    key = move.to.to_key()
    if kind in ("zero", "negative", "large"):
        move = move.model_copy(update={"placement_count": {"zero": 0, "negative": -1, "large": 4}[kind]})
    if kind == "supply":
        state.players[0].rings_in_hand = 1
        move = move.model_copy(update={"placement_count": 2})
    if kind == "occupied":
        state.board.stacks[key] = RingStack(
            position=move.to, rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
        )
        move = move.model_copy(update={"placement_count": 2})
    if kind == "collapsed":
        state.board.collapsed_spaces[key] = 2
    if kind == "marker":
        state.board.markers[key] = MarkerInfo(position=move.to, player=2, type="regular")
    if kind == "off":
        move = move.model_copy(update={"to": pos(20)})
    if kind == "alias":
        move = move.model_copy(update={"to": Position(x=0, y=0, z=None if hex_board else 0)})
    if kind == "dead":
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                if (x or y) and (abs(x+y) < 2 if hex_board else min(x, y) >= 0):
                    state.board.collapsed_spaces[pos(x, y).to_key()] = 2
    if kind == "skip":
        move = move.model_copy(update={"type": MoveType.SKIP_PLACEMENT})
    if kind == "noop":
        move = move.model_copy(update={"type": MoveType.NO_PLACEMENT_ACTION})
    before = state.model_dump()
    for trace in (False, True):
        with pytest.raises(ValueError, match="(?i)placement"):
            GameEngine.apply_move(state, move, trace_mode=trace)
    assert state.model_dump() == before


def test_reject_first_dead_placement_in_historical_four_player_game():
    import json
    from pathlib import Path

    from scripts.generate_py_differential_fixture import digest

    source = Path(__file__).resolve().parents[2] / "tests/fixtures/py-differential/games.json"
    game = next(
        g for g in json.loads(source.read_text())
        if (g["board"], g["players"], g["seed"]) == ("hexagonal", 4, 4000)
    )
    state = create_initial_state(BoardType.HEXAGONAL, num_players=4)
    for index, data in enumerate(game["moves"][:825]):
        move = Move.model_validate(dict(data, id=str(index + 1), timestamp="1970-01-01T00:00:00Z"))
        if index < 824:
            state = GameEngine.apply_move(state, move)
            continue
        assert digest(state) == game["states"][823][4]
        assert (move.to.to_key(), move.placement_count) == ("7,-6,-1", 2)
        assert [m.placement_count for m in GameEngine.get_valid_moves(state, 1)
                if m.to == move.to] == [1, 3]
        with pytest.raises(ValueError, match="Invalid placement"):
            GameEngine.apply_move(state, move)
