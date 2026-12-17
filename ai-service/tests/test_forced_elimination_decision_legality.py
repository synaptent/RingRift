"""R205-206. A forced move must target a blocked player's own whole cap."""
import json
from pathlib import Path

import pytest

from app.game_engine import GameEngine
from app.models import Position
from app.rules.serialization import TestVector as Vector


@pytest.fixture
def trapped():
    path = Path(__file__).resolve().parents[2] / "tests/fixtures/contract-vectors/v2/forced_elimination.vectors.json"
    data = json.loads(path.read_text())
    vector = Vector(next(v for v in data["vectors"] if v["id"] == "forced_elimination.anm_guard.hexagonal"))
    state = vector.input_state
    move, = GameEngine.get_valid_moves(state, 1)
    return state, move


def test_entire_cap(trapped):
    state, move = trapped
    result = GameEngine.apply_move(state, move)
    assert result.players[0].eliminated_rings == 2
    assert result.current_player == 2
    assert "0,0,0" not in result.board.stacks
    assert result.board.stacks["0,3,-3"].stack_height == 2


@pytest.mark.parametrize("kind", ["opponent", "empty", "unblocked", "wrong_price", "line", "recovery"])
def test_reject_before_advance(trapped, kind):
    state, move = trapped
    if kind == "unblocked":
        state.board.collapsed_spaces.clear()
        assert not GameEngine.get_valid_moves(state, 1)
    elif kind in ("opponent", "empty"):
        y = 3 if kind == "opponent" else 2
        move = move.model_copy(update={"to": Position(x=0, y=y, z=-y)})
    elif kind == "wrong_price":
        move = move.model_copy(update={"eliminated_rings": ({"player": 1, "count": 1},)})
    else:
        move = move.model_copy(update={"elimination_context": kind})
    before = state.model_dump()
    for trace in (False, True):
        with pytest.raises(ValueError, match=r"(?i)forced elimination"):
            GameEngine.apply_move(state, move, trace_mode=trace)
    assert state.model_dump() == before
