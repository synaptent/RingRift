"""Same anonymous sandbox fixture and action fingerprint as PythonWire.mixedStacks.test.ts."""

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.game_engine import GameEngine
from app.main import MoveRequest, app
from app.models import GameState
from app.rules.serialization import deserialize_game_state

POSITION = Path(__file__).resolve().parents[2] / "tests/fixtures/hex8-mixed-110.json"
TARGET = "-4,4,0"


def actions(state):
    def key(move):
        if move.type.value != "place_ring":
            return move.type.value
        p = move.to
        return f"place_ring:{p.x},{p.y},{p.z}:{move.placement_count}"

    return sorted(key(m) for m in GameEngine.get_valid_moves(state, 4))


@pytest.fixture
def wire():
    return deserialize_game_state(json.loads(POSITION.read_text())).model_dump(mode="json", by_alias=True)


def test_exact_legal_set_at_hex8_move_110(wire):
    state = MoveRequest(game_state=wire, player_number=4, difficulty=4).game_state
    assert state.board.stacks[TARGET].rings == [4, 4, 3]
    legal = actions(state)
    assert len(legal) == 85 and legal.count("skip_placement") == 1
    assert hashlib.sha256("\n".join(legal).encode()).hexdigest() == (
        "5734803767ac5bd98550b8c6c2fc67f9f291fbc35f75bd3278833020f276e4fc"
    )
    # Negative control. Reconstruct the old payload without going through the API.
    for stack in wire["board"]["stacks"].values():
        stack["rings"].reverse()
    assert actions(GameState.model_validate(wire)) == sorted([*legal, "place_ring:-4,4,0:1"])


@pytest.mark.parametrize("url,extra", [
    ("/ai/move", {"player_number": 4, "difficulty": 4}),
    ("/ai/evaluate", {"player_number": 4}),
    ("/ai/evaluate_position", {}),
    ("/ai/choice/line_reward_option", {"player_number": 4, "options": ["option_2_min_collapse_no_elimination"]}),
    ("/rules/evaluate_move", {}),
])
@pytest.mark.parametrize("fault", ["order", "cap", "height", "empty"])
def test_reject_inconsistent_stacks_before_search(wire, url, extra, fault):
    if url == "/rules/evaluate_move":
        move = GameEngine.get_valid_moves(GameState.model_validate(wire), 4)[0]
        extra = {"move": move.model_dump(mode="json", by_alias=True)}
    stack = wire["board"]["stacks"][TARGET]
    if fault == "order":
        stack["rings"].reverse()
    elif fault == "cap":
        stack["capHeight"] += 1
    elif fault == "height":
        stack["stackHeight"] -= 1
    else:
        stack["rings"] = []
    response = TestClient(app).post(url, json={"game_state": wire, **extra})
    assert response.status_code == 422
    errors = response.json()["detail"]
    assert len(errors) == 1
    assert f"inconsistent stack at {TARGET}" in errors[0]["msg"].lower()
