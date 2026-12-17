"""Replay actual service selections against every current contract position."""

from fastapi.testclient import TestClient

from app import main
from app.ai.mcts_tree import _move_key
from app.game_engine import GameEngine
from app.models import GameStatus, Move
from app.rules.default_engine import DefaultRulesEngine
from tests.contracts.test_contract_vectors import load_all_vectors


def test_level_one_returns_a_playable_action_in_every_phase():
    client = TestClient(main.app)
    rules = DefaultRulesEngine()
    phases = set()
    for vector in load_all_vectors():
        state = vector.input_state
        if state.game_status != GameStatus.ACTIVE:
            continue
        legal = rules.get_valid_moves(state, state.current_player)
        assert legal, vector.id
        res = client.post("/ai/move", json={
            "game_state": state.model_dump(mode="json", by_alias=True),
            "player_number": state.current_player,
            "difficulty": 1,
            "seed": 1215,
        })
        assert res.status_code == 200, (vector.id, res.text)
        move = Move.model_validate(res.json()["move"])
        assert _move_key(move) in {_move_key(m) for m in legal}, vector.id
        GameEngine.apply_move(state, move)
        phases.add(state.current_phase.value)
    assert phases == {
        "ring_placement", "movement", "capture", "chain_capture", "line_processing",
        "territory_processing", "forced_elimination",
    }
