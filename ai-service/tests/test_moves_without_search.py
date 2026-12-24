"""A move that needed no network is the level's own move, not a failed one.

The browser and the game server refuse any reply with a ``fallback_reason``, so
a level that wins at once, plays its random move or has one legal move must not
report its network as unavailable. A network that is missing must be reported.
"""

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ai import fast_turn_search
from app.ai.base import BaseAI
from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.ai.inference_evidence import observe_search
from app.ai.mcts_ai import MCTSAI
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state

MINIMAX, DESCENT = 4, 7  # square8 levels


@pytest.fixture
def service(monkeypatch, tmp_path):
    """Real players whose network file exists but cannot be loaded."""
    path = tmp_path / "canonical_square8_2p.pth"
    path.write_bytes(b"test-only, not a network")
    tier = main.get_ladder_tier_config
    changes = {"randomness": 0.0, "turn_guard": None, "turn_tactics": False, "think_time_ms": 200}
    monkeypatch.setattr(main, "get_ladder_tier_config", lambda *key: replace(tier(*key), **changes))
    monkeypatch.setattr(main, "serving_path", lambda *args: path)
    monkeypatch.setattr(main, "ai_instances", {})
    monkeypatch.setenv("RINGRIFT_TURN_GUARD", "1")
    state = create_initial_state(BoardType.SQUARE8, 2)
    client = TestClient(main.app)

    def play(level, status=200):
        response = client.post("/ai/move", json={
            "game_state": state.model_dump(mode="json", by_alias=True),
            "player_number": 1, "difficulty": level, "seed": 5,
        })
        if status is None:
            return response
        assert response.status_code == status, response.text
        return response.json()

    return play, changes, state


def _own_move_without_network(reply):
    assert reply["fallback_reason"] is None
    # No network took part, so none is named.
    assert reply["use_neural_net"] is False
    assert reply["model_id"] is None and reply["model_sha256"] is None


@pytest.mark.parametrize("level", [MINIMAX, DESCENT])
def test_random_move(service, level):
    play, changes, _ = service
    changes["randomness"] = 1.0
    _own_move_without_network(play(level))


def test_only_move(service, monkeypatch):
    play, _, state = service
    only = GameEngine.get_valid_moves(state, 1)[:1]
    monkeypatch.setattr(BaseAI, "get_valid_moves", lambda *_: only)
    _own_move_without_network(play(DESCENT))


def test_win_found_by_the_level_itself(service, monkeypatch):
    play, changes, state = service
    changes["turn_tactics"] = True
    win = GameEngine.get_valid_moves(state, 1)[3]
    monkeypatch.setattr("app.ai.turn_tactics.find_turn_win", lambda *_: win)
    reply = play(DESCENT)
    _own_move_without_network(reply)
    assert reply["move"]["to"] == win.to.model_dump()


@pytest.mark.parametrize("level", [MINIMAX, DESCENT])
@pytest.mark.parametrize("choice", ["win", "only safe move"])
def test_move_chosen_by_the_guard(service, monkeypatch, level, choice):
    play, changes, state = service
    changes["turn_guard"] = "full"
    moves = GameEngine.get_valid_moves(state, 1)
    verdicts = [(m, fast_turn_search.SAFE if m is moves[3] else fast_turn_search.LOSES) for m in moves]
    monkeypatch.setattr(fast_turn_search, "search", lambda *_: (choice == "win", moves[3:4]))
    monkeypatch.setattr(fast_turn_search, "judge_first_steps", lambda *_: verdicts)
    reply = play(level)
    _own_move_without_network(reply)
    assert reply["move"]["to"] == moves[3].to.model_dump()


@pytest.mark.parametrize("level", [MINIMAX, DESCENT])
def test_search_without_its_network_is_refused(service, level):
    play, _, _ = service
    reply = play(level, status=None)
    assert reply.status_code >= 500 or reply.json()["fallback_reason"]


@pytest.mark.parametrize("level", [MINIMAX, DESCENT])
def test_missing_file_is_reported_even_for_a_random_move(service, monkeypatch, level):
    play, changes, _ = service
    changes["randomness"] = 1.0
    monkeypatch.setattr(main, "serving_path", lambda *_: None)
    assert play(level)["fallback_reason"] == "requested_neural_net_unavailable"


def test_network_that_failed_to_build_is_reported_even_for_a_random_move(service, monkeypatch):
    play, changes, _ = service
    changes["randomness"] = 1.0
    create = main._create_ai_instance

    def without_network(*args, **kwargs):
        ai = create(*args, **kwargs)
        ai.neural_net = None
        return ai

    monkeypatch.setattr(main, "_create_ai_instance", without_network)
    assert play(DESCENT)["fallback_reason"] == "requested_neural_net_unavailable"


@pytest.mark.parametrize("method", [MCTSAI, GumbelMCTSAI])
def test_tree_searches_say_when_there_was_one_move(service, monkeypatch, method):
    _, _, state = service
    ai = method(1, AIConfig(difficulty=5, use_neural_net=method is GumbelMCTSAI, allow_fresh_weights=True))
    only = GameEngine.get_valid_moves(state, 1)[:1]
    monkeypatch.setattr(BaseAI, "get_valid_moves", lambda *_: only)
    with observe_search() as evidence:
        assert ai.select_move(state) == only[0]
    assert evidence.no_search == "only move"
