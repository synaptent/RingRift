"""Points games on square8 with two players are judged without the networks, which never saw points."""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ai.points_judgement import hand_judgement_is_better
from app.models import AIConfig, AIType, BoardType, GameState
from app.training.initial_state import create_initial_state

POINTS = {"swapRuleEnabled": False, "scoring": "multiplier", "pointsTarget": 48, "ringsPerPlayer": 24,
          "territoryClaim": "keep-a-stack"}
CLASSIC = {"swapRuleEnabled": False}


def _start(board=BoardType.SQUARE8, players=2, rules=POINTS) -> GameState:
    state = create_initial_state(board, players)
    return GameState.model_validate({**state.model_dump(by_alias=True), "rulesOptions": rules})


@pytest.fixture
def ask(monkeypatch):
    """The settings a level would play with; a random player answers in its place."""
    made = []

    def create(ai_type, player, config, board_type):
        made.append((ai_type, config))
        return main._create_ai_instance(AIType.RANDOM, player, AIConfig(difficulty=1, rngSeed=1), board_type=board_type)

    monkeypatch.setattr(main, "_create_ai_for_request", create)
    monkeypatch.setattr(main, "ai_instances", {})
    client = TestClient(main.app)

    def ask(state, level, **extra):
        made.clear()
        reply = client.post("/ai/move", json={"game_state": state.model_dump(mode="json", by_alias=True),
                                              "player_number": state.current_player, "difficulty": level, "seed": 5, **extra})
        return reply, *(made[0] if made else (None, None))

    return ask


@pytest.mark.parametrize("level", range(4, 11))
def test_points_games_on_square8_use_the_hand_judgement(ask, level):
    reply, ai_type, config = ask(_start(), level)
    assert reply.status_code == 200, reply.text
    assert ai_type in (AIType.MINIMAX, AIType.DESCENT)
    assert config.use_neural_net is False
    assert config.nn_model_id is None
    assert config.heuristic_profile_id == "heuristic_v1_sq8_2p"
    assert reply.json()["use_neural_net"] is False
    assert reply.json()["fallback_reason"] is None


def test_a_requested_mcts_uses_it_too(ask):
    _, ai_type, config = ask(_start(), 7, ai_type="mcts")
    assert (ai_type, config.use_neural_net) == (AIType.MCTS, False)


@pytest.mark.parametrize("state", [
    _start(rules=CLASSIC),
    _start(BoardType.HEX8),
    _start(players=3),
], ids=["classic", "hex8", "three players"])
def test_everything_else_is_unchanged(state):
    for ai_type in AIType:
        assert not hand_judgement_is_better(state, ai_type)


def test_classic_levels_still_ask_for_their_network(ask):
    _, ai_type, config = ask(_start(rules=CLASSIC), 7)
    if config is not None:  # without the file the service refuses before it makes a player
        assert (ai_type, config.use_neural_net) == (AIType.DESCENT, True)


def test_gumbel_search_keeps_the_network_it_needs():
    assert not hand_judgement_is_better(_start(), AIType.GUMBEL_MCTS)
