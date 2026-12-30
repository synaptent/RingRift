"""Points games on square8 and hex8 with two players are judged without the networks, which never saw points."""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ai.points_judgement import hand_judgement_is_better, points_level
from app.config.ladder_config import get_effective_ladder_config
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


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
@pytest.mark.parametrize("level", range(4, 11))
def test_points_games_use_minimax_and_the_points_judgement(ask, level, board):
    tier = get_effective_ladder_config(level, board, 2)
    reply, ai_type, config = ask(_start(board), level)
    assert reply.status_code == 200, reply.text
    assert ai_type == AIType.MINIMAX
    assert config.race_scoring is True
    assert not config.turn_tactics
    assert config.think_time == tier.think_time_ms
    assert config.use_neural_net is False
    assert config.nn_model_id is None
    assert config.heuristic_profile_id == tier.heuristic_profile_id
    assert reply.json()["use_neural_net"] is False
    assert reply.json()["fallback_reason"] is None


@pytest.mark.parametrize("named", [AIType.MCTS, AIType.DESCENT, AIType.MINIMAX])
def test_a_requested_search_keeps_the_hand_judgement(ask, named):
    _, ai_type, config = ask(_start(), 7, ai_type=named.value)
    assert (ai_type, config.use_neural_net, config.race_scoring) == (named, False, False)


def test_a_persona_keeps_its_own_weights(ask, monkeypatch):
    monkeypatch.setattr(main, "_resolve_persona_profile_id", lambda persona: persona and f"heuristic_v1_{persona}")
    _, ai_type, config = ask(_start(), 7, persona_id="aggressive")
    assert (ai_type, config.race_scoring) == (AIType.DESCENT, False)
    assert config.heuristic_profile_id == "heuristic_v1_aggressive"


@pytest.mark.parametrize("level", (2, 3))
def test_the_easy_levels_are_unchanged(ask, level):
    _, ai_type, config = ask(_start(), level)
    assert (ai_type, config.race_scoring) == (AIType.HEURISTIC, False)


@pytest.mark.parametrize("state", [
    _start(rules=CLASSIC),
    _start(BoardType.HEX8, rules=CLASSIC),
    _start(BoardType.HEXAGONAL),
    _start(players=3),
    _start(BoardType.HEX8, players=3),
], ids=["classic", "classic hex8", "large hexagon", "three players", "three players hex8"])
def test_everything_else_is_unchanged(state):
    for level in range(2, 11):
        tier = get_effective_ladder_config(level, state.board.type, len(state.players))
        assert points_level(tier, state, level) is tier
    for ai_type in AIType:
        assert not hand_judgement_is_better(state, ai_type)


@pytest.mark.parametrize("ai_type", AIType)
def test_a_requested_search_on_hex8_keeps_its_network(ai_type):
    assert not hand_judgement_is_better(_start(BoardType.HEX8), ai_type)


def test_classic_levels_still_ask_for_their_network(ask):
    _, ai_type, config = ask(_start(rules=CLASSIC), 7)
    if config is not None:  # without the file the service refuses before it makes a player
        assert (ai_type, config.use_neural_net) == (AIType.DESCENT, True)


def test_gumbel_search_keeps_the_network_it_needs():
    assert not hand_judgement_is_better(_start(), AIType.GUMBEL_MCTS)
