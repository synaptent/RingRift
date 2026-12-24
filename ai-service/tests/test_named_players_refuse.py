"""A player asked for by name plays as itself or refuses; no other player stands in."""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ai import mcts_ai, mcts_tree
from app.ai.gpu_minimax_ai import GPUMinimaxAI
from app.ai.mcts_ai import MCTSAI
from app.ai.minimax_ai import MinimaxAI
from app.errors import NetworkRequiredError
from app.models import AIConfig, AIType, BoardType
from app.training.initial_state import create_initial_state

UNAVAILABLE = ["ig_gmo", "policy_only", "hybrid_nn", "improved_mcts", "gnn", "hybrid"]
FILE = "nnue_policy_square8_2p.pt"


def _ask(ai_type=None, level=2):
    state = create_initial_state(BoardType.SQUARE8, 2)
    body = {
        "game_state": state.model_dump(mode="json", by_alias=True),
        "player_number": 1, "difficulty": level, "seed": 5,
    }
    if ai_type:
        body["ai_type"] = ai_type
    return TestClient(main.app).post("/ai/move", json=body)


@pytest.mark.parametrize("name", UNAVAILABLE)
def test_the_service_refuses_a_player_it_cannot_build(name):
    reply = _ask(name)
    # A 5xx would count against the health of the whole service.
    assert reply.status_code == 422
    assert reply.json()["detail"] == "ai_type_unavailable"
    with pytest.raises(NetworkRequiredError, match=name):
        main._create_ai_instance(AIType(name), 1, AIConfig(difficulty=5))


def test_no_level_uses_a_refused_player():
    refused = main._UNAVAILABLE_AI_TYPES
    assert {t.value for t in refused} == set(UNAVAILABLE)
    for level in range(1, 11):
        assert main._get_difficulty_profile(level)["ai_type"] not in refused
        for board in BoardType:
            for players in (2, 3, 4):
                try:
                    tier = main.get_ladder_tier_config(level, board, players)
                except KeyError:
                    continue
                assert tier.ai_type not in refused


@pytest.mark.parametrize("fault", ["missing", "damaged"])
def test_gpu_minimax_stops_without_its_network(monkeypatch, fault):
    def load(*args, allow_fresh=True, **kwargs):
        assert allow_fresh is False, "an untrained network must not stand in"
        if fault == "damaged":
            raise RuntimeError("damaged file")
        return None

    monkeypatch.setattr("app.ai.nnue.load_nnue_model", load)
    state = create_initial_state(BoardType.SQUARE8, 2)
    ai = GPUMinimaxAI(1, AIConfig(difficulty=5))
    for _ in range(2):  # the second move must not slip through either
        with pytest.raises(NetworkRequiredError, match="GPUMinimaxAI"):
            ai.select_move(state)


def test_gpu_minimax_may_be_told_to_play_without_a_network():
    state = create_initial_state(BoardType.SQUARE8, 2)
    ai = GPUMinimaxAI(1, AIConfig(difficulty=5, think_time=50, use_neural_net=False))
    assert ai.select_move(state) is not None


@pytest.fixture
def no_optional_network(monkeypatch):
    """The optional network cannot be read, whether or not this machine has it."""
    def refuse(*args, **kwargs):
        raise OSError("unreadable")

    monkeypatch.setattr("app.utils.torch_utils.safe_load_checkpoint", refuse)
    monkeypatch.setattr(mcts_tree, "_NNUE_POLICY_CACHE", {})


@pytest.mark.parametrize("player", [MinimaxAI, MCTSAI])
def test_a_missing_optional_network_is_noted_and_the_move_is_played(no_optional_network, player):
    state = create_initial_state(BoardType.SQUARE8, 2)
    ai = player(1, AIConfig(difficulty=5, think_time=50, use_neural_net=False))
    assert ai.optional_network_missing is None
    assert ai.select_move(state) is not None
    assert ai.optional_network_missing == FILE


def test_a_loaded_or_unwanted_optional_network_is_not_noted(monkeypatch):
    monkeypatch.setattr(mcts_ai, "_get_cached_nnue_policy", lambda *_: object())
    ai = MCTSAI(1, AIConfig(difficulty=5, use_neural_net=False))
    ai._init_nnue_policy_model(BoardType.SQUARE8, 2)
    assert ai.nnue_policy_model is not None and ai.optional_network_missing is None

    low = MinimaxAI(1, AIConfig(difficulty=3, think_time=50))
    assert low.select_move(create_initial_state(BoardType.SQUARE8, 2)) is not None
    assert low.optional_network_missing is None


def test_the_note_reaches_the_answer_without_marking_the_move_as_a_fallback(no_optional_network):
    reply = _ask("mcts", level=2).json()
    assert reply["optional_network_missing"] == FILE
    assert reply["fallback_reason"] is None
    assert _ask(level=2).json()["optional_network_missing"] is None
