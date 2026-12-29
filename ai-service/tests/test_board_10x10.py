"""The 10x10 board has the rules in Python, as the TypeScript engine plays them, and nothing else.

tests/fixtures/board-10x10-games.json is written by ``scripts/check_optional_rules_parity.py
--standard --land-target --games 2 --seed 60 --only square10 --save FILE``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.ai import nnue
from app.ai.fast_geometry import FastGeometry
from app.ai.gnn_ai import GNNAI
from app.ai.gpu_batch_state import BatchGameState
from app.ai.gumbel_mcts_gpu import GPUSimulationEngine
from app.ai.hybrid_gpu import create_hybrid_evaluator
from app.ai.neural_net.constants import get_policy_size_for_board, get_spatial_size_for_board
from app.ai.neural_net.square_encoding import get_action_encoder
from app.main import app
from app.models import AI_BOARDS, BoardType, require_ai_board
from app.rules.core import BOARD_CONFIGS, get_effective_line_length, get_territory_victory_minimum
from app.rules.geometry import BoardGeometry
from app.rules.serialization import serialize_game_state
from app.rules.standard_rules import rules_for_new_game
from app.training import model_factory
from app.training.encoding import get_encoder_for_board_type
from app.training.initial_state import create_initial_state
from app.utils.canonical_naming import CANONICAL_CONFIG_KEYS, make_config_key
from scripts.check_optional_rules_parity import replay

BOARD = BoardType.SQUARE10
GAMES = json.loads((Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "board-10x10-games.json").read_text())
REFUSED = "10x10 board"


def test_numbers():
    config = BOARD_CONFIGS[BOARD]
    assert (config.size, config.total_spaces, config.rings_per_player, config.line_length) == (10, 100, 36, 4)
    alone = {"territoryRules": "land-target"}
    for players, points, land, today in ((2, 60, 51, 51), (3, 48, 41, 34), (4, 42, 34, 26)):
        rules = rules_for_new_game(BOARD, players)
        assert (rules["ringsPerPlayer"], rules["pointsTarget"]) == (36, points)
        assert get_effective_line_length(BOARD, players) == 4
        assert get_territory_victory_minimum(BOARD, players, alone) == land
        assert get_territory_victory_minimum(BOARD, players, rules) == today
        assert [p.rings_in_hand for p in create_initial_state(BOARD, players).players] == [36] * players
    assert BoardGeometry.get_center_positions(BOARD, 10) == {"4,4", "4,5", "5,4", "5,5"}


@pytest.mark.parametrize("game", GAMES, ids=lambda game: f"{game['players']}p-{game['seed']}")
def test_games_of_the_shared_engine(game):
    assert game["board"] == BOARD.value
    assert replay(game) is None


def test_every_player_count_is_among_the_games():
    assert {game["players"] for game in GAMES} == {2, 3, 4}


@pytest.mark.parametrize(
    "ask",
    [
        lambda: require_ai_board("square10"),
        lambda: make_config_key(BOARD, 2),
        lambda: get_policy_size_for_board(BOARD),
        lambda: get_spatial_size_for_board(BOARD),
        lambda: get_action_encoder(BOARD),
        lambda: model_factory.get_board_size(BOARD),
        lambda: FastGeometry.get_instance().get_los_directions(BOARD),
        lambda: BatchGameState.from_game_states([create_initial_state(BOARD, 2)]),
        lambda: nnue.get_feature_dim_for_version(BOARD, 1),
        lambda: nnue.get_feature_dim_for_version(BOARD, 2),
        lambda: nnue.get_feature_dim_for_version(BOARD, 3),
        lambda: nnue.detect_feature_version_from_accumulator((256, 1), BOARD),
        lambda: get_encoder_for_board_type(BOARD),
        lambda: GPUSimulationEngine(BOARD, 2),
        lambda: create_hybrid_evaluator("square10"),
        lambda: GNNAI._state_to_graph(None, create_initial_state(BOARD, 2)),
    ],
)
def test_networks_and_searches_refuse_the_board(ask):
    with pytest.raises(ValueError, match=REFUSED):
        ask()


def test_it_has_no_training_config():
    assert BOARD not in AI_BOARDS
    assert len(CANONICAL_CONFIG_KEYS) == 12


@pytest.mark.parametrize(
    ("path", "extra"),
    [("/ai/move", {"player_number": 1, "difficulty": 3}), ("/ai/evaluate", {"player_number": 1}), ("/ai/evaluate_position", {})],
)
def test_the_service_refuses_the_board(path, extra):
    state = json.loads(create_initial_state(BOARD, 2).model_dump_json(by_alias=True))
    answer = TestClient(app).post(path, json={"game_state": state, **extra})
    assert answer.status_code == 422
    assert REFUSED in answer.text


def test_the_ladder_does_not_list_the_board():
    client = TestClient(app)
    assert client.get("/internal/ladder/health", params={"board_type": BOARD.value}).status_code == 400
    assert BOARD.value not in {row["board_type"] for row in client.get("/internal/ladder/health").json()["tiers"]}


def test_the_state_can_be_written_down():
    assert serialize_game_state(create_initial_state(BOARD, 2))["board"]["type"] == "square10"
