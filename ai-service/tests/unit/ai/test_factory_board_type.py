"""AIFactory must forward board_type to Gumbel MCTS (hex boards otherwise load the square8 model class)."""

from types import SimpleNamespace

import pytest

from app.ai.factory import AIFactory
from app.models import AIConfig, AIType, BoardType

pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def network_boards(monkeypatch):
    """Stand in for the network, whose files are not in the repository, and note its board."""
    boards = []

    def network(player_number, config, board_type=None):
        boards.append(board_type)
        return SimpleNamespace()

    monkeypatch.setattr("app.ai.gumbel_mcts_ai.NeuralNetAI", network)
    return boards


def _cfg(bt: str) -> AIConfig:
    return AIConfig(
        difficulty=8, think_time=0, randomness=0.0, rng_seed=1,
        nn_model_id=f"canonical_{bt}_2p", use_neural_net=True,
        gumbel_simulation_budget=16, num_players=2,
    )


@pytest.mark.parametrize("bt", ["hex8", "square8"])
def test_create_forwards_board_type(bt, network_boards):
    ai = AIFactory.create(AIType.GUMBEL_MCTS, 1, _cfg(bt), board_type=bt)
    assert ai.board_type == BoardType(bt)
    assert network_boards == [BoardType(bt)]


def test_create_from_difficulty_forwards_board_type_hex8(network_boards):
    ai = AIFactory.create_from_difficulty(
        8, 1, num_players=2, board_type="hex8", think_time_override=1, rng_seed=1
    )
    assert ai.board_type == BoardType.HEX8
    assert network_boards == [BoardType.HEX8]


def test_create_without_board_type_unchanged():
    ai = AIFactory.create(AIType.GUMBEL_MCTS, 1, _cfg("square8"))
    assert ai.board_type == BoardType.SQUARE8
