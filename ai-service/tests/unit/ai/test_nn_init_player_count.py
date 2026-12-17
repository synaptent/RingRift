"""A network initialised eagerly (board_type given) must use the game's player count.

MCTS and Gumbel tiers pass board_type, so NeuralNetAI built its model in the
constructor without a player count and picked the 2-player network; the later
lazy call with the real count returned early. 3- and 4-player games at those
tiers played with the 2-player network.
"""

import pytest

from app.ai.neural_net import NeuralNetAI
from app.models import AIConfig, BoardType


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_eager_init_gets_player_count_from_config(monkeypatch, num_players):
    seen = []
    monkeypatch.setattr(
        NeuralNetAI,
        "_ensure_model_initialized",
        lambda self, board_type, n=None: seen.append((board_type, n)),
    )
    NeuralNetAI(1, AIConfig(difficulty=8, num_players=num_players), board_type=BoardType.HEX8)
    assert seen == [(BoardType.HEX8, num_players)]


def test_explicit_player_count_wins(monkeypatch):
    seen = []
    monkeypatch.setattr(
        NeuralNetAI,
        "_ensure_model_initialized",
        lambda self, board_type, n=None: seen.append(n),
    )
    NeuralNetAI(1, AIConfig(difficulty=8), board_type=BoardType.SQUARE8, num_players=4)
    assert seen == [4]


def test_main_passes_player_count_into_ai_config():
    import inspect

    import app.main as main

    src = inspect.getsource(main)
    assert "num_players=len(request.game_state.players)" in src
