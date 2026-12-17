"""MCTS built without a board type must not search with a random hex network.

With no board type the network is loaded on first use, so at construction
NeuralNetAI.model is None. MCTS used to build a fresh, randomly initialised
hex network in that case; on a hex board every move then failed (no hex
encoder had been set up) and the search could never use the real checkpoint.
"""

from app.ai import neural_net as neural_net_pkg
from app.ai.mcts_ai import MCTSAI
from app.models import AIConfig


class _LazyNet:
    """Stands in for a NeuralNetAI that has not loaded its model yet."""

    def __init__(self, player_number, config, board_type=None):
        self.model = None
        self.device = "cpu"


def test_no_random_hex_model_when_network_loads_lazily(monkeypatch):
    monkeypatch.setattr(neural_net_pkg, "NeuralNetAI", _LazyNet)
    ai = MCTSAI(1, AIConfig(difficulty=8, use_neural_net=True))
    assert isinstance(ai.neural_net, _LazyNet)
    assert ai.hex_model is None
