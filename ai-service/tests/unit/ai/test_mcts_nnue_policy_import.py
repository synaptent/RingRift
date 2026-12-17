"""MCTS root priors from the NNUE policy model must not crash.

_compute_nnue_policy imported a module that no longer exists
(app.ai.nnue_features), so every heuristic-MCTS level that loaded a policy
model (level 7 on square8/square19/hexagonal 2p) raised on its first search.
"""

import torch

from app.ai.mcts_ai import MCTSAI
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


class _FakePolicy:
    def __init__(self, cells: int):
        self.cells = cells

    def __call__(self, features, return_policy=False):
        n = features.shape[0]
        logits = torch.linspace(0.0, 1.0, self.cells).repeat(n, 1)
        return torch.zeros(n, 1), logits, logits


def test_nnue_policy_priors_cover_legal_moves():
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    ai = MCTSAI(1, AIConfig(difficulty=7, randomness=0.0, think_time=100, rngSeed=1))
    ai.nnue_policy_model = _FakePolicy(64)
    moves = ai.get_valid_moves(state)
    priors = ai._compute_nnue_policy(moves, state)
    assert priors, "no priors returned"
    assert abs(sum(priors.values()) - 1.0) < 1e-6
