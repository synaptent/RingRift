"""MCTS must not renormalise a network policy that misses the legal moves.

The shipped networks put <1% of their policy mass on legal movement and
placement moves; scaling that residue to 1 made noise look like confident
priors. Below the threshold MCTS now uses its non-network priors (uniform here).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from app.ai.mcts_ai import MCTSAI
from app.models import AIConfig, BoardType
from app.training.env import RingRiftEnv


def _setup(policy_mass_on_first: float):
    env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2, default_seed=1)
    state = env.reset(seed=1)
    ai = MCTSAI(1, AIConfig(difficulty=7, think_time=10, randomness=0.0, rngSeed=1, use_neural_net=False))
    ai.nnue_policy_model = None
    moves = ai.rules_engine.get_valid_moves(state, state.current_player)
    index = {str(m): i for i, m in enumerate(moves)}
    ai.neural_net = SimpleNamespace(encode_move=lambda m, b: index[str(m)])
    policy = np.zeros(len(moves) + 10, dtype=np.float32)
    policy[0] = policy_mass_on_first
    policy[-1] = 1.0 - policy_mass_on_first  # mass on an illegal index
    node = SimpleNamespace(children=[], policy_map={}, untried_moves=[])
    return ai, node, state, policy, moves


@pytest.mark.parametrize("method", ["_update_node_policy_lite", "_update_node_policy_legacy"])
def test_low_mass_policy_falls_back_to_uniform(method):
    ai, node, state, policy, moves = _setup(0.003)
    getattr(ai, method)(node, state, policy, False)
    vals = list(node.policy_map.values())
    assert len(vals) == len(moves)
    assert max(vals) == pytest.approx(min(vals))


@pytest.mark.parametrize("method", ["_update_node_policy_lite", "_update_node_policy_legacy"])
def test_informative_policy_is_kept(method):
    ai, node, state, policy, moves = _setup(0.5)
    getattr(ai, method)(node, state, policy, False)
    assert node.policy_map[str(moves[0])] == pytest.approx(1.0)
