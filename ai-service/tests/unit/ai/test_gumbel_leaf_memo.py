"""Per-decision memo of single-state network evaluations in GumbelMCTSAI."""

from types import SimpleNamespace

import numpy as np

from app.ai.gumbel_mcts_ai import GumbelMCTSAI


class _FakeNN:
    def __init__(self, num_heuristics: int = 0):
        self.model = SimpleNamespace(num_heuristics=num_heuristics)
        self.game_history: dict = {}
        self.history_length = 2
        self.device = "cpu"
        self.calls = 0

    def _extract_features(self, state):
        feats = np.full((3, 4, 4), state.v, dtype=np.float32)
        return feats, np.full((5,), state.v, dtype=np.float32)

    def evaluate_batch(self, states, tensor_input=None, globals_input=None, value_head=None):
        self.calls += 1
        v = float(states[0].v)
        if tensor_input is not None:
            assert tuple(tensor_input.shape) == (1, 9, 4, 4)
        return [v * 0.5], np.full((1, 7), v, dtype=np.float32)


def _ai(nn):
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.neural_net = nn
    ai._leaf_memo = None
    ai._leaf_memo_stats = [0, 0]
    return ai


def _state(v, sid="g"):
    return SimpleNamespace(v=v, id=sid)


def test_memo_reuses_identical_inputs_and_returns_copies():
    nn = _FakeNN()
    ai = _ai(nn)
    ai._leaf_memo = {}
    v1, p1 = ai._nn_eval_one(_state(1.0), None)
    p1[:] = -1.0  # caller mutation must not corrupt the memo
    v2, p2 = ai._nn_eval_one(_state(1.0), None)
    v3, _ = ai._nn_eval_one(_state(2.0), None)
    assert nn.calls == 2
    assert v1 == v2 == [0.5] and v3 == [1.0]
    assert np.all(p2 == 1.0)
    assert ai._leaf_memo_stats == [3, 1]


def test_value_head_is_part_of_key():
    nn = _FakeNN()
    ai = _ai(nn)
    ai._leaf_memo = {}
    ai._nn_eval_one(_state(1.0), None)
    ai._nn_eval_one(_state(1.0), 0)
    assert nn.calls == 2


def test_no_memo_outside_a_decision_or_with_heuristic_inputs():
    nn = _FakeNN()
    ai = _ai(nn)
    ai._nn_eval_one(_state(1.0), None)
    ai._nn_eval_one(_state(1.0), None)
    assert nn.calls == 2
    nn2 = _FakeNN(num_heuristics=21)
    ai2 = _ai(nn2)
    ai2._leaf_memo = {}
    ai2._nn_eval_one(_state(1.0), None)
    ai2._nn_eval_one(_state(1.0), None)
    assert nn2.calls == 2 and ai2._leaf_memo == {}


def test_memo_is_bounded():
    nn = _FakeNN()
    ai = _ai(nn)
    ai._leaf_memo = {}
    ai._LEAF_MEMO_MAX_ENTRIES = 2
    for i in range(5):
        ai._nn_eval_one(_state(float(i)), None)
    assert len(ai._leaf_memo) == 2
