"""The leaf memo keeps network values only; policies are not stored for leaves."""

from types import SimpleNamespace

import numpy as np

from app.ai.gumbel_mcts_ai import GumbelMCTSAI


class _FakeNN:
    def __init__(self):
        self.model = SimpleNamespace(num_heuristics=0)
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
        return [v * 0.5], np.full((1, 7), v, dtype=np.float32)


def _ai(nn):
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.neural_net = nn
    ai._leaf_memo = {}
    ai._leaf_memo_stats = [0, 0]
    return ai


def _state(v):
    return SimpleNamespace(v=v, id="g")


def test_leaf_calls_store_no_policy():
    ai = _ai(_FakeNN())
    for i in range(4):
        ai._nn_eval_one(_state(float(i)), None, need_policy=False)
    assert len(ai._leaf_memo) == 4
    assert all(v[1] is None for v in ai._leaf_memo.values())


def test_leaf_hit_returns_same_values_without_rerun():
    nn = _FakeNN()
    ai = _ai(nn)
    v1, _ = ai._nn_eval_one(_state(2.0), None, need_policy=False)
    v2, p2 = ai._nn_eval_one(_state(2.0), None, need_policy=False)
    assert nn.calls == 1 and v1 == v2 == [1.0] and p2 is None
    assert ai._leaf_memo_stats == [2, 1]


def test_root_call_after_leaf_hit_without_policy_is_a_miss_with_same_result():
    nn = _FakeNN()
    ai = _ai(nn)
    ai._nn_eval_one(_state(3.0), None, need_policy=False)
    values, policy = ai._nn_eval_one(_state(3.0), None, need_policy=True)
    assert nn.calls == 2
    assert values == [1.5] and policy.shape == (1, 7) and np.all(policy == 3.0)
    # the root entry now carries the policy, and a repeat root call hits
    values2, policy2 = ai._nn_eval_one(_state(3.0), None, need_policy=True)
    assert nn.calls == 2 and np.all(policy2 == 3.0)
    policy2[:] = -1.0
    _, policy3 = ai._nn_eval_one(_state(3.0), None, need_policy=True)
    assert np.all(policy3 == 3.0)
    # a later leaf hit still works on the upgraded entry
    v, p = ai._nn_eval_one(_state(3.0), None, need_policy=False)
    assert v == [1.5] and nn.calls == 2


def test_root_policy_is_identical_with_and_without_prior_leaf_entry():
    a = _ai(_FakeNN())
    b = _ai(_FakeNN())
    b._nn_eval_one(_state(5.0), None, need_policy=False)
    va, pa = a._nn_eval_one(_state(5.0), None, need_policy=True)
    vb, pb = b._nn_eval_one(_state(5.0), None, need_policy=True)
    assert va == vb and np.array_equal(pa, pb)


def test_entry_bound_still_holds_for_leaves_and_root_upgrades():
    ai = _ai(_FakeNN())
    ai._LEAF_MEMO_MAX_ENTRIES = 2
    for i in range(5):
        ai._nn_eval_one(_state(float(i)), None, need_policy=False)
    assert len(ai._leaf_memo) == 2
    # root upgrade of an existing entry is allowed at the cap; new keys are not
    ai._nn_eval_one(_state(0.0), None, need_policy=True)
    assert len(ai._leaf_memo) == 2 and ai._leaf_memo_stats[0] == 6
    ai._nn_eval_one(_state(9.0), None, need_policy=True)
    assert len(ai._leaf_memo) == 2


def test_default_still_returns_policy():
    ai = _ai(_FakeNN())
    _, p = ai._nn_eval_one(_state(1.0), None)
    assert p is not None


def _stored_bytes(ai):
    return sum(
        len(k[0]) + len(k[1]) + 8 * len(v[0]) + (0 if v[1] is None else v[1].nbytes)
        for k, v in ai._leaf_memo.items()
    )


def test_byte_cap_bounds_storage_and_keeps_results():
    capped = _ai(_FakeNN())
    free = _ai(_FakeNN())
    capped._leaf_memo_bytes = 0
    free._leaf_memo_bytes = 0
    capped._LEAF_MEMO_MAX_BYTES = 700  # small enough that only one leaf entry fits
    for rnd in range(2):
        for i in range(8):
            for need in (False, True):
                a = capped._nn_eval_one(_state(float(i)), None, need_policy=need)
                b = free._nn_eval_one(_state(float(i)), None, need_policy=need)
                assert a[0] == b[0]
                if need:
                    assert np.array_equal(a[1], b[1])
        assert capped._leaf_memo_bytes == _stored_bytes(capped)
        assert capped._leaf_memo_bytes <= 700
    assert 0 < len(capped._leaf_memo) < len(free._leaf_memo)


def test_default_byte_cap_is_64_mb():
    assert GumbelMCTSAI._LEAF_MEMO_MAX_BYTES == 64 * 1024 * 1024
