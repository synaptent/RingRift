"""Opt-in hard wall-clock deadline for the Gumbel MCTS CPU search.

config.hard_deadline_ms=None (the default) must leave the search untouched;
when set, the simulation loop stops at the deadline and returns the best
root action found so far.
"""

import time
from types import SimpleNamespace

from app.ai import gumbel_mcts_ai as mod
from app.ai.gumbel_common import GumbelAction
from app.ai.gumbel_mcts_ai import GumbelMCTSAI

NUM_MOVES = 8
BUDGET = 64


class _FakeState:
    current_player = 1
    winner = None

    @classmethod
    def from_immutable(cls, _state):
        return cls()

    def make_move(self, _move):
        return None

    def unmake_move(self, _undo):
        pass

    def is_game_over(self):
        return False

    def to_immutable(self):
        return None


def _make_ai(monkeypatch, deadline_ms, sim_sleep=0.0, calls=None):
    monkeypatch.setattr(mod, "RulesSearchState", _FakeState)
    monkeypatch.setattr(GumbelMCTSAI, "_SECONDS_PER_SIM", {})
    monkeypatch.setenv("RINGRIFT_GUMBEL_FILL_TIME", "0")
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.config = SimpleNamespace(
        think_time=None, hard_deadline_ms=deadline_ms, gpu_tree_eval_mode=None
    )
    ai.simulation_budget = BUDGET
    ai.move_count = 0
    ai.player_number = 1
    ai.neural_net = None
    ai._use_gpu_tree = False
    ai._gpu_available = False
    ai._last_search_stats = None
    ai._last_search_actions = []
    moves = [f"m{i}" for i in range(NUM_MOVES)]
    ai.get_valid_moves = lambda _s: moves
    ai.maybe_select_swap_move = lambda *_: None
    ai._begin_mp_search = lambda _s: None
    ai._get_policy_logits = lambda _s, _m: None
    ai._ensure_gpu_available = lambda: None
    ai._get_adaptive_budget = lambda _s: ai.simulation_budget
    ai._gumbel_top_k_sample = lambda mv, _l: [
        GumbelAction(move=m, policy_logit=0.0, gumbel_noise=0.0, perturbed_value=-i)
        for i, m in enumerate(mv)
    ]

    def fake_sim(_mstate, _root, max_depth=10):
        if calls is not None:
            calls.append(1)
        if sim_sleep:
            time.sleep(sim_sleep)
        # Deterministic value that favours later moves.
        return 0.01 * (len(calls) if calls is not None else 1) % 1.0

    ai._run_tree_simulation = fake_sim
    return ai


_STATE = SimpleNamespace(
    board_type=SimpleNamespace(value="square8"), move_history=[], players=[1, 2]
)


def test_default_path_runs_full_budget_and_matches_unset_deadline(monkeypatch):
    calls_none, calls_big = [], []
    ai_none = _make_ai(monkeypatch, None, calls=calls_none)
    move_none = ai_none.select_move(_STATE)
    ai_big = _make_ai(monkeypatch, 10**9, calls=calls_big)
    move_big = ai_big.select_move(_STATE)

    # 8 -> 4 -> 2 candidates, 21 sims per phase: 8*2 + 4*5 + 2*10 = 56.
    assert len(calls_none) == 56
    assert len(calls_big) == 56
    assert move_none == move_big
    assert ai_none._hard_deadline_at is None
    assert ai_none.simulation_budget == BUDGET


def test_hard_deadline_stops_search_and_returns_legal_move(monkeypatch):
    sleep = 0.01
    # Full budget (56 sims) would take ~0.56 s; deadline is a third of it.
    deadline_ms = 190
    calls = []
    ai = _make_ai(monkeypatch, deadline_ms, sim_sleep=sleep, calls=calls)
    t0 = time.perf_counter()
    move = ai.select_move(_STATE)
    elapsed = time.perf_counter() - t0

    assert move in [f"m{i}" for i in range(NUM_MOVES)]
    assert len(calls) < 56
    assert len(calls) >= 1
    # deadline plus at most one simulation (plus scheduling slack)
    assert elapsed < deadline_ms / 1000.0 + sleep + 0.1
    assert ai._hard_deadline_at is None
    assert ai.simulation_budget == BUDGET
    assert sum(a.visit_count for a in ai._last_search_actions) == len(calls)


def test_deadline_already_passed_still_returns_a_move(monkeypatch):
    calls = []
    ai = _make_ai(monkeypatch, 1, sim_sleep=0.005, calls=calls)
    # A 1 ms deadline expires after the first simulation or two.
    move = ai.select_move(_STATE)
    assert move is not None
    assert len(calls) <= 3
