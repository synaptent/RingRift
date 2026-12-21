"""Ply-depth Max-N (RINGRIFT_MAXN_COMPLETED_DEPTH on): depth N = N plies.

- flag off: the new search is never reached (behaviour identical to before).
- flag on: depth 2 completes on a small position within a small node budget (mocked clock),
  interior nodes are capped at top-k, a PV / diagnostics are reported.
"""

import random

import pytest

from app.models import AIConfig, BoardType
from app.training.env import RingRiftEnv

import app.ai.maxn_ai as maxn_mod


class _Clk:
    ticks = 0


class _TimeShim:
    @staticmethod
    def time():
        return _Clk.ticks * 1e-3


def _position(ply=30, seed=2101, num_players=3):
    rng = random.Random(seed)
    env = RingRiftEnv(BoardType.SQUARE8, num_players=num_players)
    s = env.reset(seed=seed)
    for _ in range(ply):
        legal = env.legal_moves()
        s, *_ = env.step(legal[rng.randrange(len(legal))])
    return s


def _ai(monkeypatch, flag, budget_ticks, k=None):
    if flag:
        monkeypatch.setenv("RINGRIFT_MAXN_COMPLETED_DEPTH", "1")
    else:
        monkeypatch.delenv("RINGRIFT_MAXN_COMPLETED_DEPTH", raising=False)
    monkeypatch.setenv("RINGRIFT_GPU_MAXN_DISABLE", "1")
    if k is not None:
        monkeypatch.setenv("RINGRIFT_MAXN_PLY_K", str(k))
    s = _position()
    cfg = AIConfig(difficulty=7, randomness=0.0, think_time=budget_ticks, rng_seed=1,
                   use_neural_net=False, num_players=3, board_type=BoardType.SQUARE8)
    ai = maxn_mod.MaxNAI(s.current_player, cfg)
    ai._gpu_enabled = False
    _Clk.ticks = 0
    monkeypatch.setattr(maxn_mod, "time", _TimeShim)
    # one tick per ply node and per ordering evaluation
    o_ply, o_st = maxn_mod.MaxNAI._maxn_search_ply, maxn_mod.MaxNAI._ply_static_eval

    def c_ply(self, *a, **kw):
        _Clk.ticks += 1
        return o_ply(self, *a, **kw)

    def c_st(self, *a, **kw):
        _Clk.ticks += 1
        return o_st(self, *a, **kw)

    monkeypatch.setattr(maxn_mod.MaxNAI, "_maxn_search_ply", c_ply)
    monkeypatch.setattr(maxn_mod.MaxNAI, "_ply_static_eval", c_st)
    return ai, s


def test_flag_off_never_uses_ply_search(monkeypatch):
    monkeypatch.delenv("RINGRIFT_MAXN_COMPLETED_DEPTH", raising=False)
    monkeypatch.setenv("RINGRIFT_GPU_MAXN_DISABLE", "1")
    s = _position()
    cfg = AIConfig(difficulty=5, randomness=0.0, think_time=300, rng_seed=1,
                   use_neural_net=False, num_players=3, board_type=BoardType.SQUARE8)
    ai = maxn_mod.MaxNAI(s.current_player, cfg)
    ai._gpu_enabled = False

    def boom(*a, **k):
        raise AssertionError("ply search used with flag off")

    monkeypatch.setattr(maxn_mod.MaxNAI, "_maxn_search_ply", boom)
    move = ai.select_move(s)
    assert move in ai.get_valid_moves(s)
    assert "depth_log" not in ai.last_search_stats


def test_flag_on_completes_depth_two_and_beyond(monkeypatch):
    ai, s = _ai(monkeypatch, True, 6000)
    move = ai.select_move(s)
    assert move in ai.get_valid_moves(s)
    st = ai.last_search_stats
    assert st["deepest_complete"] >= 2
    d2 = [d for d in st["depth_log"] if d["depth"] == 2][0]
    assert d2["complete"] and d2["searched"] == d2["candidates"] == st["root_total"]
    # depth 2 in plies is cheap: far fewer nodes than one turn-based depth-2 subtree (>12k)
    assert d2["nodes"] < 3000
    assert "pv_has_opp" in st and st["pv_len"] >= 1


def test_flag_on_interior_cap_limits_branching(monkeypatch):
    ai, s = _ai(monkeypatch, True, 6000, k=2)
    seen = []
    orig = maxn_mod.MaxNAI._maxn_search_ply

    def spy(self, state, depth):
        seen.append(depth)
        return orig(self, state, depth)

    monkeypatch.setattr(maxn_mod.MaxNAI, "_maxn_search_ply", spy)
    ai.select_move(s)
    assert ai.ply_interior_k == 2
    assert max(seen) >= 2  # went past depth 2 thanks to the cap
    assert ai.last_search_stats["deepest_complete"] >= 3


def test_flag_on_incomplete_depth_keeps_last_complete_move(monkeypatch):
    ai, s = _ai(monkeypatch, True, 1500)
    ai.select_move(s)
    st = ai.last_search_stats
    log = st["depth_log"]
    last_complete = [d for d in log if d["complete"]][-1]
    assert st["deepest_complete"] == last_complete["depth"]
    assert log[-1]["t"] <= 1.6
