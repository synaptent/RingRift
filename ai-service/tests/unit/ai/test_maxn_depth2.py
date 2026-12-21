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


def test_pv_does_not_count_forced_reply_beyond_depth1_leaf(monkeypatch):
    """Every opponent move is forced (single legal move): a depth-1 leaf must still report
    a one-move PV, and no completed depth may report more traversed moves than it searched
    plies + free forced moves *inside* the tree."""
    ai, s = _ai(monkeypatch, True, 3000)
    me = ai.player_number
    real = ai.rules_engine.get_valid_moves

    def forced_opp(state, player):
        moves = real(state, player)
        return moves[:1] if player != me and moves else moves

    monkeypatch.setattr(ai.rules_engine, "get_valid_moves", forced_opp)
    ai.select_move(s)
    log = ai.last_search_stats["depth_log"]
    d1 = [d for d in log if d["depth"] == 1][0]
    assert d1["complete"]
    assert d1["pv_len"] == 1          # the root move only, no appended forced reply
    assert d1["pv_players"] == [me]
    assert d1["pv_has_opp"] is False
    for d in log:
        if d["complete"]:
            free = d["pv_free"]
            assert len(free) == d["pv_len"] == len(d["pv_players"])
            assert free[0] is False and free[-1] is False   # no forced move past the leaf
            assert 1 <= free.count(False) <= d["depth"]      # only traversed plies are counted


def test_tt_hit_clip_drops_forced_item_past_depth(monkeypatch):
    """Stored line [A, F(forced opp), B] hit at depth 1 must give [A]: F lies past the leaf."""
    ai, s = _ai(monkeypatch, True, 100000)
    ai._detect_board_config(s)
    ai._num_players = 3
    ai.start_time = maxn_mod.time.time()
    ai.time_limit = 1e9
    ms = maxn_mod.RulesSearchState.from_immutable(s, ai.rules_engine)
    me = ai.player_number
    opp = me % 3 + 1
    key = maxn_mod.tt_key(ms, ms.zobrist_hash)
    ai.transposition_table.put(key, {
        "scores": {1: 0.0, 2: 0.0, 3: 0.0}, "depth": 3,
        "line": ((me, False), (opp, True), (me, False)),
    })
    ai._maxn_search_ply(ms, 1)
    assert ai._ply_line == ((me, False),)
    st = ai._ply_pv_stats(ai._ply_line)
    assert st["pv_has_opp"] is False and opp not in st["pv_players"]


def test_pv_of_last_completed_depth_survives_partial_next_depth(monkeypatch):
    """A partial next depth overwrites table entries of the first subtree; the reported PV must
    still be the line traversed at the last completed depth."""
    ai, s = _ai(monkeypatch, True, 6000)
    ai.select_move(s)
    log = ai.last_search_stats["depth_log"]
    done = [d for d in log if d["complete"]]
    assert done
    # find a completed depth d (>=2) followed by a partial one
    target = None
    for d, nxt in zip(log, log[1:]):
        if d["complete"] and d["depth"] >= 2 and not nxt["complete"] and nxt["searched"] >= 1:
            target = (d, nxt)
    if target is None:
        # budget variant: stop a little after the completion of depth 3
        d3 = [d for d in log if d["depth"] == 3 and d["complete"]][0]
        budget = int(d3["t"] * 1000) + 40
        ai2, s2 = _ai(monkeypatch, True, budget)
        ai2.select_move(s2)
        log2 = ai2.last_search_stats["depth_log"]
        assert log2[-1]["depth"] > 3 and not log2[-1]["complete"] and log2[-1]["searched"] >= 1
        st2 = ai2.last_search_stats
        assert st2["deepest_complete"] == 3
        ref = [d for d in log2 if d["depth"] == 3][0]
        assert st2["pv_players"] == ref["pv_players"] == d3["pv_players"]
        return
    st = ai.last_search_stats
    d, nxt = target
    assert st["deepest_complete"] == d["depth"]
    assert st["pv_players"] == d["pv_players"]
    assert st["pv_len"] == d["pv_len"] and st["pv_has_opp"] == d["pv_has_opp"]


def test_pv_stats_equal_depth_log_of_deepest_complete(monkeypatch):
    ai, s = _ai(monkeypatch, True, 2500)
    ai.select_move(s)
    st = ai.last_search_stats
    ref = [d for d in st["depth_log"] if d["depth"] == st["deepest_complete"]][0]
    assert (st["pv_len"], st["pv_has_opp"], st["pv_players"]) == (ref["pv_len"], ref["pv_has_opp"], ref["pv_players"])
