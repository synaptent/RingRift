"""Per-decision memo of tree move keys in GumbelMCTSAI (_tree_key)."""

from __future__ import annotations

from datetime import datetime

import pytest

import app.ai.gumbel_mcts_ai as mod
from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.models import Move, MoveType, Position


def _mv(x, mid="m", ts=None):
    return Move(
        id=mid, type=MoveType.PLACE_RING, player=1, to=Position(x=x, y=0),
        timestamp=ts, think_time=0, move_number=3,
    )


def _ai():
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai._move_key_memo = None
    return ai


@pytest.mark.parametrize("flag", [False, True])
def test_memo_key_equals_tree_move_key(monkeypatch, flag):
    monkeypatch.setattr(mod, "_STABLE_TREE_MOVE_KEY", flag)
    ai = _ai()
    ai._move_key_memo = {}
    moves = [_mv(i, ts=datetime.now()) for i in range(5)] + [_mv(1, ts=None)]
    for m in moves + moves:
        assert ai._tree_key(m) == mod._tree_move_key(m)
    assert len(ai._move_key_memo) == len(moves)


def test_memo_computes_once_per_object(monkeypatch):
    calls = []
    real = mod._tree_move_key
    monkeypatch.setattr(mod, "_tree_move_key", lambda m: calls.append(m) or real(m))
    ai = _ai()
    ai._move_key_memo = {}
    m = _mv(1)
    for _ in range(4):
        ai._tree_key(m)
    assert len(calls) == 1
    # an equal-content but distinct object is keyed separately
    ai._tree_key(_mv(1))
    assert len(calls) == 2


def test_no_memo_outside_decision():
    ai = _ai()
    m = _mv(2)
    assert ai._tree_key(m) == mod._tree_move_key(m)
    assert ai._move_key_memo is None


def test_move_is_frozen_so_key_cannot_change():
    m = _mv(1)
    with pytest.raises(Exception):
        m.player = 2


def test_memo_holds_move_so_id_not_reused():
    ai = _ai()
    ai._move_key_memo = {}
    ids = set()
    for i in range(50):
        m = _mv(i)
        ai._tree_key(m)
        ids.add(id(m))
        del m
    # every id is distinct because the memo keeps each move alive
    assert len(ids) == 50


def test_size_cap_still_returns_correct_keys(monkeypatch):
    monkeypatch.setattr(GumbelMCTSAI, "_MOVE_KEY_MEMO_MAX_ENTRIES", 2)
    ai = _ai()
    ai._move_key_memo = {}
    ms = [_mv(i) for i in range(5)]
    assert [ai._tree_key(m) for m in ms] == [mod._tree_move_key(m) for m in ms]
    assert len(ai._move_key_memo) == 2


def test_select_move_sets_and_clears_memo(monkeypatch):
    ai = _ai()
    seen = {}

    ai.simulation_budget = 8
    ai._leaf_memo = None
    ai._use_gpu_tree = False
    ai.move_count = 0
    ai.get_valid_moves = lambda s: [_mv(1), _mv(2)]
    ai.maybe_select_swap_move = lambda s, v: None
    ai._time_fill_key = lambda s: "k"
    ai._time_filled_budget = lambda k, b: b
    ai._get_adaptive_budget = lambda s: 8
    ai._record_time_per_sim = lambda *a, **k: None

    def fake_search(state, moves):
        seen["memo"] = ai._move_key_memo
        ai._tree_key(moves[0])
        seen["n"] = len(ai._move_key_memo)
        return moves[0]

    ai._gumbel_mcts_search = fake_search
    monkeypatch.setattr(mod, "check_search_cancelled", lambda: None)
    ai.select_move(object())
    first = seen["memo"]
    assert first is not None and seen["n"] == 1
    assert ai._move_key_memo is None  # cleared after the decision
    ai.select_move(object())
    assert seen["memo"] is not first  # fresh memo per decision, no reuse
    assert seen["n"] == 1

    # cleared even when the search raises
    def boom(state, moves):
        raise RuntimeError("x")
    ai._gumbel_mcts_search = boom
    with pytest.raises(RuntimeError):
        ai.select_move(object())
    assert ai._move_key_memo is None
