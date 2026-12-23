"""Optional timestamp-free tree key (RINGRIFT_GUMBEL_STABLE_TREE_MOVE_KEY)."""

from __future__ import annotations

from datetime import datetime, timedelta

import app.ai.gumbel_mcts_ai as mod
from app.models import Move, MoveType, Position


def _mv(x, ts, mid="m"):
    return Move(
        id=mid, type=MoveType.PLACE_RING, player=1, to=Position(x=x, y=0),
        timestamp=ts, think_time=0, move_number=3,
    )


def test_flag_off_key_is_str(monkeypatch):
    monkeypatch.setattr(mod, "_STABLE_TREE_MOVE_KEY", False)
    m = _mv(1, datetime.now())
    assert mod._tree_move_key(m) == str(m)
    # Historical behaviour: a different stamp is a different key.
    assert mod._tree_move_key(m) != mod._tree_move_key(_mv(1, datetime.now() + timedelta(seconds=1)))


def test_flag_on_key_ignores_only_the_timestamp(monkeypatch):
    monkeypatch.setattr(mod, "_STABLE_TREE_MOVE_KEY", True)
    t0 = datetime.now()
    a, b = _mv(1, t0), _mv(1, t0 + timedelta(seconds=1))
    assert mod._tree_move_key(a) == mod._tree_move_key(b)
    assert "datetime" not in mod._tree_move_key(a)
    assert mod._tree_move_key(a) != mod._tree_move_key(_mv(2, t0))
    assert mod._tree_move_key(a) != mod._tree_move_key(_mv(1, t0, mid="other"))
    assert mod._tree_move_key(_mv(1, None)) == mod._tree_move_key(a)
