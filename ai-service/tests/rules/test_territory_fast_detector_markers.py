"""The fast region detector must find collapsed-bounded regions that contain
markers, as TS findRegionsWithoutMarkerBorder and the slow path do.

It used to treat markers as walls in that pass, so on 2,000 random boards it
missed 130 regions that TS (and the slow path) report.
"""
import app.board_manager as bm
from app.board_manager import BoardManager
from app.models import BoardState, BoardType, MarkerInfo, Position, RingStack


def _board() -> BoardState:
    b = BoardState(type=BoardType.SQUARE8, size=8)
    for y in range(8):  # collapsed wall down column 3
        b.collapsed_spaces[f"3,{y}"] = 1
    b.markers["0,0"] = MarkerInfo(player=2, position=Position(x=0, y=0), type="regular")
    b.stacks["1,1"] = RingStack(position=Position(x=1, y=1), rings=[1], stackHeight=1,
                                capHeight=1, controllingPlayer=1)
    b.stacks["6,6"] = RingStack(position=Position(x=6, y=6), rings=[2], stackHeight=1,
                                capHeight=1, controllingPlayer=2)
    return b


def _regions(fast: bool, monkeypatch) -> set[frozenset[str]]:
    monkeypatch.setattr(bm, "USE_FAST_TERRITORY", fast)
    regs = BoardManager.find_disconnected_regions(_board(), 1)
    return {frozenset(p.to_key() for p in r.spaces) for r in regs}


def test_fast_matches_slow_on_collapsed_region_with_marker(monkeypatch):
    slow = _regions(False, monkeypatch)
    fast = _regions(True, monkeypatch)
    left_with_marker = frozenset(f"{x},{y}" for x in range(3) for y in range(8))
    assert left_with_marker in slow
    assert fast == slow
