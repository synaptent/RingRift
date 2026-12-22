"""Parity and cache-isolation tests for optimized territory_cache region scans."""

from __future__ import annotations

from app import board_manager as bm_module
from app.ai.territory_cache import RegionCache, find_disconnected_regions_fast
from app.board_manager import BoardManager
from app.models import BoardState, BoardType, MarkerInfo, Position, RingStack


def _slow_find_regions(monkeypatch, board: BoardState, player: int):
    monkeypatch.setattr(bm_module, "USE_FAST_TERRITORY", False)
    return BoardManager.find_disconnected_regions(board, player)


def _region_signature(regions) -> list[tuple[int, list[str]]]:
    return [(r.controlling_player, sorted(p.to_key() for p in r.spaces)) for r in regions]


def test_collapsed_enclosure_with_interior_marker_and_buried_ring_matches_slow_path(monkeypatch) -> None:
    board = BoardState(type=BoardType.SQUARE8, size=8)
    origin = Position(x=0, y=0)
    marker = Position(x=1, y=0)
    board.stacks["0,0"] = RingStack(
        position=origin, rings=[2, 1], stackHeight=2, capHeight=1, controllingPlayer=1
    )
    board.markers["1,0"] = MarkerInfo(position=marker, player=2, type="regular")
    board.collapsed_spaces = {"0,1": 1, "1,1": 1, "2,0": 1}

    fast = find_disconnected_regions_fast(board, 1)
    slow = _slow_find_regions(monkeypatch, board, 1)
    assert _region_signature(fast) == _region_signature(slow)
    assert any(set(r.spaces) == {origin, marker} and r.controlling_player == 1 for r in fast)


def test_hex8_abbreviated_and_cube_keys_produce_identical_regions() -> None:
    board_cube = BoardState(type=BoardType.HEX8, size=9)
    stack = RingStack(
        position=Position(x=0, y=0, z=0), rings=[2, 1], stackHeight=2, capHeight=1, controllingPlayer=1
    )
    board_cube.stacks["0,0,0"] = stack
    board_cube.markers["1,0,-1"] = MarkerInfo(
        position=Position(x=1, y=0, z=-1), player=2, type="regular"
    )

    board_short = BoardState(type=BoardType.HEX8, size=9)
    board_short.stacks["0,0"] = stack
    board_short.markers["1,0"] = MarkerInfo(
        position=Position(x=1, y=0, z=-1), player=2, type="regular"
    )

    assert _region_signature(find_disconnected_regions_fast(board_cube, 1)) == _region_signature(
        find_disconnected_regions_fast(board_short, 1)
    )


def test_region_cache_returns_caller_owned_spaces_and_invalidates_on_change(monkeypatch) -> None:
    cache = RegionCache()
    board = BoardState(type=BoardType.SQUARE8, size=8)
    board.stacks["0,0"] = RingStack(
        position=Position(x=0, y=0), rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )
    board.stacks["7,7"] = RingStack(
        position=Position(x=7, y=7), rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
    )
    board.collapsed_spaces = {"0,1": 1, "1,0": 1}

    first = find_disconnected_regions_fast(board, 1, cache=cache)
    expected = _region_signature(first)
    assert expected
    # Mutate returned list in-place; cached geometry and RegionCache must remain intact.
    first[0].spaces.clear()

    second = find_disconnected_regions_fast(board, 1, cache=cache)
    assert _region_signature(second) == expected

    # Mutate board (add a marker): cache key must invalidate and reflect new regions.
    board.markers["6,7"] = MarkerInfo(position=Position(x=6, y=7), player=1, type="regular")
    board.markers["7,6"] = MarkerInfo(position=Position(x=7, y=6), player=1, type="regular")
    third = find_disconnected_regions_fast(board, 1, cache=cache)
    slow = _slow_find_regions(monkeypatch, board, 1)
    assert _region_signature(third) == _region_signature(slow)


def test_fast_matches_slow_on_square19_and_hexagonal(monkeypatch) -> None:
    for board_type, size, s1, s2, collapsed in (
        (
            BoardType.SQUARE19,
            19,
            (Position(x=0, y=0), "0,0"),
            (Position(x=10, y=10), "10,10"),
            {"0,1": 1, "1,0": 1},
        ),
        (
            BoardType.HEXAGONAL,
            25,
            (Position(x=0, y=0, z=0), "0,0,0"),
            (Position(x=5, y=0, z=-5), "5,0,-5"),
            {"1,0,-1": 1, "1,-1,0": 1, "0,-1,1": 1, "-1,0,1": 1, "-1,1,0": 1, "0,1,-1": 1},
        ),
    ):
        board = BoardState(type=board_type, size=size)
        board.stacks[s1[1]] = RingStack(
            position=s1[0], rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
        )
        board.stacks[s2[1]] = RingStack(
            position=s2[0], rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
        )
        board.collapsed_spaces = collapsed
        fast = find_disconnected_regions_fast(board, 1)
        slow = _slow_find_regions(monkeypatch, board, 1)
        assert _region_signature(fast) == _region_signature(slow)
