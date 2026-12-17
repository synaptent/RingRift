"""RR-CANON-R145 step 2: border-only marker collapse.

When a disconnected region R is processed, only the markers of the single
border colour B that lie on the border of R collapse. The border is the set
of cells territory-adjacent to R (Von Neumann on square boards, hex
adjacency on hex8 and hexagonal). Markers further along a chain, markers
that touch the border only diagonally, and markers of other colours stay.

Mirrors tests/unit/territoryBorders.canonicalR145.test.ts. These cases
failed on the pre-Dec-2026 helper, which flood-filled from the border across
every Moore-adjacent marker of any colour on square and hex8 boards.
"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from app.board_manager import BoardManager  # noqa: E402
from app.game_engine import GameEngine  # noqa: E402
from app.models import (  # noqa: E402
    BoardState,
    BoardType,
    GamePhase,
    MarkerInfo,
    Player,
    Position,
    RingStack,
)
from app.rules.mutators.territory import TerritoryMutator  # noqa: E402
from tests.rules.helpers import _make_base_game_state  # noqa: E402


def _p(x: int, y: int, z: int | None = None) -> Position:
    return Position(x=x, y=y, z=z)


def _keys(ps) -> list[str]:
    return sorted(p.to_key() for p in ps)


def _state(board_type: BoardType, size: int):
    state = _make_base_game_state()
    state.board = BoardState(type=board_type, size=size)
    state.board_type = board_type
    state.players.append(
        Player(
            id="p3",
            username="p3",
            type="human",
            playerNumber=3,
            isReady=True,
            timeRemaining=60,
            aiDifficulty=None,
            ringsInHand=18,
            eliminatedRings=0,
            territorySpaces=0,
        )
    )
    state.max_players = 3
    state.current_phase = GamePhase.TERRITORY_PROCESSING
    state.current_player = 1
    state.territory_victory_threshold = 1000
    return state


def _marker(state, pos: Position, player: int) -> None:
    state.board.markers[pos.to_key()] = MarkerInfo(
        player=player, position=pos, type="regular"
    )


def _stack(state, pos: Position, player: int, height: int = 1) -> None:
    state.board.stacks[pos.to_key()] = RingStack(
        position=pos,
        rings=[player] * height,
        stackHeight=height,
        capHeight=height,
        controllingPlayer=player,
    )


def _claim(state, region_spaces: list[Position]):
    """Claim the region via GameEngine and TerritoryMutator; both must agree."""
    want = _keys(region_spaces)
    regions = BoardManager.find_disconnected_regions(state.board, 1)
    region = next(r for r in regions if _keys(r.spaces) == want)

    moves = GameEngine._get_territory_processing_moves(state, 1)
    move = next(
        m
        for m in moves
        if m.disconnected_regions
        and _keys(m.disconnected_regions[0].spaces) == want
    )
    engine_next = GameEngine.apply_move(state, move)
    mutated = state.model_copy(deep=True)
    TerritoryMutator().apply(mutated, move)

    assert mutated.board.collapsed_spaces == engine_next.board.collapsed_spaces
    assert mutated.board.markers == engine_next.board.markers
    return region, mutated


def test_square8_corner_region_collapses_two_border_markers_only() -> None:
    state = _state(BoardType.SQUARE8, 8)
    _marker(state, _p(1, 0), 2)
    _marker(state, _p(0, 1), 2)
    for x in range(2, 8):
        _marker(state, _p(x, 0), 2)
    _marker(state, _p(2, 1), 3)
    _marker(state, _p(5, 5), 1)
    _stack(state, _p(6, 6), 1, 2)
    _stack(state, _p(6, 3), 2)
    _stack(state, _p(3, 6), 3)

    region_spaces = [_p(0, 0)]
    border = BoardManager.get_border_marker_positions(region_spaces, state.board)
    assert _keys(border) == _keys([_p(1, 0), _p(0, 1)])

    _, after = _claim(state, region_spaces)
    assert len(after.board.collapsed_spaces) == 3
    p1 = next(p for p in after.players if p.player_number == 1)
    assert p1.territory_spaces == 3
    for x in range(2, 8):
        assert after.board.markers[_p(x, 0).to_key()].player == 2
    assert after.board.markers[_p(2, 1).to_key()].player == 3


def test_square8_ring_corners_are_not_border() -> None:
    state = _state(BoardType.SQUARE8, 8)
    block = [_p(2, 2), _p(3, 2), _p(2, 3), _p(3, 3)]
    border = [
        _p(2, 1), _p(3, 1), _p(1, 2), _p(4, 2),
        _p(1, 3), _p(4, 3), _p(2, 4), _p(3, 4),
    ]
    corners = [_p(1, 1), _p(4, 1), _p(1, 4), _p(4, 4)]
    for p in border + corners:
        _marker(state, p, 1)
    for p in block:
        _stack(state, p, 2)
    _stack(state, _p(7, 7), 1, 2)
    _stack(state, _p(6, 7), 3)

    got = BoardManager.get_border_marker_positions(block, state.board)
    assert _keys(got) == _keys(border)

    _, after = _claim(state, block)
    assert len(after.board.collapsed_spaces) == 4 + 8
    for c in corners:
        assert c.to_key() not in after.board.collapsed_spaces
        assert after.board.markers[c.to_key()].player == 1


HEX_RING = [
    _p(1, 0, -1), _p(1, -1, 0), _p(0, -1, 1),
    _p(-1, 0, 1), _p(-1, 1, 0), _p(0, 1, -1),
]


@pytest.mark.parametrize(
    "board_type,size", [(BoardType.HEX8, 9), (BoardType.HEXAGONAL, 25)]
)
def test_hex_single_cell_region_collapses_exactly_six(board_type, size) -> None:
    state = _state(board_type, size)
    for p in HEX_RING:
        _marker(state, p, 2)
    # Hex-adjacent to the ring but not to the region; the old hex8 path
    # reached both via square-Moore steps on hex coordinates.
    _marker(state, _p(2, 0, -2), 2)
    _marker(state, _p(1, 1, -2), 3)
    _stack(state, _p(-3, 3, 0), 1, 2)
    _stack(state, _p(3, -3, 0), 2)
    _stack(state, _p(0, 3, -3), 3)

    region_spaces = [_p(0, 0, 0)]
    got = BoardManager.get_border_marker_positions(region_spaces, state.board)
    assert _keys(got) == _keys(HEX_RING)

    _, after = _claim(state, region_spaces)
    assert len(after.board.collapsed_spaces) == 7
    assert after.board.markers[_p(2, 0, -2).to_key()].player == 2
    assert after.board.markers[_p(1, 1, -2).to_key()].player == 3


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize(
    "inside,outside,allowed",
    [([], 1, True), ([2, 3], 1, True), ([1, 2], 1, False), ([1], 2, False)],
)
def test_collapsed_island_checks_active_colors_and_outside_cost(
    monkeypatch, fast, inside, outside, allowed
):
    monkeypatch.setattr("app.board_manager.USE_FAST_TERRITORY", fast)
    GameEngine.clear_cache()
    state = _state(BoardType.SQUARE8, 8)
    for key in ("0,1", "1,1", "2,0"):
        state.board.collapsed_spaces[key] = 1
    for x, player in enumerate(inside):
        _stack(state, _p(x, 0), player)
    _stack(state, _p(5, 5), outside)
    moves = GameEngine._get_territory_processing_moves(state, 1)
    options = [
        m for m in moves
        if m.disconnected_regions
        and _keys(m.disconnected_regions[0].spaces) == ["0,0", "1,0"]
    ]
    assert len(options) == int(allowed)
    if allowed:
        assert options[0].disconnected_regions[0].controlling_player == 1
        assert any(m.type.value == "skip_territory_processing" for m in moves)
        _, after = _claim(state, [_p(0, 0), _p(1, 0)])
        assert after.board.collapsed_spaces["0,0"] == 1
        assert after.board.collapsed_spaces["1,0"] == 1
        assert after.board.stacks["5,5"].rings == [1]
