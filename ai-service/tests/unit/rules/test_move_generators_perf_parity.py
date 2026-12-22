"""Parity, bug-regression, and optimization tests for canonical move generators.

Covers:
1. RED->GREEN regression for MovementGenerator hex `_is_path_clear` bug:
   previously omitted `z` coordinate when constructing intermediate Position
   keys, allowing height>=2 stacks on HEX8 and HEXAGONAL to teleport over
   blocking stacks and collapsed spaces (diverging from GameEngine).
2. RED->GREEN regression for CaptureGenerator ignoring `limit` during
   CHAIN_CAPTURE phase.
3. Exact ordered Move-list parity and golden SHA256 digests across
   square8 (2p/4p), hex8 (2p), square19 (2p), and hexagonal (2p) for
   MovementGenerator, CaptureGenerator, PlacementGenerator, and
   short_landing_height.
4. Monkeypatch safety for BoardManager and capture_chain helpers.
"""

from __future__ import annotations

import hashlib

import pytest

from app.board_manager import BoardManager
from app.game_engine import GameEngine
from app.models import (
    BoardType,
    ChainCaptureState,
    GamePhase,
    GameState,
    Move,
    MoveType,
    Position,
    RingStack,
)
from app.rules.generators import capture as capture_mod
from app.rules.generators.capture import CaptureGenerator
from app.rules.generators.movement import MovementGenerator
from app.rules.generators.placement import PlacementGenerator, short_landing_height
from app.training.initial_state import create_initial_state


def _play_seeded_trajectory(bt: BoardType, num_players: int, n_moves: int) -> GameState:
    st = create_initial_state(board_type=bt, num_players=num_players)
    for i in range(n_moves):
        moves = GameEngine.get_valid_moves(st, st.current_player)
        if not moves:
            req = GameEngine.get_phase_requirement(st, st.current_player)
            if req is not None:
                m = GameEngine.synthesize_bookkeeping_move(req, st)
                st = GameEngine.apply_move(st, m, trace_mode=True)
                continue
            break
        m = moves[(i * 13 + 5) % len(moves)]
        st = GameEngine.apply_move(st, m, trace_mode=True)
    return st


def _moves_sha(moves: list[Move]) -> str:
    h = hashlib.sha256()
    for m in moves:
        fp = m.from_pos.to_key() if m.from_pos else ""
        tp = m.to.to_key() if m.to else ""
        ct = m.capture_target.to_key() if m.capture_target else ""
        h.update(
            f"{m.type.value}|{m.player}|{fp}|{tp}|{ct}|{m.placement_count}|{m.move_number};".encode()
        )
    return h.hexdigest()[:16]


# =============================================================================
# 1. RED->GREEN Bug Regressions
# =============================================================================


@pytest.mark.parametrize("board_type", [BoardType.HEX8, BoardType.HEXAGONAL])
def test_movement_generator_hex_does_not_jump_over_blockers(board_type: BoardType) -> None:
    """Height>=2 stacks on hex boards must not jump over stacks or collapsed spaces."""
    st = create_initial_state(board_type=board_type, num_players=2)
    origin = Position(x=0, y=0, z=0)
    st.board.stacks["0,0,0"] = RingStack(
        position=origin, rings=[1, 1], stackHeight=2, capHeight=2, controllingPlayer=1
    )
    # Blocking stack at (1, 0, -1) along East axis
    st.board.stacks["1,0,-1"] = RingStack(
        position=Position(x=1, y=0, z=-1), rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
    )
    # Blocking collapsed space at (0, 1, -1) along Southeast/South-like axis
    st.board.collapsed_spaces["0,1,-1"] = 2

    mg = MovementGenerator()
    # Direct _is_path_clear checks must detect hex blockers
    assert not mg._is_path_clear(st.board, origin, Position(x=2, y=0, z=-2))
    assert not mg._is_path_clear(st.board, origin, Position(x=0, y=2, z=-2))
    assert mg._is_path_clear(st.board, origin, Position(x=-2, y=2, z=0))

    mg_moves = mg.generate(st, 1)
    ge_moves = GameEngine._get_movement_moves(st, 1)
    mg_pairs = {(m.from_pos.to_key(), m.to.to_key()) for m in mg_moves}
    ge_pairs = {(m.from_pos.to_key(), m.to.to_key()) for m in ge_moves}
    assert ("0,0,0", "2,0,-2") not in mg_pairs
    assert ("0,0,0", "0,2,-2") not in mg_pairs
    assert mg_pairs == ge_pairs


def test_capture_generator_respects_limit_during_chain_capture() -> None:
    """CaptureGenerator.generate(..., limit=1) must honor limit in CHAIN_CAPTURE phase."""
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    origin = Position(x=3, y=3)
    st.board.stacks["3,3"] = RingStack(
        position=origin, rings=[1, 1], stackHeight=2, capHeight=2, controllingPlayer=1
    )
    # Target at (3, 4) -> multiple landing cells (3, 5), (3, 6), (3, 7)
    st.board.stacks["3,4"] = RingStack(
        position=Position(x=3, y=4), rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
    )
    st.current_phase = GamePhase.CHAIN_CAPTURE
    st.chain_capture_state = ChainCaptureState(
        player_number=1,
        start_position=origin,
        current_position=origin,
        segments=[],
        availableMoves=[],
        visitedPositions=[],
    )

    cg = CaptureGenerator()
    all_cont = cg.generate(st, 1)
    assert len(all_cont) >= 2
    limited = cg.generate(st, 1, limit=1)
    assert len(limited) == 1
    assert limited[0] == all_cont[0]


# =============================================================================
# 2. Exact Ordered Move-List & Golden SHA256 Parity Across All Board Types
# =============================================================================


@pytest.mark.parametrize(
    ("name", "board_type", "num_players", "n_moves", "exp_cg_sha", "exp_pg_sha"),
    [
        ("sq8_2p_mid", BoardType.SQUARE8, 2, 120, "d81df3d7682afb98", "e3b0c44298fc1c14"),
        ("sq8_4p_mid", BoardType.SQUARE8, 4, 120, "1521c5168cdd967a", "e3b0c44298fc1c14"),
        ("hex8_2p_mid", BoardType.HEX8, 2, 120, "adb9b20c272001da", "e3b0c44298fc1c14"),
        ("sq19_2p_mid", BoardType.SQUARE19, 2, 120, "e3b0c44298fc1c14", "0b45169679100d62"),
        ("hex_2p_mid", BoardType.HEXAGONAL, 2, 120, "b179417c3617751a", "2705ce6e1b49b7fa"),
    ],
    ids=["sq8_2p", "sq8_4p", "hex8_2p", "sq19_2p", "hex_2p"],
)
def test_generators_exact_parity_across_all_canonical_boards(
    name: str,
    board_type: BoardType,
    num_players: int,
    n_moves: int,
    exp_cg_sha: str,
    exp_pg_sha: str,
) -> None:
    """MovementGenerator matches GameEngine; Capture & Placement match golden SHA256."""
    st = _play_seeded_trajectory(board_type, num_players, n_moves)
    st_free = st.model_copy(update={"must_move_from_stack_key": None})

    mg = MovementGenerator()
    cg = CaptureGenerator()
    pg = PlacementGenerator()

    # MovementGenerator must now match GameEngine._get_movement_moves on ALL boards
    # (including hex8 and hexagonal where origin/main diverged!)
    mg_moves = mg.generate(st_free, 1)
    ge_moves = GameEngine._get_movement_moves(st_free, 1)
    assert _moves_sha(mg_moves) == _moves_sha(ge_moves), f"Movement mismatch on {name}"

    # Verify must_move_from_stack_key filtering matches ignore_must_move_key=False
    if st_free.board.stacks:
        first_key = next(
            (k for k, s in st_free.board.stacks.items() if s.controlling_player == 1),
            None,
        )
        if first_key is not None:
            st_constrained = st_free.model_copy(update={"must_move_from_stack_key": first_key})
            con_moves = mg.generate(st_constrained, 1)
            expected_con = [m for m in mg_moves if m.from_pos and m.from_pos.to_key() == first_key]
            assert _moves_sha(con_moves) == _moves_sha(expected_con)

    # CaptureGenerator golden SHA256 & limit=1 parity
    cg_moves = cg.generate(st_free, 1)
    assert _moves_sha(cg_moves) == exp_cg_sha
    assert cg.has_any_capture(st_free, 1) == (len(cg_moves) > 0)
    if cg_moves:
        assert cg.generate(st_free, 1, limit=1) == cg_moves[:1]

    # PlacementGenerator golden SHA256
    pg_moves = pg.generate(st_free, 1)
    assert _moves_sha(pg_moves) == exp_pg_sha


@pytest.mark.parametrize(
    ("board_type", "size"),
    [
        (BoardType.SQUARE8, 8),
        (BoardType.SQUARE19, 19),
        (BoardType.HEX8, 9),
        (BoardType.HEXAGONAL, 25),
    ],
)
def test_short_landing_height_exact_parity_square_and_hex(
    board_type: BoardType, size: int
) -> None:
    """short_landing_height handles blocked keys (including hex 2D alias keys) accurately."""
    if board_type in (BoardType.SQUARE8, BoardType.SQUARE19):
        origin = Position(x=3, y=3)
        assert short_landing_height(board_type, size, origin, set()) == 3
        # Block all 8 neighbors at distance 1 -> height 0
        blocked_d1 = {
            f"{3 + dx},{3 + dy}"
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if not (dx == 0 and dy == 0)
        }
        assert short_landing_height(board_type, size, origin, blocked_d1) == 0
        # Open one neighbor at distance 1, block distance 2 on that ray -> height 1
        blocked_d1.remove("4,3")
        blocked_d1.add("5,3")
        assert short_landing_height(board_type, size, origin, blocked_d1) == 1
    else:
        origin = Position(x=0, y=0, z=0)
        assert short_landing_height(board_type, size, origin, set()) == 3
        # Block all 6 hex neighbors using legacy 2D x,y keys -> height 0
        hex_dirs = [(1, 0, -1), (1, -1, 0), (0, -1, 1), (-1, 0, 1), (-1, 1, 0), (0, 1, -1)]
        blocked_2d = {f"{dx},{dy}" for dx, dy, _dz in hex_dirs}
        assert short_landing_height(board_type, size, origin, blocked_2d) == 0


def test_capture_and_movement_respect_monkeypatches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Monkeypatching BoardManager or enumerate_capture_moves_py bypasses fast paths cleanly."""
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    st.board.stacks["3,3"] = RingStack(
        position=Position(x=3, y=3), rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )

    # 1. CaptureGenerator: monkeypatch enumerate_capture_moves_py even with only 1 stack
    sentinel = Move(
        id="mock-cap",
        type=MoveType.OVERTAKING_CAPTURE,
        player=1,
        from_pos=Position(x=3, y=3),
        to=Position(x=5, y=3),
        captureTarget=Position(x=4, y=3),
        timestamp=st.last_move_at,
        thinkTime=0,
        moveNumber=1,
    )
    monkeypatch.setattr(
        capture_mod, "enumerate_capture_moves_py", lambda *_a, **_kw: [sentinel]
    )
    assert CaptureGenerator().generate(st, 1) == [sentinel]

    # 2. MovementGenerator: monkeypatch BoardManager.is_collapsed_space to block everything
    monkeypatch.setattr(BoardManager, "is_collapsed_space", staticmethod(lambda _p, _b: True))
    assert MovementGenerator().generate(st, 1) == []
