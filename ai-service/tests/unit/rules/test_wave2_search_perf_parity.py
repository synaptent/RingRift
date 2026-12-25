"""Parity and regression tests for Wave 2 search geometry, capture, and prior caching."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.ai.canonical_move_encoding import get_encoder_for_board
from app.ai.legal_priors import _policy_index_cache, project_policy
from app.ai.neural_net import NeuralNetAI, get_policy_size_for_board
from app.board_manager import _movement_rays
from app.game_engine import GameEngine
from app.models import BoardType, MarkerInfo, Position, RingStack
from app.rules.capture_chain import enumerate_capture_moves_py
from app.rules.geometry import BoardGeometry
from app.training.initial_state import create_initial_state


def test_board_geometry_adjacent_returns_fresh_list_across_boards() -> None:
    BoardGeometry._adjacent.cache_clear()
    for board_type, size, pos, expected_len in (
        (BoardType.SQUARE8, 8, Position(x=0, y=0), 3),
        (BoardType.SQUARE8, 8, Position(x=3, y=3), 8),
        (BoardType.HEX8, 9, Position(x=0, y=0, z=0), 6),
        (BoardType.HEX8, 9, Position(x=4, y=0, z=-4), 3),
    ):
        first = BoardGeometry.get_adjacent_positions(pos, board_type, size)
        assert len(first) == expected_len
        snapshot = list(first)
        first.clear()  # Mutate caller list; cache must stay intact.
        second = BoardGeometry.get_adjacent_positions(pos, board_type, size)
        assert second == snapshot


def test_square_feature_neighbor_cache_reads_live_board_contents() -> None:
    nn = NeuralNetAI.__new__(NeuralNetAI)
    nn.feature_version = 2
    nn.history_length = 3
    nn.board_size = 8
    nn._hex_encoder = None
    nn._feature_cache = None
    nn.model = None

    state = create_initial_state(BoardType.SQUARE8, 2)
    center = Position(x=3, y=3)
    nbr = Position(x=3, y=4)
    state.board.stacks[center.to_key()] = RingStack(
        position=center, rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )
    f_open, _ = nn._extract_features(state)

    # Occupy an adjacent cell with a collapsed space -> center liberties must drop.
    state_blocked = state.model_copy(deep=True)
    state_blocked.board.collapsed_spaces[nbr.to_key()] = 2
    f_blocked, _ = nn._extract_features(state_blocked)
    assert f_blocked[6, 3, 3] < f_open[6, 3, 3]

    # Add two same-color adjacent markers -> marker line potential must increase.
    state_markers = state.model_copy(deep=True)
    state_markers.board.markers["1,1"] = MarkerInfo(player=1, position=Position(x=1, y=1), type="regular")
    f_one_marker, _ = nn._extract_features(state_markers)
    state_two_markers = state_markers.model_copy(deep=True)
    state_two_markers.board.markers["1,2"] = MarkerInfo(player=1, position=Position(x=1, y=2), type="regular")
    f_two_markers, _ = nn._extract_features(state_two_markers)
    assert f_two_markers[8, 1, 1] > f_one_marker[8, 1, 1]


def test_capture_enumeration_movement_rays_respects_hex_keys_and_blockers() -> None:
    _movement_rays.cache_clear()
    state = create_initial_state(BoardType.HEX8, 2)
    origin = Position(x=0, y=0, z=0)
    target = Position(x=1, y=0, z=-1)
    blocker = Position(x=3, y=0, z=-3)

    state.board.stacks[origin.to_key()] = RingStack(
        position=origin, rings=[1, 1], stackHeight=2, capHeight=2, controllingPlayer=1
    )
    # Store target under abbreviated "x,y" hex key format to verify alternate lookup.
    state.board.stacks["1,0"] = RingStack(
        position=target, rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
    )
    # Place a blocking collapsed space at (3,0,-3) so landing stops at (2,0,-2).
    state.board.collapsed_spaces[blocker.to_key()] = 2

    moves = enumerate_capture_moves_py(state, 1, origin, kind="initial")
    landings = [(m.capture_target.to_key(), m.to.to_key()) for m in moves]
    assert landings == [("1,0,-1", "2,0,-2")]

    # If target cap height exceeds attacker cap height, ray is blocked with 0 captures.
    tall_state = state.model_copy(deep=True)
    tall_state.board.stacks["1,0"] = RingStack(
        position=target, rings=[2, 2, 2], stackHeight=3, capHeight=3, controllingPlayer=2
    )
    assert enumerate_capture_moves_py(tall_state, 1, origin, kind="initial") == []


def test_legal_priors_canonical_cache_matches_uncached_and_respects_monkeypatch(monkeypatch) -> None:
    _policy_index_cache.cache_clear()

    # 1. Hex8 canonical ActionEncoderHex cold vs warm parity.
    hx_state = create_initial_state(BoardType.HEX8, 2)
    hx_moves = GameEngine.get_valid_moves(hx_state, 1)
    hx_enc = get_encoder_for_board(BoardType.HEX8)
    hx_row = np.linspace(1.0, 2.0, hx_enc.policy_size, dtype=np.float32)
    hx_row /= hx_row.sum()

    cold_hx = project_policy(hx_row, hx_moves, hx_state.board, None, minimum=0.0, hex_encoder=True)
    warm_hx = project_policy(hx_row, hx_moves, hx_state.board, None, minimum=0.0, hex_encoder=True)
    assert cold_hx.source == "network"
    assert warm_hx.source == "network"
    assert np.array_equal(cold_hx.probabilities, warm_hx.probabilities)
    assert cold_hx.legal_mass == pytest.approx(warm_hx.legal_mass)

    # 2. Square8 canonical NeuralNetAI cold vs warm parity + monkeypatch bypass.
    sq_state = create_initial_state(BoardType.SQUARE8, 2)
    sq_moves = GameEngine.get_valid_moves(sq_state, 1)[:12]
    sq_width = get_policy_size_for_board(BoardType.SQUARE8)
    nn = NeuralNetAI.__new__(NeuralNetAI)
    nn.board_size = 8
    nn.model = SimpleNamespace(policy_size=sq_width)
    sq_row = np.linspace(1.0, 3.0, sq_width, dtype=np.float32)
    sq_row /= sq_row.sum()

    cold_sq = project_policy(sq_row, sq_moves, sq_state.board, nn, minimum=0.0, hex_encoder=False)
    warm_sq = project_policy(sq_row, sq_moves, sq_state.board, nn, minimum=0.0, hex_encoder=False)
    assert cold_sq.source == "network"
    assert warm_sq.source == "network"
    assert np.array_equal(cold_sq.probabilities, warm_sq.probabilities)

    # Monkeypatching encode_move on the instance must bypass the cache immediately.
    monkeypatch.setattr(nn, "encode_move", lambda m, b: 0 if m is sq_moves[0] else 1)
    custom_row = np.zeros(sq_width, dtype=np.float32)
    custom_row[0] = 0.8
    custom_row[1] = 0.2
    patched_sq = project_policy(custom_row, sq_moves[:2], sq_state.board, nn, hex_encoder=False)
    assert patched_sq.source == "network"
    assert patched_sq.probabilities == pytest.approx([0.8, 0.2])
