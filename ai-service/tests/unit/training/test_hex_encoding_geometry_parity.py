"""Parity tests for cached hex feature geometry in HexStateEncoder."""

from __future__ import annotations

import numpy as np

from app.game_engine import GameEngine
from app.models import BoardType, MarkerInfo, Position, RingStack
from app.rules.geometry import BoardGeometry
from app.training.encoding import HexStateEncoder, _hex_feature_cell, _pos_from_key
from app.training.initial_state import create_initial_state


def _reference_encode_spatial(encoder: HexStateEncoder, state) -> np.ndarray:
    """Uncached reference implementation of HexStateEncoder spatial channels."""
    features = np.zeros(
        (encoder.NUM_CHANNELS, encoder.board_size, encoder.board_size),
        dtype=np.float32,
    )
    board = state.board
    current_player = state.current_player

    for pos_key, stack in board.stacks.items():
        pos = _pos_from_key(pos_key)
        coords = encoder.encode_position(pos, board)
        if coords is None:
            continue
        cx, cy = coords
        val = min(stack.stack_height / 5.0, 1.0)
        features[0 if stack.controlling_player == current_player else 1, cy, cx] = val

        liberties = 0
        for npos in BoardGeometry.get_adjacent_positions(pos, board.type, board.size):
            if not BoardGeometry.is_within_bounds(npos, board.type, board.size):
                continue
            n_key = npos.to_key()
            if n_key not in board.stacks and n_key not in board.collapsed_spaces:
                liberties += 1
        features[6 if stack.controlling_player == current_player else 7, cy, cx] = min(
            liberties / 6.0, 1.0
        )

    for pos_key, marker in board.markers.items():
        pos = _pos_from_key(pos_key)
        coords = encoder.encode_position(pos, board)
        if coords is None:
            continue
        cx, cy = coords
        features[2 if marker.player == current_player else 3, cy, cx] = 1.0

        neighbor_count = 0
        for npos in BoardGeometry.get_adjacent_positions(pos, board.type, board.size):
            if not BoardGeometry.is_within_bounds(npos, board.type, board.size):
                continue
            other = board.markers.get(npos.to_key())
            if other is not None and other.player == marker.player:
                neighbor_count += 1
        features[8 if marker.player == current_player else 9, cy, cx] = min(
            neighbor_count / 3.0, 1.0
        )

    for pos_key, owner in board.collapsed_spaces.items():
        pos = _pos_from_key(pos_key)
        coords = encoder.encode_position(pos, board)
        if coords is None:
            continue
        cx, cy = coords
        features[4 if owner == current_player else 5, cy, cx] = 1.0

    return features


def test_hex_feature_encoder_matches_reference_across_game_and_live_mutations() -> None:
    _hex_feature_cell.cache_clear()
    encoder = HexStateEncoder(board_size=9)
    state = create_initial_state(BoardType.HEX8, 2)

    for step in range(14):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            mv = legal[(step * 5) % len(legal)]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            mv = GameEngine.synthesize_bookkeeping_move(req, state)
        state = GameEngine.apply_move(state, mv, trace_mode=True)

        actual, _ = encoder.encode_state(state)
        expected = _reference_encode_spatial(encoder, state)
        assert np.array_equal(actual, expected)

    # Verify cached cell geometry never retains stale board contents when
    # stacks, markers, and collapsed spaces change at the exact same cells.
    origin = Position(x=0, y=0, z=0)
    adj = Position(x=1, y=0, z=-1)
    mutated = state.model_copy(deep=True)
    mutated.board.stacks[origin.to_key()] = RingStack(
        position=origin, rings=[1, 2], stackHeight=2, capHeight=1, controllingPlayer=2
    )
    mutated.board.markers[adj.to_key()] = MarkerInfo(
        player=1, position=adj, type="regular"
    )
    mutated.board.collapsed_spaces["-1,0,1"] = 1

    actual_mut, _ = encoder.encode_state(mutated)
    expected_mut = _reference_encode_spatial(encoder, mutated)
    assert np.array_equal(actual_mut, expected_mut)
