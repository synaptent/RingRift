"""Bit-exact float32 parity tests for NNUE V3 feature extraction and forward_single."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from app.ai.nnue import (
    FEATURE_DIMS,
    FEATURE_PLANES,
    GLOBAL_FEATURES,
    RingRiftNNUE,
    _compute_line_length,
    _pos_to_index,
    _rotate_player_perspective,
    extract_features_from_gamestate,
    extract_features_from_mutable,
    get_board_size,
)
from app.game_engine import GameEngine
from app.models import BoardType, MarkerInfo, Position, RingStack, Territory
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def _reference_extract_v3(state, player_number: int) -> np.ndarray:
    """Uncached reference implementation of extract_features_from_gamestate."""
    board = state.board
    board_type = board.type
    board_size = get_board_size(board_type)
    num_positions = board_size * board_size
    num_players = len(state.players) if hasattr(state, "players") else 2

    features = np.zeros(num_positions * FEATURE_PLANES, dtype=np.float32)
    stacks_by_pos: dict[str, tuple[int, int, int]] = {}

    for pos_key, ring_stack in (board.stacks or {}).items():
        parts = pos_key.split(",")
        if len(parts) < 2:
            continue
        x, y = int(parts[0]), int(parts[1])
        z = int(parts[2]) if len(parts) == 3 else None
        idx = _pos_to_index(Position(x=x, y=y, z=z), board_size, board_type)
        if not (0 <= idx < num_positions):
            continue
        for ring_owner in getattr(ring_stack, "rings", []):
            if 1 <= ring_owner <= 4:
                rot = _rotate_player_perspective(ring_owner, player_number, num_players)
                features[(rot - 1) * num_positions + idx] = 1.0
        owner = getattr(ring_stack, "controlling_player", 0)
        height = getattr(ring_stack, "stack_height", 0)
        cap_height = getattr(ring_stack, "cap_height", 0)
        if 1 <= owner <= 4 and height > 0:
            rot = _rotate_player_perspective(owner, player_number, num_players)
            features[(4 + rot - 1) * num_positions + idx] = min(height / 5.0, 1.0)
            features[(16 + rot - 1) * num_positions + idx] = min(cap_height / 5.0, 1.0)
            stacks_by_pos[pos_key] = (owner, height, cap_height)

    for territory in (board.territories or {}).values():
        pnum = getattr(territory, "player", 0)
        if 1 <= pnum <= 4:
            rot = _rotate_player_perspective(pnum, player_number, num_players)
            for pos in (getattr(territory, "spaces", None) or []):
                idx = _pos_to_index(pos, board_size, board_type)
                if 0 <= idx < num_positions:
                    features[(8 + rot - 1) * num_positions + idx] = 1.0

    markers = getattr(board, "markers", None) or {}
    marker_count = 0
    line_directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
    for pos_key, marker in markers.items():
        parts = pos_key.split(",")
        if len(parts) < 2:
            continue
        x, y = int(parts[0]), int(parts[1])
        z = int(parts[2]) if len(parts) == 3 else None
        idx = _pos_to_index(Position(x=x, y=y, z=z), board_size, board_type)
        marker_owner = getattr(marker, "player", 0)
        if 0 <= idx < num_positions and 1 <= marker_owner <= 4:
            marker_count += 1
            rot = _rotate_player_perspective(marker_owner, player_number, num_players)
            features[(12 + rot - 1) * num_positions + idx] = 1.0
            if rot == 1:
                for dir_idx, (dx, dy) in enumerate(line_directions):
                    line_len = _compute_line_length(markers, pos_key, marker_owner, dx, dy, board_size)
                    slot = (20 + dir_idx) * num_positions + idx
                    features[slot] = max(features[slot], min(line_len / 5.0, 1.0))

    for pos_key, (owner, _height, cap_height) in stacks_by_pos.items():
        parts = pos_key.split(",")
        if len(parts) < 2:
            continue
        x, y = int(parts[0]), int(parts[1])
        idx = y * board_size + x
        if idx < 0 or idx >= num_positions:
            continue
        rot_owner = _rotate_player_perspective(owner, player_number, num_players)
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]:
            neighbor_key = f"{x + dx},{y + dy}"
            if neighbor_key in stacks_by_pos:
                n_owner, _n_h, n_cap = stacks_by_pos[neighbor_key]
                if n_owner != owner and rot_owner == 1:
                    if n_cap >= cap_height:
                        features[24 * num_positions + idx] = max(
                            features[24 * num_positions + idx],
                            min((n_cap - cap_height + 1) / 5.0, 1.0),
                        )
                    if cap_height >= n_cap:
                        features[25 * num_positions + idx] = max(
                            features[25 * num_positions + idx],
                            min((cap_height - n_cap + 1) / 5.0, 1.0),
                        )

    global_features = np.zeros(GLOBAL_FEATURES, dtype=np.float32)
    initial_rings = 18 if num_players == 2 else (12 if num_players == 3 else 9)
    total_rings_remaining = 0
    for p in range(1, min(num_players + 1, 5)):
        rot = _rotate_player_perspective(p, player_number, num_players)
        pdata = state.players[p - 1] if p <= len(state.players) else None
        rings_in_hand = getattr(pdata, "rings_in_hand", initial_rings) if pdata else initial_rings
        global_features[rot - 1] = rings_in_hand / initial_rings
        total_rings_remaining += rings_in_hand

    global_features[4] = 1.0
    victory_threshold = 3 if num_players == 2 else (2 if num_players <= 3 else 1)
    for p in range(1, min(num_players + 1, 5)):
        rot = _rotate_player_perspective(p, player_number, num_players)
        pdata = state.players[p - 1] if p <= len(state.players) else None
        elim = getattr(pdata, "eliminated_rings", 0) if pdata else 0
        terr = getattr(pdata, "territory_spaces", 0) if pdata else 0
        global_features[12 + rot - 1] = min(elim / 5.0, 1.0)
        global_features[16 + rot - 1] = min(terr / (victory_threshold * 2), 1.0)
        prox = max(terr / victory_threshold, elim / 12)
        global_features[20 + rot - 1] = min(prox, 1.0)
        rings_in_hand = getattr(pdata, "rings_in_hand", 0) if pdata else 0
        if total_rings_remaining > 0:
            global_features[27 + rot - 1] = rings_in_hand / total_rings_remaining

    global_features[24] = len(stacks_by_pos) / num_positions
    global_features[25] = marker_count / num_positions
    global_features[26] = 0.0
    return np.concatenate([features, global_features])


@pytest.mark.parametrize(
    "board_type,num_players,plies",
    [
        (BoardType.SQUARE8, 2, 16),
        (BoardType.SQUARE8, 4, 20),
        (BoardType.HEX8, 2, 16),
        (BoardType.HEX8, 3, 18),
        (BoardType.SQUARE19, 2, 12),
        (BoardType.HEXAGONAL, 2, 12),
    ],
)
def test_nnue_v3_immutable_and_mutable_bit_exact_parity(
    board_type: BoardType,
    num_players: int,
    plies: int,
) -> None:
    state = create_initial_state(board_type, num_players)
    for step in range(plies):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            mv = legal[(step * 7 + 1) % len(legal)]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            if req is None:
                break
            mv = GameEngine.synthesize_bookkeeping_move(req, state)
        state = GameEngine.apply_move(state, mv, trace_mode=True)

    mutable = MutableGameState.from_immutable(state)
    for player in range(1, num_players + 1):
        ref = _reference_extract_v3(state, player)
        imm = extract_features_from_gamestate(state, player)
        mut = extract_features_from_mutable(mutable, player)
        assert imm.shape == (FEATURE_DIMS[board_type],)
        assert imm.dtype == np.float32
        assert np.array_equal(imm, ref)
        assert np.array_equal(mut, ref)


def test_nnue_v3_rich_tactical_planes_and_direct_mutable_skips_to_immutable(monkeypatch) -> None:
    state = create_initial_state(BoardType.SQUARE8, 2)
    # Build mixed stacks with capture vulnerability & opportunity, marker lines, and territory.
    state.board.stacks["3,3"] = RingStack(
        position=Position(x=3, y=3), rings=[2, 1, 1], stackHeight=3, capHeight=2, controllingPlayer=1
    )
    state.board.stacks["3,4"] = RingStack(
        position=Position(x=3, y=4), rings=[1, 2, 2, 2], stackHeight=4, capHeight=3, controllingPlayer=2
    )
    state.board.stacks["4,3"] = RingStack(
        position=Position(x=4, y=3), rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
    )
    for x in range(1, 5):
        state.board.markers[f"{x},1"] = MarkerInfo(
            player=1, position=Position(x=x, y=1), type="regular"
        )
    state.board.territories["t1"] = Territory(
        spaces=[Position(x=0, y=0), Position(x=0, y=1)],
        controllingPlayer=1,
        isDisconnected=False,
    )
    # Exercise legacy/alt territory attribute `player` as well as spaces.
    state.players[0].eliminated_rings = 3
    state.players[0].territory_spaces = 2
    state.players[1].eliminated_rings = 1

    mutable = MutableGameState.from_immutable(state)

    # Confirm real MutableGameState extraction never calls to_immutable().
    def _fail_to_immutable(self):
        raise AssertionError("extract_features_from_mutable should not call to_immutable()")

    monkeypatch.setattr(MutableGameState, "to_immutable", _fail_to_immutable)

    for player in (1, 2):
        ref = _reference_extract_v3(state, player)
        imm = extract_features_from_gamestate(state, player)
        mut = extract_features_from_mutable(mutable, player)
        assert np.array_equal(imm, ref)
        assert np.array_equal(mut, ref)

    # Verify non-zero line threats (plane 20) and capture vulnerability/opportunity (planes 24-25).
    p1_feats = extract_features_from_gamestate(state, 1)
    assert p1_feats[20 * 64 + (1 * 8 + 2)] == pytest.approx(4.0 / 5.0)
    assert p1_feats[24 * 64 + (3 * 8 + 3)] > 0.0
    assert p1_feats[25 * 64 + (3 * 8 + 3)] > 0.0


def test_nnue_forward_single_matches_forward_on_float32_and_float64() -> None:
    torch.manual_seed(0)
    model = RingRiftNNUE(board_type=BoardType.SQUARE8, hidden_dim=32, num_hidden_layers=1)
    model.eval()

    feats32 = np.linspace(-0.5, 0.5, FEATURE_DIMS[BoardType.SQUARE8], dtype=np.float32)
    feats64 = feats32.astype(np.float64)

    with torch.no_grad():
        expected = float(model.forward(torch.from_numpy(feats32).unsqueeze(0)).item())

    assert model.forward_single(feats32) == pytest.approx(expected, abs=1e-6)
    assert model.forward_single(feats64) == pytest.approx(expected, abs=1e-6)
    assert not model.training
