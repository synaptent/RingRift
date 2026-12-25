"""Earlier positions in the network's input during play (app/ai/position_history.py)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from app.ai import position_history as ph
from app.ai.neural_net import NeuralNetAI
from app.ai.tt_key import tt_key
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus
from app.rules.default_engine import DefaultRulesEngine
from app.rules.mutable_state import MutableGameState
from app.training.encoding import get_encoder_for_board_type
from app.training.export_core import encode_state_with_history
from app.training.initial_state import create_initial_state

BOARDS = [(BoardType.SQUARE8, 2), (BoardType.SQUARE8, 3), (BoardType.HEX8, 2)]


def _network(board: BoardType, mode: str | None) -> NeuralNetAI:
    """The encoder the players use, without loading a network file."""
    nn = NeuralNetAI(1, AIConfig(difficulty=6, network_history=mode))
    if board == BoardType.HEX8:
        nn._hex_encoder = get_encoder_for_board_type(board, "v2", feature_version=2)
    nn._ensure_model_initialized = lambda *a, **k: None
    return nn


def _play(state, plies: int, seed: int):
    """``state`` after random moves, and the export's frames before it."""
    rng, engine, frames = random.Random(seed), DefaultRulesEngine(), []
    encoder = _network(state.board_type, None)
    for _ in range(plies):
        moves = engine.get_valid_moves(state, state.current_player)
        frames.append(encoder._extract_features(state)[0])
        state = GameEngine.apply_move(state, rng.choice(moves))
        assert state.game_status == GameStatus.ACTIVE
    return state, frames


def _input(nn: NeuralNetAI, state) -> np.ndarray:
    frame = nn._extract_features(state)[0]
    return np.concatenate([frame, *nn.earlier_frames(state, frame)])


@pytest.mark.parametrize("board, players", BOARDS)
@pytest.mark.parametrize("plies", [0, 1, 2, 3, 14])
def test_root_and_search_positions_match_the_training_export(board, players, plies):
    nn = _network(board, "real")
    root, before = _play(create_initial_state(board, players), plies, seed=plies)
    nn.begin_search(root)
    expected, _ = encode_state_with_history(nn, root, before, 3)
    assert np.array_equal(_input(nn, root), expected)
    for seed in range(3):
        leaf, path = _play(root, 5, seed)  # its parents were never given to the network
        expected, _ = encode_state_with_history(nn, leaf, before + path, 3)
        assert np.array_equal(_input(nn, leaf), expected)
    assert nn._position_history.stats["failed_replays"] == 0


@pytest.mark.parametrize("board, players", BOARDS)
def test_off_changes_nothing(board, players):
    nn = _network(board, None)
    state, _ = _play(create_initial_state(board, players), 9, seed=1)
    nn.begin_search(state)
    assert ph.NETWORK_HISTORY == {}
    assert nn.earlier_frames(state, nn._extract_features(state)[0]) is None
    assert ph.search_key(nn, state, 1234) == 1234
    assert nn._position_history is None


def test_blank_and_copies():
    state, _ = _play(create_initial_state(BoardType.SQUARE8, 2), 9, seed=1)
    for mode, same in (("blank", False), ("copies", True)):
        nn = _network(BoardType.SQUARE8, mode)
        frame = nn._extract_features(state)[0]
        for earlier in nn.earlier_frames(state, frame):
            assert np.array_equal(earlier, frame) if same else not earlier.any()
        assert ph.search_key(nn, state, 1234) == 1234


def test_table_chooses_per_network_and_the_players_setting_wins(monkeypatch):
    monkeypatch.setitem(ph.NETWORK_HISTORY, "square8_3p", "real")
    assert ph.history_mode(AIConfig(difficulty=6), BoardType.SQUARE8, 3) == "real"
    assert ph.history_mode(AIConfig(difficulty=6), BoardType.SQUARE8, 2) is None
    assert ph.history_mode(AIConfig(difficulty=6, network_history="blank"), BoardType.SQUARE8, 3) == "blank"


def _turns_in_order(root, turns):
    """``root`` after these turns, or None when one of the moves is not legal there."""
    engine, state = DefaultRulesEngine(), root
    for turn in turns:
        for move in turn:
            legal = {ph._move_key(m): m for m in engine.get_valid_moves(state, state.current_player)}
            if ph._move_key(move) not in legal:
                return None
            state = GameEngine.apply_move(state, legal[ph._move_key(move)])
    return state


def test_search_tables_keep_different_histories_apart():
    """One position reached by two orders of turns: one key without real history, two with it."""
    root, _ = _play(create_initial_state(BoardType.SQUARE8, 2), 8, seed=2)
    nn = _network(BoardType.SQUARE8, "real")
    nn.begin_search(root)
    pairs = 0
    for seed in range(60):
        end, _ = _play(root, 12, seed)  # three turns: place, move, two bookkeeping steps
        steps, turns = end.move_history[len(root.move_history):], []
        for move in steps:
            if turns and turns[-1][0].player == move.player:
                turns[-1].append(move)
            else:
                turns.append([move])
        if len(turns) != 3:
            continue
        other = _turns_in_order(root, [turns[2], turns[1], turns[0]])
        if other is None or tt_key(other, other.zobrist_hash) != tt_key(end, end.zobrist_hash):
            continue
        pairs += 1
        key = tt_key(end, end.zobrist_hash)
        assert not np.array_equal(_input(nn, end), _input(nn, other))
        assert ph.search_key(nn, end, key) != ph.search_key(nn, other, key)
        off = _network(BoardType.SQUARE8, None)
        assert ph.search_key(off, end, key) == ph.search_key(off, other, key)
    assert pairs, "no position was reached by two orders of turns"


def test_mutable_state_gives_the_same_key():
    root, _ = _play(create_initial_state(BoardType.SQUARE8, 2), 8, seed=2)
    nn = _network(BoardType.SQUARE8, "real")
    nn.begin_search(root)
    leaf, _ = _play(root, 3, seed=5)
    assert nn.history_signature(MutableGameState.from_immutable(leaf)) == nn.history_signature(leaf)


def test_dropping_frames_when_full_changes_no_input(monkeypatch):
    monkeypatch.setattr(ph, "MAX_FRAME_BYTES", 0)
    root, before = _play(create_initial_state(BoardType.SQUARE8, 2), 8, seed=2)
    nn = _network(BoardType.SQUARE8, "real")
    nn.begin_search(root)
    for seed in range(3):
        leaf, path = _play(root, 4, seed)
        assert np.array_equal(_input(nn, leaf), encode_state_with_history(nn, leaf, before + path, 3)[0])


def test_a_game_that_cannot_be_replayed_gets_blanks():
    root, _ = _play(create_initial_state(BoardType.SQUARE8, 2), 8, seed=2)
    root = root.model_copy(update={"move_history": root.move_history[1:]})
    nn = _network(BoardType.SQUARE8, "real")
    nn.begin_search(root)
    frame = nn._extract_features(root)[0]
    assert not any(f.any() for f in nn.earlier_frames(root, frame))
    assert nn._position_history.stats["failed_replays"] == 1
    leaf, path = _play(root, 2, seed=1)  # the search path itself is still known
    assert np.array_equal(nn.earlier_frames(leaf, frame)[0], path[-1])


def test_the_next_move_starts_from_the_new_position():
    nn = _network(BoardType.SQUARE8, "real")
    first, before = _play(create_initial_state(BoardType.SQUARE8, 2), 8, seed=2)
    nn.begin_search(first)
    _input(nn, _play(first, 3, seed=9)[0])
    second, path = _play(first, 2, seed=4)
    nn.begin_search(second)
    assert np.array_equal(_input(nn, second), encode_state_with_history(nn, second, before + path, 3)[0])
    assert nn._position_history.stats["roots"] == 2


def test_set_up_positions_with_the_same_game_id_do_not_share_history():
    """Two games can both be called "self-play" and start with no moves."""
    first, second = (
        _play(create_initial_state(BoardType.SQUARE8, 2), 16, seed)[0].model_copy(update={"move_history": []})
        for seed in (1, 2)
    )
    assert first.id == second.id
    shared, fresh = _network(BoardType.SQUARE8, "real"), _network(BoardType.SQUARE8, "real")
    shared.begin_search(first)
    _input(shared, _play(first, 2, seed=3)[0])
    child, _ = _play(second, 1, seed=3)
    for nn in (shared, fresh):
        nn.begin_search(second)
    assert np.array_equal(_input(shared, child), _input(fresh, child))
