"""Exercise the opt-in minimax tensor path on CPU, without a game, network or GPU."""

from __future__ import annotations

import time
from unittest.mock import Mock

import pytest
import torch

from app.ai import gpu_heuristic
from app.ai.gpu_minimax_ai import GPUMinimaxAI
from app.ai.turn_budget import cancellation_signal, selection_deadline
from app.models import AIConfig, BoardType, GameStatus
from app.training.initial_state import create_initial_state


@pytest.fixture
def ai():
    engine = GPUMinimaxAI(player_number=1, config=AIConfig(difficulty=2, use_neural_net=False))
    engine._gpu_device = torch.device("cpu")
    engine._gpu_available = True
    engine.use_gpu_batch = True
    engine.gpu_min_batch = 2
    engine.start_time = time.time()
    engine.time_limit = 60.0
    return engine


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
def test_root_and_leaf_use_the_real_batch_evaluator(ai, board, monkeypatch):
    state = create_initial_state(board, 2)
    moves = ai.get_valid_moves(state)[:2]
    assert len(moves) == 2
    children = [ai.rules_engine.apply_move(state, move) for move in moves]
    batch = ai._create_batch_from_states(children)
    original = gpu_heuristic.evaluate_positions_batch
    scores = ai._to_zero_sum_scores(original(batch, ai._get_weights())).tolist()
    evaluate = Mock(wraps=original)
    monkeypatch.setattr(gpu_heuristic, "evaluate_positions_batch", evaluate)
    monkeypatch.setattr(ai, "_score_and_sort_moves", lambda *_: pytest.fail("root fell back"))
    monkeypatch.setattr(ai, "evaluate_position", lambda *_: pytest.fail("leaf fell back"))

    ranked = ai._gpu_score_root_moves(state, moves)
    expected = [(score + ai._get_move_priority_bonus(move), move) for score, move in zip(scores, moves, strict=True)]
    assert ranked == sorted(expected, key=lambda item: item[0], reverse=True)
    ai._leaf_buffer = [(children[0], 41), (children[1], 43)]
    ai._flush_leaf_buffer()
    assert evaluate.call_count == 2
    assert ai._leaf_results == {41: scores[0], 43: scores[1]}
    assert not ai._leaf_buffer
    assert ai.transposition_table.get(43)["score"] == scores[1]


@pytest.mark.parametrize("bad", [RuntimeError("unavailable"), torch.zeros(1, 3), torch.full((2, 3), float("nan"))])
def test_failed_batch_never_partially_populates_the_cache(ai, monkeypatch, bad):
    state = create_initial_state(BoardType.SQUARE8, 2)
    evaluate = Mock(side_effect=[bad])
    monkeypatch.setattr(gpu_heuristic, "evaluate_positions_batch", evaluate)
    monkeypatch.setattr(ai, "evaluate_position", Mock(side_effect=[1.5, -2.0]))
    ai._leaf_buffer = [(state, 1), (state, 2)]
    ai._flush_leaf_buffer()
    evaluate.assert_called_once()
    assert ai._leaf_results == {1: 1.5, 2: -2.0}
    assert [ai.transposition_table.get(key)["score"] for key in (1, 2)] == [1.5, -2.0]


@pytest.mark.parametrize("mode", ["off", "unavailable", "network", "race", "standard", "leave", "override", "terminal"])
def test_never_substitutes_the_classic_heuristic_for_other_evaluations(ai, mode, monkeypatch):
    state = create_initial_state(BoardType.SQUARE8, 2, rules="standard" if mode == "standard" else "classic")
    if mode == "off":
        ai.use_gpu_batch = False
    elif mode == "unavailable":
        ai._gpu_available = False
    elif mode == "network":
        ai.use_nnue = True
    elif mode == "race":
        ai.config.race_scoring = True
    elif mode == "leave":
        state = state.model_copy(update={"rules_options": {"leaveRing": "either"}})
    elif mode == "override":
        state = state.model_copy(update={"victory_threshold": state.victory_threshold + 1})
    elif mode == "terminal":
        state = state.model_copy(update={"game_status": GameStatus.COMPLETED, "winner": 1})
    evaluate = Mock()
    monkeypatch.setattr(gpu_heuristic, "evaluate_positions_batch", evaluate)
    monkeypatch.setattr(ai, "evaluate_position", lambda _: 100000.0)
    ai._leaf_buffer = [(state, 7)]
    ai._flush_leaf_buffer()
    evaluate.assert_not_called()
    assert ai._leaf_results == {7: 100000.0}


def test_cancelled_root_never_generates_children(ai, monkeypatch):
    state = create_initial_state(BoardType.HEX8, 2)
    moves = ai.get_valid_moves(state)[:2]
    monkeypatch.setattr(ai.rules_engine, "apply_move", lambda *_: pytest.fail("cancelled but applied move"))
    with cancellation_signal() as signal:
        signal.set()
        with pytest.raises(TimeoutError, match="cancelled"):
            ai._gpu_score_root_moves(state, moves)


def test_root_observes_batch_cap_and_scores_the_last_singleton(ai, monkeypatch):
    state = create_initial_state(BoardType.SQUARE8, 3)
    moves = ai.get_valid_moves(state)[:5]
    assert len(moves) == 5
    ai.gpu_batch_size = 2
    evaluate = Mock(wraps=gpu_heuristic.evaluate_positions_batch)
    monkeypatch.setattr(gpu_heuristic, "evaluate_positions_batch", evaluate)
    monkeypatch.setattr(ai, "_score_and_sort_moves", lambda *_: pytest.fail("unexpected CPU fallback"))
    ranked = ai._gpu_score_root_moves(state, moves)
    assert [call.args[0].batch_size for call in evaluate.call_args_list] == [2, 2, 1]
    assert sorted(m.id for _, m in ranked) == sorted(m.id for m in moves)
    assert [score for score, _ in ranked] == sorted((score for score, _ in ranked), reverse=True)


def test_root_falls_back_as_a_whole_if_last_batch_fails(ai, monkeypatch):
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = ai.get_valid_moves(state)[:3]
    ai.gpu_batch_size = 2
    evaluate = Mock(side_effect=[torch.zeros((2, 3)), RuntimeError("unavailable")])
    fallback = Mock(return_value=[(1.0, moves[-1])])
    monkeypatch.setattr(gpu_heuristic, "evaluate_positions_batch", evaluate)
    monkeypatch.setattr(ai, "_score_and_sort_moves", fallback)
    assert ai._gpu_score_root_moves(state, moves) == fallback.return_value
    assert evaluate.call_count == 2
    fallback.assert_called_once_with(state, moves)


def test_expired_turn_does_not_begin_root_batch(ai, monkeypatch):
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = ai.get_valid_moves(state)[:2]
    monkeypatch.setattr(ai.rules_engine, "apply_move", lambda *_: pytest.fail("expired but applied move"))
    with selection_deadline(0):
        assert ai._select_move_gpu(state, moves) == moves[0]


def test_cancel_during_child_generation_skips_the_batch(ai, monkeypatch):
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = ai.get_valid_moves(state)[:2]
    evaluate = Mock(wraps=gpu_heuristic.evaluate_positions_batch)
    monkeypatch.setattr(gpu_heuristic, "evaluate_positions_batch", evaluate)
    with cancellation_signal() as signal:

        def apply(_, move):
            if move is moves[-1]:
                signal.set()
            return state

        monkeypatch.setattr(ai.rules_engine, "apply_move", apply)
        with pytest.raises(TimeoutError, match="cancelled"):
            ai._gpu_score_root_moves(state, moves)
    evaluate.assert_not_called()


@pytest.mark.parametrize("mode", ["same-geometry-standard", "NNUE", "disabled"])
def test_root_preserves_other_evaluators(ai, mode, monkeypatch):
    state = create_initial_state(BoardType.HEX8, 2, rules="standard" if mode == "same-geometry-standard" else "classic")
    moves = ai.get_valid_moves(state)[:2]
    if mode == "NNUE":
        ai.use_nnue = True
    if mode == "disabled":
        ai.use_gpu_batch = False
    fallback = Mock(return_value=[(1.0, moves[0])])
    monkeypatch.setattr(ai, "_score_and_sort_moves", fallback)
    monkeypatch.setattr(ai.rules_engine, "apply_move", lambda *_: pytest.fail("wrong root evaluator"))
    assert ai._gpu_score_root_moves(state, moves) == fallback.return_value
    fallback.assert_called_once_with(state, moves)
