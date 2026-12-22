"""The default, full-rules minimax path must use its advertised weights."""

import time
from unittest.mock import Mock

import pytest
import torch
from fastapi.testclient import TestClient

from app import main
from app.ai import nnue
from app.ai.heuristic_ai import HeuristicAI
from app.ai.inference_evidence import observe_search
from app.ai.minimax_ai import MinimaxAI
from app.ai.serving_checkpoint import checkpoint_digest
from app.models import AIConfig, BoardType, GameStatus
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def player():
    return MinimaxAI(1, AIConfig(difficulty=4, use_neural_net=True, randomness=0, rngSeed=1))


def test_full_rules_search_uses_nnue_score_but_preserves_terminal_values():
    ai = player()
    assert not ai.use_incremental_search
    ai.use_nnue = True
    ai.nnue_evaluator = Mock()
    ai.nnue_evaluator.evaluate_gamestate.return_value = 213.5
    state = create_initial_state(BoardType.SQUARE8, 2)
    assert ai.evaluate_position(state) == 213.5
    end = state.model_copy(update={"game_status": GameStatus.COMPLETED, "winner": 2})
    assert ai.evaluate_position(end) == -100000
    ai.nnue_evaluator.evaluate_gamestate.assert_called_once_with(state)


def test_heuristic_failure_does_not_flip_minimax_seat(monkeypatch):
    ai = player()
    state = create_initial_state(BoardType.HEX8, 2)

    def fail_on_opponent(instance, *_):
        if instance.player_number == 2:
            raise RuntimeError("opponent evaluation failed")
        return 0.0

    monkeypatch.setattr(HeuristicAI, "evaluate_position", fail_on_opponent)
    with pytest.raises(RuntimeError, match="opponent evaluation"):
        ai.evaluate_position(state)
    assert ai.player_number == 1


@pytest.fixture
def fixture_path(tmp_path, monkeypatch):
    monkeypatch.setattr(nnue, "_NNUE_CACHE", {})
    monkeypatch.setenv("RINGRIFT_NNUE_EVAL_DEVICE", "cpu")
    monkeypatch.setenv("RINGRIFT_NNUE_ZERO_SUM_EVAL", "true")
    path = tmp_path / "test-only.pt"
    monkeypatch.setattr(nnue, "get_nnue_model_path", lambda *a, **k: path)

    def make(board):
        torch.save(nnue.RingRiftNNUE(board_type=board).state_dict(), path)
        return path

    return make


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.2])
@pytest.mark.parametrize("perspective", [1, 2])
def test_bad_perspective_records_fallback_once(fixture_path, incremental, bad, perspective):
    board = BoardType.SQUARE8
    fixture_path(board)
    ai = player()
    state = create_initial_state(board, 2)
    ai.nnue_evaluator = nnue.NNUEEvaluator(board_type=board, player_number=1)
    forward = Mock(side_effect=[bad] if perspective == 1 else [0.2, bad])
    ai.nnue_evaluator.model.forward_single = forward
    expected = ai.evaluate_position(state)
    ai.use_nnue = True
    with observe_search() as evidence:
        score = ai._evaluate_mutable(MutableGameState.from_immutable(state)) if incremental else ai.evaluate_position(state)
    assert evidence.failure == "neural_inference_failed"
    assert score == pytest.approx(expected)
    assert not ai.use_nnue
    assert forward.call_count == perspective


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
@pytest.mark.parametrize("level", [4, 5])
def test_real_probe_executes_forward_passes(fixture_path, board, level, monkeypatch):
    fixture_path(board)
    count = 0
    original = nnue.RingRiftNNUE.forward_single

    def trace(self, features):
        nonlocal count
        count += 1
        return original(self, features)

    monkeypatch.setattr(nnue.RingRiftNNUE, "forward_single", trace)
    params = {"board_type": board.value, "num_players": 2, "difficulty": level}
    response = TestClient(main.app).get("/internal/ladder/health", params=params)
    assert response.json()["tiers"][0]["availability"] == "available"
    assert count >= 2


@pytest.mark.parametrize("level", [4, 5])
def test_probe_allows_for_a_slow_server(fixture_path, level, monkeypatch):
    """A small server needs over 0.2 seconds to finish the first search depth."""
    fixture_path(BoardType.HEX8)
    original = nnue.RingRiftNNUE.forward_single

    def slow(self, features):
        time.sleep(0.001)
        return original(self, features)

    monkeypatch.setattr(nnue.RingRiftNNUE, "forward_single", slow)
    params = {"board_type": "hex8", "num_players": 2, "difficulty": level}
    response = TestClient(main.app).get("/internal/ladder/health", params=params)
    assert response.json()["tiers"][0]["availability"] == "available"


def test_unexercised_evaluator_cannot_pass_opening_probe(fixture_path, monkeypatch):
    fixture_path(BoardType.HEX8)
    monkeypatch.setattr(MinimaxAI, "evaluate_position", lambda *_: 0.0)
    params = {"board_type": "hex8", "num_players": 2, "difficulty": 4}
    response = TestClient(main.app).get("/internal/ladder/health", params=params)
    assert response.json()["tiers"][0]["availability"] == "load_failed"


def test_service_counts_search_separately_from_post_move_diagnostic(fixture_path, monkeypatch):
    board = BoardType.HEX8
    path = fixture_path(board)
    calls = []
    original = nnue.RingRiftNNUE.forward_single

    def trace(self, features):
        calls.append(1)
        return original(self, features)

    monkeypatch.setattr(nnue.RingRiftNNUE, "forward_single", trace)
    monkeypatch.setattr(MinimaxAI, "should_pick_random_move", lambda self: False)
    state = create_initial_state(board, 2)
    payload = {
        "game_state": state.model_dump(mode="json", by_alias=True),
        "player_number": 1, "difficulty": 4, "seed": 1214,
    }
    result = TestClient(main.app).post("/ai/move", json=payload).json()
    assert result["model_sha256"] == checkpoint_digest(path)
    assert result["fallback_reason"] is None
    assert len(calls) > 2
    assert result["nnue_forward_passes"] == len(calls) - 2


@pytest.mark.parametrize("board", [BoardType.HEX8, BoardType.SQUARE8])
def test_first_choice_swap_is_not_a_downgrade(fixture_path, board, monkeypatch):
    from app.ai.base import SwapEvaluator
    from app.evaluation.search_pairs import legal
    from app.game_engine import GameEngine
    from app.models import MoveType

    path = fixture_path(board)
    state = create_initial_state(board, 2).model_copy(update={"rules_options": {"swapRuleEnabled": True}})
    for _ in range(10):
        if state.current_player == 2:
            break
        state = GameEngine.apply_move(state, legal(state)[0])
    assert any(m.type == MoveType.SWAP_SIDES for m in legal(state))
    monkeypatch.setattr(SwapEvaluator, "evaluate_swap_with_classifier", lambda *_: 1.0)
    result = TestClient(main.app).post("/ai/move", json={
        "game_state": state.model_dump(mode="json", by_alias=True),
        "player_number": 2, "difficulty": 4, "seed": 1214,
    }).json()
    assert result["move"]["type"] == "swap_sides"
    assert result["fallback_reason"] is None
    assert result["model_sha256"] == checkpoint_digest(path)
    # The opening classifier makes the choice, not the minimax tree.
    assert result["nnue_forward_passes"] == 0
