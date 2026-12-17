"""The bulk helper is heuristic search, not a ladder qualification route."""

import pytest
import torch
from fastapi.testclient import TestClient

from app import main
from app.ai.factory import create_mcts
from app.ai.mcts_tree import _move_key
from app.models import BoardType, GameStatus, Move
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state


@pytest.fixture
def rows():
    rules = DefaultRulesEngine()
    first = create_initial_state(BoardType.HEX8, 2)
    second = create_initial_state(BoardType.SQUARE8, 2)
    after = first
    for _ in range(4):
        after = rules.apply_move(after, rules.get_valid_moves(after, after.current_player)[0])
    assert after.current_player == 2
    return [after, second, first.model_copy(update={"game_status": GameStatus.COMPLETED})]


def payload(states, mode):
    return {
        "game_states": [s.model_dump(mode="json", by_alias=True) for s in states],
        "player_numbers": [s.current_player for s in states],
        "difficulty": 10,
        "simulation_budget": 10,
        "mode": mode,
        "device": "cpu",
    }


@pytest.mark.parametrize("mode", ["batch", "tensor"])
def test_actual_cpu_endpoint_without_ladder_or_checkpoint(rows, mode, monkeypatch):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    response = TestClient(main.app).post("/ai/moves_batch", json=payload(rows, mode))
    assert response.status_code == 200, response.text[:200]
    result = response.json()
    assert result["games_processed"] == len(rows)
    assert result["mode"] == mode
    assert result["device"] == "cpu"
    assert result["eval_mode"] == "heuristic"
    assert result["difficulty_applied"] is False
    assert result["evaluation_available"] is False
    assert [item["game_index"] for item in result["moves"]] == list(range(len(rows)))
    rules = DefaultRulesEngine()
    for row, state in zip(result["moves"], rows, strict=True):
        if state.game_status != GameStatus.ACTIVE:
            assert row["move"] is None
        else:
            move = Move.model_validate(row["move"])
            assert move.player == state.current_player
            assert _move_key(move) in {
                _move_key(m) for m in rules.get_valid_moves(state, state.current_player)
            }


@pytest.mark.parametrize("seats", [[1, 1, 1], [2, 3, 1], [2, 1, 0]])
def test_does_not_search_for_a_different_seat(rows, seats):
    request = payload(rows, "tensor")
    request["player_numbers"] = seats
    assert TestClient(main.app).post("/ai/moves_batch", json=request).status_code == 422


@pytest.mark.parametrize("mode", ["batch", "tensor", "gpu"])
@pytest.mark.parametrize("device", ["auto", "cuda"])
def test_cpu_override_wins_in_the_factory(monkeypatch, mode, device):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    mcts = create_mcts(board_type="square8", mode=mode, device=device)
    assert str(mcts.device) == "cpu"


def test_no_unverified_auto_mps_for_tensor_search(monkeypatch):
    monkeypatch.delenv("RINGRIFT_FORCE_CPU", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert str(create_mcts(board_type="hex8", mode="tensor", device="auto").device) == "cpu"


def test_unavailable_device_rejected_before_selection(monkeypatch, rows):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    request = payload(rows, "tensor")
    request["device"] = "cuda"
    from app.ai.tensor_gumbel_tree import MultiTreeMCTS
    monkeypatch.setattr(MultiTreeMCTS, "search_batch", lambda *a: ([None] * len(rows), []))
    assert TestClient(main.app).post("/ai/moves_batch", json=request).status_code == 503


def test_partial_results_are_never_reported_as_all_games(monkeypatch, rows):
    from app.ai.tensor_gumbel_tree import MultiTreeMCTS
    monkeypatch.setattr(MultiTreeMCTS, "search_batch", lambda *a: ([None], []))
    response = TestClient(main.app).post("/ai/moves_batch", json=payload(rows, "tensor"))
    assert response.status_code >= 500
