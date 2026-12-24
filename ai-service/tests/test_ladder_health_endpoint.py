"""Smoke tests for the /internal/ladder/health endpoint."""

from __future__ import annotations

import os
import sys

from fastapi.testclient import TestClient

# Ensure app/ is importable when running tests directly.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main import app  # type: ignore

client = TestClient(app)


def test_ladder_health_endpoint_returns_tiers() -> None:
    resp = client.get("/internal/ladder/health")
    assert resp.status_code == 200
    payload = resp.json()

    assert "summary" in payload
    assert "tiers" in payload
    assert isinstance(payload["tiers"], list)
    assert payload["summary"]["tiers"] == len(payload["tiers"])

    tiers = payload["tiers"]
    assert any(
        t.get("board_type") == "square8"
        and t.get("num_players") == 2
        and t.get("difficulty") == 2
        for t in tiers
    )


def test_ladder_health_endpoint_filters_to_single_tier() -> None:
    resp = client.get(
        "/internal/ladder/health",
        params={"board_type": "square8", "num_players": 2, "difficulty": 6},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["summary"]["tiers"] == 1
    tier = payload["tiers"][0]
    assert tier["board_type"] == "square8"
    assert tier["num_players"] == 2
    assert tier["difficulty"] == 6


def test_ladder_health_endpoint_rejects_invalid_board_type() -> None:
    resp = client.get("/internal/ladder/health", params={"board_type": "not-a-board"})
    assert resp.status_code == 400


def test_public_ladder_has_exactly_one_row_per_seat_count_board_and_level() -> None:
    rows = client.get("/internal/ladder/health").json()["tiers"]
    index = {(r["board_type"], r["num_players"], r["difficulty"]): r for r in rows}
    assert len(rows) == len(index) == 120
    for board in ("hex8", "square8", "square19", "hexagonal"):
        for count in (2, 3, 4):
            assert index[board, count, 1]["availability"] == "available"
            for level in range(1, 11):
                row = index[board, count, level]
                if row["use_neural_net"]:
                    assert row["availability"] != "available"
    assert all(tier["availability"] != "unconfigured" for tier in rows)
    assert index["hex8", 3, 4]["use_neural_net"] is False
    assert index["hex8", 3, 6]["model_id"] == "canonical_hex8_3p"
    # Levels 8-10 follow level 7, which has no network on hex8 3p.
    assert index["hex8", 3, 8]["model_id"] is None
    assert index["hex8", 2, 5]["ai_type"] == "minimax"
    assert index["hex8", 2, 8]["ai_type"] == "mcts"
    # Levels 9-10 are Gumbel on two-player hex8 only.
    for level in (9, 10):
        gumbel = {k for k, row in index.items() if k[2] == level and row["ai_type"] == "gumbel_mcts"}
        assert gumbel == {("hex8", 2, level)}
    assert index["square8", 2, 5]["ai_type"] == "minimax"


def test_quarantined_model_is_unavailable_under_any_alias(monkeypatch, tmp_path):
    import app.main as main
    from app.ai.serving_checkpoint import checkpoint_digest
    model = tmp_path / "renamed.pth"
    model.write_bytes(b"bad weights")
    monkeypatch.setattr(main, "QUARANTINED", {checkpoint_digest(model)})
    monkeypatch.setattr(main, "serving_path", lambda *args: model)
    params = {"board_type": "hex8", "num_players": 2, "difficulty": 10}
    def status():
        return client.get("/internal/ladder/health", params=params).json()["tiers"][0]["availability"]
    assert status() == "quarantined"
    model.write_bytes(b"new weights to test")
    monkeypatch.setattr(main, "verify_checkpoint", lambda *args: False)
    assert status() == "load_failed"
    monkeypatch.setattr(main, "verify_checkpoint", lambda *args: True)
    assert status() == "available"


def test_live_easy_moves_are_legal_on_both_release_boards():
    from app.models import BoardType, Move
    from app.game_engine import GameEngine
    from app.training.initial_state import create_initial_state
    for board in (BoardType.HEX8, BoardType.SQUARE8):
        for level in (1, 2, 3):
            state = create_initial_state(board_type=board, num_players=2)
            response = client.post("/ai/move", json={
                "game_state": state.model_dump(mode="json", by_alias=True),
                "player_number": 1, "difficulty": level, "seed": 1214,
            })
            assert response.status_code == 200, response.text
            reply = response.json()
            assert reply["ai_type"] == ("random" if level == 1 else "heuristic")
            assert not reply["fallback_reason"]
            chosen = Move.model_validate(reply["move"])
            assert any(m.type == chosen.type and m.to == chosen.to
                       for m in GameEngine.get_valid_moves(state, 1))
