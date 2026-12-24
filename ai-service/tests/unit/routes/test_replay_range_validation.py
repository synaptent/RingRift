"""Regression tests for range validation in ai-service/app/routes/replay.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes.replay import reset_replay_db, router


def _client_with_mock(db: MagicMock) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    reset_replay_db()
    return TestClient(app)


def test_get_moves_rejects_inverted_end_before_start():
    db = MagicMock()
    db.get_game_metadata.return_value = {"game_id": "g1", "total_moves": 20}
    db.get_move_records.return_value = []
    client = _client_with_mock(db)
    with patch("app.routes.replay.get_replay_db", return_value=db):
        resp = client.get("/api/replay/games/g1/moves?start=10&end=5")
    assert resp.status_code == 400
    assert "end" in resp.json()["detail"].lower()
    db.get_move_records.assert_not_called()


def test_list_games_rejects_min_moves_greater_than_max_moves():
    db = MagicMock()
    db.query_games.return_value = []
    db.get_game_count.return_value = 0
    client = _client_with_mock(db)
    with patch("app.routes.replay.get_replay_db", return_value=db):
        resp = client.get("/api/replay/games?min_moves=20&max_moves=10")
    assert resp.status_code == 400
    assert "min_moves" in resp.json()["detail"].lower()
    db.query_games.assert_not_called()
