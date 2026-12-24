"""Offline checks on the actual mounted routes. Never train or fetch remote data."""

import asyncio
import hashlib
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from app import main
from app.coordination.production_game_import_daemon import (
    ProductionGameImportDaemon,
    ProductionImportConfig,
)
from app.routes import human_games, online_learning

ADMIN = {"X-Admin-Key": "only-for-this-fixture"}
QUERY = "?board_type=hex8&num_players=2"


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ADMIN_API_KEY", ADMIN["X-Admin-Key"])
    discovery = Mock()
    discovery.find_all_databases.return_value = []
    discovery.find_databases_for_config.return_value = []
    monkeypatch.setattr(human_games, "get_discovery", lambda: discovery)
    monkeypatch.setattr(online_learning, "SHADOW_MODEL_DIR", tmp_path)
    update = AsyncMock(side_effect=AssertionError("must not touch shadow weights"))
    monkeypatch.setattr(
        online_learning, "_ensure_shadow_model_exists", update, raising=False
    )
    return TestClient(main.app), discovery, update


@pytest.mark.parametrize(
    "url",
    ["human-games/list" + QUERY, "human-games/stats", "online-learning/shadow_models"],
)
def test_admin_required_before_discovery(offline, url):
    client, discovery, _ = offline
    assert client.get("/api/" + url).status_code == 401
    assert (
        client.get("/api/" + url, headers={"X-Admin-Key": "wrong"}).status_code == 403
    )
    assert not discovery.mock_calls
    assert client.get("/api/" + url, headers=ADMIN).status_code == 200


def test_human_training_export_is_retired(offline):
    client, discovery, _ = offline
    response = client.get("/api/human-games/export" + QUERY, headers=ADMIN)
    assert response.status_code == 410
    assert not discovery.mock_calls


def test_human_win_cannot_update_the_shadow_model(offline):
    client, _, update = offline
    request = {
        "board_type": "hex8",
        "num_players": 2,
        "winner": 1,
        "human_player": 1,
        "human_won": True,
        "moves": [],
    }
    response = client.post(
        "/api/online-learning/learn_from_game", json=request, headers=ADMIN
    )
    update.assert_not_awaited()
    assert response.status_code == 410


def test_stale_import_settings_do_not_trigger_polling(monkeypatch, tmp_path):
    monkeypatch.setenv("RINGRIFT_PRODUCTION_SYNC_ENABLED", "true")
    monkeypatch.chdir(tmp_path)
    poll = AsyncMock()
    monkeypatch.setattr(
        ProductionGameImportDaemon, "_fetch_and_import_games", poll, raising=False
    )
    daemon = ProductionGameImportDaemon(ProductionImportConfig.from_env())
    asyncio.run(daemon._run_cycle())
    poll.assert_not_awaited()
    assert daemon.health_check().details["enabled"] is False
    assert not (tmp_path / "data/games").exists()


@pytest.mark.parametrize("conflict", [True, False])
def test_closed_review_pagination_and_outcomes(offline, tmp_path, conflict):
    client, discovery, _ = offline
    files = []
    for file_id in [1, 2]:
        path = tmp_path / f"experimental_review_{file_id}.db"
        files.append(SimpleNamespace(path=path, board_type="hex8", num_players=2))
        db = sqlite3.connect(path)
        try:
            db.execute("""CREATE TABLE games(game_id TEXT, board_type TEXT, num_players INTEGER,
                winner INTEGER, source TEXT,created_at TEXT,total_moves INTEGER,metadata_json TEXT,
                excluded_from_training INTEGER)""")
            for key, winner in [("a", 1), ("b", 2), ("c", None)]:
                # Duplicate a across files. The old exporter accepted this false eligibility flag.
                ident = key if key == "a" else f"{key}{file_id}"
                meta = {"humanPlayer": 1, "eligibleForTraining": True, "humanWon": True}
                db.execute(
                    "INSERT INTO games VALUES(?, 'hex8',2,?,'human_vs_ai',?,12,?,1)",
                    (
                        ident,
                        winner,
                        "2026-01-0" + str(file_id if conflict or key != "a" else 1),
                        json.dumps(meta),
                    ),
                )
            db.execute(
                "INSERT INTO games VALUES('other','square8',2,1,'human_vs_ai','2026',2,'{}',1)"
            )
            db.commit()
        finally:
            db.close()
    discovery.find_databases_for_config.return_value = files
    discovery.find_all_databases.return_value = files
    before = [hashlib.sha256(f.path.read_bytes()).hexdigest() for f in files]
    path = "/api/human-games/list" + QUERY
    page = client.get(path + "&offset=1&limit=2", headers=ADMIN)
    if conflict:
        assert page.status_code == 409, page.text
        return
    assert page.status_code == 200, page.text
    data = page.json()
    assert data["skipped_databases"] == 0
    assert data["total"] == 5
    assert data["has_more"]
    assert len(data["games"]) == 2
    assert all(g["eligible_for_training"] is False for g in data["games"])
    wins = client.get(path + "&human_wins_only=true", headers=ADMIN).json()
    assert [g["game_id"] for g in wins["games"]] == ["a"]
    stats = client.get("/api/human-games/stats?board_type=hex8", headers=ADMIN).json()
    assert (stats["total_games"], stats["human_wins"], stats["human_losses"]) == (
        5,
        1,
        2,
    )
    assert [hashlib.sha256(f.path.read_bytes()).hexdigest() for f in files] == before
    assert stats["unassigned"] == 2
    assert stats["human_win_rate"] == 0.333
    assert [g["game_id"] for g in data["games"]] == ["b2", "c1"]
    assert page.headers["cache-control"] == "private, no-store"
    # A missing snapshot must never be created. Preserve both the original
    # file and the reason that this is only a partial review.
    discovery.find_databases_for_config.return_value = files + [
        SimpleNamespace(path=tmp_path / "missing.db")
    ]
    partial = client.get(path, headers=ADMIN).json()
    assert partial["skipped_databases"] == 1
    assert partial["total"] == 5
    assert not (tmp_path / "missing.db").exists()


def test_review_reads_final_seats_without_promoting_a_substitute():
    row = {
        "game_id": "example",
        "winner": 2,
        "board_type": "hex8",
        "num_players": 2,
        "total_moves": 4,
        "created_at": "2026-01-01",
        "metadata_json": json.dumps(
            {
                "humanPlayer": 1,
                "humanWon": False,
                "aiDifficulty": 10,
                "players": [
                    {
                        "playerType": "ai",
                        "playerNumber": 1,
                        "aiMode": "local_heuristic",
                        "aiDifficulty": 10,
                    },
                    {"playerType": "human", "playerNumber": 2},
                ],
            }
        ),
    }
    meta = human_games._summary(row)
    assert meta.human_player == 2 and meta.human_won
    assert meta.ai_difficulty is None and meta.ai_type == "local_heuristic"
    assert meta.eligible_for_training is False


@pytest.mark.parametrize(
    "endpoint",
    ["human-games/export", "online-learning/learn_from_game", "online-learning/validate_merge/hex8/2"],
)
def test_training_paths_block_before_body_processing(offline, endpoint):
    client, discovery, update = offline
    method = client.get if endpoint.endswith("export") else client.post
    assert method("/api/" + endpoint).status_code == 401
    assert not discovery.mock_calls
    update.assert_not_awaited()
