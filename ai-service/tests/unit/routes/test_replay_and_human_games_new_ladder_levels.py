"""Tests that replay and human-games routes preserve NEW_LADDER levels up to MOST_LEVELS."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.models.core import MOST_LEVELS
from app.routes import (
    human_games as human_games_route,
    replay as replay_route,
)
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state


def _play_short_game(board: BoardType = BoardType.SQUARE8, plies: int = 6):
    initial = create_initial_state(board, 2)
    rules = DefaultRulesEngine()
    state = initial
    moves = []
    for _ in range(plies):
        move = rules.get_valid_moves(state, state.current_player)[0]
        state = GameEngine.apply_move(state, move, trace_mode=True)
        moves.append(move)
    return initial, state, moves


@pytest.mark.parametrize("level", [11, 13, 17, MOST_LEVELS])
def test_replay_routes_preserve_new_ladder_local_heuristic_levels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: int
) -> None:
    db = GameReplayDB(str(tmp_path / "replay.db"))
    monkeypatch.setattr(replay_route, "_db_instance", db)
    try:
        initial, final, moves = _play_short_game()
        initial_dict = initial.model_dump(mode="json", by_alias=True)
        final_dict = final.model_dump(mode="json", by_alias=True)
        for p in (initial_dict["players"][1], final_dict["players"][1]):
            p["type"] = "ai"
            p["aiDifficulty"] = level
        final_dict["gameStatus"] = "completed"
        final_dict["winner"] = 1
        final_dict["players"][1]["aiProfile"] = {
            "mode": "local_heuristic",
            "difficulty": level,
            "localAfterMove": 2,
        }

        payload = {
            "gameId": f"new-ladder-{level}",
            "initialState": initial_dict,
            "finalState": final_dict,
            "moves": [m.model_dump(mode="json", by_alias=True) for m in moves],
            "metadata": {"source": "sandbox", "termination_reason": "ring_elimination"},
        }

        client = TestClient(app_main.app)
        stored = client.post("/api/replay/games", json=payload)
        assert stored.status_code == 200, stored.text

        # GET /api/replay/games/{game_id} must expose requestedDifficulty for 11..MOST_LEVELS.
        detail = client.get(f"/api/replay/games/new-ladder-{level}")
        assert detail.status_code == 200, detail.text
        ai_player = next(p for p in detail.json()["players"] if p["playerNumber"] == 2)
        assert ai_player["aiMode"] == "local_heuristic"
        assert ai_player["requestedDifficulty"] == level
        assert ai_player["localAfterMove"] == 2

        # GET /api/replay/games/{game_id}/state must restore aiProfile at move >= localAfterMove.
        state_resp = client.get(
            f"/api/replay/games/new-ladder-{level}/state",
            params={"move_number": 3},
        )
        assert state_resp.status_code == 200, state_resp.text
        replayed_ai = next(
            p for p in state_resp.json()["gameState"]["players"] if p["playerNumber"] == 2
        )
        assert replayed_ai["aiProfile"] == {
            "difficulty": level,
            "mode": "local_heuristic",
            "localAfterMove": 2,
        }

        # Identical re-upload must still deduplicate cleanly with the preserved level.
        dedup = client.post("/api/replay/games", json=payload)
        assert dedup.status_code == 200, dedup.text
        assert dedup.json()["deduplicated"] is True
        assert dedup.json()["matchedContent"] is True
    finally:
        db.close()


def test_replay_and_human_games_reject_out_of_range_and_boolean_levels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = GameReplayDB(str(tmp_path / "bounds.db"))
    monkeypatch.setattr(replay_route, "_db_instance", db)
    try:
        initial, final, moves = _play_short_game()
        for bad_level, game_id in ((0, "bad-zero"), (MOST_LEVELS + 1, "bad-high"), (True, "bad-bool")):
            db.store_game(
                game_id,
                initial,
                final,
                moves,
                metadata={
                    "source": "human_vs_ai",
                    "players": [
                        {"playerNumber": 1, "playerType": "human"},
                        {
                            "playerNumber": 2,
                            "playerType": "ai",
                            "playerId": final.players[1].id,
                            "aiMode": "local_heuristic",
                            "requestedDifficulty": bad_level,
                            "localAfterMove": 0,
                        },
                    ],
                },
            )
            client = TestClient(app_main.app)
            detail = client.get(f"/api/replay/games/{game_id}")
            assert detail.status_code == 200
            ai_player = next(p for p in detail.json()["players"] if p["playerNumber"] == 2)
            assert ai_player["requestedDifficulty"] is None

            row = db.get_game_metadata(game_id)
            assert row is not None
            summary = human_games_route._summary(row)
            assert summary.ai_difficulty is None
    finally:
        db.close()


@pytest.mark.parametrize("level", [11, 15, 17, MOST_LEVELS])
def test_human_games_list_preserves_new_ladder_ai_difficulty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: int
) -> None:
    db_path = tmp_path / f"human_{level}.db"
    db = GameReplayDB(str(db_path))
    try:
        initial, final, moves = _play_short_game()
        db.store_game(
            f"human-new-ladder-{level}",
            initial,
            final,
            moves,
            metadata={
                "source": "human_vs_ai",
                "players": [
                    {"playerNumber": 1, "playerType": "human"},
                    {
                        "playerNumber": 2,
                        "playerType": "ai",
                        "aiDifficulty": level,
                        "aiType": "gumbel_mcts",
                        "aiMode": "service",
                    },
                ],
            },
        )
    finally:
        db.close()

    fake_discovery = SimpleNamespace(
        find_databases_for_config=lambda *_a, **_kw: [SimpleNamespace(path=str(db_path))],
        find_all_databases=lambda **_kw: [SimpleNamespace(path=str(db_path))],
    )
    monkeypatch.setattr(human_games_route, "get_discovery", lambda: fake_discovery)
    monkeypatch.setattr(app_main, "ADMIN_API_KEY", "test-admin-key")

    client = TestClient(app_main.app)
    resp = client.get(
        "/api/human-games/list",
        params={"board_type": "square8", "num_players": 2},
        headers={"X-Admin-Key": "test-admin-key"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total"] == 1
    assert body["games"][0]["ai_difficulty"] == level
    assert body["games"][0]["ai_type"] == "gumbel_mcts"
