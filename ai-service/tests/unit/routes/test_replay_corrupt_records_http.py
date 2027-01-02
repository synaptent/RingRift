"""Regression tests for corrupt stored replay rows and non-finite evals in app/routes/replay.py."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, Move
from app.routes.replay import reset_replay_db, router
from app.training.initial_state import create_initial_state


def _store_small_game(db_path: Path, game_id: str = "replay-corrupt-1") -> None:
    """Create a valid 5-move canonical square8 2p game in a temporary GameReplayDB."""
    initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    state = initial.model_copy(deep=True)
    moves: list[Move] = []
    for idx in range(5):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            base = legal[0]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            assert req is not None
            base = GameEngine.synthesize_bookkeeping_move(req, state)
            assert base is not None
        mv = base.model_copy(update={"id": f"m{idx + 1}", "move_number": idx + 1, "timestamp": datetime.now()})
        moves.append(mv)
        state = GameEngine.apply_move(state, mv, trace_mode=True)

    final = state.model_copy(deep=True)
    final.game_status = GameStatus.COMPLETED
    final.winner = 1

    with GameReplayDB(str(db_path)) as db:
        db.store_game(
            game_id=game_id,
            initial_state=initial,
            final_state=final,
            moves=moves,
            metadata={"source": "test", "termination_reason": "ring_elimination"},
        )


@pytest.fixture
def replay_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Temporary SQLite replay DB wired into a real FastAPI TestClient."""
    db_path = tmp_path / "replay.db"
    _store_small_game(db_path)
    monkeypatch.setenv("GAME_REPLAY_DB_PATH", str(db_path))
    reset_replay_db()
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app, raise_server_exceptions=False)
    try:
        yield client, db_path
    finally:
        reset_replay_db()


def test_get_state_legacy_corrupt_opening_and_moves_return_409(replay_env) -> None:
    """GET /state?legacy=true must return 409 (not 500) on corrupt initial state or moves."""
    client, db_path = replay_env

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET move_json = '{corrupt' WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    resp_moves = client.get("/api/replay/games/replay-corrupt-1/state?move_number=1&legacy=true")
    assert resp_moves.status_code == 409, resp_moves.text
    assert "gameState" not in resp_moves.json()

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_initial_state SET initial_state_json = '{corrupt' WHERE game_id = 'replay-corrupt-1'"
        )
        conn.commit()
    resp_opening = client.get("/api/replay/games/replay-corrupt-1/state?move_number=0&legacy=true")
    assert resp_opening.status_code == 409, resp_opening.text
    assert "gameState" not in resp_opening.json()


def test_get_state_survives_malformed_optional_engine_pv(replay_env) -> None:
    """Corrupt optional engine_pv must not break valid GET /state reconstruction."""
    client, db_path = replay_env

    # 1. Corrupt engine_pv JSON on move 0 (state at move_number=1 is still valid).
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET engine_pv = '{not-json' WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    resp = client.get("/api/replay/games/replay-corrupt-1/state?move_number=1")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["moveNumber"] == 1
    assert body["engineEval"] is None
    assert body["enginePV"] is None

    # 2. Wrong JSON shape for engine_pv (dict instead of list[str]) while preserving valid engine_eval.
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET engine_pv = '{\"pv\": 1}', engine_eval = 0.25 "
            "WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    resp2 = client.get("/api/replay/games/replay-corrupt-1/state?move_number=1")
    assert resp2.status_code == 200, resp2.text
    body2 = resp2.json()
    assert body2["moveNumber"] == 1
    assert body2["engineEval"] == pytest.approx(0.25)
    assert body2["enginePV"] is None

    # Negative control: valid finite engine_eval and list[str] engine_pv are preserved verbatim.
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET engine_pv = '[\"a1\", \"b2\"]', engine_eval = 0.42 "
            "WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    resp3 = client.get("/api/replay/games/replay-corrupt-1/state?move_number=1")
    assert resp3.status_code == 200, resp3.text
    body3 = resp3.json()
    assert body3["engineEval"] == pytest.approx(0.42)
    assert body3["enginePV"] == ["a1", "b2"]


def test_get_moves_corrupt_json_and_wrong_shape_return_409(replay_env) -> None:
    """GET /moves must return 409 (not 500) on wrong move JSON shape or corrupt move JSON."""
    client, db_path = replay_env

    # 1. Wrong JSON shape (JSON list instead of object for move_json) must return 409, not 500.
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET move_json = '[]' WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    resp_shape = client.get("/api/replay/games/replay-corrupt-1/moves")
    assert resp_shape.status_code == 409, resp_shape.text
    assert "moves" not in resp_shape.json()

    # 2. Corrupt move_json must return 409 Conflict, not 500.
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET move_json = '{corrupt' WHERE game_id = 'replay-corrupt-1' AND move_number = 1"
        )
        conn.commit()
    resp_bad = client.get("/api/replay/games/replay-corrupt-1/moves")
    assert resp_bad.status_code == 409, resp_bad.text
    assert "moves" not in resp_bad.json()


def test_get_choices_corrupt_json_and_wrong_shape_return_409(replay_env) -> None:
    """GET /choices must return 409 (not 500) on corrupt JSON or wrong stored choice schema."""
    client, db_path = replay_env

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            INSERT INTO game_choices (
                game_id, move_number, choice_type, player, options_json, selected_option_json, ai_reasoning
            ) VALUES ('replay-corrupt-1', 0, 'ring_elimination', 1, '{corrupt', '{}', NULL)
            """
        )
        conn.commit()
    resp_corrupt = client.get("/api/replay/games/replay-corrupt-1/choices?move_number=0")
    assert resp_corrupt.status_code == 409, resp_corrupt.text
    assert "choices" not in resp_corrupt.json()

    # Wrong JSON shape (options_json is an object instead of a list of dicts).
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_choices SET options_json = '{}' WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    resp_shape = client.get("/api/replay/games/replay-corrupt-1/choices?move_number=0")
    assert resp_shape.status_code == 409, resp_shape.text
    assert "choices" not in resp_shape.json()
