"""Regression tests for corrupt stored replay rows and non-finite evals in app/routes/replay.py."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.db.game_replay import GameReplayDB
from app.db.unified_recording import RecordingQualityGate
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, Move
from app.routes import human_games
from app.routes.replay import StoreGameRequest, reset_replay_db, router, store_game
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


def test_get_state_omits_nonfinite_engine_eval_and_survives_invalid_utf8_engine_pv(replay_env) -> None:
    """Non-finite SQLite engine_eval or invalid UTF-8 engine_pv must not 500-crash GET /state."""
    client, db_path = replay_env

    for bad_sql in ("9e999", "-9e999"):
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                f"UPDATE game_moves SET engine_eval = {bad_sql}, engine_pv = NULL "
                "WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
            )
            conn.commit()
        resp = client.get("/api/replay/games/replay-corrupt-1/state?move_number=1")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["moveNumber"] == 1
        assert body["engineEval"] is None

    # Invalid UTF-8 bytes in optional engine_pv must be ignored rather than raising OperationalError (500).
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET engine_eval = 0.5, engine_pv = CAST(X'FFFE' AS TEXT) "
            "WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    resp_utf8 = client.get("/api/replay/games/replay-corrupt-1/state?move_number=1")
    assert resp_utf8.status_code == 200, resp_utf8.text
    body_utf8 = resp_utf8.json()
    assert body_utf8["moveNumber"] == 1
    assert body_utf8["enginePV"] is None


def test_get_moves_rejects_nonfinite_engine_eval_json_and_invalid_utf8_with_409(replay_env) -> None:
    """GET /moves must return 409 (not 500) on non-finite engine_eval, NaN/Infinity JSON, or bad UTF-8."""
    client, db_path = replay_env

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET engine_eval = 9e999 WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    resp_inf = client.get("/api/replay/games/replay-corrupt-1/moves")
    assert resp_inf.status_code == 409, resp_inf.text
    assert "moves" not in resp_inf.json()

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET engine_eval = NULL, move_json = '{\"id\":\"m1\",\"x\":Infinity}' "
            "WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    resp_const = client.get("/api/replay/games/replay-corrupt-1/moves")
    assert resp_const.status_code == 409, resp_const.text
    assert "moves" not in resp_const.json()

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET move_json = CAST(X'FFFE' AS TEXT) "
            "WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    resp_utf8 = client.get("/api/replay/games/replay-corrupt-1/moves")
    assert resp_utf8.status_code == 409, resp_utf8.text
    assert "moves" not in resp_utf8.json()


@pytest.mark.asyncio
async def test_store_game_offloads_validation_and_quality_gate_off_event_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """POST /api/replay/games must run Pydantic state/move parsing and quality-gate checks off the event loop."""
    db_path = tmp_path / "store_offload.db"
    monkeypatch.setenv("GAME_REPLAY_DB_PATH", str(db_path))
    reset_replay_db()

    initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    state = initial.model_copy(deep=True)
    moves: list[dict] = []
    for idx in range(5):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        base = legal[0] if legal else GameEngine.synthesize_bookkeeping_move(
            GameEngine.get_phase_requirement(state, state.current_player), state
        )
        assert base is not None
        mv = base.model_copy(update={"id": f"m{idx + 1}", "move_number": idx + 1, "timestamp": datetime.now()})
        moves.append(mv.model_dump(mode="json", by_alias=True))
        state = GameEngine.apply_move(state, mv, trace_mode=True)
    final = state.model_copy(update={"game_status": GameStatus.COMPLETED, "winner": 1})

    loop_tid = threading.get_ident()
    seen_tids: list[int] = []
    orig_validate = RecordingQualityGate.validate

    def recording_validate(self, *args, **kwargs):
        seen_tids.append(threading.get_ident())
        return orig_validate(self, *args, **kwargs)

    monkeypatch.setattr(RecordingQualityGate, "validate", recording_validate)
    try:
        req = StoreGameRequest(
            gameId="store-offload-1",
            initialState=initial.model_dump(mode="json", by_alias=True),
            finalState=final.model_dump(mode="json", by_alias=True),
            moves=moves,
            metadata={"source": "sandbox"},
        )
        resp = await store_game(req)
    finally:
        reset_replay_db()

    assert resp.success is True
    assert resp.gameId == "store-offload-1"
    assert len(seen_tids) == 1
    assert seen_tids[0] != loop_tid


def test_human_games_get_discovery_initializes_once_under_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent calls to human_games.get_discovery() must initialize the singleton once."""
    created: list[object] = []
    barrier = threading.Barrier(4)

    class SlowDiscovery:
        def __init__(self) -> None:
            time.sleep(0.02)
            created.append(self)

    monkeypatch.setattr(human_games, "_discovery", None)
    monkeypatch.setattr(human_games, "GameDiscovery", SlowDiscovery)

    def worker() -> object:
        barrier.wait()
        return human_games.get_discovery()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: worker(), range(4)))

    assert len(created) == 1
    assert all(item is created[0] for item in results)


@pytest.mark.parametrize("number", ["1e400", "-1e400", "1.5e-4"])
def test_move_metadata_exponents(replay_env, number: str) -> None:
    """Reject a numeric overflow before the HTTP response can silently turn it into null."""
    client, db_path = replay_env
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE game_moves SET move_json = ? WHERE game_id = 'replay-corrupt-1' AND move_number = 0",
            ('{"id":"m1","metadata":{"score":' + number + "}}",),
        )
    response = client.get("/api/replay/games/replay-corrupt-1/moves")
    if number == "1.5e-4":
        assert response.status_code == 200, response.text
        assert response.json()["moves"][0]["move"]["metadata"]["score"] == 1.5e-4
    else:
        assert response.status_code == 409, response.text
        assert "moves" not in response.json()


@pytest.mark.parametrize("number", ["1e400", "-1e400", "Infinity", "1.5e-4"])
def test_get_choices_rejects_exponent_overflow_and_preserves_finite(replay_env, number: str) -> None:
    """GET /choices must reject non-finite numeric exponents with 409 and keep finite values intact."""
    client, db_path = replay_env
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            INSERT INTO game_choices (
                game_id, move_number, choice_type, player, options_json, selected_option_json, ai_reasoning
            ) VALUES ('replay-corrupt-1', 0, 'ring_elimination', 1, ?, '{"id":"opt1"}', NULL)
            """,
            ('[{"id":"opt1","score":' + number + "}]",),
        )
        conn.commit()
    response = client.get("/api/replay/games/replay-corrupt-1/choices?move_number=0")
    if number == "1.5e-4":
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["options"][0]["score"] == 1.5e-4
    else:
        assert response.status_code == 409, response.text
        assert "choices" not in response.json()


def test_get_choices_invalid_utf8_returns_409(replay_env) -> None:
    """GET /choices must return 409 (not 500 OperationalError) on invalid UTF-8 bytes."""
    client, db_path = replay_env
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            INSERT INTO game_choices (
                game_id, move_number, choice_type, player, options_json, selected_option_json, ai_reasoning
            ) VALUES ('replay-corrupt-1', 0, 'ring_elimination', 1, CAST(X'FFFE' AS TEXT), '{}', NULL)
            """
        )
        conn.commit()
    response = client.get("/api/replay/games/replay-corrupt-1/choices?move_number=0")
    assert response.status_code == 409, response.text
    assert "choices" not in response.json()


@pytest.mark.parametrize("bad_sql", ["'{\"a1\": 1e400}'", "'{\"a1\": Infinity}'", "CAST(X'FFFE' AS TEXT)"])
def test_get_move_probs_batch_rejects_nonfinite_and_invalid_utf8(replay_env, bad_sql: str) -> None:
    """get_move_probs_batch must raise ValueError on exponent overflow, Infinity, or invalid UTF-8."""
    _, db_path = replay_env
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            f"UPDATE game_moves SET move_probs = {bad_sql} "
            "WHERE game_id = 'replay-corrupt-1' AND move_number = 0"
        )
        conn.commit()
    with GameReplayDB(str(db_path)) as db, pytest.raises(ValueError, match="Malformed move_probs JSON"):
        db.get_move_probs_batch(["replay-corrupt-1"])
