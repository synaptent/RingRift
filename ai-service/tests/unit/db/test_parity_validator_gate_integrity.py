"""Regression tests for parity gate certification and TS hash persistence integrity."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from app.db import parity_validator
from app.db.game_replay import GameReplayDB, _compute_state_hash
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state


def _play_short_game() -> tuple[list, list]:
    states = [create_initial_state(board_type=BoardType.SQUARE8, num_players=2)]
    moves = []
    for _ in range(6):
        state = states[-1]
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            assert req is not None
            move = GameEngine.synthesize_bookkeeping_move(req, state)
        moves.append(move)
        states.append(GameEngine.apply_move(state, move, trace_mode=True))
    return states, moves


def _make_summaries(states: list) -> dict[int, parity_validator.StateSummary]:
    return {
        k: parity_validator.StateSummary(
            move_index=k - 1,
            current_player=state.current_player,
            current_phase=state.current_phase.value,
            game_status=state.game_status.value,
            state_hash=_compute_state_hash(state),
        )
        for k, state in enumerate(states)
    }


def _make_two_game_db(db_path: Path, states: list, moves: list) -> None:
    with GameReplayDB(str(db_path), enforce_canonical_history=False) as db:
        db.store_game("g1", states[0], states[-1], moves)
        db.store_game("g2", states[0], states[-1], moves)


def _read_gate_status(db_path: Path) -> str | None:
    with closing(sqlite3.connect(str(db_path))) as conn:
        row = conn.execute(
            "SELECT value FROM schema_metadata WHERE key = 'parity_gate_status'"
        ).fetchone()
    return row[0] if row else None


def test_validate_database_with_ts_hashes_partial_sample_cannot_certify_passed(
    tmp_path: Path,
) -> None:
    """Validating only max_games < total DB games (or skipping 0-move games) must record 'partial'."""
    states, moves = _play_short_game()
    summaries = _make_summaries(states)

    db_path = tmp_path / "sampled.db"
    _make_two_game_db(db_path, states, moves)
    with GameReplayDB(str(db_path), enforce_canonical_history=False) as db:
        assert parity_validator.store_ts_hashes(db, "g1", summaries) == len(summaries)
        assert parity_validator.store_ts_hashes(db, "g2", summaries) == len(summaries)

    result = parity_validator.validate_database_with_ts_hashes(
        db_path, max_games=1, update_status=True
    )
    assert result["passed"] == 1
    assert result["failed"] == 0
    assert _read_gate_status(db_path) == "partial"

    # Also verify a DB with an unchecked 0-move game cannot be certified 'passed'.
    orphan_db = tmp_path / "with_orphan.db"
    _make_two_game_db(orphan_db, states, moves)
    with GameReplayDB(str(orphan_db), enforce_canonical_history=False) as db:
        parity_validator.store_ts_hashes(db, "g1", summaries)
    with closing(sqlite3.connect(str(orphan_db))) as conn, conn:
        conn.execute("DELETE FROM game_moves WHERE game_id = 'g2'")
        conn.execute("UPDATE games SET total_moves = 0 WHERE game_id = 'g2'")

    result_orphan = parity_validator.validate_database_with_ts_hashes(
        orphan_db, update_status=True
    )
    assert result_orphan["passed"] == 1
    assert _read_gate_status(orphan_db) == "partial"


def test_populate_ts_hashes_from_validation_partial_sample_cannot_certify_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Populating TS hashes for max_games < total DB games must record 'partial', never 'passed'."""
    states, moves = _play_short_game()
    summaries = _make_summaries(states)

    db_path = tmp_path / "populate_sampled.db"
    _make_two_game_db(db_path, states, moves)

    monkeypatch.setattr(parity_validator, "_is_ts_replay_available", lambda: True)
    monkeypatch.setattr(
        parity_validator,
        "_run_ts_replay",
        lambda _db_path, _game_id: (len(moves), summaries),
    )

    result = parity_validator.populate_ts_hashes_from_validation(db_path, max_games=1)
    assert result["passed"] == 1
    assert result["failed"] == 0
    assert _read_gate_status(db_path) == "partial"

    # Also verify when an unchecked 0-move game exists in the DB.
    orphan_db = tmp_path / "populate_orphan.db"
    _make_two_game_db(orphan_db, states, moves)
    with closing(sqlite3.connect(str(orphan_db))) as conn, conn:
        conn.execute("DELETE FROM game_moves WHERE game_id = 'g2'")
        conn.execute("UPDATE games SET total_moves = 0 WHERE game_id = 'g2'")

    result_orphan = parity_validator.populate_ts_hashes_from_validation(orphan_db)
    assert result_orphan["passed"] == 1
    assert result_orphan["failed"] == 0
    assert _read_gate_status(orphan_db) == "partial"


def test_store_ts_hashes_returns_zero_on_rollback_and_populate_does_not_mark_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mid-transaction SQLite failure in store_ts_hashes must return 0 and fail populate_ts_hashes_for_game."""
    states, moves = _play_short_game()
    summaries = _make_summaries(states)
    db_path = tmp_path / "rollback.db"
    with GameReplayDB(str(db_path), enforce_canonical_history=False) as db:
        db.store_game("g1", states[0], states[-1], moves)
        parity_validator._ensure_ts_hashes_table(db)

    # Inject a deterministic SQLite failure on the third inserted hash (move_number = 2).
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute(
            """
            CREATE TRIGGER fail_third_hash
            BEFORE INSERT ON ts_parity_hashes
            WHEN NEW.move_number = 2
            BEGIN
                SELECT RAISE(ABORT, 'simulated write failure');
            END;
            """
        )

    monkeypatch.setattr(
        parity_validator,
        "_run_ts_replay",
        lambda _db_path, _game_id: (len(moves), summaries),
    )

    with GameReplayDB(str(db_path), enforce_canonical_history=False) as db:
        stored = parity_validator.store_ts_hashes(db, "g1", summaries)
        assert stored == 0
        assert parity_validator.get_ts_hashes(db, "g1") is None

        with pytest.raises(RuntimeError, match="Failed to store TypeScript"):
            parity_validator.populate_ts_hashes_for_game(db, db_path, "g1")

    with closing(sqlite3.connect(str(db_path))) as conn:
        status = conn.execute(
            "SELECT parity_status FROM games WHERE game_id = 'g1'"
        ).fetchone()[0]
    assert status != "passed"
