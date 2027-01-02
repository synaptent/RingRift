"""Tests for validate_db_games.py using only disposable temp databases."""

from __future__ import annotations

import logging
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.training.generate_data import create_initial_state
from scripts import validate_db_games as validator


def _table_game_ids(db_path: Path, table: str) -> set[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return {row[0] for row in conn.execute(f"SELECT game_id FROM {table}")}


def _create_ordinary_valid_game_db(db_path: Path, game_id: str = "valid-game-1") -> Path:
    """Create a disposable DB with a genuine legal game using GameReplayDB."""
    db = GameReplayDB(str(db_path))
    state = create_initial_state(BoardType.SQUARE8, 2)
    initial_state = state
    moves = []
    for _ in range(8):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            assert req is not None
            move = GameEngine.synthesize_bookkeeping_move(req, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move)

    state.game_status = GameStatus.COMPLETED
    state.winner = 1
    db.store_game(game_id, initial_state, state, moves, metadata={"source": "unit_test"})
    return db_path


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["validate_db_games.py", *argv])
    return validator.main()


def test_ordinary_valid_game_from_game_replay_db_is_not_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db = _create_ordinary_valid_game_db(tmp_path / "ordinary_valid.db")

    # Confirm the legacy validator itself cannot replay an ordinary GameReplayDB game,
    # and reports it as could_not_check (not invalid).
    stats = validator.validate_database(str(db), max_games=10, delete_invalid=False)
    assert stats["sampled"] == 1
    assert stats["invalid"] == 0
    assert stats["invalid_ids"] == []
    assert stats["could_not_check"] == 1
    assert stats["could_not_check_ids"] == ["valid-game-1"]

    # Direct API call with delete_invalid=True must refuse without deleting anything.
    with pytest.raises(RuntimeError, match=r"disabled|cannot replay|refus"):
        validator.validate_database(str(db), max_games=10, delete_invalid=True)

    # CLI --delete and --delete-all-invalid must both refuse with a clear message.
    for flag in ("--delete", "--delete-all-invalid"):
        rc = _run_cli(monkeypatch, "--db", str(db), flag)
        out = capsys.readouterr().out
        assert rc != 0
        assert "refus" in out.lower() or "disabled" in out.lower()

    # The valid game and all its moves must remain intact in the database.
    assert _table_game_ids(db, "games") == {"valid-game-1"}
    assert _table_game_ids(db, "game_moves") == {"valid-game-1"}


def test_cli_delete_directly_refuses_and_preserves_valid_game(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _create_ordinary_valid_game_db(tmp_path / "ordinary_valid_cli_delete.db")
    rc = _run_cli(monkeypatch, "--db", str(db), "--delete")
    assert rc != 0
    assert _table_game_ids(db, "games") == {"valid-game-1"}
    assert _table_game_ids(db, "game_moves") == {"valid-game-1"}


def test_db_without_move_json_counts_as_could_not_check_and_preserves_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "missing_move_json.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                winner INTEGER
            );
            CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, player INTEGER, move_type TEXT);
            CREATE TABLE game_state_snapshots (game_id TEXT, move_number INTEGER, state_json TEXT);
            CREATE TABLE game_history_entries (game_id TEXT, move_number INTEGER, entry_json TEXT);
            CREATE TABLE game_choices (game_id TEXT, move_number INTEGER, choice_json TEXT);

            INSERT INTO games VALUES ('g1', 'square8', 2, 1);
            INSERT INTO games VALUES ('g2', 'square8', 2, 2);
            INSERT INTO games VALUES ('g3', 'hex8', 2, 1);
            INSERT INTO game_state_snapshots VALUES ('g1', 20, '{"moveHistory":[]}');
            INSERT INTO game_history_entries VALUES ('g2', 1, '{}');
            INSERT INTO game_choices VALUES ('g3', 1, '{}');
            """
        )

    stats = validator.validate_database(str(db), max_games=10, delete_invalid=False)
    assert stats["sampled"] == 3
    assert stats["invalid"] == 0
    assert stats["invalid_ids"] == []
    assert stats["could_not_check"] == 3
    assert set(stats["could_not_check_ids"]) == {"g1", "g2", "g3"}

    rc = _run_cli(monkeypatch, "--db", str(db), "--delete")
    assert rc != 0

    assert _table_game_ids(db, "games") == {"g1", "g2", "g3"}
    assert _table_game_ids(db, "game_state_snapshots") == {"g1"}
    assert _table_game_ids(db, "game_history_entries") == {"g2"}
    assert _table_game_ids(db, "game_choices") == {"g3"}


def test_uncheckable_games_are_counted_separately_and_never_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "uncheckable_cases.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                winner INTEGER
            );
            CREATE TABLE game_moves (
                game_id TEXT,
                move_number INTEGER,
                player INTEGER,
                move_type TEXT,
                move_json TEXT
            );
            CREATE TABLE game_state_snapshots (game_id TEXT, move_number INTEGER, state_json TEXT);

            INSERT INTO games VALUES ('no_moves', 'square8', 2, 1);
            INSERT INTO game_state_snapshots VALUES ('no_moves', 10, '{"state":1}');

            INSERT INTO games VALUES ('bad_json', 'square8', 2, 1);
            INSERT INTO game_moves VALUES ('bad_json', 0, 1, 'place_ring', '{broken');
            INSERT INTO game_state_snapshots VALUES ('bad_json', 10, '{"state":2}');

            INSERT INTO games VALUES ('null_json', 'square8', 2, 1);
            INSERT INTO game_moves VALUES ('null_json', 0, 1, 'place_ring', NULL);
            INSERT INTO game_state_snapshots VALUES ('null_json', 10, '{"state":3}');

            INSERT INTO games VALUES ('list_json', 'square8', 2, 1);
            INSERT INTO game_moves VALUES ('list_json', 0, 1, 'place_ring', '[1, 2, 3]');
            INSERT INTO game_state_snapshots VALUES ('list_json', 10, '{"state":6}');

            INSERT INTO games VALUES ('unknown_move', 'square8', 2, 1);
            INSERT INTO game_moves VALUES ('unknown_move', 0, 1, 'quantum_hop', '{"type":"quantum_hop"}');
            INSERT INTO game_state_snapshots VALUES ('unknown_move', 10, '{"state":4}');

            INSERT INTO games VALUES ('unknown_board', 'pentagon99', 2, 1);
            INSERT INTO game_moves VALUES ('unknown_board', 0, 1, 'place_ring', '{"type":"place_ring","to":{"x":0,"y":0}}');
            INSERT INTO game_state_snapshots VALUES ('unknown_board', 10, '{"state":5}');
            """
        )

    stats = validator.validate_database(str(db), max_games=20, delete_invalid=False)
    expected_ids = {"no_moves", "bad_json", "null_json", "list_json", "unknown_move", "unknown_board"}
    assert stats["sampled"] == 6
    assert stats["valid"] == 0
    assert stats["invalid"] == 0
    assert stats["invalid_ids"] == []
    assert stats["could_not_check"] == 6
    assert set(stats["could_not_check_ids"]) == expected_ids
    assert stats["could_not_check_reasons"]

    rc = _run_cli(monkeypatch, "--db", str(db), "--delete")
    assert rc != 0

    assert _table_game_ids(db, "games") == expected_ids
    assert _table_game_ids(db, "game_state_snapshots") == expected_ids


def test_cli_report_logs_could_not_check_without_mutating_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    db = _create_ordinary_valid_game_db(tmp_path / "readonly_report.db")
    before = db.read_bytes()

    with caplog.at_level(logging.INFO, logger=validator.logger.name):
        rc = _run_cli(monkeypatch, "--db", str(db), "--max-games", "10")

    assert rc == 0
    assert db.read_bytes() == before
    assert "Could not check: 1" in caplog.text


@pytest.mark.parametrize("bad_limit", [-1, True, False, 1.5])
def test_validate_database_rejects_invalid_max_games(tmp_path: Path, bad_limit) -> None:
    db = _create_ordinary_valid_game_db(tmp_path / "limit_check.db")
    with pytest.raises(ValueError, match="max_games"):
        validator.validate_database(str(db), max_games=bad_limit)


def test_cli_rejects_negative_max_games_and_directory_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db = _create_ordinary_valid_game_db(tmp_path / "valid.db")
    with pytest.raises(SystemExit) as exc_info:
        _run_cli(monkeypatch, "--db", str(db), "--max-games", "-1")
    assert exc_info.value.code == 2
    assert "--max-games" in capsys.readouterr().err

    db_dir = tmp_path / "not_a_db"
    db_dir.mkdir()
    with pytest.raises(SystemExit) as exc_info:
        _run_cli(monkeypatch, "--db", str(db_dir))
    assert exc_info.value.code == 2
    assert "directory" in capsys.readouterr().err.lower()


def test_cli_returns_nonzero_on_unreadable_corrupt_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"not sqlite data" * 16)
    rc = _run_cli(monkeypatch, "--db", str(corrupt))
    assert rc == 1
