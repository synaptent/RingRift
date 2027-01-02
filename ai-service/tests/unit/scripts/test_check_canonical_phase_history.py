"""Input handling for the standalone phase-history checker."""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import check_canonical_phase_history as history


def test_missing_database_is_rejected_without_creating_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "missing" / "games.db"
    assert not db.parent.exists()

    # Exercise the real CLI path, including the database open if the check is skipped.
    try:
        status = history.main(["--db", str(db)])
    except SystemExit as exc:
        status = exc.code

    assert (status, db.parent.exists(), db.exists()) == (2, False, False)
    assert str(db) in capsys.readouterr().err


def test_direct_check_cannot_create_a_replay(tmp_path: Path) -> None:
    db = tmp_path / "missing" / "experimental_replay.db"
    with pytest.raises(history.ReplayInputError, match="existing replay database"):
        history.check_db(str(db))
    assert not db.parent.exists()


def test_directory_is_not_a_database(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        history.main(["--db", str(tmp_path)])
    assert exc.value.code == 2
    assert str(tmp_path) in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["zero", "unrelated", "wrong-games", "view", "text"])
def test_invalid_file_is_rejected_without_changing_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    db = tmp_path / "experimental_input.db"
    if kind == "zero":
        db.touch()
    elif kind == "text":
        db.write_bytes(b"not a SQLite database")
    else:
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE notes (note TEXT)")
            conn.execute("INSERT INTO notes VALUES ('keep this')")
            if kind == "wrong-games":
                conn.execute("CREATE TABLE games (id INTEGER PRIMARY KEY, title TEXT)")
            if kind == "view":
                conn.execute(
                    "CREATE VIEW games AS SELECT 1 AS game_id, 2 AS num_players, 'hex8' AS board_type, '[]' AS moves"
                )
            conn.commit()
    original = db.read_bytes()

    try:
        status = history.main(["--db", str(db)])
    except SystemExit as exc:
        status = exc.code

    assert (status, db.read_bytes() == original) == (2, True)
    assert str(db) in capsys.readouterr().err


def test_empty_initialized_replay_and_unknown_id_keep_their_exit_codes(tmp_path: Path) -> None:
    db = tmp_path / "experimental_empty.db"
    with history.GameReplayDB(str(db)):
        pass
    assert history.main(["--db", str(db)]) == 0
    assert history.main(["--db", str(db), "--game-id", "unknown"]) == 1


def test_legacy_inline_moves_in_wal_are_visible_to_the_input_check(tmp_path: Path) -> None:
    db = tmp_path / "experimental_inline.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER, moves TEXT)")
        conn.commit()
        with patch.object(history, "GameReplayDB") as open_db:
            assert history.main(["--db", str(db)]) == 0
        open_db.assert_called_once_with(str(db))


@pytest.mark.parametrize(
    ("options", "game_ids", "result"),
    [
        ([], None, 0),
        (["--game-id", "second", "--game-id", "first"], ["second", "first"], 1),
    ],
)
def test_existing_file_preserves_game_selection_and_result(
    tmp_path: Path, options: list[str], game_ids: list[str] | None, result: int
) -> None:
    db = tmp_path / "experimental_replay #1%20.db"
    with history.GameReplayDB(str(db)):
        pass
    with patch.object(history, "check_db", return_value=result) as check:
        assert history.main(["--db", str(db), *options]) == result
    check.assert_called_once_with(str(db), game_ids)


@pytest.mark.parametrize("for_migration", [False, True])
def test_empty_db_beside_wal_is_rejected_without_deleting_wal(
    tmp_path: Path, for_migration: bool
) -> None:
    db = tmp_path / "empty_pending.db"
    db.write_bytes(b"")
    wal = db.with_name(db.name + "-wal")
    wal.write_bytes(b"pending-wal-games")

    with pytest.raises(sqlite3.OperationalError, match="sidecar"):
        history.replay_database_kind(db, for_migration=for_migration)

    assert wal.exists()
    assert wal.read_bytes() == b"pending-wal-games"

    with pytest.raises(history.ReplayInputError, match="cannot read replay database"):
        history.check_db(str(db))

    assert wal.exists()
    assert wal.read_bytes() == b"pending-wal-games"


def test_python310_without_sqlite_cantopen_constant_or_errorcode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """replay_database_kind handles empty-with-sidecar and for_migration fallback on Python 3.10."""
    monkeypatch.delattr(sqlite3, "SQLITE_CANTOPEN", raising=False)

    empty_db = tmp_path / "py310_empty.db"
    empty_db.write_bytes(b"")
    wal = empty_db.with_name(empty_db.name + "-wal")
    wal.write_bytes(b"pending-wal-games")

    with pytest.raises(sqlite3.OperationalError, match="sidecar") as exc_info:
        history.replay_database_kind(empty_db, for_migration=True)
    assert getattr(exc_info.value, "sqlite_errorcode", None) == 14
    assert wal.read_bytes() == b"pending-wal-games"

    replay_db = tmp_path / "py310_replay.db"
    with history.GameReplayDB(str(replay_db)):
        pass

    real_inspect = history._inspect_schema

    def _py310_inspect(path: Path, mode: str):
        if mode == "ro":
            raise sqlite3.OperationalError("unable to open database file")
        return real_inspect(path, mode)

    monkeypatch.setattr(history, "_inspect_schema", _py310_inspect)
    assert history.replay_database_kind(replay_db, for_migration=True) == "replay"
    with pytest.raises(sqlite3.OperationalError, match="unable to open database file"):
        history.replay_database_kind(replay_db, for_migration=False)


def test_standalone_cli_help_works_without_pythonpath() -> None:
    script = Path(history.__file__).resolve()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=script.parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--db" in proc.stdout


def test_cyclic_symlink_and_permission_error_are_rejected_with_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    loop = tmp_path / "loop.db"
    loop.symlink_to(loop)

    with pytest.raises(history.ReplayInputError):
        history.check_db(str(loop))

    with pytest.raises(SystemExit) as exc:
        history.main(["--db", str(loop)])
    assert exc.value.code == 2
    assert str(loop) in capsys.readouterr().err

    unreadable = tmp_path / "restricted.db"
    with patch.object(Path, "is_file", side_effect=PermissionError("permission denied")):
        with pytest.raises(history.ReplayInputError, match="cannot access replay database"):
            history.check_db(str(unreadable))
        with pytest.raises(SystemExit) as perm_exc:
            history.main(["--db", str(unreadable)])
    assert perm_exc.value.code == 2
    assert str(unreadable) in capsys.readouterr().err


def test_sqlite_error_during_replay_read_raises_replay_input_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.models import BoardType
    from app.training.initial_state import create_initial_state

    db = tmp_path / "broken_initial_state_schema.db"
    with history.GameReplayDB(str(db)) as replay:
        state = create_initial_state(BoardType.SQUARE8, num_players=2)
        state.id = "g1"
        replay._create_placeholder_game("g1", state)
        replay._store_initial_state("g1", state)

    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "ALTER TABLE game_initial_state RENAME COLUMN initial_state_json TO unexpected_col"
        )

    with pytest.raises(history.ReplayInputError, match="cannot read replay database"):
        history.check_db(str(db))

    with pytest.raises(SystemExit) as exc:
        history.main(["--db", str(db)])
    assert exc.value.code == 2
    assert str(db) in capsys.readouterr().err
