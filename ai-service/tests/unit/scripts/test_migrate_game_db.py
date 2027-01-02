"""Regression tests for scripts/migrate_game_db.py."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from scripts import migrate_game_db as migrate


def test_status_missing_and_corrupt_db_return_false_and_exit_nonzero(tmp_path: Path) -> None:
    """--status must report False and exit non-zero on missing or corrupt databases."""
    missing = tmp_path / "does_not_exist.db"
    assert migrate.show_status(str(missing)) is False
    assert not missing.exists()
    assert migrate.main(["--db", str(missing), "--status"]) == 1

    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"not a valid sqlite database")
    assert migrate.show_status(str(corrupt)) is False
    assert migrate.main(["--db", str(corrupt), "--status"]) == 1


def test_directory_db_is_rejected_with_exit_2_and_false(tmp_path: Path) -> None:
    """Directory paths must be rejected upfront (exit 2 via CLI, False via helpers)."""
    assert migrate.show_status(str(tmp_path)) is False
    assert migrate.run_migration(str(tmp_path)) is False

    for flag in ("--status", "--migrate"):
        with pytest.raises(SystemExit) as exc:
            migrate.main(["--db", str(tmp_path), flag])
        assert exc.value.code == 2


@pytest.mark.parametrize("raw_value", [None, "not-a-number", ""])
def test_null_and_non_int_schema_version_handled_cleanly(
    tmp_path: Path, raw_value: str | None
) -> None:
    """NULL or non-integer schema_version in schema_metadata must raise ValueError and fail cleanly."""
    db_path = tmp_path / "bad_version.db"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE schema_metadata (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO schema_metadata (key, value) VALUES ('schema_version', ?)", (raw_value,))
        conn.commit()

    with pytest.raises(ValueError, match="schema_version"):
        migrate.get_db_schema_version(str(db_path))

    assert migrate.show_status(str(db_path)) is False
    assert migrate.run_migration(str(db_path)) is False
    assert migrate.main(["--db", str(db_path), "--status"]) == 1
    assert migrate.main(["--db", str(db_path), "--migrate", "--dry-run"]) == 1


def test_status_and_dry_run_migration_on_valid_v1_db(tmp_path: Path) -> None:
    """Negative control: valid v1 DB succeeds on --status and --migrate --dry-run without mutating disk."""
    db_path = tmp_path / "v1.db"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g1')")
        conn.commit()
    before = db_path.read_bytes()

    assert migrate.get_db_schema_version(str(db_path)) == 1
    assert migrate.show_status(str(db_path)) is True
    assert migrate.main(["--db", str(db_path), "--status"]) == 0
    assert migrate.main(["--db", str(db_path), "--migrate", "--dry-run"]) == 0
    assert db_path.read_bytes() == before
    assert list(tmp_path.glob("*.backup.*")) == []
