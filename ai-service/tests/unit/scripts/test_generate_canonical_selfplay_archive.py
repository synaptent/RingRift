"""Safety tests for archive_db_in_place() in scripts/generate_canonical_selfplay.py."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

import scripts.generate_canonical_selfplay as gen
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _restrict_to_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def _create_wal_db_with_uncheckpointed_game(db_path: Path) -> None:
    """Create a WAL-mode DB with one base game and one uncheckpointed WAL game."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('base_game')")
        conn.commit()
    finally:
        conn.close()

    # Write a second game with autocheckpoint disabled and capture raw .db + -wal
    # so the uncheckpointed -wal remains on disk after closing.
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA wal_autocheckpoint = 0")
        conn.execute("INSERT INTO games VALUES ('wal_only_game')")
        conn.commit()
        wal_path = db_path.parent / f"{db_path.name}-wal"
        assert wal_path.exists() and wal_path.stat().st_size > 0
        raw_db = db_path.read_bytes()
        raw_wal = wal_path.read_bytes()
    finally:
        conn.close()

    db_path.write_bytes(raw_db)
    (db_path.parent / f"{db_path.name}-wal").write_bytes(raw_wal)


class TestArchiveDbInPlace:
    """archive_db_in_place must checkpoint WAL, refuse open DBs, and never overwrite."""

    def test_checkpoints_wal_into_db_and_leaves_no_wal_behind(self, tmp_path: Path) -> None:
        db_path = tmp_path / "canonical_hex8_2p.db"
        _create_wal_db_with_uncheckpointed_game(db_path)

        archived = gen.archive_db_in_place(db_path)

        assert not db_path.exists()
        assert not (tmp_path / "canonical_hex8_2p.db-wal").exists()
        assert not (tmp_path / "canonical_hex8_2p.db-shm").exists()
        assert archived.exists()

        # Both the base game AND the previously WAL-only game are inside the archived .db.
        conn = sqlite3.connect(str(archived))
        try:
            ids = {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
        finally:
            conn.close()
        assert ids == {"base_game", "wal_only_game"}

    def test_refuses_when_database_is_open_and_moves_nothing(self, tmp_path: Path) -> None:
        db_path = tmp_path / "open_canonical.db"
        _create_wal_db_with_uncheckpointed_game(db_path)

        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("SELECT COUNT(*) FROM games").fetchall()
            with pytest.raises(RuntimeError, match=r"open|locked|checkpoint"):
                gen.archive_db_in_place(db_path)
        finally:
            conn.close()

        assert db_path.exists()
        assert list(tmp_path.glob("*.archived_*")) == []

    def test_refuses_when_writing_lock_or_journal_exists(self, tmp_path: Path) -> None:
        db_path = tmp_path / "locked_canonical.db"
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
            conn.commit()
        finally:
            conn.close()

        lock_path = tmp_path / "locked_canonical.db.writing"
        lock_path.write_text("123\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="write lock"):
            gen.archive_db_in_place(db_path)
        assert db_path.exists()
        lock_path.unlink()

        journal_path = tmp_path / "locked_canonical.db-journal"
        journal_path.write_bytes(b"hot-journal")
        with pytest.raises(RuntimeError, match="journal"):
            gen.archive_db_in_place(db_path)
        assert db_path.exists()
        assert journal_path.exists()
        assert list(tmp_path.glob("*.archived_*")) == []

    def test_refuses_when_wal_checkpoint_reports_busy_and_moves_nothing(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "busy_ckpt.db"
        _create_wal_db_with_uncheckpointed_game(db_path)
        wal_path = tmp_path / "busy_ckpt.db-wal"

        class _BusyCursor:
            def __init__(self, row):
                self._row = row

            def fetchone(self):
                return self._row

        class _BusyConn:
            def execute(self, sql: str):
                if "journal_mode" in sql:
                    return _BusyCursor(("wal",))
                assert "wal_checkpoint(TRUNCATE)" in sql
                return _BusyCursor((1, 4, 2))

            def close(self) -> None:
                return None

        with (
            patch("scripts.generate_canonical_selfplay.sqlite3.connect", return_value=_BusyConn()),
            pytest.raises(RuntimeError, match="WAL checkpoint incomplete"),
        ):
            gen.archive_db_in_place(db_path)

        assert db_path.exists()
        assert wal_path.exists()
        assert list(tmp_path.glob("*.archived_*")) == []

    def test_refuses_when_exclusive_lock_contended_and_moves_nothing(self, tmp_path: Path) -> None:
        db_path = tmp_path / "contended.db"
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
            conn.commit()
        finally:
            conn.close()

        with (
            patch(
                "scripts.generate_canonical_selfplay.fcntl.lockf",
                side_effect=BlockingIOError("locked by another process"),
            ),
            pytest.raises(RuntimeError, match="open or locked"),
        ):
            gen.archive_db_in_place(db_path)

        assert db_path.exists()
        assert list(tmp_path.glob("*.archived_*")) == []

    def test_refuses_when_stray_wal_sits_next_to_non_wal_db(self, tmp_path: Path) -> None:
        db_path = tmp_path / "non_wal.db"
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
            conn.execute("INSERT INTO games VALUES ('g1')")
            conn.commit()
        finally:
            conn.close()

        stray_wal = tmp_path / "non_wal.db-wal"
        stray_wal.write_bytes(b"stray-wal-bytes")

        with pytest.raises(RuntimeError, match=r"uncheckpointed|sidecar"):
            gen.archive_db_in_place(db_path)

        assert db_path.exists()
        assert stray_wal.read_bytes() == b"stray-wal-bytes"
        assert list(tmp_path.glob("*.archived_*")) == []

    def test_never_overwrites_existing_archive_name(self, tmp_path: Path) -> None:
        db_path = tmp_path / "canonical_square8_2p.db"
        fixed_now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)

        class _FixedDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed_now

        # First archive
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
            conn.execute("INSERT INTO games VALUES ('first_archive_game')")
            conn.commit()
        finally:
            conn.close()

        with patch("scripts.generate_canonical_selfplay.datetime", _FixedDatetime):
            first_archived = gen.archive_db_in_place(db_path)

        # Second archive within the exact same second must use a brand-new unused name.
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
            conn.execute("INSERT INTO games VALUES ('second_archive_game')")
            conn.commit()
        finally:
            conn.close()

        with patch("scripts.generate_canonical_selfplay.datetime", _FixedDatetime):
            second_archived = gen.archive_db_in_place(db_path)

        assert first_archived != second_archived
        assert first_archived.exists() and second_archived.exists()

        for path, expected_id in (
            (first_archived, "first_archive_game"),
            (second_archived, "second_archive_game"),
        ):
            check = sqlite3.connect(str(path))
            try:
                ids = [row[0] for row in check.execute("SELECT game_id FROM games").fetchall()]
            finally:
                check.close()
            assert ids == [expected_id]
