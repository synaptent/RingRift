"""A replacement game committed just as the repair detaches the live name must survive."""

from __future__ import annotations

import multiprocessing
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.db import integrity


def _leave_uncheckpointed_wal(path: Path) -> None:
    db = sqlite3.connect(path, isolation_level=None)
    assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    db.execute("CREATE TABLE games(id TEXT PRIMARY KEY)")
    db.execute("INSERT INTO games VALUES ('old')")
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.execute("INSERT INTO games VALUES ('new')")
    os._exit(0)  # Simulate a crash without SQLite's last-close checkpoint.


def _commit_replacement(path: Path, sync) -> None:
    db = sqlite3.connect(path, isolation_level=None)
    assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    assert db.execute("SELECT count(*) FROM sqlite_master").fetchone() == (0,)
    sync.wait()  # Open the index while the original name is first available.
    sync.wait()  # Write only after the repair has released its locks.
    db.execute("CREATE TABLE games(id TEXT PRIMARY KEY)")
    db.execute("INSERT INTO games VALUES ('replacement')")
    assert not db.in_transaction
    assert db.execute("SELECT id FROM games").fetchall() == [("replacement",)]
    sync.wait()  # Keep both databases available for independent readers.
    sync.wait()
    os._exit(0)  # A committed game must survive without a graceful shutdown.


def _join(worker) -> None:
    worker.join(15)
    if worker.is_alive():
        worker.terminate()
        worker.join(2)
    assert worker.exitcode == 0


def _games(path: Path) -> set[str]:
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True)) as db:
        return {row[0] for row in db.execute("SELECT id FROM games")}


@pytest.mark.parametrize("repair", [True, False])
def test_committed_replacement_survives_abrupt_exit(tmp_path: Path, repair: bool) -> None:
    path = tmp_path / "games.db"
    ctx = multiprocessing.get_context("spawn")
    original = ctx.Process(target=_leave_uncheckpointed_wal, args=(path,))
    original.start()
    _join(original)
    assert Path(f"{path}-wal").stat().st_size > 0

    sync = ctx.Barrier(2, timeout=10)
    replacement = ctx.Process(target=_commit_replacement, args=(path, sync))
    unlink, rename = Path.unlink, Path.rename

    def start_on_detach(file: Path) -> None:
        if file == path:
            replacement.start()
            sync.wait()

    def remove(file: Path, **kwargs) -> None:
        unlink(file, **kwargs)
        start_on_detach(file)

    def move(file: Path, target: Path) -> Path:
        result = rename(file, target)
        start_on_detach(file)
        return result

    try:
        with patch.object(Path, "unlink", remove), patch.object(Path, "rename", move):
            if repair:
                assert not integrity.recover_corrupted_database(path)
            else:
                with patch.object(integrity, "check_database_integrity", return_value=(False, "forced")):
                    integrity.check_and_repair_databases(tmp_path, auto_repair=False, min_size_bytes=1)
        sync.wait()
        sync.wait()
        try:
            [archive] = (tmp_path / "corrupted").glob("*.db.corrupted")
            assert _games(archive) == {"old", "new"}
            assert _games(path) == {"replacement"}
        finally:
            sync.wait()
    finally:
        if replacement.pid is not None:
            _join(replacement)
    [archive] = (tmp_path / "corrupted").glob("*.db.corrupted")
    assert _games(archive) == {"old", "new"}
    if repair:
        assert _games(Path(f"{archive}.rebuilt")) == {"old", "new"}
    assert _games(path) == {"replacement"}


@pytest.mark.parametrize("repair", [True, False])
def test_idle_wal_connection_can_keep_using_the_original(tmp_path: Path, repair: bool) -> None:
    path = tmp_path / "games.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE games(id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO games VALUES ('before')")
        assert not db.in_transaction
        if repair:
            assert not integrity.recover_corrupted_database(path)
        else:
            with patch.object(integrity, "check_database_integrity", return_value=(False, "forced")):
                integrity.check_and_repair_databases(tmp_path, auto_repair=False, min_size_bytes=1)
        assert not list((tmp_path / "corrupted").iterdir())
        db.execute("INSERT INTO games VALUES ('later')")
    assert _games(path) == {"before", "later"}


def test_commit_between_dump_and_exclusive_access_aborts_repair(tmp_path: Path) -> None:
    path = tmp_path / "games.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE games(id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO games VALUES ('before')")
    connect = sqlite3.connect

    class WriterInGap(sqlite3.Connection):
        def rollback(self) -> None:
            super().rollback()
            with closing(connect(path, isolation_level=None, timeout=0)) as other:
                other.execute("INSERT INTO games VALUES ('during')")

    with patch.object(sqlite3, "connect", side_effect=lambda *a, **kw: connect(*a, **kw, factory=WriterInGap)):
        assert not integrity.recover_corrupted_database(path)
    assert not list((tmp_path / "corrupted").iterdir())
    assert _games(path) == {"before", "during"}


def test_late_archive_collision_keeps_both_originals(tmp_path: Path) -> None:
    path = tmp_path / "games.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE games(id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO games VALUES ('first')")
    rename = Path.rename

    def competing_publication(file, target):
        result = rename(file, target)
        if file == path:
            (target.parent.parent / target.name).write_bytes(b"reserved by another repair")
        return result

    with patch.object(Path, "rename", competing_publication):
        assert integrity.recover_corrupted_database(path)
    directory = tmp_path / "corrupted"
    [other] = directory.glob("*.db.corrupted")
    [staged] = directory.glob("moving-*/*.db.corrupted")
    assert other.read_bytes() == b"reserved by another repair"
    assert _games(staged) == _games(path) == {"first"}


def test_cleanup_cannot_leave_a_connection_to_a_temporary_database(tmp_path: Path) -> None:
    path = tmp_path / "games.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE games(id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO games VALUES ('first')")
    unlink = Path.unlink
    attempts = []

    def write_at_unlink(file, **kwargs):
        if file == Path(f"{path}-wal"):
            attempts.append(file)
            # A connection that hasn't run SQL yet holds no lock. If a
            # temporary empty file were opened here, that stale connection's
            # first read could delete the replacement's WAL after repair.
            with pytest.raises(sqlite3.OperationalError, match="unable to open"):
                sqlite3.connect(path, timeout=0).close()
        unlink(file, **kwargs)

    with patch.object(Path, "unlink", write_at_unlink):
        assert integrity.recover_corrupted_database(path)
    assert len(attempts) == 1
    assert _games(path) == {"first"}


def test_failed_cleanup_reports_the_intact_archive(tmp_path: Path, capsys) -> None:
    path = tmp_path / "games.db"
    ctx = multiprocessing.get_context("spawn")
    writer = ctx.Process(target=_leave_uncheckpointed_wal, args=(path,))
    writer.start()
    _join(writer)
    rmdir = Path.rmdir

    def fail_on_reservation(file: Path) -> None:
        if file == path:
            raise OSError("interrupted cleanup")
        rmdir(file)

    with patch.object(Path, "rmdir", fail_on_reservation):
        assert not integrity.recover_corrupted_database(path)
    [archive] = (tmp_path / "corrupted").glob("moving-*/*.db.corrupted")
    assert str(archive) in capsys.readouterr().out
    assert path.is_dir() and not list(path.iterdir())
    assert _games(archive) == {"old", "new"}
