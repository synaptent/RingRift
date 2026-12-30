"""Regression tests for EXT24-RR-11: WAL sidecar archival and failed-reimport cleanup."""

from __future__ import annotations

import contextlib
import os
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.db import integrity
from app.db.integrity import check_and_repair_databases, recover_corrupted_database


def test_auto_repair_false_archives_wal_and_shm_sidecars(tmp_path: Path) -> None:
    """Archiving a corrupted DB without auto_repair must move -wal/-shm sidecars with it."""
    # Case 1: verify exact -wal/-shm payload preservation without sqlite3 CLI mutating sidecars.
    dir_mock = tmp_path / "mocked"
    dir_mock.mkdir()
    db_path = dir_mock / "games.db"
    wal_path = Path(f"{db_path}-wal")
    shm_path = Path(f"{db_path}-shm")
    db_path.write_bytes(b"corrupted-main-db" + b"x" * 2048)
    wal_path.write_bytes(b"stale-wal-frames")
    shm_path.write_bytes(b"stale-shm-header")

    with patch("app.db.integrity.check_database_integrity", return_value=(False, "malformed")):
        results = check_and_repair_databases(dir_mock, auto_repair=False, min_size_bytes=100)

    assert results["corrupted"] == 1
    assert results["failed"] == 1
    assert not db_path.exists()
    assert not wal_path.exists()
    assert not shm_path.exists()

    archived_dbs = list((dir_mock / "corrupted").glob("games_*.db.corrupted"))
    assert len(archived_dbs) == 1
    backup = archived_dbs[0]
    assert Path(f"{backup}-wal").read_bytes() == b"stale-wal-frames"
    assert Path(f"{backup}-shm").exists()  # SQLite rebuilds its content on opening

    # Case 2: end-to-end with real check_database_integrity — no orphaned -wal/-shm left behind.
    dir_real = tmp_path / "real"
    dir_real.mkdir()
    db_real = dir_real / "real_bad.db"
    db_real.write_bytes(b"not-sqlite" + b"x" * 2048)
    Path(f"{db_real}-wal").write_bytes(b"wal")
    Path(f"{db_real}-shm").write_bytes(b"shm")

    real_res = check_and_repair_databases(dir_real, auto_repair=False, min_size_bytes=100)
    assert real_res["corrupted"] == 1
    assert not db_real.exists()
    assert not Path(f"{db_real}-wal").exists()
    assert not Path(f"{db_real}-shm").exists()


def test_recover_corrupted_database_removes_partial_reimport_and_sidecars_on_failure(
    tmp_path: Path,
) -> None:
    """Failed reimport must remove the partial DB and its -wal/-shm sidecars while keeping the backup."""
    db_path = tmp_path / "broken.db"
    db_path.write_bytes(b"original-corrupted")

    def fake_run(cmd, **kwargs):
        if cmd[-1] == ".dump":
            return MagicMock(returncode=0, stdout=b"CREATE TABLE t (x INT);\n")
        assert db_path.read_bytes() == b"original-corrupted"  # Not built in the live place
        Path(cmd[1]).write_bytes(b"partial-db")
        Path(f"{cmd[1]}-journal").write_bytes(b"partial-journal")
        return MagicMock(returncode=1, stdout=b"", stderr=b"disk full")

    with patch("subprocess.run", side_effect=fake_run):
        ok = recover_corrupted_database(db_path, log_prefix="[TEST]")

    assert ok is False
    assert not db_path.exists()
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()
    assert [p.read_bytes() for p in (tmp_path / "corrupted").iterdir()] == [b"original-corrupted"]


def test_recover_corrupted_database_cleans_partial_file_on_reimport_timeout(
    tmp_path: Path,
) -> None:
    """A timeout during reimport after archiving must clean up the partial DB, while a dump timeout preserves the original."""
    db_path = tmp_path / "slow_reimport.db"
    db_path.write_bytes(b"original-corrupted")

    def fake_reimport_timeout(cmd, **kwargs):
        if cmd[-1] == ".dump":
            return MagicMock(returncode=0, stdout=b"CREATE TABLE t (x INT);\n")
        Path(cmd[1]).write_bytes(b"half-written-db")
        Path(f"{cmd[1]}-journal").write_bytes(b"half-written-journal")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=600)

    with patch("subprocess.run", side_effect=fake_reimport_timeout):
        ok = recover_corrupted_database(db_path, log_prefix="[TEST]")

    assert ok is False
    assert not db_path.exists()
    assert not Path(f"{db_path}-wal").exists()
    assert [p.read_bytes() for p in (tmp_path / "corrupted").iterdir()] == [b"original-corrupted"]

    db_dump = tmp_path / "slow_dump.db"
    db_dump.write_bytes(b"keep-me-intact")
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["sqlite3"], timeout=300)):
        ok_dump = recover_corrupted_database(db_dump, log_prefix="[TEST]")

    assert ok_dump is False
    assert db_dump.read_bytes() == b"keep-me-intact"


def _games(db_path: Path) -> set[str]:
    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=rw", uri=True)
    try:
        return {row[0] for row in conn.execute("SELECT id FROM games")}
    finally:
        conn.close()


def _wal_database(db_path: Path) -> sqlite3.Connection:
    """A database with one game in the main file and one only in its -wal file."""
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE games (id TEXT PRIMARY KEY)")
    conn.execute("INSERT INTO games VALUES ('old')")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("INSERT INTO games VALUES ('new')")
    return conn


def _closed_wal(db_path: Path) -> None:
    """Copy an idle test fixture with one committed row still in its WAL."""
    template = db_path.with_suffix(".template")
    with contextlib.closing(_wal_database(template)):
        for suffix in ("", "-wal"):
            Path(f"{db_path}{suffix}").write_bytes(Path(f"{template}{suffix}").read_bytes())


def _archives(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "corrupted").rglob("*.db.corrupted"))


def test_recovery_keeps_every_game_and_the_original(tmp_path: Path) -> None:
    db_path = tmp_path / "games.db"
    _closed_wal(db_path)
    assert recover_corrupted_database(db_path) is True
    assert _games(db_path) == {"old", "new"}
    assert [_games(p) for p in _archives(tmp_path)] == [{"old", "new"}]
    assert not list((tmp_path / "corrupted").glob("*.rebuilt*"))


@pytest.mark.parametrize("auto_repair", [True, False])
def test_database_in_use_is_left_alone(tmp_path: Path, auto_repair: bool) -> None:
    db_path = tmp_path / "games.db"
    writer = sqlite3.connect(db_path, isolation_level=None)
    writer.execute("CREATE TABLE games (id TEXT)")
    writer.execute("INSERT INTO games VALUES ('a')")
    writer.execute("BEGIN EXCLUSIVE")
    real_connect = sqlite3.connect
    try:
        results = check_and_repair_databases(tmp_path, auto_repair=auto_repair, min_size_bytes=1)
        # Also when the check fails for another reason just before the repair
        with patch("app.db.integrity.check_database_integrity", return_value=(False, "malformed")), patch(
            "app.db.integrity.sqlite3.connect", side_effect=lambda *a, **k: real_connect(*a, **{**k, "timeout": 0})
        ):
            check_and_repair_databases(tmp_path, auto_repair=auto_repair, min_size_bytes=1)
    finally:
        writer.close()
    assert results["corrupted"] == 0
    assert _games(db_path) == {"a"}
    assert _archives(tmp_path) == []


def test_unreadable_pages_are_not_reported_as_recovered(tmp_path: Path) -> None:
    """Such a dump ends in ROLLBACK. Importing it gives a healthy but empty database."""
    db_path = tmp_path / "games.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE games (id TEXT)")
    conn.executemany("INSERT INTO games VALUES (?)", [(f"{i:0500}",) for i in range(400)])
    conn.commit()
    conn.close()
    damaged = bytearray(db_path.read_bytes())
    middle = len(damaged) // 4096 // 2 * 4096
    damaged[middle : middle + 4096] = b"\xff" * 4096
    db_path.write_bytes(damaged)

    results = check_and_repair_databases(tmp_path, min_size_bytes=1)

    assert (results["recovered"], results["failed"]) == (0, 1)
    assert not db_path.exists()
    assert [p.read_bytes() for p in _archives(tmp_path)] == [bytes(damaged)]


def test_a_database_started_meanwhile_is_not_replaced(tmp_path: Path) -> None:
    db_path = tmp_path / "games.db"
    _wal_database(db_path).close()
    archive = integrity._archive_with_sidecars

    def archive_then_other_process_starts(live: Path, backup: Path) -> None:
        archive(live, backup)
        other = sqlite3.connect(live)
        other.execute("CREATE TABLE games (id TEXT)")
        other.execute("INSERT INTO games VALUES ('played meanwhile')")
        other.commit()
        other.close()

    with patch("app.db.integrity._archive_with_sidecars", archive_then_other_process_starts):
        assert recover_corrupted_database(db_path) is False

    assert _games(db_path) == {"played meanwhile"}
    assert _games(_archives(tmp_path)[0]) == {"old", "new"}
    assert [_games(p) for p in (tmp_path / "corrupted").glob("*.rebuilt")] == [{"old", "new"}]


def test_full_disk_while_archiving_leaves_the_original(tmp_path: Path) -> None:
    db_path = tmp_path / "games.db"
    _closed_wal(db_path)
    link = os.link
    calls = []

    def second_link_fails(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        link(src, dst)

    with patch("app.db.integrity.os.link", second_link_fails):
        assert recover_corrupted_database(db_path) is False
    assert len(calls) == 2
    assert _archives(tmp_path) == []
    assert _games(db_path) == {"old", "new"}


def _hold_archive_open(archive: Path, sync) -> None:
    reader = sqlite3.connect(archive)
    try:
        assert set(reader.execute("SELECT id FROM games")) == {("old",), ("new",)}
        sync.wait()
        sync.wait()
    finally:
        reader.close()


def test_last_archive_reader_does_not_discard_a_late_commit(tmp_path: Path) -> None:
    """Any commit acknowledged by the original writer must survive the last close."""
    import multiprocessing

    source = tmp_path / "games.db"
    archive = tmp_path / "games.db.corrupted"
    context = multiprocessing.get_context("spawn")
    sync = context.Barrier(2, timeout=10)
    reader = context.Process(target=_hold_archive_open, args=(archive, sync))
    expected = {"old", "new"}
    writer = _wal_database(source)
    try:
        with integrity._writers_blocked(source):
            integrity._archive_with_sidecars(source, archive)
        reader.start()
        sync.wait()
        try:
            writer.execute("INSERT INTO games VALUES ('later')")
        except sqlite3.OperationalError as exc:
            # macOS can report VNODE for this moved file. A refused write
            # must leave exactly the original rows, including the WAL row.
            if getattr(exc, "sqlite_errorname", None) not in {"SQLITE_READONLY_DBMOVED", "SQLITE_IOERR_VNODE"}:
                raise
        else:
            assert not writer.in_transaction
            expected.add("later")
    finally:
        writer.close()
        if reader.pid is not None:
            try:
                sync.wait()
            finally:
                reader.join(12)
                if reader.is_alive():
                    reader.terminate()
                    reader.join(2)
    assert reader.exitcode == 0
    assert _games(archive) == expected


def _sqlite(path: Path, sql: str) -> set[str]:
    result = subprocess.run(
        ["sqlite3", "-batch", "-bail", str(path), sql],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    return set(result.stdout.splitlines())


def test_no_game_is_lost_wherever_the_repair_stops(tmp_path: Path) -> None:
    """Stop before each step that adds or removes a file name, then let a new process open the old name."""

    class Stopped(BaseException):
        pass

    real_link, real_unlink, real_rename = os.link, Path.unlink, Path.rename
    for stop_at in range(1, 50):
        folder = tmp_path / str(stop_at)
        folder.mkdir()
        db_path = folder / "games.db"
        _closed_wal(db_path)
        steps = 0

        def step(stop_at: int = stop_at) -> None:
            nonlocal steps
            steps += 1
            if steps == stop_at:
                raise Stopped

        def link(src, dst):
            step()
            real_link(src, dst)

        def unlink(self, missing_ok=False):
            step()
            real_unlink(self, missing_ok=missing_ok)

        def rename(self, target):
            step()
            return real_rename(self, target)

        try:
            with patch.object(os, "link", link), patch.object(Path, "unlink", unlink), patch.object(
                Path, "rename", rename
            ):
                finished = recover_corrupted_database(db_path)
        except Stopped:
            finished = None

        live = _sqlite(db_path, "CREATE TABLE IF NOT EXISTS games (id TEXT PRIMARY KEY); SELECT id FROM games")
        archived = [_sqlite(p, "SELECT id FROM games") for p in _archives(folder)]
        assert live.union(*archived) == {"old", "new"}, f"stopped before step {stop_at}"
        # Closing the last reader can checkpoint or remove sidecars. Check again.
        assert _games(db_path) == live
        assert [_games(p) for p in _archives(folder)] == archived
        if finished is not None:
            assert finished is True
            assert stop_at > 6
            return
    pytest.fail("the repair never finished")


def _fresh_game(path: Path, name: str) -> None:
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE games(id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES (?)", (name,))


@pytest.mark.parametrize("leftover", [".rebuilt", ".rebuilt-journal", "-wal", ""])
def test_retry_uses_a_different_name_for_a_prior_repair(tmp_path, leftover):
    source = tmp_path / "games.db"
    _fresh_game(source, "incoming")
    source.chmod(0o600)
    folder = tmp_path / "corrupted"
    folder.mkdir()
    existing = folder / f"games_20261230_031500.db.corrupted{leftover}"
    if leftover in {"", ".rebuilt"}:
        _fresh_game(existing, "previous")
    else:
        existing.write_bytes(b"previous sidecar")
    original = existing.read_bytes()
    with patch.object(integrity, "datetime") as clock:
        clock.now.return_value = datetime(2026, 12, 30, 3, 15)
        ok = recover_corrupted_database(source)
    assert existing.exists() and existing.read_bytes() == original
    assert ok and _games(source) == {"incoming"}
    assert source.stat().st_mode & 0o777 == 0o600
    [backup] = [archive for archive in _archives(tmp_path) if archive != existing]
    assert backup.name != "games_20261230_031500.db.corrupted"
    assert _games(backup) == {"incoming"}


def test_two_archive_only_attempts_in_the_same_second_keep_both_files(tmp_path):
    source = tmp_path / "games.db"
    with patch.object(integrity, "datetime") as clock, patch.object(
        integrity, "check_database_integrity", return_value=(False, "malformed")
    ):
        clock.now.return_value = datetime(2026, 12, 30, 3, 15)
        for name in ("earlier", "later"):
            _fresh_game(source, name)
            check_and_repair_databases(tmp_path, auto_repair=False, min_size_bytes=1)
            assert not source.exists()
    assert sorted(_games(p).pop() for p in _archives(tmp_path)) == ["earlier", "later"]


def test_repair_leaves_a_late_arrival_at_the_rebuild_name_untouched(tmp_path):
    source = tmp_path / "games.db"
    _fresh_game(source, "incoming")
    import_dump = integrity._import_dump

    def arrive_before_import(dump, path, **kwargs):
        _fresh_game(path, "meanwhile")
        return import_dump(dump, path, **kwargs)

    with patch.object(integrity, "_import_dump", arrive_before_import):
        assert not recover_corrupted_database(source)
    assert _games(source) == {"incoming"}
    [other] = (tmp_path / "corrupted").glob("*.rebuilt")
    assert _games(other) == {"meanwhile"}
