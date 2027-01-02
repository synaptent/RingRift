"""Tests for app.utils.sqlite_utils (connect_safe and _SafeConnection)."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from app.utils import sqlite_utils
from app.utils.sqlite_utils import _SafeConnection, connect_safe


def _pragma(conn, name: str):
    return conn.execute(f"PRAGMA {name}").fetchone()[0]


def _assert_closed(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


class _RecordingConnect:
    """Stand-in for sqlite3.connect that records the real connections it opens."""

    def __init__(self) -> None:
        self.opened: list[sqlite3.Connection] = []
        self._real = sqlite3.connect

    def __call__(self, *args, **kwargs):
        conn = self._real(*args, **kwargs)
        self.opened.append(conn)
        return conn


class _FakeConn:
    """Fake connection whose Nth execute() raises."""

    def __init__(self, fail_on: int, exc: BaseException, close_exc=None) -> None:
        self.fail_on = fail_on
        self.exc = exc
        self.close_exc = close_exc
        self.calls = 0
        self.closed = 0
        self.row_factory = None

    def execute(self, sql, *args):
        self.calls += 1
        if self.calls == self.fail_on:
            raise self.exc
        return None

    def close(self) -> None:
        self.closed += 1
        if self.close_exc is not None:
            raise self.close_exc


# ---------------------------------------------------------------------------
# 1. Happy path
# ---------------------------------------------------------------------------


def test_returns_safe_connection_with_wal(tmp_path: Path) -> None:
    conn = connect_safe(tmp_path / "a.db")
    try:
        assert isinstance(conn, _SafeConnection)
        assert str(_pragma(conn, "journal_mode")).lower() == "wal"
    finally:
        conn.close()


def test_wal_mode_false_does_not_switch_journal_mode(tmp_path: Path) -> None:
    conn = connect_safe(tmp_path / "b.db", wal_mode=False)
    try:
        assert str(_pragma(conn, "journal_mode")).lower() != "wal"
    finally:
        conn.close()


def test_cache_and_mmap_reflect_arguments(tmp_path: Path) -> None:
    conn = connect_safe(tmp_path / "c.db", cache_size_kb=1234, mmap_size=1048576)
    try:
        assert _pragma(conn, "cache_size") == -1234
        # The build may cap mmap_size (SQLITE_MAX_MMAP_SIZE), so only an
        # upper bound is portable.
        assert _pragma(conn, "mmap_size") <= 1048576
    finally:
        conn.close()


def test_row_factory_default_is_sqlite_row(tmp_path: Path) -> None:
    conn = connect_safe(tmp_path / "d.db")
    try:
        assert conn.row_factory is sqlite3.Row
        assert conn.execute("SELECT 1 AS x").fetchone()["x"] == 1
    finally:
        conn.close()


def test_row_factory_none_leaves_it_unset(tmp_path: Path) -> None:
    conn = connect_safe(tmp_path / "e.db", row_factory=None)
    try:
        assert conn.row_factory is None
        assert conn.execute("SELECT 1").fetchone() == (1,)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. _SafeConnection
# ---------------------------------------------------------------------------


def test_context_manager_commits_and_closes(tmp_path: Path) -> None:
    path = tmp_path / "cm.db"
    with connect_safe(path) as raw:
        raw.execute("CREATE TABLE t (v INTEGER)")
        raw.execute("INSERT INTO t VALUES (1)")
    _assert_closed(raw)

    check = sqlite3.connect(str(path))
    try:
        assert check.execute("SELECT v FROM t").fetchall() == [(1,)]
    finally:
        check.close()


def test_context_manager_rolls_back_and_closes_on_exception(tmp_path: Path) -> None:
    path = tmp_path / "rb.db"
    setup = sqlite3.connect(str(path))
    setup.execute("CREATE TABLE t (v INTEGER)")
    setup.commit()
    setup.close()

    with pytest.raises(RuntimeError, match="boom"), connect_safe(path) as raw:
        raw.execute("INSERT INTO t VALUES (1)")
        raise RuntimeError("boom")
    _assert_closed(raw)

    check = sqlite3.connect(str(path))
    try:
        assert check.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 0
    finally:
        check.close()


def test_close_without_with_and_attribute_forwarding(tmp_path: Path) -> None:
    conn = connect_safe(tmp_path / "f.db")
    # __getattr__ forwards to the wrapped connection.
    conn.execute("CREATE TABLE t (v INTEGER)")
    assert conn.in_transaction is False
    assert conn.total_changes == 0
    conn.close()
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


# ---------------------------------------------------------------------------
# 3. The leak: PRAGMA failure on a real file
# ---------------------------------------------------------------------------


def test_pragma_failure_on_non_database_file_closes_connection(tmp_path: Path) -> None:
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"this is definitely not a sqlite database file" * 64)
    recorder = _RecordingConnect()

    with patch.object(sqlite_utils.sqlite3, "connect", recorder), pytest.raises(
        sqlite3.DatabaseError
    ):
        connect_safe(junk)

    assert len(recorder.opened) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        recorder.opened[0].execute("SELECT 1")


# ---------------------------------------------------------------------------
# 4. Fake connection failing on the Nth statement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_failure_on_nth_statement_closes_and_preserves_error(n: int) -> None:
    err = sqlite3.OperationalError(f"statement {n} failed")
    fake = _FakeConn(n, err)
    with patch.object(sqlite_utils.sqlite3, "connect", return_value=fake), pytest.raises(
        sqlite3.OperationalError
    ) as info:
        connect_safe("ignored.db")
    assert info.value is err
    assert str(info.value) == f"statement {n} failed"
    assert fake.closed == 1
    assert fake.calls == n


@pytest.mark.parametrize("n", [1, 5])
def test_close_failure_does_not_mask_original_error(n: int) -> None:
    err = sqlite3.OperationalError("original")
    fake = _FakeConn(n, err, close_exc=sqlite3.ProgrammingError("close failed"))
    with patch.object(sqlite_utils.sqlite3, "connect", return_value=fake), pytest.raises(
        sqlite3.OperationalError, match="original"
    ) as info:
        connect_safe("ignored.db")
    assert info.value is err
    assert fake.closed == 1


def test_keyboard_interrupt_during_configuration_closes_connection() -> None:
    fake = _FakeConn(3, KeyboardInterrupt())
    with patch.object(sqlite_utils.sqlite3, "connect", return_value=fake), pytest.raises(
        KeyboardInterrupt
    ):
        connect_safe("ignored.db")
    assert fake.closed == 1


def test_success_with_fake_runs_five_statements_and_does_not_close() -> None:
    fake = _FakeConn(fail_on=0, exc=RuntimeError("unused"))
    with patch.object(sqlite_utils.sqlite3, "connect", return_value=fake):
        conn = connect_safe("ignored.db")
    assert isinstance(conn, _SafeConnection)
    assert fake.calls == 5
    assert fake.closed == 0


# ---------------------------------------------------------------------------
# 5. sqlite3.connect itself fails
# ---------------------------------------------------------------------------


def test_connect_failure_propagates(tmp_path: Path) -> None:
    missing = tmp_path / "no_such_dir" / "x.db"
    with pytest.raises(sqlite3.OperationalError):
        connect_safe(missing)
    assert not missing.parent.exists()


# ---------------------------------------------------------------------------
# 6. Exception preservation, parameter validation, and atomic snapshots
# ---------------------------------------------------------------------------


def test_context_manager_preserves_original_exception_when_connection_already_closed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "closed_inside_with.db"
    with pytest.raises(RuntimeError, match="boom"), connect_safe(path) as raw:
        raw.close()
        raise RuntimeError("boom")


def test_context_manager_preserves_original_exception_when_rollback_and_close_fail() -> None:
    class _BrokenExitConn:
        def __init__(self) -> None:
            self.rollback_calls = 0
            self.close_calls = 0

        def rollback(self) -> None:
            self.rollback_calls += 1
            raise sqlite3.OperationalError("rollback failed")

        def close(self) -> None:
            self.close_calls += 1
            raise sqlite3.ProgrammingError("close failed")

    fake = _BrokenExitConn()
    with pytest.raises(ValueError, match="caller boom"), _SafeConnection(fake):  # type: ignore[arg-type]
        raise ValueError("caller boom")
    assert fake.rollback_calls == 1
    assert fake.close_calls == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": -1.0},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"timeout": True},
        {"cache_size_kb": 0},
        {"cache_size_kb": -64},
        {"cache_size_kb": True},
        {"cache_size_kb": 1.5},
        {"mmap_size": -1},
        {"mmap_size": True},
        {"mmap_size": 1.5},
    ],
)
def test_connect_safe_rejects_invalid_numeric_parameters_without_creating_db(
    tmp_path: Path, kwargs: dict[str, object]
) -> None:
    db_path = tmp_path / "should_not_exist.db"
    with pytest.raises(ValueError):
        connect_safe(db_path, **kwargs)  # type: ignore[arg-type]
    assert not db_path.exists()


def _make_sample_db(path: Path, row_id: str) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("CREATE TABLE items (id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO items VALUES (?)", (row_id,))
        conn.commit()
    finally:
        conn.close()


def test_write_sqlite_snapshot_file_failure_leaves_no_partial_file_and_preserves_existing(
    tmp_path: Path,
) -> None:
    src = tmp_path / "src.db"
    _make_sample_db(src, "src-row")

    # Failure on a fresh destination must not leave a 0-byte or partial file behind.
    fresh_dst = tmp_path / "fresh_snap.db"
    with (
        patch.object(
            sqlite_utils,
            "write_sqlite_snapshot",
            side_effect=sqlite3.OperationalError("database is locked"),
        ),
        pytest.raises(sqlite3.OperationalError, match="locked"),
    ):
        sqlite_utils.write_sqlite_snapshot_file(src, fresh_dst, free_space_margin_bytes=0)
    assert not fresh_dst.exists()

    # Failure when replacing an existing destination must leave prior contents intact.
    existing_dst = tmp_path / "existing_snap.db"
    _make_sample_db(existing_dst, "keep-old")
    original_bytes = existing_dst.read_bytes()
    with (
        patch.object(
            sqlite_utils,
            "write_sqlite_snapshot",
            side_effect=sqlite3.DatabaseError("integrity failed"),
        ),
        pytest.raises(sqlite3.DatabaseError, match="integrity failed"),
    ):
        sqlite_utils.write_sqlite_snapshot_file(src, existing_dst, free_space_margin_bytes=0)
    assert existing_dst.read_bytes() == original_bytes


def test_write_sqlite_snapshot_file_replaces_symlink_without_clobbering_target(
    tmp_path: Path,
) -> None:
    src = tmp_path / "src.db"
    victim = tmp_path / "victim.db"
    _make_sample_db(src, "from-src")
    _make_sample_db(victim, "from-victim")
    victim_before = victim.read_bytes()

    dst_link = tmp_path / "snap_link.db"
    dst_link.symlink_to(victim)

    size = sqlite_utils.write_sqlite_snapshot_file(src, dst_link, free_space_margin_bytes=0)
    assert size > 0
    assert not dst_link.is_symlink()
    assert victim.read_bytes() == victim_before
    check = sqlite3.connect(str(dst_link))
    try:
        assert check.execute("SELECT id FROM items").fetchall() == [("from-src",)]
    finally:
        check.close()


def test_write_sqlite_snapshot_file_rejects_same_file_and_invalid_margin(
    tmp_path: Path,
) -> None:
    src = tmp_path / "same.db"
    _make_sample_db(src, "only")
    with pytest.raises(ValueError, match="itself"):
        sqlite_utils.write_sqlite_snapshot_file(src, src, free_space_margin_bytes=0)

    dst_dir = tmp_path / "dir_target"
    dst_dir.mkdir()
    with pytest.raises(IsADirectoryError):
        sqlite_utils.write_sqlite_snapshot_file(src, dst_dir, free_space_margin_bytes=0)

    for bad_margin in (-1, True, 1.5):
        with pytest.raises(ValueError):
            sqlite_utils.write_sqlite_snapshot_file(
                src, tmp_path / "out.db", free_space_margin_bytes=bad_margin  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_write_sqlite_snapshot_file_refuses_destination_with_sidecar_before_writing(
    tmp_path: Path, suffix: str
) -> None:
    src = tmp_path / "src.db"
    dst = tmp_path / "dst.db"
    _make_sample_db(src, "from-src")
    _make_sample_db(dst, "keep-existing")
    dst_before = dst.read_bytes()
    sidecar = tmp_path / f"dst.db{suffix}"
    sidecar.write_bytes(b"existing-sidecar-bytes")

    with (
        patch.object(sqlite_utils, "open_readonly_sqlite") as mock_open,
        pytest.raises(FileExistsError, match="sidecar"),
    ):
        sqlite_utils.write_sqlite_snapshot_file(src, dst, free_space_margin_bytes=0)

    mock_open.assert_not_called()
    assert dst.read_bytes() == dst_before
    assert sidecar.read_bytes() == b"existing-sidecar-bytes"


def test_write_sqlite_snapshot_file_refuses_live_wal_destination_leaving_db_valid(
    tmp_path: Path,
) -> None:
    src = tmp_path / "src.db"
    dst = tmp_path / "live_wal_dst.db"
    _make_sample_db(src, "new-row")
    _make_sample_db(dst, "old-row")

    # Keep an active uncheckpointed WAL beside dst (matching an existing WAL database).
    holder = sqlite3.connect(str(dst))
    try:
        holder.execute("PRAGMA journal_mode=WAL")
        holder.execute("PRAGMA wal_autocheckpoint=0")
        holder.execute("INSERT INTO items VALUES ('wal-row')")
        holder.commit()
        assert tmp_path.joinpath("live_wal_dst.db-wal").stat().st_size > 0

        with pytest.raises(FileExistsError, match="sidecar"):
            sqlite_utils.write_sqlite_snapshot_file(src, dst, free_space_margin_bytes=0)

        assert holder.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        assert holder.execute("SELECT id FROM items ORDER BY id").fetchall() == [
            ("old-row",),
            ("wal-row",),
        ]
    finally:
        holder.close()


@pytest.mark.parametrize("bad_timeout", [0, -1.0, float("nan"), float("inf"), True])
def test_write_sqlite_snapshot_rejects_invalid_timeout(
    tmp_path: Path, bad_timeout: object
) -> None:
    src = sqlite3.connect(":memory:")
    dst = sqlite3.connect(":memory:")
    try:
        with pytest.raises(ValueError, match="timeout"):
            sqlite_utils.write_sqlite_snapshot(src, dst, timeout=bad_timeout)  # type: ignore[arg-type]
    finally:
        src.close()
        dst.close()
