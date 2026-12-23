"""Parity and correctness regression tests for app.coordination.sync_integrity."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import app.coordination.sync_integrity as sync_integrity
from app.coordination.sync_integrity import (
    _run_fast_integrity_check,
    atomic_file_write,
    check_sqlite_integrity,
    compute_file_checksum,
    compute_remote_checksum,
    prepare_database_for_transfer,
    quarantine_corrupted_db,
    verify_and_retry_sync,
    verify_checksum,
    verify_sync_checksum,
)


def _create_valid_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE games (id INTEGER PRIMARY KEY, val TEXT)")
        conn.execute("INSERT INTO games VALUES (1, 'ok')")
        conn.commit()
    finally:
        conn.close()


def test_sqlite_integrity_checks_close_connections(tmp_path) -> None:
    """check_sqlite_integrity and _run_fast_integrity_check must explicitly close SQLite connections
    (sqlite3.Connection.__exit__ only commits/rolls back; it does NOT close the FD).
    """
    db_path = tmp_path / "close_check.db"
    _create_valid_db(db_path)

    opened: list[MagicMock] = []
    real_connect = sqlite3.connect

    def tracked_connect(*args, **kwargs):
        real_conn = real_connect(*args, **kwargs)
        wrapper = MagicMock(wraps=real_conn)
        wrapper.closed = False
        wrapper.__enter__.return_value = wrapper
        wrapper.__exit__.side_effect = real_conn.__exit__

        def _close() -> None:
            wrapper.closed = True
            real_conn.close()

        wrapper.close.side_effect = _close
        opened.append(wrapper)
        return wrapper

    with patch("app.coordination.sync_integrity.sqlite3.connect", side_effect=tracked_connect):
        ok_fast, errs_fast = _run_fast_integrity_check(db_path)
        ok_full, errs_full = check_sqlite_integrity(db_path)

    assert ok_fast is True and errs_fast == []
    assert ok_full is True and errs_full == []
    assert len(opened) == 2
    assert all(c.closed for c in opened), "SQLite connections were leaked without calling .close()"


def test_sqlite_integrity_handles_uri_special_chars_in_path(tmp_path) -> None:
    """Paths containing '#', '?', or '%' must work with read-only SQLite URI mode."""
    special_dir = tmp_path / "run#1_100%"
    special_dir.mkdir()
    db_path = special_dir / "games#v2.db"
    _create_valid_db(db_path)

    ok_fast, errs_fast = _run_fast_integrity_check(db_path)
    ok_full, errs_full = check_sqlite_integrity(db_path)

    assert ok_fast is True, f"Fast check failed on '#' path: {errs_fast}"
    assert ok_full is True, f"Full check failed on '#' path: {errs_full}"


def test_check_sqlite_integrity_timeout_returns_promptly_and_validates_arg(tmp_path) -> None:
    """check_sqlite_integrity must reject NaN/non-positive timeout_seconds and MUST NOT block
    inside ThreadPoolExecutor.__exit__(wait=True) after timing out.
    """
    db_path = tmp_path / "timeout.db"
    _create_valid_db(db_path)

    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="timeout_seconds"):
            check_sqlite_integrity(db_path, timeout_seconds=bad)

    def slow_connect(*args, **kwargs):
        time.sleep(4.0)
        return sqlite3.connect(str(db_path))

    start = time.monotonic()
    with patch("app.coordination.sync_integrity.sqlite3.connect", side_effect=slow_connect):
        is_valid, errors = check_sqlite_integrity(db_path, timeout_seconds=0.05)
    elapsed = time.monotonic() - start

    assert is_valid is False
    assert any("timed out" in e.lower() for e in errors)
    assert elapsed < 3.0, f"check_sqlite_integrity hung for {elapsed:.2f}s waiting on timed-out thread"


def test_compute_file_checksum_rejects_invalid_chunk_size(tmp_path) -> None:
    """chunk_size <= 0 previously caused f.read(0)==b'' and returned the empty-file hash!"""
    f = tmp_path / "data.bin"
    f.write_bytes(b"non-empty-payload")

    for bad in (0, -64, True):
        with pytest.raises(ValueError, match="chunk_size"):
            compute_file_checksum(f, chunk_size=bad)  # type: ignore[arg-type]


def test_verify_checksum_is_case_insensitive_and_strips_whitespace(tmp_path) -> None:
    """verify_checksum must accept uppercase hex digests and surrounding whitespace."""
    f = tmp_path / "model.bin"
    payload = b"ringrift-weights"
    f.write_bytes(payload)
    upper_hash = hashlib.sha256(payload).hexdigest().upper() + "\n"

    assert verify_checksum(f, upper_hash, algorithm="sha256") is True


def test_prepare_database_for_transfer_invalidates_cache_when_wal_reappears(tmp_path) -> None:
    """If a WAL file exists on disk (e.g. reopened in WAL mode with uncheckpointed writes that
    don't modify the main .db stat), prepare_database_for_transfer must NOT return a stale cache hit.
    """
    db_path = tmp_path / "wal_dirty.db"
    _create_valid_db(db_path)
    sync_integrity._VACUUM_CACHE.clear()

    ok1, _ = prepare_database_for_transfer(db_path)
    assert ok1 is True

    # Simulate a WAL sidecar appearing without altering main db_path size/mtime
    wal_path = Path(str(db_path) + "-wal")
    wal_path.write_bytes(b"dirty-wal-frames")

    ok2, msg2 = prepare_database_for_transfer(db_path)
    assert ok2 is True
    assert "cached" not in msg2.lower()
    assert not wal_path.exists()


def test_prepare_database_cache_rejects_nan_timestamp_in_marker(tmp_path) -> None:
    """A NaN timestamp in .vacuum.json must never be treated as a fresh cache hit."""
    db_path = tmp_path / "nan_marker.db"
    _create_valid_db(db_path)
    sync_integrity._VACUUM_CACHE.clear()

    stat = db_path.stat()
    marker = sync_integrity._get_vacuum_marker_path(db_path)
    marker.write_text(
        json.dumps({"timestamp": float("nan"), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}),
        encoding="utf-8",
    )

    assert sync_integrity._load_vacuum_cache_entry(db_path) is None


@pytest.mark.asyncio
async def test_compute_remote_checksum_shell_quotes_path_and_validates_algorithm() -> None:
    """compute_remote_checksum must shlex.quote remote_path, whitelist algorithm (mapping blake2b->b2sum),
    accept 40-char SHA1 digests, and reject command-injection algorithm strings.
    """
    # Command injection via algorithm must be rejected without spawning ssh
    with patch("asyncio.create_subprocess_exec", new=AsyncMock()) as mock_exec:
        bad_res = await compute_remote_checksum(
            "10.0.0.1",
            "/data/file.db",
            algorithm="md5; touch /tmp/pwn #",  # type: ignore[arg-type]
        )
    assert bad_res is None
    mock_exec.assert_not_awaited()

    captured_cmds: list[tuple[str, ...]] = []
    sha1_hex = "a" * 40

    async def fake_exec(*cmd, **kwargs):
        captured_cmds.append(cmd)
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(f"{sha1_hex}\n".encode(), b""))
        return proc

    dangerous_path = "/data/foo'; touch /tmp/pwn; #.db"
    with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
        res = await compute_remote_checksum("10.0.0.1", dangerous_path, algorithm="sha1")

    assert res == sha1_hex
    remote_cmd = captured_cmds[0][-1]
    assert "sha1sum " in remote_cmd
    # Raw unescaped single-quote breakout must NOT appear
    assert f"'{dangerous_path}'" not in remote_cmd


@pytest.mark.asyncio
async def test_compute_remote_checksum_reaps_subprocess_on_timeout() -> None:
    """compute_remote_checksum must kill and reap SSH subprocess on timeout."""
    proc = MagicMock()
    proc.returncode = None

    async def hang():
        await asyncio.sleep(10)
        return b"", b""

    def kill_proc():
        proc.returncode = -9

    proc.communicate = AsyncMock(side_effect=hang)
    proc.kill = MagicMock(side_effect=kill_proc)
    proc.wait = AsyncMock(return_value=-9)

    with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)):
        res = await compute_remote_checksum("10.0.0.1", "/data/a.db", algorithm="md5", timeout=0.02)

    assert res is None
    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_verify_sync_checksum_uses_full_hash_for_large_remote_files(tmp_path) -> None:
    """When ssh_host is set, verify_sync_checksum compares against remote full md5sum/sha256sum.
    It MUST use full compute_file_checksum (not fast sampled checksum) even when file > 100MB.
    """
    src = tmp_path / "huge_model.pth"
    src.write_bytes(b"simulated-large-file")
    full_md5 = hashlib.md5(b"simulated-large-file").hexdigest()

    real_stat = src.stat()
    fake_stat = MagicMock()
    fake_stat.st_mode = real_stat.st_mode
    fake_stat.st_size = 150 * 1024 * 1024  # > 100MB

    with (
        patch.object(Path, "stat", return_value=fake_stat),
        patch(
            "app.coordination.sync_integrity.compute_fast_checksum",
            return_value="0" * 32,  # Distinct sampled fingerprint
        ) as mock_fast,
        patch(
            "app.coordination.sync_integrity.compute_remote_checksum",
            new=AsyncMock(return_value=full_md5),
        ),
    ):
        ok, err = await verify_sync_checksum(
            str(src),
            "/remote/huge_model.pth",
            ssh_host="10.0.0.2",
            algorithm="md5",
            use_fast_checksum=True,
        )

    assert ok is True, f"Remote verification falsely mismatched due to fast-vs-full hash: {err}"
    mock_fast.assert_not_called()


@pytest.mark.asyncio
async def test_verify_and_retry_sync_honors_max_retries_and_quotes_remote_rm() -> None:
    """verify_and_retry_sync must:
    1) Loop up to max_retries times (not stop after 1 retry when max_retries=3)
    2) shlex.quote dest_path in the remote 'rm -f' command.
    """
    verify_results = iter([
        (False, "mismatch 1"),
        (False, "mismatch 2"),
        (True, ""),
    ])
    sync_calls = 0

    async def flaky_sync() -> bool:
        nonlocal sync_calls
        sync_calls += 1
        return True

    rm_cmds: list[tuple[str, ...]] = []

    async def fake_exec(*cmd, **kwargs):
        rm_cmds.append(cmd)
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    dest = "/data/bad'; rm -rf /; #.db"
    with (
        patch(
            "app.coordination.sync_integrity.verify_sync_checksum",
            new=AsyncMock(side_effect=lambda **kw: next(verify_results)),
        ),
        patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
        patch("app.coordination.sync_integrity._emit_sync_checksum_failed", new=AsyncMock()),
    ):
        ok, err = await verify_and_retry_sync(
            "/local/src.db",
            dest,
            ssh_host="10.0.0.5",
            sync_func=flaky_sync,
            max_retries=3,
        )

    assert ok is True, f"Expected retry #2 to succeed, got: {err}"
    assert sync_calls == 2
    assert len(rm_cmds) == 2
    assert f"rm -f '{dest}'" not in rm_cmds[0][-1]


def test_quarantine_corrupted_db_avoids_same_second_collision_and_rejects_dir(tmp_path) -> None:
    """quarantine_corrupted_db must not overwrite an existing quarantined file within the same
    second, and must return None when given a directory.
    """
    assert quarantine_corrupted_db(tmp_path) is None

    db1 = tmp_path / "corrupt.db"
    db1.write_bytes(b"first-corrupt")
    with patch("app.coordination.sync_integrity.time.time", return_value=1700000000.0):
        q1 = quarantine_corrupted_db(db1)
        db1.write_bytes(b"second-corrupt")
        q2 = quarantine_corrupted_db(db1)

    assert q1 is not None and q2 is not None
    assert q1 != q2
    assert q1.read_bytes() == b"first-corrupt"
    assert q2.read_bytes() == b"second-corrupt"


def test_atomic_file_write_uses_unique_temp_path_and_decodes_bytes_stderr(tmp_path) -> None:
    """atomic_file_write must handle bytes stderr cleanly and avoid clobbering a pre-existing
    fixed '.name.tmp' file from another concurrent writer.
    """
    import subprocess

    target = tmp_path / "weights.pth"
    other_writer_tmp = tmp_path / ".weights.pth.tmp"
    other_writer_tmp.write_bytes(b"in-flight-from-other-writer")

    def failing_bytes_writer(temp_path: Path):
        temp_path.write_bytes(b"partial")
        return subprocess.CompletedProcess(
            args=["aria2c"],
            returncode=1,
            stdout=b"",
            stderr=b"\xff\xfe download failed",
        )

    ok, msg = atomic_file_write(target, failing_bytes_writer)
    assert ok is False
    assert "download failed" in msg
    assert "b'" not in msg
    assert other_writer_tmp.exists(), "Concurrent writer's temp file must not be clobbered"


def test_module_all_exports_large_db_threshold() -> None:
    """__all__ must include LARGE_DB_THRESHOLD (previously overwritten by duplicate __all__)."""
    assert "LARGE_DB_THRESHOLD" in sync_integrity.__all__
