"""Safety tests for shared ephemeral WAL and pending-writes JSONL files."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import json
import logging
import multiprocessing
import os
import signal
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.coordination import sync_ephemeral_mixin
from app.coordination.auto_sync_daemon import AutoSyncDaemon
from tests.fixtures.only_inside import only_inside
from tests.unit.coordination.test_sync_integrity_safety import _make_sender


@pytest.fixture(autouse=True)
def _restrict_to_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def _make_ephemeral(
    tmp_path: Path,
    wal_path: Path,
    sent: dict[str, bool],
) -> AutoSyncDaemon:
    daemon = _make_sender(tmp_path)
    daemon._is_ephemeral = True
    daemon._wal_initialized = True
    daemon._wal_path = wal_path
    daemon._pending_writes_file = tmp_path / "ephemeral_pending_writes.jsonl"
    daemon._emit_game_synced = AsyncMock()
    daemon._emit_sync_failed = AsyncMock()
    daemon._emit_sync_stalled = AsyncMock()
    daemon._get_ephemeral_sync_targets = AsyncMock(return_value=["node-a"])
    daemon._prepare_for_push = lambda *_a, **_kw: True  # type: ignore[method-assign]
    daemon._send_prepared = AsyncMock(side_effect=lambda db_path, _t, **_: sent[Path(db_path).name])
    return daemon


def test_two_processes_rewrite_keeps_other_process_entries(tmp_path: Path) -> None:
    """Two real processes share one WAL; one pushes and rewrites without dropping the other's lines."""
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    for name in ("a1.db", "a2.db", "b.db"):
        (tmp_path / name).touch()

    a_mid_push_r, a_mid_push_w = os.pipe()
    b_appended_r, b_appended_w = os.pipe()
    a_done_r, a_done_w = os.pipe()

    def proc_a() -> None:
        os.close(a_mid_push_r)
        os.close(b_appended_w)
        os.close(a_done_r)
        daemon = _make_ephemeral(tmp_path, wal_path, {"a1.db": True, "a2.db": False})
        for gid, db_name in (("a-1", "a1.db"), ("a-2", "a2.db")):
            entry = {"game_id": gid, "db_path": str(tmp_path / db_name), "synced": False}
            daemon._pending_games.append(entry)
            daemon._append_to_wal(entry)

        async def send_and_wait(db_path: str, _target: str, **_: object) -> bool:
            if Path(db_path).name == "a1.db":
                os.write(a_mid_push_w, b"1")
                assert os.read(b_appended_r, 1) == b"1"
                return True
            return False

        daemon._send_prepared = AsyncMock(side_effect=send_and_wait)
        assert asyncio.run(daemon._push_pending_games_with_confirmation()) is False
        os.write(a_done_w, b"1")
        os.close(a_mid_push_w)
        os.close(b_appended_r)
        os.close(a_done_w)

    def proc_b() -> None:
        os.close(a_mid_push_w)
        os.close(b_appended_r)
        os.close(a_done_w)
        assert os.read(a_mid_push_r, 1) == b"1"
        daemon = _make_ephemeral(tmp_path, wal_path, {"b.db": True})
        for gid in ("b-1", "b-2"):
            entry = {"game_id": gid, "db_path": str(tmp_path / "b.db"), "synced": False}
            daemon._pending_games.append(entry)
            daemon._append_to_wal(entry)
        os.write(b_appended_w, b"1")
        assert os.read(a_done_r, 1) == b"1"
        # After A rewrote the WAL, B's lines and A's unsent a-2 must all remain
        after_a = [json.loads(line)["game_id"] for line in wal_path.read_text().splitlines()]
        assert sorted(after_a) == ["a-2", "b-1", "b-2"]
        assert asyncio.run(daemon._push_pending_games_with_confirmation()) is True
        os.close(a_mid_push_r)
        os.close(b_appended_w)
        os.close(a_done_r)

    ctx = multiprocessing.get_context("fork")
    pa = ctx.Process(target=proc_a)
    pb = ctx.Process(target=proc_b)
    pa.start()
    pb.start()
    for fd in (a_mid_push_r, a_mid_push_w, b_appended_r, b_appended_w, a_done_r, a_done_w):
        os.close(fd)
    try:
        pa.join(timeout=15)
        pb.join(timeout=15)
        assert pa.exitcode == 0
        assert pb.exitcode == 0
    finally:
        for proc in (pa, pb):
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)

    remaining = [json.loads(line)["game_id"] for line in wal_path.read_text().splitlines()]
    assert remaining == ["a-2"]


def test_sigkill_during_rewrite_leaves_complete_old_or_new_wal(tmp_path: Path) -> None:
    """SIGKILL mid-rewrite leaves either the full old WAL or the full new WAL and frees the lock."""
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    daemon = _make_ephemeral(tmp_path, wal_path, {})
    entries = [
        {"game_id": f"g-{i}", "db_path": str(tmp_path / f"db{i}.db"), "synced": False}
        for i in range(4)
    ]
    for e in entries:
        daemon._pending_games.append(e)
        daemon._append_to_wal(e)
    old_ids = ["g-0", "g-1", "g-2", "g-3"]
    new_ids = ["g-1", "g-2", "g-3"]

    # Deterministic SIGKILL right after temp file is fsynced, before os.replace
    ready_r, ready_w = os.pipe()

    def pause_before_replace() -> None:
        os.close(ready_r)
        orig_replace = sync_ephemeral_mixin.os.replace

        def stalled_replace(src: str, dst: os.PathLike[str] | str) -> None:
            os.write(ready_w, b"R")
            time.sleep(60)
            orig_replace(src, dst)

        sync_ephemeral_mixin.os.replace = stalled_replace  # type: ignore[assignment]
        sync_ephemeral_mixin._rewrite_jsonl_locked(wal_path, [entries[0]])

    ctx = multiprocessing.get_context("fork")
    child = ctx.Process(target=pause_before_replace)
    child.start()
    os.close(ready_w)
    try:
        assert os.read(ready_r, 1) == b"R"
        os.kill(child.pid, signal.SIGKILL)  # type: ignore[arg-type]
        child.join(timeout=5)
        assert child.exitcode == -signal.SIGKILL
    finally:
        os.close(ready_r)
        if child.is_alive():
            child.kill()
            child.join(timeout=5)

    assert [json.loads(line)["game_id"] for line in wal_path.read_text().splitlines()] == old_ids

    # Kernel released the flock on SIGKILL, so a subsequent rewrite works immediately
    # Also test unhooked SIGKILL during a real rewrite: must leave either full old or full new
    started_r, started_w = os.pipe()

    def live_rewrite() -> None:
        os.close(started_r)
        os.write(started_w, b"S")
        sync_ephemeral_mixin._rewrite_jsonl_locked(wal_path, [entries[0]])

    child2 = ctx.Process(target=live_rewrite)
    child2.start()
    os.close(started_w)
    try:
        assert os.read(started_r, 1) == b"S"
        os.kill(child2.pid, signal.SIGKILL)  # type: ignore[arg-type]
        child2.join(timeout=5)
    finally:
        os.close(started_r)
        if child2.is_alive():
            child2.kill()
            child2.join(timeout=5)

    lines = wal_path.read_text().splitlines()
    parsed_ids = [json.loads(line)["game_id"] for line in lines]
    assert parsed_ids in (old_ids, new_ids)
    # Lock is free after SIGKILL
    sync_ephemeral_mixin._append_jsonl_locked(
        wal_path, {"game_id": "after-kill", "db_path": str(tmp_path / "db0.db"), "synced": False}
    )
    assert "after-kill" in [json.loads(line)["game_id"] for line in wal_path.read_text().splitlines()]


def test_append_after_unfinished_last_line_does_not_glue(tmp_path: Path) -> None:
    """An unfinished trailing line without newline must not glue onto the next append."""
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    wal_path.write_text('{"game_id": "earlier", "db_path": "a.db", "synced": false}\n{"game_id": "cut')

    daemon = _make_ephemeral(tmp_path, wal_path, {})
    daemon._append_to_wal({"game_id": "fresh", "db_path": str(tmp_path / "b.db"), "synced": False})

    raw_lines = wal_path.read_text().splitlines()
    assert len(raw_lines) == 3
    assert raw_lines[1] == '{"game_id": "cut'
    assert json.loads(raw_lines[2])["game_id"] == "fresh"

    restarted = _make_ephemeral(tmp_path, wal_path, {})
    restarted._load_ephemeral_wal()
    assert [g["game_id"] for g in restarted._pending_games] == ["earlier", "fresh"]


@pytest.mark.asyncio
async def test_damaged_line_stays_across_rewrite(tmp_path: Path) -> None:
    """Unparseable and non-dict lines stay verbatim when valid entries are dropped."""
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    db_path = tmp_path / "ok.db"
    db_path.touch()
    wal_path.write_text(
        json.dumps({"game_id": "sent-1", "db_path": str(db_path), "synced": False})
        + "\n"
        + "not valid json {damaged\n"
        + "[1, 2, 3]\n"
    )

    daemon = _make_ephemeral(tmp_path, wal_path, {"ok.db": True})
    daemon._load_ephemeral_wal()
    assert [g["game_id"] for g in daemon._pending_games] == ["sent-1"]

    assert await daemon._push_pending_games_with_confirmation() is True
    assert wal_path.read_text().splitlines() == ["not valid json {damaged", "[1, 2, 3]"]


def test_duplicate_looking_entries_dropping_one_keeps_other(tmp_path: Path) -> None:
    """Dropping one of two look-alike entries never drops both (with or without wal_id)."""
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    db_path = str(tmp_path / "a.db")

    # 1. Two new entries with identical fields (including game_id=None and same timestamp)
    e1 = {"game_id": None, "db_path": db_path, "timestamp": 100.0, "synced": False}
    e2 = {"game_id": None, "db_path": db_path, "timestamp": 100.0, "synced": False}
    sync_ephemeral_mixin._append_jsonl_locked(wal_path, e1)
    sync_ephemeral_mixin._append_jsonl_locked(wal_path, e2)
    assert e1["wal_id"] != e2["wal_id"]

    sync_ephemeral_mixin._rewrite_jsonl_locked(wal_path, [e1])
    remaining = [json.loads(line) for line in wal_path.read_text().splitlines()]
    assert len(remaining) == 1
    assert remaining[0]["wal_id"] == e2["wal_id"]

    # 2. Two identical legacy lines (no wal_id) on disk
    legacy = {"game_id": None, "db_path": db_path, "synced": False}
    wal_path.write_text(json.dumps(legacy) + "\n" + json.dumps(legacy) + "\n")
    sync_ephemeral_mixin._rewrite_jsonl_locked(wal_path, [legacy])
    remaining_legacy = [json.loads(line) for line in wal_path.read_text().splitlines()]
    assert len(remaining_legacy) == 1


def test_game_is_kept_and_listed_without_the_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A held lock or a disk without locks is logged, and saving a game never fails."""
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    wal_path.touch()
    db_path = tmp_path / "a.db"
    db_path.touch()
    lock_path = wal_path.resolve().with_name(f".{wal_path.name}-lock")
    monkeypatch.setattr(sync_ephemeral_mixin, "_WAL_LOCK_TIMEOUT", 0.15)

    # 1. Real second process holds flock on the lock file
    locked_r, locked_w = os.pipe()
    release_r, release_w = os.pipe()

    def hold_lock() -> None:
        os.close(locked_r)
        os.close(release_w)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.write(locked_w, b"L")
            os.read(release_r, 1)
        finally:
            os.close(fd)
            os.close(locked_w)
            os.close(release_r)

    ctx = multiprocessing.get_context("fork")
    holder = ctx.Process(target=hold_lock)
    holder.start()
    os.close(locked_w)
    os.close(release_r)
    try:
        assert os.read(locked_r, 1) == b"L"
        daemon = _make_ephemeral(tmp_path, wal_path, {"a.db": False})
        with caplog.at_level(logging.WARNING):
            started = time.monotonic()
            ok = asyncio.run(daemon.on_game_complete({"game_id": "held-1"}, db_path))
            elapsed = time.monotonic() - started
        assert ok is False  # push returned False, not a lock crash
        assert elapsed < 1.5
        assert [g["game_id"] for g in daemon._pending_games] == ["held-1"]
        assert "without its lock" in caplog.text
        os.write(release_w, b"U")
        holder.join(timeout=5)
        assert holder.exitcode == 0
    finally:
        os.close(locked_r)
        os.close(release_w)
        if holder.is_alive():
            holder.kill()
            holder.join(timeout=5)

    # 2. Disk without flock support (ENOLCK): game still saves and succeeds on push, logs error
    caplog.clear()
    monkeypatch.setattr(
        sync_ephemeral_mixin.fcntl,
        "flock",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOLCK, "no locks available")),
    )
    daemon_ok = _make_ephemeral(tmp_path, wal_path, {"a.db": True})
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(daemon_ok.on_game_complete({"game_id": "nolock-ok"}, db_path)) is True
    assert "without its lock" in caplog.text

    caplog.clear()
    daemon_fail = _make_ephemeral(tmp_path, wal_path, {"a.db": False})
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(daemon_fail.on_game_complete({"game_id": "nolock-mem"}, db_path)) is False
    assert [g["game_id"] for g in daemon_fail._pending_games] == ["nolock-mem"]
    assert "without its lock" in caplog.text


def _listed(path: Path) -> list[str]:
    return [json.loads(line)["game_id"] for line in path.read_text().splitlines()]


def _waiting(daemon: AutoSyncDaemon, path: Path, *names: str) -> None:
    for name in names:
        (path / f"{name}.db").touch()
        entry = {"game_id": name, "db_path": str(path / f"{name}.db"), "synced": False}
        daemon._pending_games.append(entry)
        daemon._append_to_wal(entry)


@pytest.fixture(params=[errno.EWOULDBLOCK, errno.ENOLCK], ids=["taken", "disk without locks"])
def no_lock(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Let every try to take the lock fail inside this context."""

    @contextmanager
    def block():
        with monkeypatch.context() as m:
            m.setattr(sync_ephemeral_mixin, "_WAL_LOCK_TIMEOUT", 0.05)
            m.setattr(sync_ephemeral_mixin.fcntl, "flock", lambda *_: (_ for _ in ()).throw(OSError(request.param, "no")))
            yield request.param == errno.ENOLCK

    return block


def test_waiting_game_that_the_list_lacks_is_added_once(tmp_path: Path) -> None:
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    daemon = _make_ephemeral(tmp_path, wal_path, {})
    _waiting(daemon, tmp_path, "a", "b")
    wal_path.write_text(wal_path.read_text().splitlines(keepends=True)[0])
    for _ in range(2):
        daemon._rewrite_wal()
        assert _listed(wal_path) == ["a", "b"]
    assert [path.name for path in tmp_path.glob(".ephemeral*")] == [".ephemeral_sync_wal.jsonl-lock"]


def test_list_is_read_and_extended_without_the_lock(tmp_path: Path, no_lock) -> None:
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    wal_path.write_text(json.dumps({"game_id": "of a dead program", "db_path": "x.db", "synced": False}) + "\n")
    daemon = _make_ephemeral(tmp_path, wal_path, {})
    with no_lock():
        daemon._load_ephemeral_wal()
        _waiting(daemon, tmp_path, "new")
    assert [game["game_id"] for game in daemon._pending_games] == ["of a dead program", "new"]
    assert _listed(wal_path) == ["of a dead program", "new"]


def test_sent_game_leaves_the_list_once_the_lock_is_free(tmp_path: Path, no_lock) -> None:
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    daemon = _make_ephemeral(tmp_path, wal_path, {"a.db": True})
    _waiting(daemon, tmp_path, "a")
    with no_lock() as rewritten:
        assert asyncio.run(daemon._push_pending_games_with_confirmation()) is True
    assert _listed(wal_path) == ([] if rewritten else ["a"])
    assert asyncio.run(daemon._push_pending_games_with_confirmation()) is True
    assert _listed(wal_path) == []


def test_game_sent_before_the_time_ran_out_leaves_the_list_later(tmp_path: Path) -> None:
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    daemon = _make_ephemeral(tmp_path, wal_path, {})
    _waiting(daemon, tmp_path, "sent", "waits")
    slow = True

    async def send(db_path: str, _target: str, **_: object) -> bool:
        if db_path.endswith("waits.db") and slow:
            await asyncio.sleep(30)
        return True

    daemon._send_prepared = send  # type: ignore[method-assign]
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(asyncio.wait_for(daemon._push_pending_games_with_confirmation(), 0.2))
    assert _listed(wal_path) == ["sent", "waits"]
    slow = False
    assert asyncio.run(daemon._push_pending_games_with_confirmation()) is True
    assert _listed(wal_path) == []


def test_pending_writes_two_processes_keeps_concurrent_append_and_damaged_line(tmp_path: Path) -> None:
    """_process_pending_writes keeps another process's concurrent append, updates retries, and keeps damaged lines."""
    pending_file = tmp_path / "ephemeral_pending_writes.jsonl"
    wal_path = tmp_path / "ephemeral_sync_wal.jsonl"
    db_ok = str(tmp_path / "ok.db")
    db_fail = str(tmp_path / "fail.db")
    db_b = str(tmp_path / "b.db")

    seed = _make_ephemeral(tmp_path, wal_path, {})
    seed._pending_writes_file = pending_file
    seed._persist_failed_write({"game_id": "pw-ok", "db_path": db_ok})
    seed._persist_failed_write({"game_id": "pw-retry", "db_path": db_fail})
    with open(pending_file, "a", encoding="utf-8") as f:
        f.write("damaged pending line\n")

    mid_r, mid_w = os.pipe()
    b_done_r, b_done_w = os.pipe()

    def proc_a() -> None:
        os.close(mid_r)
        os.close(b_done_w)
        daemon = _make_ephemeral(tmp_path, wal_path, {})
        daemon._pending_writes_file = pending_file
        daemon._running = True

        async def fake_sleep(_seconds: float) -> None:
            daemon._running = False

        async def fake_push(entry: dict[str, object], max_attempts: int = 2) -> bool:
            if entry.get("game_id") == "pw-ok":
                os.write(mid_w, b"1")
                assert os.read(b_done_r, 1) == b"1"
                return True
            return False

        daemon._push_with_retry = AsyncMock(side_effect=fake_push)  # type: ignore[method-assign]
        orig_sleep = sync_ephemeral_mixin.asyncio.sleep
        sync_ephemeral_mixin.asyncio.sleep = fake_sleep  # type: ignore[assignment]
        try:
            asyncio.run(daemon._process_pending_writes())
        finally:
            sync_ephemeral_mixin.asyncio.sleep = orig_sleep
            os.close(mid_w)
            os.close(b_done_r)

    def proc_b() -> None:
        os.close(mid_w)
        os.close(b_done_r)
        assert os.read(mid_r, 1) == b"1"
        daemon = _make_ephemeral(tmp_path, wal_path, {})
        daemon._pending_writes_file = pending_file
        daemon._persist_failed_write({"game_id": "pw-from-b", "db_path": db_b})
        os.write(b_done_w, b"1")
        os.close(mid_r)
        os.close(b_done_w)

    ctx = multiprocessing.get_context("fork")
    pa = ctx.Process(target=proc_a)
    pb = ctx.Process(target=proc_b)
    pa.start()
    pb.start()
    for fd in (mid_r, mid_w, b_done_r, b_done_w):
        os.close(fd)
    try:
        pa.join(timeout=15)
        pb.join(timeout=15)
        assert pa.exitcode == 0
        assert pb.exitcode == 0
    finally:
        for proc in (pa, pb):
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)

    lines = pending_file.read_text().splitlines()
    assert "damaged pending line" in lines
    entries = {json.loads(line)["game_id"]: json.loads(line) for line in lines if line != "damaged pending line"}
    assert set(entries) == {"pw-retry", "pw-from-b"}
    assert entries["pw-retry"]["retry_count"] == 1
    assert entries["pw-from-b"]["retry_count"] == 0


def test_pending_writes_unfinished_last_line_does_not_glue(tmp_path: Path) -> None:
    """_persist_failed_write starts on a new line if ephemeral_pending_writes.jsonl ended mid-line."""
    pending_file = tmp_path / "ephemeral_pending_writes.jsonl"
    pending_file.write_text('{"game_id": "truncated')
    daemon = _make_ephemeral(tmp_path, tmp_path / "wal.jsonl", {})
    daemon._pending_writes_file = pending_file
    daemon._persist_failed_write({"game_id": "fresh-pw", "db_path": str(tmp_path / "x.db")})

    lines = pending_file.read_text().splitlines()
    assert len(lines) == 2
    assert lines[0] == '{"game_id": "truncated'
    assert json.loads(lines[1])["game_id"] == "fresh-pw"

