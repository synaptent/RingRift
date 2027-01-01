"""Tests for WAL-safe serving, inventory/checksum parity, atomic store_download,
and stale SQLite sidecar cleanup in aria2_data_sync and Aria2Transport.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import threading
import time
from collections import namedtuple
from contextlib import closing
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from app.config import cluster_auth
from app.distributed.aria2_transport import Aria2Config, Aria2Transport
from scripts import aria2_data_sync

TOKEN = "test-aria2-wal-token"
_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _make_wal_db_with_uncheckpointed_rows(
    db_path: Path,
    base_rows: list[tuple[str, str]],
    wal_rows: list[tuple[str, str]],
) -> sqlite3.Connection:
    """Create a WAL-mode DB with committed rows left uncheckpointed in -wal.

    Returns the open writer connection so callers can keep WAL uncheckpointed
    and commit additional WAL rows. Caller must close the returned connection.
    """
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner TEXT)")
    conn.executemany("INSERT INTO games VALUES (?, ?)", base_rows)
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.executemany("INSERT INTO games VALUES (?, ?)", wal_rows)
    conn.commit()
    wal = db_path.with_name(f"{db_path.name}-wal")
    assert wal.exists() and wal.stat().st_size > 0
    return conn


def _make_standalone_db(db_path: Path, rows: list[tuple[str, str]]) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner TEXT)")
        conn.executemany("INSERT INTO games VALUES (?, ?)", rows)
        conn.commit()


def _start_test_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    games_dir = tmp_path / "games"
    models_dir = tmp_path / "models"
    training_dir = tmp_path / "training"
    torrents_dir = tmp_path / "torrents"
    elo_dir = tmp_path / "elo"
    for directory in (games_dir, models_dir, training_dir, torrents_dir, elo_dir):
        directory.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(aria2_data_sync, "GAMES_DIRS", [games_dir])
    monkeypatch.setattr(aria2_data_sync, "MODELS_DIR", models_dir)
    monkeypatch.setattr(aria2_data_sync, "TRAINING_DIR", training_dir)
    monkeypatch.setattr(aria2_data_sync, "TORRENT_DIR", torrents_dir)
    monkeypatch.setattr(aria2_data_sync, "ELO_DB_PATHS", [elo_dir / "unified_elo.db"])
    monkeypatch.setattr(aria2_data_sync.DataHTTPHandler, "_checksum_cache", {})
    monkeypatch.delenv(cluster_auth.AUTH_TOKEN_FILE_ENV, raising=False)
    monkeypatch.setattr(cluster_auth, "_process_token", "")
    monkeypatch.setattr(cluster_auth, "DEFAULT_NODE_TOKEN_FILE", "/nonexistent/token")
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), aria2_data_sync.DataHTTPHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread, games_dir


def _http_get(port: int, path: str) -> tuple[int, bytes]:
    req = Request(
        f"http://127.0.0.1:{port}/{path.lstrip('/')}",
        headers={"Authorization": f"Bearer {TOKEN}"},
    )
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except HTTPError as exc:
        return exc.code, exc.read()


def test_serve_file_checksum_and_inventory_include_uncheckpointed_wal_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    httpd, thread, games_dir = _start_test_server(monkeypatch, tmp_path)
    db_path = games_dir / "live.db"
    writer = _make_wal_db_with_uncheckpointed_rows(
        db_path,
        base_rows=[("g1", "p1")],
        wal_rows=[("g2", "p2"), ("g3", "p3")],
    )
    try:
        port = httpd.server_address[1]
        status, body = _http_get(port, "/games/live.db")
        assert status == 200

        downloaded = tmp_path / "downloaded.db"
        downloaded.write_bytes(body)
        with closing(sqlite3.connect(downloaded)) as conn:
            rows = sorted(conn.execute("SELECT game_id, winner FROM games").fetchall())
        assert rows == [("g1", "p1"), ("g2", "p2"), ("g3", "p3")]

        cs_status, cs_body = _http_get(port, "/checksum/games/live.db")
        assert cs_status == 200
        cs_payload = json.loads(cs_body.decode())
        assert cs_payload["size"] == len(body)
        assert cs_payload["checksum"] == hashlib.sha256(body).hexdigest()

        inv_status, inv_body = _http_get(port, "/inventory.json")
        assert inv_status == 200
        inv = json.loads(inv_body.decode())
        entry = inv["files"]["games/live.db"]
        assert entry["size_bytes"] == len(body)
        wal_mtime = db_path.with_name(f"{db_path.name}-wal").stat().st_mtime
        assert entry["mtime"] >= wal_mtime

        # Commit another WAL-only row and verify checksum cache invalidates
        time.sleep(0.02)
        writer.execute("INSERT INTO games VALUES (?, ?)", ("g4", "p4"))
        writer.commit()

        status2, body2 = _http_get(port, "/games/live.db")
        assert status2 == 200
        cs_status2, cs_body2 = _http_get(port, "/checksum/games/live.db")
        assert cs_status2 == 200
        cs_payload2 = json.loads(cs_body2.decode())
        assert cs_payload2["cached"] is False
        assert cs_payload2["size"] == len(body2)
        assert cs_payload2["checksum"] == hashlib.sha256(body2).hexdigest()

        downloaded2 = tmp_path / "downloaded2.db"
        downloaded2.write_bytes(body2)
        with closing(sqlite3.connect(downloaded2)) as conn:
            rows2 = sorted(conn.execute("SELECT game_id, winner FROM games").fetchall())
        assert rows2 == [("g1", "p1"), ("g2", "p2"), ("g3", "p3"), ("g4", "p4")]
    finally:
        writer.close()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_serve_file_and_checksum_fail_closed_on_zero_byte_db_beside_wal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    httpd, thread, games_dir = _start_test_server(monkeypatch, tmp_path)
    db_path = games_dir / "broken.db"
    wal_path = games_dir / "broken.db-wal"
    wal_bytes = b"preserved-uncheckpointed-wal-payload" * 32
    db_path.write_bytes(b"")
    wal_path.write_bytes(wal_bytes)
    try:
        port = httpd.server_address[1]
        status, _ = _http_get(port, "/games/broken.db")
        assert status == 500
        cs_status, _ = _http_get(port, "/checksum/games/broken.db")
        assert cs_status == 500
        assert wal_path.read_bytes() == wal_bytes
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_serve_file_returns_507_when_temp_space_insufficient_for_wal_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    httpd, thread, games_dir = _start_test_server(monkeypatch, tmp_path)
    db_path = games_dir / "live.db"
    writer = _make_wal_db_with_uncheckpointed_rows(
        db_path,
        base_rows=[("g1", "p1")],
        wal_rows=[("g2", "p2")],
    )
    try:
        port = httpd.server_address[1]
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _path: _DiskUsage(total=1024 * 1024, used=1024 * 1024 - 1024, free=1024),
        )
        status, _ = _http_get(port, "/games/live.db")
        assert status == 507
        cs_status, _ = _http_get(port, "/checksum/games/live.db")
        assert cs_status == 507
    finally:
        writer.close()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_store_download_preserves_target_on_replace_failure_and_avoids_same_second_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _FrozenDatetime:
        @classmethod
        def now(cls) -> datetime:
            return datetime(2027, 1, 1, 10, 0, 0)

    monkeypatch.setattr(aria2_data_sync, "datetime", _FrozenDatetime)

    target = tmp_path / "model.pth"
    target.write_bytes(b"version-1")

    copy1 = tmp_path / "download1.pth"
    copy1.write_bytes(b"version-2")
    assert aria2_data_sync.store_download(copy1, target) is True
    assert target.read_bytes() == b"version-2"

    copy2 = tmp_path / "download2.pth"
    copy2.write_bytes(b"version-3")
    assert aria2_data_sync.store_download(copy2, target) is True
    assert target.read_bytes() == b"version-3"

    backups = sorted(tmp_path.glob("model.pth.replaced-*"))
    assert len(backups) == 2
    assert {b.read_bytes() for b in backups} == {b"version-1", b"version-2"}

    # If replacing target fails, target must remain intact and no extra backup is left behind
    copy3 = tmp_path / "download3.pth"
    copy3.write_bytes(b"version-4")
    real_replace = Path.replace

    def failing_replace(self: Path, dest: Path) -> Path:
        if self == copy3:
            raise OSError("simulated replace failure")
        return real_replace(self, dest)

    monkeypatch.setattr(Path, "replace", failing_replace)
    assert aria2_data_sync.store_download(copy3, target) is False

    assert target.exists()
    assert target.read_bytes() == b"version-3"
    assert len(list(tmp_path.glob("model.pth.replaced-*"))) == 2


def test_store_download_batch_continues_past_damaged_middle_db(tmp_path: Path) -> None:
    """A single damaged/empty old DB beside -wal must return False without aborting the batch."""
    dl_dir = tmp_path / "downloads"
    dl_dir.mkdir()
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()

    # File 1: normal file replacement
    copy1 = dl_dir / "first.npz"
    copy1.write_bytes(b"first-new")
    target1 = dest_dir / "first.npz"
    target1.write_bytes(b"first-old")

    # File 2 (middle): 0-byte DB beside non-empty -wal (backup_sqlite refuses it)
    copy2 = dl_dir / "middle.db"
    _make_standalone_db(copy2, [("incoming", "p1")])
    target2 = dest_dir / "middle.db"
    target2.write_bytes(b"")
    wal2 = dest_dir / "middle.db-wal"
    wal2_bytes = b"untouched-wal-bytes" * 16
    wal2.write_bytes(wal2_bytes)

    # File 3: normal file after the bad middle file
    copy3 = dl_dir / "third.npz"
    copy3.write_bytes(b"third-new")
    target3 = dest_dir / "third.npz"

    batch = [(copy1, target1), (copy2, target2), (copy3, target3)]
    stored = sum(aria2_data_sync.store_download(src, dst) for src, dst in batch)

    assert stored == 2
    assert target1.read_bytes() == b"first-new"
    assert target2.read_bytes() == b""
    assert wal2.read_bytes() == wal2_bytes
    assert target3.read_bytes() == b"third-new"


def test_serve_file_does_not_call_send_error_after_200_headers_sent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """If the client hangs up mid-stream after 200 headers, close the connection without send_error."""
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    db_path = games_dir / "live.db"
    writer = _make_wal_db_with_uncheckpointed_rows(
        db_path,
        base_rows=[("g1", "p1")],
        wal_rows=[("g2", "p2")],
    )
    monkeypatch.setattr(aria2_data_sync, "GAMES_DIRS", [games_dir])

    class _DisconnectWriter:
        def write(self, _data: bytes) -> int:
            raise BrokenPipeError("client disconnected")

    handler = aria2_data_sync.DataHTTPHandler.__new__(aria2_data_sync.DataHTTPHandler)
    handler.close_connection = False
    handler.wfile = _DisconnectWriter()
    responses: list[int] = []
    errors: list[int] = []
    handler.send_response = lambda code, *_args, **_kwargs: responses.append(code)
    handler.send_header = lambda *_args, **_kwargs: None
    handler.end_headers = lambda: None
    handler.send_error = lambda code, *_args, **_kwargs: errors.append(code)

    try:
        handler.serve_file("games/live.db")
    finally:
        writer.close()

    assert responses == [200]
    assert errors == []
    assert handler.close_connection is True


def test_store_download_snapshots_wal_backup_and_clears_stale_sidecars_on_db_target(
    tmp_path: Path,
) -> None:
    target = tmp_path / "selfplay.db"
    writer = _make_wal_db_with_uncheckpointed_rows(
        target,
        base_rows=[("old_1", "p1")],
        wal_rows=[("old_wal", "p2")],
    )
    copy = tmp_path / "incoming.db"
    _make_standalone_db(copy, [("new_1", "p3")])

    try:
        assert aria2_data_sync.store_download(copy, target) is True
    finally:
        writer.close()

    # Stale sidecars must not survive beside target
    for suffix in ("-wal", "-shm", "-journal"):
        assert not target.with_name(f"{target.name}{suffix}").exists()

    # Target must read only the new database rows
    with closing(sqlite3.connect(target)) as conn:
        assert conn.execute("SELECT game_id, winner FROM games").fetchall() == [("new_1", "p3")]

    # Replaced backup must be a standalone snapshot preserving the old WAL row
    backups = list(tmp_path.glob("selfplay.db.replaced-*"))
    assert len(backups) == 1
    with closing(sqlite3.connect(backups[0])) as conn:
        assert sorted(conn.execute("SELECT game_id, winner FROM games").fetchall()) == [
            ("old_1", "p1"),
            ("old_wal", "p2"),
        ]


@pytest.mark.asyncio
async def test_aria2_transport_download_file_clears_stale_sqlite_sidecars(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = out_dir / "games.db"
    writer = _make_wal_db_with_uncheckpointed_rows(
        target,
        base_rows=[("old_base", "p1")],
        wal_rows=[("old_wal", "p2")],
    )

    incoming_src = tmp_path / "remote.db"
    _make_standalone_db(incoming_src, [("fresh_row", "p4")])
    incoming_bytes = incoming_src.read_bytes()

    async def fake_fetch_file(
        _safe_sources, temp_dir: Path, target_name: str, _expected_checksum, _expected_size=None
    ):
        (temp_dir / target_name).write_bytes(incoming_bytes)
        return True, len(incoming_bytes), ""

    transport = Aria2Transport(Aria2Config(enabled=True))
    try:
        with (
            patch.object(transport, "why_not", return_value=None),
            patch.object(transport, "_fetch_file", new=AsyncMock(side_effect=fake_fetch_file)),
        ):
            ok, size, err = await transport.download_file(
                ["http://127.0.0.1:8766/games/games.db"],
                out_dir,
                "games.db",
            )
    finally:
        writer.close()
        await transport.close()

    assert (ok, size, err) == (True, len(incoming_bytes), "")
    for suffix in ("-wal", "-shm", "-journal"):
        assert not target.with_name(f"{target.name}{suffix}").exists()
    with closing(sqlite3.connect(target)) as conn:
        assert conn.execute("SELECT game_id, winner FROM games").fetchall() == [("fresh_row", "p4")]
