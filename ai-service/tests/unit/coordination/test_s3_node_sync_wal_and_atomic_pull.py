"""Tests for WAL-safe SQLite S3 uploads, atomic staged S3 pulls, and
subprocess reaping / cancellation safety in S3NodeSyncDaemon.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
from collections import namedtuple
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.s3_node_sync_daemon import S3NodeSyncConfig, S3NodeSyncDaemon

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _make_wal_db_with_uncheckpointed_rows(
    db_path: Path,
    base_rows: list[tuple[str, str]],
    wal_rows: list[tuple[str, str]],
) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, payload TEXT)")
    conn.executemany("INSERT INTO games VALUES (?, ?)", base_rows)
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.executemany("INSERT INTO games VALUES (?, ?)", wal_rows)
    conn.commit()
    wal = db_path.with_name(f"{db_path.name}-wal")
    assert wal.exists() and wal.stat().st_size > 0
    return conn


@pytest.mark.asyncio
async def test_push_games_snapshots_wal_db_including_small_main_file_with_large_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_NODE_ID", "node-wal")
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    db_path = games_dir / "canonical_hex8_2p.db"

    # Keep main .db under the 10KB threshold (4096 bytes) while uncheckpointed WAL grows > 10KB
    writer = sqlite3.connect(db_path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    writer.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, payload TEXT)")
    writer.executemany(
        "INSERT INTO games VALUES (?, ?)",
        [(f"g{i}", "x" * 600) for i in range(40)],
    )
    writer.commit()
    assert db_path.stat().st_size < 10000

    config = S3NodeSyncConfig(games_dir=games_dir)
    daemon = S3NodeSyncDaemon(config)

    captured_bytes: dict[str, bytes] = {}

    async def fake_upload(local_path: str, s3_path: str) -> bool:
        captured_bytes[s3_path] = Path(local_path).read_bytes()
        return True

    try:
        # Manifest must reflect logical WAL-complete size and WAL mtime
        manifest = await daemon._build_local_manifest()
        entry = manifest.files["games/canonical_hex8_2p.db"]
        wal_mtime = db_path.with_name(f"{db_path.name}-wal").stat().st_mtime
        assert entry["size"] >= 10000
        assert entry["mtime"] >= wal_mtime

        # _should_upload must compare S3 ContentLength against WAL-complete logical size
        head_proc = AsyncMock()
        head_proc.returncode = 0
        head_proc.communicate = AsyncMock(
            return_value=(json.dumps({"ContentLength": db_path.stat().st_size}).encode(), b"")
        )
        with patch("asyncio.create_subprocess_exec", return_value=head_proc):
            assert await daemon._should_upload(db_path, "nodes/node-wal/games/canonical_hex8_2p.db") is True

        with (
            patch.object(daemon, "_should_upload", new=AsyncMock(return_value=True)),
            patch.object(daemon, "_s3_upload", new=AsyncMock(side_effect=fake_upload)),
        ):
            result = await daemon._push_games()
    finally:
        writer.close()

    assert result.uploaded_files == ["canonical_hex8_2p.db"]
    assert result.errors == []
    uploaded_payload = captured_bytes["nodes/node-wal/games/canonical_hex8_2p.db"]
    assert len(uploaded_payload) == entry["size"]
    assert result.bytes_transferred == len(uploaded_payload)

    restored = tmp_path / "restored.db"
    restored.write_bytes(uploaded_payload)
    with closing(sqlite3.connect(restored)) as conn:
        ids = {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
    assert ids == {f"g{i}" for i in range(40)}


@pytest.mark.asyncio
async def test_push_games_fails_closed_on_zero_byte_db_beside_nonempty_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_NODE_ID", "node-wal")
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    db_path = games_dir / "broken.db"
    wal_path = games_dir / "broken.db-wal"
    wal_bytes = b"preserved-wal-data" * 1024
    db_path.write_bytes(b"")
    wal_path.write_bytes(wal_bytes)

    daemon = S3NodeSyncDaemon(S3NodeSyncConfig(games_dir=games_dir))
    upload_mock = AsyncMock(return_value=True)
    with (
        patch.object(daemon, "_should_upload", new=AsyncMock(return_value=True)),
        patch.object(daemon, "_s3_upload", new=upload_mock),
    ):
        result = await daemon._push_games()

    upload_mock.assert_not_awaited()
    assert result.uploaded_files == []
    assert any("broken.db" in err for err in result.errors)
    assert wal_path.read_bytes() == wal_bytes


@pytest.mark.asyncio
async def test_push_games_fails_closed_when_temp_space_insufficient_for_wal_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_NODE_ID", "node-wal")
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    db_path = games_dir / "live.db"
    writer = _make_wal_db_with_uncheckpointed_rows(
        db_path,
        base_rows=[(f"b{i}", "a" * 500) for i in range(30)],
        wal_rows=[(f"w{i}", "b" * 500) for i in range(10)],
    )
    daemon = S3NodeSyncDaemon(S3NodeSyncConfig(games_dir=games_dir))
    upload_mock = AsyncMock(return_value=True)
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: _DiskUsage(total=1024 * 1024, used=1024 * 1024 - 1024, free=1024),
    )
    try:
        with (
            patch.object(daemon, "_should_upload", new=AsyncMock(return_value=True)),
            patch.object(daemon, "_s3_upload", new=upload_mock),
        ):
            result = await daemon._push_games()
    finally:
        writer.close()

    upload_mock.assert_not_awaited()
    assert result.uploaded_files == []
    assert any("live.db" in err for err in result.errors)


@pytest.mark.asyncio
async def test_pull_training_data_and_pull_model_preserve_existing_files_on_failed_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_NODE_ID", "node-pull")
    npz_dir = tmp_path / "training"
    models_dir = tmp_path / "models"
    npz_dir.mkdir()
    models_dir.mkdir()

    live_npz = npz_dir / "hex8_2p.npz"
    live_model = models_dir / "canonical_hex8_2p.pth"
    live_npz.write_bytes(b"GOOD_NPZ_CONTENT")
    live_model.write_bytes(b"GOOD_MODEL_CONTENT")
    os.chmod(live_npz, 0o644)
    os.chmod(live_model, 0o644)

    daemon = S3NodeSyncDaemon(S3NodeSyncConfig(npz_dir=npz_dir, models_dir=models_dir))

    async def partial_failed_download(_s3_path: str, local_path: str) -> bool:
        Path(local_path).write_bytes(b"TRUNCATED_CORRUPT_BYTES")
        return False

    with patch.object(daemon, "_s3_download", new=AsyncMock(side_effect=partial_failed_download)):
        npz_res = await daemon.pull_training_data("hex8_2p")
        model_res = await daemon.pull_model("canonical_hex8_2p.pth")

    assert npz_res.downloaded_files == []
    assert model_res.downloaded_files == []
    assert live_npz.read_bytes() == b"GOOD_NPZ_CONTENT"
    assert live_model.read_bytes() == b"GOOD_MODEL_CONTENT"

    # Successful pull atomically replaces live files and preserves existing permissions
    async def good_download(_s3_path: str, local_path: str) -> bool:
        Path(local_path).write_bytes(b"NEW_VERIFIED_CONTENT")
        os.chmod(local_path, 0o600)
        return True

    with patch.object(daemon, "_s3_download", new=AsyncMock(side_effect=good_download)):
        npz_ok = await daemon.pull_training_data("hex8_2p")
        model_ok = await daemon.pull_model("canonical_hex8_2p.pth")

    assert npz_ok.downloaded_files == ["hex8_2p.npz"]
    assert model_ok.downloaded_files == ["canonical_hex8_2p.pth"]
    assert live_npz.read_bytes() == b"NEW_VERIFIED_CONTENT"
    assert live_model.read_bytes() == b"NEW_VERIFIED_CONTENT"
    assert (live_npz.stat().st_mode & 0o777) == 0o644
    assert (live_model.stat().st_mode & 0o777) == 0o644


@pytest.mark.asyncio
async def test_s3_upload_and_download_reap_process_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_NODE_ID", "node-reap")
    daemon = S3NodeSyncDaemon(
        S3NodeSyncConfig(upload_timeout_seconds=0.05, download_timeout_seconds=0.05)
    )

    def _make_hanging_proc() -> MagicMock:
        proc = MagicMock()
        proc.returncode = None
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=-9)

        async def slow_comm():
            await asyncio.sleep(10)
            return (b"", b"")

        proc.communicate = slow_comm
        return proc

    up_proc = _make_hanging_proc()
    with patch("asyncio.create_subprocess_exec", return_value=up_proc):
        assert await daemon._s3_upload(str(tmp_path / "a.db"), "nodes/n/a.db") is False
    up_proc.kill.assert_called_once()
    up_proc.wait.assert_awaited_once()

    down_proc = _make_hanging_proc()
    with patch("asyncio.create_subprocess_exec", return_value=down_proc):
        assert await daemon._s3_download("consolidated/a.npz", str(tmp_path / "a.npz")) is False
    down_proc.kill.assert_called_once()
    down_proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_should_upload_propagates_cancelled_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_NODE_ID", "node-cancel")
    f = tmp_path / "a.db"
    f.write_bytes(b"abc")
    daemon = S3NodeSyncDaemon(S3NodeSyncConfig())

    proc = MagicMock()
    proc.returncode = None
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=-9)
    proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())

    with (
        patch("asyncio.create_subprocess_exec", return_value=proc),
        pytest.raises(asyncio.CancelledError),
    ):
        await daemon._should_upload(f, "nodes/n/a.db")
    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()
