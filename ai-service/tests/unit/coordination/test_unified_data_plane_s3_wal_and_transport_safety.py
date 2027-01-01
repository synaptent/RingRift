"""Tests for WAL-complete S3 backups in UnifiedDataPlaneDaemon and
fail-closed/quoted/staged S3 & base64 transfers in TransportManager.
"""

from __future__ import annotations

import shlex
import shutil
import sqlite3
import subprocess
from collections import namedtuple
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.data_catalog import DataEntry, DataType
from app.coordination.transport_manager import Transport, TransportManager
from app.coordination.unified_data_plane_daemon import (
    DataPlaneConfig,
    UnifiedDataPlaneDaemon,
)

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _make_wal_db(
    db_path: Path,
    base_rows: list[tuple[str, str]],
    wal_rows: list[tuple[str, str]],
) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner TEXT)")
    conn.executemany("INSERT INTO games VALUES (?, ?)", base_rows)
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.executemany("INSERT INTO games VALUES (?, ?)", wal_rows)
    conn.commit()
    assert db_path.with_name(f"{db_path.name}-wal").stat().st_size > 0
    return conn


@pytest.mark.asyncio
async def test_unified_data_plane_s3_backup_snapshots_wal_db_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "canonical_hex8_2p.db"
    writer = _make_wal_db(db_path, [("g1", "p1")], [("g2", "p2"), ("g3", "p3")])

    entry = DataEntry(
        path=str(db_path),
        data_type=DataType.GAMES,
        config_key="hex8_2p",
        size_bytes=db_path.stat().st_size,
        mtime=db_path.stat().st_mtime,
        checksum="",
        locations={"local"},
        primary_location="local",
    )
    catalog = MagicMock()
    catalog.get_under_replicated.return_value = [entry]
    catalog.mark_synced = MagicMock()

    daemon = UnifiedDataPlaneDaemon(
        DataPlaneConfig(s3_enabled=True, s3_bucket="test-bucket")
    )
    daemon._catalog = catalog

    uploaded_payloads: list[bytes] = []

    def fake_run(cmd: list[str], **_kwargs):
        uploaded_payloads.append(Path(cmd[3]).read_bytes())
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=b"", stderr=b"")

    try:
        with patch("subprocess.run", side_effect=fake_run):
            await daemon._run_s3_backup()

        assert len(uploaded_payloads) == 1
        out = tmp_path / "restored.db"
        out.write_bytes(uploaded_payloads[0])
        with closing(sqlite3.connect(out)) as conn:
            ids = {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
        assert ids == {"g1", "g2", "g3"}
        assert daemon._stats.s3_backups == 1
        assert daemon._stats.s3_bytes == len(uploaded_payloads[0])
        catalog.mark_synced.assert_called_once_with(str(db_path), "s3")

        # Low temp space fails closed without calling aws s3 cp or mark_synced
        catalog.mark_synced.reset_mock()
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _path: _DiskUsage(total=1024 * 1024, used=1024 * 1024 - 1024, free=1024),
        )
        with patch("subprocess.run", side_effect=fake_run):
            await daemon._run_s3_backup()
        assert len(uploaded_payloads) == 1
        catalog.mark_synced.assert_not_called()
    finally:
        writer.close()

    # 0-byte DB beside non-empty -wal fails closed, never marks S3 synced, preserves -wal
    monkeypatch.undo()
    broken_db = tmp_path / "canonical_broken.db"
    broken_wal = tmp_path / "canonical_broken.db-wal"
    wal_bytes = b"udp-wal-data" * 32
    broken_db.write_bytes(b"")
    broken_wal.write_bytes(wal_bytes)
    catalog.get_under_replicated.return_value = [
        DataEntry(
            path=str(broken_db),
            data_type=DataType.GAMES,
            config_key="hex8_2p",
            size_bytes=0,
            mtime=broken_db.stat().st_mtime,
            checksum="",
            locations={"local"},
            primary_location="local",
        )
    ]
    catalog.mark_synced.reset_mock()
    with patch("subprocess.run", side_effect=fake_run):
        await daemon._run_s3_backup()
    assert len(uploaded_payloads) == 1
    catalog.mark_synced.assert_not_called()
    assert broken_wal.read_bytes() == wal_bytes


@pytest.mark.asyncio
async def test_transfer_s3_fails_closed_when_source_or_target_ssh_target_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    manager = TransportManager()

    # Unknown source node must fail instead of returning success=True
    with patch.object(manager, "_get_ssh_target", side_effect=lambda n: None if n == "ghost-src" else "u@10.0.0.2"):
        res_src = await manager._transfer_s3("ghost-src", "node-2", "/data/a.npz", "/data/a.npz")
    assert res_src.success is False
    assert res_src.transport_used == Transport.S3

    # Unknown target node must fail instead of returning success=True
    mock_proc = AsyncMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(b"", b""))
    with (
        patch.object(manager, "_get_ssh_target", side_effect=lambda n: "u@10.0.0.1" if n == "node-1" else None),
        patch("asyncio.create_subprocess_exec", return_value=mock_proc),
    ):
        res_dst = await manager._transfer_s3("node-1", "ghost-dst", "/data/a.npz", "/data/a.npz")
    assert res_dst.success is False
    assert res_dst.transport_used == Transport.S3


@pytest.mark.asyncio
async def test_transfer_s3_quotes_paths_and_stages_remote_download_atomically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    manager = TransportManager()
    recorded_cmds: list[tuple[str, ...]] = []

    mock_proc = AsyncMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(b"", b""))

    async def fake_exec(*cmd, **_kwargs):
        recorded_cmds.append(cmd)
        return mock_proc

    with (
        patch.object(manager, "_get_ssh_target", return_value="ubuntu@10.0.0.1"),
        patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
    ):
        res = await manager._transfer_s3(
            "node-1", "node-2", "/data/my file;id.npz", "/dest/my file;id.npz"
        )

    assert res.success is True
    assert len(recorded_cmds) == 2
    upload_remote = recorded_cmds[0][-1]
    download_remote = recorded_cmds[1][-1]
    assert "'/data/my file;id.npz'" in upload_remote
    assert "'/dest/my file;id.npz'" in download_remote
    # Download must stage to a temp path and move atomically rather than clobbering in place
    assert "mv -f " in download_remote
    assert ".tmp." in download_remote


@pytest.mark.asyncio
async def test_transfer_base64_quotes_paths_and_verifies_size_on_missing_and_cutoff_source(
    tmp_path: Path,
) -> None:
    """_transfer_base64 must reject missing or cut-off sources without overwriting target."""
    manager = TransportManager()
    recorded_shell_cmds: list[str] = []

    mock_proc = AsyncMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(b"", b""))

    async def fake_shell(cmd: str, **_kwargs):
        recorded_shell_cmds.append(cmd)
        return mock_proc

    src_path = tmp_path / "src dir" / "a b.npz"
    src_path.parent.mkdir(parents=True)
    src_payload = b"valid-payload-" * 32
    src_path.write_bytes(src_payload)

    dst_path = tmp_path / "dst dir" / "a b.npz"
    dst_path.parent.mkdir(parents=True)
    original_dst = b"EXISTING_GOOD_TARGET_DATA"
    dst_path.write_bytes(original_dst)

    def _extract_remote_commands(shell_cmd: str) -> tuple[str, str]:
        tokens = shlex.split(shell_cmd)
        pipe_idx = tokens.index("|")
        return tokens[pipe_idx - 1], tokens[-1]

    # 1. Missing source must fail and leave existing target intact with no leftover temp file
    missing_src = tmp_path / "src dir" / "does_not_exist.npz"
    with (
        patch.object(manager, "_get_ssh_target", return_value="ubuntu@10.0.0.1"),
        patch("asyncio.create_subprocess_shell", side_effect=fake_shell),
    ):
        await manager._transfer_base64("node-1", "node-2", str(missing_src), str(dst_path))
    remote_src_missing, remote_dst_missing = _extract_remote_commands(recorded_shell_cmds[-1])
    proc_missing = subprocess.run(
        f"/bin/sh -c {shlex.quote(remote_src_missing)} | /bin/sh -c {shlex.quote(remote_dst_missing)}",
        shell=True,
        capture_output=True,
    )
    assert proc_missing.returncode != 0
    assert dst_path.read_bytes() == original_dst
    assert list(dst_path.parent.iterdir()) == [dst_path]

    # 2. Cut-off source (truncated stream shorter than declared size) must fail and preserve target
    with (
        patch.object(manager, "_get_ssh_target", return_value="ubuntu@10.0.0.1"),
        patch("asyncio.create_subprocess_shell", side_effect=fake_shell),
    ):
        await manager._transfer_base64("node-1", "node-2", str(src_path), str(dst_path))
    remote_src_ok, remote_dst_ok = _extract_remote_commands(recorded_shell_cmds[-1])
    cutoff_src = f"printf '%d\\n' {len(src_payload)}; printf 'cut' | base64"
    proc_cutoff = subprocess.run(
        f"/bin/sh -c {shlex.quote(cutoff_src)} | /bin/sh -c {shlex.quote(remote_dst_ok)}",
        shell=True,
        capture_output=True,
    )
    assert proc_cutoff.returncode != 0
    assert dst_path.read_bytes() == original_dst
    assert list(dst_path.parent.iterdir()) == [dst_path]

    # 3. Full valid source succeeds and atomically replaces target
    proc_ok = subprocess.run(
        f"/bin/sh -c {shlex.quote(remote_src_ok)} | /bin/sh -c {shlex.quote(remote_dst_ok)}",
        shell=True,
        capture_output=True,
    )
    assert proc_ok.returncode == 0
    assert dst_path.read_bytes() == src_payload
    assert list(dst_path.parent.iterdir()) == [dst_path]
