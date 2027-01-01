"""Tests for atomic staged NPZ downloads with ZIP integrity validation,
subprocess reaping on timeout/cancellation, and path containment in
app.coordination.training_data_sync_daemon.
"""

from __future__ import annotations

import asyncio
import os
import zipfile
import zlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.training_data_manifest import DataSource, TrainingDataEntry
from app.coordination.training_data_sync_daemon import (
    sync_from_owc,
    sync_from_s3,
    sync_training_data_for_config,
)


@pytest.fixture(autouse=True)
def _allow_owc_pull_policy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    policy = tmp_path / "sync_policy.yaml"
    policy.write_text(
        "\n".join(
            [
                "internal_write_min_free_gb: 0",
                "pull:",
                "  default_allowed: false",
                "  require_consumer_signal: false",
                "  gauntlet_allowed: false",
                "  allowlist:",
                "    - training",
                "    - '*.npz'",
            ]
        )
    )
    monkeypatch.setenv("RINGRIFT_SYNC_POLICY_PATH", str(policy))


def _write_valid_npz(path: Path, payload: bytes = b"valid-array-data") -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("features.npy", payload)


def _build_damaged_deflate_npz(path: Path) -> bytes:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("features.npy", b"ringrift-training-sample-" * 200)
    raw = bytearray(path.read_bytes())
    with zipfile.ZipFile(path, "r") as zf:
        info = zf.getinfo("features.npy")
        offset = info.header_offset + 30 + len(info.filename.encode("utf-8")) + len(info.extra)
    raw[offset : offset + 12] = b"\xff" * 12
    path.write_bytes(bytes(raw))
    with zipfile.ZipFile(path, "r") as zf, pytest.raises(zlib.error):
        zf.testzip()
    return bytes(raw)


@pytest.mark.asyncio
async def test_sync_from_owc_stages_validates_npz_and_drops_inplace(tmp_path: Path) -> None:
    local_path = tmp_path / "training" / "hex8_2p.npz"
    local_path.parent.mkdir(parents=True)
    _write_valid_npz(local_path, b"LIVE_GOOD_NPZ")
    original = local_path.read_bytes()
    os.chmod(local_path, 0o644)

    damaged_bytes = _build_damaged_deflate_npz(tmp_path / "damaged.npz")
    entry = TrainingDataEntry(
        config_key="hex8_2p",
        path="/Volumes/RingRift-Data/training/hex8_2p.npz",
        source=DataSource.OWC,
        size_bytes=2048,
    )

    seen_cmds: list[tuple[str, ...]] = []

    async def corrupt_exec(*cmd: str, **_kwargs):
        seen_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(damaged_bytes)
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    with patch("asyncio.create_subprocess_exec", side_effect=corrupt_exec):
        res = await sync_from_owc(entry, local_path, timeout=10)

    assert res.success is False
    assert "--inplace" not in seen_cmds[0]
    assert "--partial" not in seen_cmds[0]
    assert Path(seen_cmds[0][-1]) != local_path
    assert local_path.read_bytes() == original
    assert list(local_path.parent.iterdir()) == [local_path]

    async def valid_exec(*cmd: str, **_kwargs):
        dst = Path(cmd[-1])
        _write_valid_npz(dst, b"FRESH_OWC_NPZ")
        os.chmod(dst, 0o600)
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    with patch("asyncio.create_subprocess_exec", side_effect=valid_exec):
        res_ok = await sync_from_owc(entry, local_path, timeout=10)

    assert res_ok.success is True
    assert (local_path.stat().st_mode & 0o777) == 0o644
    with zipfile.ZipFile(local_path, "r") as zf:
        assert zf.read("features.npy") == b"FRESH_OWC_NPZ"
    assert list(local_path.parent.iterdir()) == [local_path]


@pytest.mark.asyncio
async def test_sync_from_s3_stages_validates_npz_and_preserves_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    local_path = tmp_path / "training" / "square8_2p.npz"
    local_path.parent.mkdir(parents=True)
    _write_valid_npz(local_path, b"LIVE_GOOD_S3_NPZ")
    original = local_path.read_bytes()
    os.chmod(local_path, 0o644)

    damaged_bytes = _build_damaged_deflate_npz(tmp_path / "damaged_s3.npz")
    entry = TrainingDataEntry(
        config_key="square8_2p",
        path="s3://bucket/consolidated/training/square8_2p.npz",
        source=DataSource.S3,
        size_bytes=2048,
    )

    seen_dests: list[Path] = []

    async def corrupt_exec(*cmd: str, **_kwargs):
        dst = Path(cmd[4])
        seen_dests.append(dst)
        dst.write_bytes(damaged_bytes)
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    with patch("asyncio.create_subprocess_exec", side_effect=corrupt_exec):
        res = await sync_from_s3(entry, local_path, timeout=10)

    assert res.success is False
    assert seen_dests[0] != local_path
    assert local_path.read_bytes() == original
    assert list(local_path.parent.iterdir()) == [local_path]

    async def valid_exec(*cmd: str, **_kwargs):
        dst = Path(cmd[4])
        _write_valid_npz(dst, b"FRESH_S3_NPZ")
        os.chmod(dst, 0o600)
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    with patch("asyncio.create_subprocess_exec", side_effect=valid_exec):
        res_ok = await sync_from_s3(entry, local_path, timeout=10)

    assert res_ok.success is True
    assert (local_path.stat().st_mode & 0o777) == 0o644
    with zipfile.ZipFile(local_path, "r") as zf:
        assert zf.read("features.npy") == b"FRESH_S3_NPZ"
    assert list(local_path.parent.iterdir()) == [local_path]


@pytest.mark.asyncio
async def test_sync_from_owc_and_s3_reap_subprocesses_on_timeout_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    owc_entry = TrainingDataEntry(
        config_key="hex8_2p",
        path="/Volumes/RingRift-Data/training/hex8_2p.npz",
        source=DataSource.OWC,
        size_bytes=1024,
    )
    s3_entry = TrainingDataEntry(
        config_key="hex8_2p",
        path="s3://bucket/consolidated/training/hex8_2p.npz",
        source=DataSource.S3,
        size_bytes=1024,
    )

    for fn, entry in ((sync_from_owc, owc_entry), (sync_from_s3, s3_entry)):
        # Timeout must kill AND await wait()
        timeout_proc = AsyncMock()
        timeout_proc.kill = MagicMock()
        timeout_proc.wait = AsyncMock(return_value=-9)
        timeout_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())
        with patch("asyncio.create_subprocess_exec", return_value=timeout_proc):
            res = await fn(entry, tmp_path / "out.npz", timeout=1)
        assert res.success is False
        timeout_proc.kill.assert_called_once()
        timeout_proc.wait.assert_awaited_once()

        # Cancellation must kill, await wait(), and re-raise CancelledError
        cancel_proc = AsyncMock()
        cancel_proc.kill = MagicMock()
        cancel_proc.wait = AsyncMock(return_value=-9)
        cancel_proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())
        with (
            patch("asyncio.create_subprocess_exec", return_value=cancel_proc),
            pytest.raises(asyncio.CancelledError),
        ):
            await fn(entry, tmp_path / "out.npz", timeout=1)
        cancel_proc.kill.assert_called_once()
        cancel_proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_sync_training_data_for_config_rejects_escaping_config_key(
    tmp_path: Path,
) -> None:
    local_dir = tmp_path / "training"
    local_dir.mkdir()
    with patch(
        "app.coordination.training_data_sync_daemon.get_training_data_manifest",
        new=AsyncMock(),
    ) as mock_manifest:
        res = await sync_training_data_for_config("../escaped", local_dir=local_dir)

    assert res.success is False
    mock_manifest.assert_not_awaited()
    assert not (tmp_path / "escaped.npz").exists()
