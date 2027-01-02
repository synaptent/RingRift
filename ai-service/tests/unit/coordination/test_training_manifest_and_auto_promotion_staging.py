"""Tests for atomic staged NPZ downloads with ZIP integrity validation and path
containment in TrainingDataManifest, plus S3 candidate size/permission integrity
and 0-byte-beside-WAL protection in AutoPromotionDaemon.
"""

from __future__ import annotations

import os
import subprocess
import zipfile
import zlib
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.coordination.auto_promotion_daemon import AutoPromotionConfig, AutoPromotionDaemon
from app.coordination.training_data_manifest import (
    DataSource,
    TrainingDataEntry,
    TrainingDataManifest,
)


def _write_valid_npz_zip(path: Path, payload: bytes = b"valid-array-bytes") -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("features.npy", payload)


@pytest.mark.asyncio
async def test_training_manifest_ensure_available_stages_s3_and_owc_and_rejects_corrupt_npz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    target_dir = tmp_path / "training"
    target_dir.mkdir()
    live_npz = target_dir / "hex8_2p.npz"
    _write_valid_npz_zip(live_npz, b"EXISTING_GOOD_NPZ")
    original_bytes = live_npz.read_bytes()
    os.chmod(live_npz, 0o644)

    manifest = TrainingDataManifest()

    # 1. S3 download returning corrupt non-zip payload must NOT clobber live_npz
    s3_entry = TrainingDataEntry(
        source=DataSource.S3,
        path="s3://bucket/consolidated/training/hex8_2p.npz",
        config_key="hex8_2p",
        size_bytes=256,
    )

    def corrupt_s3_run(cmd: list[str], **_kwargs):
        Path(cmd[4]).write_bytes(b"TRUNCATED_NOT_A_ZIP")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("app.coordination.training_data_manifest.subprocess.run", side_effect=corrupt_s3_run):
        res = await manifest.ensure_available(s3_entry, target_dir=target_dir)

    assert res is None
    assert live_npz.read_bytes() == original_bytes
    assert list(target_dir.iterdir()) == [live_npz]

    # 2. OWC rsync returning corrupt payload must NOT clobber live_npz
    owc_entry = TrainingDataEntry(
        source=DataSource.OWC,
        path="/Volumes/RingRift-Data/training/hex8_2p.npz",
        config_key="hex8_2p",
        size_bytes=256,
    )

    def corrupt_owc_run(cmd: list[str], **_kwargs):
        Path(cmd[-1]).write_bytes(b"CORRUPT_RSYNC_OUTPUT")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("app.coordination.training_data_manifest.subprocess.run", side_effect=corrupt_owc_run):
        res_owc = await manifest.ensure_available(owc_entry, target_dir=target_dir)

    assert res_owc is None
    assert live_npz.read_bytes() == original_bytes
    assert list(target_dir.iterdir()) == [live_npz]

    # 3. Valid ZIP download atomically replaces live_npz and preserves mode 0644
    def valid_s3_run(cmd: list[str], **_kwargs):
        dst = Path(cmd[4])
        _write_valid_npz_zip(dst, b"FRESH_VERIFIED_NPZ")
        os.chmod(dst, 0o600)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("app.coordination.training_data_manifest.subprocess.run", side_effect=valid_s3_run):
        res_ok = await manifest.ensure_available(s3_entry, target_dir=target_dir)

    assert res_ok == live_npz
    assert (live_npz.stat().st_mode & 0o777) == 0o644
    with zipfile.ZipFile(live_npz, "r") as zf:
        assert zf.read("features.npy") == b"FRESH_VERIFIED_NPZ"
    assert list(target_dir.iterdir()) == [live_npz]


@pytest.mark.asyncio
async def test_training_manifest_ensure_available_rejects_escaping_config_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    target_dir = tmp_path / "training"
    target_dir.mkdir()
    manifest = TrainingDataManifest()

    bad_entry = TrainingDataEntry(
        source=DataSource.S3,
        path="s3://bucket/consolidated/training/evil.npz",
        config_key="../escaped",
        size_bytes=256,
    )
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("app.coordination.training_data_manifest.subprocess.run", side_effect=fake_run):
        res = await manifest.ensure_available(bad_entry, target_dir=target_dir)

    assert res is None
    assert calls == []
    assert not (tmp_path / "escaped.npz").exists()


@pytest.mark.asyncio
async def test_training_manifest_ensure_available_handles_zlib_error_from_damaged_deflate_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    target_dir = tmp_path / "training"
    target_dir.mkdir()
    live_npz = target_dir / "hex8_2p.npz"
    _write_valid_npz_zip(live_npz, b"EXISTING_GOOD_NPZ")
    original_bytes = live_npz.read_bytes()

    # Build a deflated ZIP whose compressed payload triggers zlib.error inside testzip().
    damaged_zip = tmp_path / "damaged_deflate.npz"
    with zipfile.ZipFile(damaged_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("features.npy", (b"ringrift-training-sample-" * 200))
    raw = bytearray(damaged_zip.read_bytes())
    with zipfile.ZipFile(damaged_zip, "r") as zf:
        info = zf.getinfo("features.npy")
        # Local file header is 30 bytes + filename length + extra length
        data_offset = info.header_offset + 30 + len(info.filename.encode("utf-8")) + len(info.extra)
    raw[data_offset : data_offset + 12] = b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff"
    damaged_zip.write_bytes(bytes(raw))

    # Confirm the fixture actually triggers zlib.error in zipfile.ZipFile.testzip()
    with zipfile.ZipFile(damaged_zip, "r") as zf, pytest.raises(zlib.error):
        zf.testzip()

    manifest = TrainingDataManifest()
    s3_entry = TrainingDataEntry(
        source=DataSource.S3,
        path="s3://bucket/consolidated/training/hex8_2p.npz",
        config_key="hex8_2p",
        size_bytes=len(raw),
    )

    def damaged_s3_run(cmd: list[str], **_kwargs):
        Path(cmd[4]).write_bytes(damaged_zip.read_bytes())
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("app.coordination.training_data_manifest.subprocess.run", side_effect=damaged_s3_run):
        res = await manifest.ensure_available(s3_entry, target_dir=target_dir)

    assert res is None
    assert live_npz.read_bytes() == original_bytes
    assert list(target_dir.iterdir()) == [live_npz]


@pytest.mark.asyncio
async def test_auto_promotion_fetch_s3_candidates_preserves_permissions_and_rejects_truncated_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    existing = models_dir / "candidate_hex8_2p.pth"
    existing.write_bytes(b"OLD_GOOD_MODEL" * 100)
    old_bytes = existing.read_bytes()
    os.chmod(existing, 0o644)

    daemon = AutoPromotionDaemon(AutoPromotionConfig())
    expected_size = 2048
    ls_stdout = f"2027-01-01 12:00:00       {expected_size} candidate_hex8_2p.pth\n"

    # 1. Truncated download (500 bytes != expected 2048) must NOT overwrite existing model
    def truncated_run(cmd: list[str], **_kwargs):
        if cmd[:3] == ["aws", "s3", "ls"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout=ls_stdout, stderr="")
        if cmd[:3] == ["aws", "s3", "cp"]:
            Path(cmd[4]).write_bytes(b"x" * 500)
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    with (
        patch("app.coordination.auto_promotion_daemon.subprocess.run", side_effect=truncated_run),
        patch.object(daemon, "_queue_candidate_evaluation", new=AsyncMock()) as mock_q,
        patch.object(daemon, "_archive_candidate_elo", new=AsyncMock()),
    ):
        fetched = await daemon._fetch_candidates_from_s3(models_dir)

    assert fetched == 0
    assert existing.read_bytes() == old_bytes
    mock_q.assert_not_awaited()
    assert list(models_dir.iterdir()) == [existing]

    # 2. Full-size download replaces existing model and preserves 0644 permissions
    new_payload = b"N" * expected_size

    def valid_run(cmd: list[str], **_kwargs):
        if cmd[:3] == ["aws", "s3", "ls"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout=ls_stdout, stderr="")
        if cmd[:3] == ["aws", "s3", "cp"]:
            Path(cmd[4]).write_bytes(new_payload)
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    with (
        patch("app.coordination.auto_promotion_daemon.subprocess.run", side_effect=valid_run),
        patch.object(daemon, "_queue_candidate_evaluation", new=AsyncMock()) as mock_q,
        patch.object(daemon, "_archive_candidate_elo", new=AsyncMock()),
    ):
        fetched2 = await daemon._fetch_candidates_from_s3(models_dir)

    assert fetched2 == 1
    assert existing.read_bytes() == new_payload
    assert (existing.stat().st_mode & 0o777) == 0o644
    mock_q.assert_awaited_once_with(existing)
    assert list(models_dir.iterdir()) == [existing]


@pytest.mark.asyncio
async def test_auto_promotion_archive_candidate_elo_refuses_zero_byte_db_beside_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    elo_db = data_dir / "unified_elo.db"
    elo_wal = data_dir / "unified_elo.db-wal"
    wal_bytes = b"precious-uncheckpointed-elo-wal" * 32
    elo_db.write_bytes(b"")
    elo_wal.write_bytes(wal_bytes)

    daemon = AutoPromotionDaemon(AutoPromotionConfig())
    await daemon._archive_candidate_elo("candidate_hex8_2p")

    # SQLite must NOT have been opened read-write on 0-byte DB beside -wal
    assert elo_wal.exists()
    assert elo_wal.read_bytes() == wal_bytes
