"""Tests for atomic staging, S3 directory-marker skipping, permission preservation,
cancellation temp cleanup, and empty-NPZ rejection in S3ImportDaemon and ImportDaemonMixin.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.coordination.mixins.import_mixin import ImportDaemonMixin
from app.coordination.s3_import_daemon import S3FileInfo, S3ImportConfig, S3ImportDaemon


class _TestMixinDaemon(ImportDaemonMixin):
    IMPORT_LOG_PREFIX = "[TestMixin]"
    IMPORT_VERIFY_CHECKSUMS = True


def _write_valid_npz(path: Path) -> None:
    import numpy as np

    np.savez(path, features=np.zeros((2, 2), dtype=np.float32))


@pytest.mark.asyncio
async def test_s3_import_download_stages_new_file_so_partial_failure_leaves_no_corrupt_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    monkeypatch.setenv("RINGRIFT_BASE_PATH", str(tmp_path))
    daemon = S3ImportDaemon(S3ImportConfig(enabled=True))
    daemon._base_path = tmp_path

    target = tmp_path / "data" / "training" / "hex8_2p.npz"
    target.parent.mkdir(parents=True)

    seen_dests: list[Path] = []

    def partial_fail_run(cmd: list[str], **_kwargs):
        dst = Path(cmd[4])
        seen_dests.append(dst)
        dst.write_bytes(b"PARTIAL_CORRUPT_PAYLOAD")
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="network drop")

    with patch("app.coordination.s3_import_daemon.subprocess.run", side_effect=partial_fail_run):
        ok = await daemon._download_file("consolidated/training/hex8_2p.npz", target)

    assert ok is False
    assert seen_dests[0] != target
    assert not target.exists()
    assert list(target.parent.iterdir()) == []


@pytest.mark.asyncio
async def test_s3_import_download_preserves_permissions_on_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    monkeypatch.setenv("RINGRIFT_BASE_PATH", str(tmp_path))
    daemon = S3ImportDaemon(S3ImportConfig(enabled=True))
    daemon._base_path = tmp_path

    target = tmp_path / "data" / "training" / "hex8_2p.npz"
    target.parent.mkdir(parents=True)
    _write_valid_npz(target)
    os.chmod(target, 0o644)

    def ok_run(cmd: list[str], **_kwargs):
        dst = Path(cmd[4])
        _write_valid_npz(dst)
        os.chmod(dst, 0o600)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("app.coordination.s3_import_daemon.subprocess.run", side_effect=ok_run):
        ok = await daemon._download_file("consolidated/training/hex8_2p.npz", target)

    assert ok is True
    assert (target.stat().st_mode & 0o777) == 0o644
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.asyncio
async def test_s3_import_skips_s3_directory_marker_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s")
    monkeypatch.setenv("RINGRIFT_BASE_PATH", str(tmp_path))

    daemon = S3ImportDaemon(S3ImportConfig(enabled=True))
    daemon._base_path = tmp_path
    daemon._s3_inventory = {
        "consolidated/games/": S3FileInfo("consolidated/games/", 0, "2027-01-01", "e0"),
        "consolidated/games/canonical_hex8_2p.db": S3FileInfo(
            "consolidated/games/canonical_hex8_2p.db", 128, "2027-01-01", "e1"
        ),
    }

    called: list[tuple[str, Path]] = []

    async def fake_download(s3_key: str, local_path: Path) -> bool:
        called.append((s3_key, local_path))
        return True

    with patch.object(daemon, "_download_file", side_effect=fake_download):
        res = await daemon.import_from_s3(data_type="games", force=True)

    assert res["files_imported"] == 1
    assert called == [
        (
            "consolidated/games/canonical_hex8_2p.db",
            tmp_path / "data" / "games" / "canonical_hex8_2p.db",
        )
    ]


@pytest.mark.asyncio
async def test_import_mixin_download_with_progress_preserves_mode_and_cleans_on_cancel(
    tmp_path: Path,
) -> None:
    mixin = _TestMixinDaemon()
    src = tmp_path / "source.bin"
    src.write_bytes(b"fresh-payload-bytes")
    os.chmod(src, 0o600)

    dest = tmp_path / "out" / "target.bin"
    dest.parent.mkdir()
    dest.write_bytes(b"old-payload-bytes")
    os.chmod(dest, 0o644)

    ok = await mixin._download_with_progress(f"file://{src}", dest)
    assert ok is True
    assert dest.read_bytes() == b"fresh-payload-bytes"
    assert (dest.stat().st_mode & 0o777) == 0o644
    assert list(dest.parent.iterdir()) == [dest]

    # Cancellation during download must leave zero temp artifacts behind
    with (
        patch.object(mixin, "_copy_local", new=AsyncMock(side_effect=asyncio.CancelledError())),
        pytest.raises(asyncio.CancelledError),
    ):
        await mixin._download_with_progress(f"file://{src}", dest)

    assert list(dest.parent.iterdir()) == [dest]


@pytest.mark.asyncio
async def test_import_mixin_validate_npz_rejects_empty_zip_archive(tmp_path: Path) -> None:
    mixin = _TestMixinDaemon()
    empty_npz = tmp_path / "empty.npz"
    with zipfile.ZipFile(empty_npz, "w"):
        pass

    res = await mixin._validate_import(empty_npz, expected_type="npz")
    assert res.valid is False
