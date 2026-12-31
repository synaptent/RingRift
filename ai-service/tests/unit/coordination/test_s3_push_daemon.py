"""Unit tests for S3PushDaemon training-data overwrite guard."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.s3_push_daemon import S3PushConfig, S3PushDaemon


def _make_daemon() -> S3PushDaemon:
    return S3PushDaemon(
        S3PushConfig(
            bucket="test-bucket",
            region="us-east-1",
            enabled=True,
        )
    )


@pytest.mark.asyncio
async def test_push_aborts_when_s3_size_check_fails(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed aws s3 ls check must not silently overwrite consolidated training data."""
    local_npz = tmp_path / "hex8_2p.npz"
    local_npz.write_bytes(b"small-export")

    daemon = _make_daemon()
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs):
        commands.append(cmd)
        if cmd[:3] == ["aws", "s3", "ls"]:
            return subprocess.CompletedProcess(
                cmd, returncode=255, stdout="", stderr="Unable to locate credentials"
            )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with (
        caplog.at_level(logging.WARNING),
        patch("app.coordination.s3_push_daemon.subprocess.run", side_effect=fake_run),
    ):
        pushed = await daemon._push_if_modified(local_npz, "consolidated/training/hex8_2p.npz")

    assert pushed is False
    assert [c[:3] for c in commands] == [["aws", "s3", "ls"]]
    assert daemon._push_stats.push_errors == 1
    assert str(local_npz) not in daemon._last_push_times
    assert any("S3 size" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_push_aborts_when_size_helper_raises(tmp_path: Path) -> None:
    """An exception from _get_s3_file_size must fail closed instead of uploading."""
    local_npz = tmp_path / "hex8_2p.npz"
    local_npz.write_bytes(b"small-export")

    daemon = _make_daemon()
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with (
        patch.object(daemon, "_get_s3_file_size", side_effect=RuntimeError("boom")),
        patch("app.coordination.s3_push_daemon.subprocess.run", side_effect=fake_run),
    ):
        pushed = await daemon._push_if_modified(local_npz, "consolidated/training/hex8_2p.npz")

    assert pushed is False
    assert commands == []
    assert daemon._push_stats.push_errors == 1


@pytest.mark.asyncio
async def test_size_check_matches_exact_filename_not_prefix_sibling() -> None:
    """aws s3 ls prefix matches must compare exact filename, not the first listed sibling."""
    daemon = _make_daemon()
    ls_output = (
        "2026-03-06 03:54:48          100 hex8_2p.npz.bak\n"
        "2026-03-06 03:54:48    221871742 hex8_2p.npz\n"
    )

    def fake_run(cmd: list[str], **kwargs):
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=ls_output, stderr="")

    with patch("app.coordination.s3_push_daemon.subprocess.run", side_effect=fake_run):
        size = await daemon._get_s3_file_size("s3://test-bucket/consolidated/training/hex8_2p.npz")

    assert size == 221871742


@pytest.mark.asyncio
async def test_push_proceeds_when_remote_object_is_confirmed_absent(tmp_path: Path) -> None:
    """Negative control: a genuinely absent S3 object (exit 1, empty stderr) still uploads."""
    local_npz = tmp_path / "square8_2p.npz"
    local_npz.write_bytes(b"brand-new-training-export")

    daemon = _make_daemon()
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs):
        commands.append(cmd)
        if cmd[:3] == ["aws", "s3", "ls"]:
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("app.coordination.s3_push_daemon.subprocess.run", side_effect=fake_run):
        pushed = await daemon._push_if_modified(local_npz, "consolidated/training/square8_2p.npz")

    assert pushed is True
    assert [c[:3] for c in commands] == [["aws", "s3", "ls"], ["aws", "s3", "cp"]]
    assert daemon._push_stats.total_files_pushed == 1
