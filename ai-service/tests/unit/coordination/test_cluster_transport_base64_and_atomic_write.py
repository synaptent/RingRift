"""Tests for atomic remote staging & byte-count verification in _base64_push,
strict base64 validation in _base64_pull, and permission preservation + fsync
in _write_bytes_atomic of app.coordination.cluster_transport.
"""

from __future__ import annotations

import base64
import os
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.coordination.cluster_transport import (
    ClusterTransport,
    NodeConfig,
    _write_bytes_atomic,
)


@pytest.mark.asyncio
async def test_base64_push_remote_shell_stages_atomically_and_rejects_truncated_stream(
    tmp_path: Path,
) -> None:
    local_file = tmp_path / "local" / "candidate_hex8_2p.pth"
    local_file.parent.mkdir()
    full_payload = b"MODEL_WEIGHTS_" * 16  # 224 bytes
    local_file.write_bytes(full_payload)

    remote_dir = tmp_path / "remote dir"
    remote_dir.mkdir()
    remote_file = remote_dir / "canonical_hex8_2p.pth"
    remote_file.write_bytes(b"EXISTING_LIVE_MODEL")

    captured_cmds: list[tuple[str, ...]] = []

    async def capture_exec(*cmd: str, **_kwargs):
        captured_cmds.append(cmd)
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    transport = ClusterTransport()
    node = NodeConfig(hostname="10.0.0.2")
    with patch("asyncio.create_subprocess_exec", side_effect=capture_exec):
        res = await transport._base64_push(local_file, str(remote_file), node)

    assert res.success is True
    assert len(captured_cmds) == 1
    remote_shell_cmd = captured_cmds[0][-1]

    # 1. Truncated 4-byte-aligned base64 stream must fail and keep EXISTING_LIVE_MODEL intact
    truncated_b64 = base64.b64encode(b"SHORT_TRUNCATED_DATA")
    proc_trunc = subprocess.run(
        ["/bin/sh", "-c", remote_shell_cmd],
        input=truncated_b64,
        capture_output=True,
    )
    assert proc_trunc.returncode != 0
    assert remote_file.read_bytes() == b"EXISTING_LIVE_MODEL"
    assert list(remote_dir.iterdir()) == [remote_file]

    # 2. Full base64 stream succeeds, replaces remote_file atomically, and leaves no temp files
    full_b64 = base64.b64encode(full_payload)
    proc_ok = subprocess.run(
        ["/bin/sh", "-c", remote_shell_cmd],
        input=full_b64,
        capture_output=True,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr.decode(errors="replace")
    assert remote_file.read_bytes() == full_payload
    assert list(remote_dir.iterdir()) == [remote_file]


@pytest.mark.asyncio
async def test_base64_pull_rejects_corrupted_non_base64_noise(tmp_path: Path) -> None:
    local_file = tmp_path / "canonical.pth"
    local_file.write_bytes(b"EXISTING_GOOD_LOCAL")

    transport = ClusterTransport()
    node = NodeConfig(hostname="10.0.0.2")

    # Non-base64 noise mixed into valid base64 is silently stripped without validate=True
    noisy_stdout = b"SGVsbG8=!SSH_BANNER_NOISE!d29ybGQ="
    proc_noisy = AsyncMock()
    proc_noisy.returncode = 0
    proc_noisy.communicate = AsyncMock(return_value=(noisy_stdout, b""))

    with patch("asyncio.create_subprocess_exec", return_value=proc_noisy):
        res = await transport._base64_pull(local_file, "/remote/canonical.pth", node)

    assert res.success is False
    assert local_file.read_bytes() == b"EXISTING_GOOD_LOCAL"

    # Valid wrapped multi-line base64 must still succeed
    wrapped = b"SGVs\nbG8g\nd29y\nbGQ=\n"
    proc_ok = AsyncMock()
    proc_ok.returncode = 0
    proc_ok.communicate = AsyncMock(return_value=(wrapped, b""))
    with patch("asyncio.create_subprocess_exec", return_value=proc_ok):
        res_ok = await transport._base64_pull(local_file, "/remote/canonical.pth", node)

    assert res_ok.success is True
    assert local_file.read_bytes() == b"Hello world"


def test_write_bytes_atomic_preserves_existing_permissions_and_fsyncs(
    tmp_path: Path,
) -> None:
    target = tmp_path / "model.pth"
    target.write_bytes(b"old-bytes")
    os.chmod(target, 0o644)

    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def track_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    with patch("os.fsync", side_effect=track_fsync):
        _write_bytes_atomic(target, b"new-bytes")

    assert target.read_bytes() == b"new-bytes"
    assert (target.stat().st_mode & 0o777) == 0o644
    assert len(fsync_calls) >= 1
    assert list(tmp_path.iterdir()) == [target]
