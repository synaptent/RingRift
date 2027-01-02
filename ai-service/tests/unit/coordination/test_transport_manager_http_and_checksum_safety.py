"""Tests for atomic staged HTTP fetch, quoted macOS+Linux remote checksum
verification, and quoted rsync SSH key handling in TransportManager.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.coordination.transport_manager import TransportConfig, TransportManager


@pytest.mark.asyncio
async def test_transfer_http_stages_atomically_so_failed_wget_preserves_live_target(
    tmp_path: Path,
) -> None:
    target_dir = tmp_path / "models dir"
    target_dir.mkdir()
    target_file = target_dir / "canonical_hex8_2p.pth"
    target_file.write_bytes(b"EXISTING_GOOD_MODEL")

    # Fake wget on PATH: writes partial bytes and exits 8 when FAIL_WGET=1, else writes full payload
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_wget = fake_bin / "wget"
    fake_wget.write_text(
        "#!/bin/sh\n"
        'out=""\n'
        'while [ $# -gt 0 ]; do\n'
        '  if [ "$1" = "-O" ]; then out="$2"; shift 2; continue; fi\n'
        '  shift\n'
        "done\n"
        'if [ "$FAIL_WGET" = "1" ]; then\n'
        '  printf "TRUNCATED" > "$out"\n'
        "  exit 8\n"
        "fi\n"
        'printf "FRESH_COMPLETE_MODEL" > "$out"\n'
        "exit 0\n"
    )
    os.chmod(fake_wget, 0o755)

    captured_cmds: list[tuple[str, ...]] = []

    async def capture_exec(*cmd: str, **_kwargs):
        captured_cmds.append(cmd)
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    mgr = TransportManager(TransportConfig())
    with (
        patch.object(mgr, "_get_node_ip", return_value="10.0.0.1"),
        patch.object(mgr, "_get_ssh_target", return_value="ubuntu@10.0.0.2"),
        patch("asyncio.create_subprocess_exec", side_effect=capture_exec),
    ):
        res = await mgr._transfer_http("src", "dst", "models/m.pth", str(target_file))

    assert res.success is True
    remote_cmd = captured_cmds[0][-1]
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}

    # 1. Failed wget must NOT truncate EXISTING_GOOD_MODEL and must leave no temp files
    proc_fail = subprocess.run(
        ["/bin/sh", "-c", remote_cmd],
        env={**env, "FAIL_WGET": "1"},
        capture_output=True,
    )
    assert proc_fail.returncode != 0
    assert target_file.read_bytes() == b"EXISTING_GOOD_MODEL"
    assert list(target_dir.iterdir()) == [target_file]

    # 2. Successful wget replaces target_file atomically and leaves no temp files
    proc_ok = subprocess.run(
        ["/bin/sh", "-c", remote_cmd],
        env={**env, "FAIL_WGET": "0"},
        capture_output=True,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr.decode(errors="replace")
    assert target_file.read_bytes() == b"FRESH_COMPLETE_MODEL"
    assert list(target_dir.iterdir()) == [target_file]


@pytest.mark.asyncio
async def test_verify_checksum_quotes_spaces_and_works_on_macos_or_linux(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "dir with spaces"
    data_dir.mkdir()
    target_file = data_dir / "model file.pth"
    payload = b"verified-model-payload"
    target_file.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    captured_cmds: list[tuple[str, ...]] = []

    async def capture_exec(*cmd: str, **_kwargs):
        captured_cmds.append(cmd)
        # Execute the exact remote shell snippet locally via /bin/sh
        real_run = subprocess.run(["/bin/sh", "-c", cmd[-1]], capture_output=True)
        proc = AsyncMock()
        proc.returncode = real_run.returncode
        proc.communicate = AsyncMock(return_value=(real_run.stdout, real_run.stderr))
        return proc

    mgr = TransportManager(TransportConfig())
    with (
        patch.object(mgr, "_get_ssh_target", return_value="ubuntu@10.0.0.2"),
        patch("asyncio.create_subprocess_exec", side_effect=capture_exec),
    ):
        ok = await mgr._verify_checksum("dst", str(target_file), expected_sha)

    assert ok is True
    assert "shasum -a 256" in captured_cmds[0][-1]


@pytest.mark.asyncio
async def test_transfer_rsync_quotes_ssh_key_with_spaces_and_omits_s_flag(
    tmp_path: Path,
) -> None:
    key_with_space = tmp_path / "my keys" / "id cluster"
    cfg = TransportConfig(ssh_key_path=str(key_with_space))
    mgr = TransportManager(cfg)

    captured_cmds: list[tuple[str, ...]] = []

    async def capture_exec(*cmd: str, **_kwargs):
        captured_cmds.append(cmd)
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"sent 100 bytes", b""))
        return proc

    with (
        patch.object(mgr, "_get_ssh_target", return_value="ubuntu@10.0.0.2"),
        patch("asyncio.create_subprocess_exec", side_effect=capture_exec),
    ):
        res = await mgr._transfer_rsync("local", "dst", "/tmp/a.pth", "/tmp/b.pth")

    assert res.success is True
    argv = captured_cmds[0]
    assert "-s" not in argv
    assert "--protect-args" not in argv
    e_idx = argv.index("-e")
    assert f"'{key_with_space}'" in argv[e_idx + 1]
