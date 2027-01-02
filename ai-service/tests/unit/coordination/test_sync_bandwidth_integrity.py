"""Regression tests for atomic fallbacks, WAL patterns, temp cleanup, and reaping in sync_bandwidth."""

from __future__ import annotations

import asyncio
import base64
import os
import stat
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.sync_bandwidth import (
    BandwidthCoordinatedRsync,
    BandwidthManager,
    BatchRsync,
    TransferPriority,
)
from tests.fixtures.only_inside import only_inside


@pytest.fixture
def sandbox_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


class TestBase64AndHttpFallbackIntegrity:
    """Tests for atomic staging, strict base64 validation, and mid-stream error safety."""

    @pytest.mark.asyncio
    async def test_base64_push_stages_verifies_size_and_preserves_target_on_truncation(
        self, tmp_path: Path
    ) -> None:
        """_base64_push must stage to a remote temp, verify decoded byte count, and never truncate target."""
        source = tmp_path / "source.bin"
        payload = b"new-verified-payload-12345"
        source.write_bytes(payload)

        remote_dir = tmp_path / "remote dir"
        remote_dir.mkdir(parents=True)
        remote_target = remote_dir / "model.pth"
        remote_target.write_bytes(b"original-remote-file")

        rsync = BandwidthCoordinatedRsync(BandwidthManager())
        captured_cmds: list[str] = []
        real_subprocess_run = subprocess.run

        # 1. Truncated stream delivered to remote shell must NOT overwrite remote_target
        def fake_truncated_ssh(cmd, input=None, **_kwargs):
            remote_cmd = cmd[-1]
            captured_cmds.append(remote_cmd)
            truncated_b64 = base64.b64encode(payload[:5]).decode("ascii")
            return real_subprocess_run(
                ["/bin/sh", "-c", remote_cmd],
                input=truncated_b64,
                capture_output=True,
                text=True,
            )

        with patch("subprocess.run", side_effect=fake_truncated_ssh):
            res_trunc = await rsync._base64_push(
                str(source), f"user@192.0.2.10:{remote_target}", "node-1", 0.0
            )

        assert res_trunc.success is False
        assert remote_target.read_bytes() == b"original-remote-file"
        assert [p.name for p in remote_dir.iterdir() if ".tmp" in p.name] == []

        # 2. Complete stream updates remote_target atomically with zero temp leftovers
        def fake_ok_ssh(cmd, input=None, **_kwargs):
            remote_cmd = cmd[-1]
            return real_subprocess_run(
                ["/bin/sh", "-c", remote_cmd],
                input=input,
                capture_output=True,
                text=True,
            )

        with patch("subprocess.run", side_effect=fake_ok_ssh):
            res_ok = await rsync._base64_push(
                str(source), f"user@192.0.2.10:{remote_target}", "node-1", 0.0
            )

        assert res_ok.success is True
        assert remote_target.read_bytes() == payload
        assert [p.name for p in remote_dir.iterdir() if ".tmp" in p.name] == []

    @pytest.mark.asyncio
    async def test_base64_pull_rejects_non_base64_noise_and_writes_atomically(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox_filesystem: None
    ) -> None:
        """_base64_pull must reject non-base64 banner/noise bytes, fsync, and preserve file mode."""
        dest = tmp_path / "pulled.bin"
        dest.write_bytes(b"existing-good-file")
        os.chmod(dest, 0o640)

        rsync = BandwidthCoordinatedRsync(BandwidthManager())

        # Non-base64 banner with multiple-of-4 valid base64 letters must fail under validate=True
        with patch(
            "subprocess.run",
            return_value=SimpleNamespace(returncode=0, stdout=b"WARN: data!!\n", stderr=b""),
        ):
            res_bad = await rsync._base64_pull(
                "user@192.0.2.10:/remote/pulled.bin", str(dest), "node-1", 0.0
            )

        assert res_bad.success is False
        assert "decode" in (res_bad.error or "").lower()
        assert dest.read_bytes() == b"existing-good-file"

        # Valid wrapped base64 writes atomically, calls os.fsync(), and preserves 0o640 mode
        fsync_calls: list[int] = []
        real_fsync = os.fsync

        def tracking_fsync(fd: int) -> None:
            fsync_calls.append(fd)
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", tracking_fsync)
        with patch(
            "subprocess.run",
            return_value=SimpleNamespace(returncode=0, stdout=b"SGVs\r\nbG8=\n", stderr=b""),
        ):
            res_ok = await rsync._base64_pull(
                "user@192.0.2.10:/remote/pulled.bin", str(dest), "node-1", 0.0
            )

        assert res_ok.success is True
        assert dest.read_bytes() == b"Hello"
        assert fsync_calls, "Expected os.fsync() during _base64_pull"
        assert stat.S_IMODE(dest.stat().st_mode) == 0o640

    @pytest.mark.asyncio
    async def test_http_pull_preserves_existing_file_on_mid_stream_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox_filesystem: None
    ) -> None:
        """_http_pull must stage downloads atomically so mid-stream errors never truncate dest_path."""
        dest = tmp_path / "models" / "canonical_hex8_2p.pth"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"existing-live-model")
        os.chmod(dest, 0o640)

        class _FailingResponse:
            def __init__(self) -> None:
                self._step = 0

            def __enter__(self) -> _FailingResponse:
                return self

            def __exit__(self, *args) -> None:
                return None

            def read(self, _size: int) -> bytes:
                self._step += 1
                if self._step == 1:
                    return b"partial-corrupt"
                raise OSError("connection dropped mid-stream")

        rsync = BandwidthCoordinatedRsync(BandwidthManager())
        with patch.object(urllib.request, "urlopen", return_value=_FailingResponse()):
            res_fail = await rsync._http_pull(
                "user@192.0.2.10:/remote/models/canonical_hex8_2p.pth",
                str(dest),
                "node-1",
                8770,
                0.0,
            )

        assert res_fail.success is False
        assert dest.read_bytes() == b"existing-live-model"
        assert [p.name for p in dest.parent.iterdir() if ".tmp" in p.name] == []

        # Positive control: clean HTTP response atomically replaces and preserves 0o640 mode
        class _OkResponse:
            def __init__(self) -> None:
                self._chunks = [b"new-model-part1-", b"part2", b""]

            def __enter__(self) -> _OkResponse:
                return self

            def __exit__(self, *args) -> None:
                return None

            def read(self, _size: int) -> bytes:
                return self._chunks.pop(0)

        with patch.object(urllib.request, "urlopen", return_value=_OkResponse()):
            res_ok = await rsync._http_pull(
                "user@192.0.2.10:/remote/models/canonical_hex8_2p.pth",
                str(dest),
                "node-1",
                8770,
                0.0,
            )

        assert res_ok.success is True
        assert dest.read_bytes() == b"new-model-part1-part2"
        assert stat.S_IMODE(dest.stat().st_mode) == 0o640

    @pytest.mark.asyncio
    async def test_http_pull_rejects_early_eof_when_content_length_mismatches(
        self, tmp_path: Path, sandbox_filesystem: None
    ) -> None:
        """_http_pull must reject early-EOF truncated downloads when Content-Length is given."""
        dest = tmp_path / "models" / "canonical_hex8_2p.pth"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"existing-live-model")

        class _HeaderResponse:
            def __init__(self, chunks: list[bytes], headers: dict[str, str]) -> None:
                self._chunks = list(chunks)
                self.headers = headers

            def __enter__(self) -> _HeaderResponse:
                return self

            def __exit__(self, *args) -> None:
                return None

            def read(self, _size: int) -> bytes:
                return self._chunks.pop(0) if self._chunks else b""

        rsync = BandwidthCoordinatedRsync(BandwidthManager())

        # 1. Early EOF: server advertises 100 bytes, sends only 10 bytes then EOF (b"")
        trunc_resp = _HeaderResponse([b"0123456789", b""], {"Content-Length": "100"})
        with patch.object(urllib.request, "urlopen", return_value=trunc_resp):
            res_trunc = await rsync._http_pull(
                "user@192.0.2.10:/remote/models/canonical_hex8_2p.pth",
                str(dest),
                "node-1",
                8770,
                0.0,
            )

        assert res_trunc.success is False
        assert "content-length" in (res_trunc.error or "").lower()
        assert dest.read_bytes() == b"existing-live-model"
        assert [p.name for p in dest.parent.iterdir() if ".tmp" in p.name] == []

        # 2. Malformed Content-Length header fails closed without touching live file
        bad_hdr_resp = _HeaderResponse([b"payload", b""], {"Content-Length": "not-a-number"})
        with patch.object(urllib.request, "urlopen", return_value=bad_hdr_resp):
            res_bad_hdr = await rsync._http_pull(
                "user@192.0.2.10:/remote/models/canonical_hex8_2p.pth",
                str(dest),
                "node-1",
                8770,
                0.0,
            )
        assert res_bad_hdr.success is False
        assert dest.read_bytes() == b"existing-live-model"

        # 3. Matching Content-Length succeeds and replaces atomically
        payload = b"complete-verified-model"
        ok_resp = _HeaderResponse(
            [payload[:8], payload[8:], b""],
            {"Content-Length": str(len(payload))},
        )
        with patch.object(urllib.request, "urlopen", return_value=ok_resp):
            res_ok = await rsync._http_pull(
                "user@192.0.2.10:/remote/models/canonical_hex8_2p.pth",
                str(dest),
                "node-1",
                8770,
                0.0,
            )
        assert res_ok.success is True
        assert res_ok.bytes_transferred == len(payload)
        assert dest.read_bytes() == payload

        # 4. Omitted Content-Length (e.g. chunked encoding) still succeeds
        chunked_payload = b"chunked-body-without-length"
        no_hdr_resp = _HeaderResponse([chunked_payload, b""], {})
        with patch.object(urllib.request, "urlopen", return_value=no_hdr_resp):
            res_chunked = await rsync._http_pull(
                "user@192.0.2.10:/remote/models/canonical_hex8_2p.pth",
                str(dest),
                "node-1",
                8770,
                0.0,
            )
        assert res_chunked.success is True
        assert dest.read_bytes() == chunked_payload


class TestBatchRsyncAndReapingIntegrity:
    """Tests for temp-file cleanup, WAL include pattern accuracy, and cancellation reaping."""

    @pytest.mark.asyncio
    async def test_batch_rsync_does_not_leak_files_from_temp_file(
        self, tmp_path: Path, sandbox_filesystem: None
    ) -> None:
        """BatchRsync.sync_batch must not leak an orphan NamedTemporaryFile on every call."""
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        (src_dir / "a.npz").write_bytes(b"npz")

        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"sent 100 bytes\n", b""))

        batch = BatchRsync(BandwidthManager())
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)):
            res = await batch.sync_files(
                source_dir=str(src_dir),
                dest="user@192.0.2.10:/remote/",
                host="node-1",
                files=["a.npz"],
                priority=TransferPriority.NORMAL,
            )

        assert res.success is True
        leaked_txts = list(tmp_path.rglob("*.txt"))
        assert leaked_txts == [], f"Leaked files-from temp files: {leaked_txts}"

    @pytest.mark.asyncio
    async def test_batch_rsync_sync_directory_expands_db_wal_patterns_with_dot(
        self, tmp_path: Path, sandbox_filesystem: None
    ) -> None:
        """Expanding canonical.db and *.db must preserve the dot before db-wal / db-shm."""
        src_dir = tmp_path / "src"
        src_dir.mkdir()

        captured_cmds: list[tuple[str, ...]] = []
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"sent 10 bytes\n", b""))

        async def fake_exec(*cmd, **_kwargs):
            captured_cmds.append(cmd)
            return proc

        batch = BatchRsync(BandwidthManager())
        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
            res = await batch.sync_directory(
                source_dir=str(src_dir),
                dest="user@192.0.2.10:/remote/",
                host="node-1",
                include_patterns=["canonical.db", "*.db"],
            )

        assert res.success is True
        assert len(captured_cmds) == 1
        cmd = list(captured_cmds[0])
        assert "--include=canonical.db-wal" in cmd
        assert "--include=canonical.db-shm" in cmd
        assert "--include=*.db-wal" in cmd
        assert "--include=*.db-shm" in cmd
        assert "--include=canonicaldb-wal" not in cmd

    @pytest.mark.asyncio
    async def test_sync_and_batch_rsync_kill_and_reap_on_cancellation(
        self, tmp_path: Path, sandbox_filesystem: None
    ) -> None:
        """BandwidthCoordinatedRsync.sync, BatchRsync.sync_batch, and sync_directory must reap on cancel."""
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        (src_dir / "a.npz").write_bytes(b"npz")

        def make_cancelled_proc() -> MagicMock:
            p = MagicMock()
            p.returncode = None
            p.kill = MagicMock()
            p.wait = AsyncMock(return_value=-9)

            async def cancel_comm(_input=None):
                raise asyncio.CancelledError()

            p.communicate = cancel_comm
            return p

        mgr = BandwidthManager()
        rsync = BandwidthCoordinatedRsync(mgr)
        batch = BatchRsync(mgr)

        p1 = make_cancelled_proc()
        with (
            patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=p1)),
            pytest.raises(asyncio.CancelledError),
        ):
            await rsync.sync(str(src_dir / "a.npz"), "user@192.0.2.10:/remote/", "node-1")
        p1.kill.assert_called_once()
        p1.wait.assert_awaited_once()

        p2 = make_cancelled_proc()
        with (
            patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=p2)),
            pytest.raises(asyncio.CancelledError),
        ):
            await batch.sync_files(str(src_dir), "user@192.0.2.10:/remote/", "node-1", ["a.npz"])
        p2.kill.assert_called_once()
        p2.wait.assert_awaited_once()

        p3 = make_cancelled_proc()
        with (
            patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=p3)),
            pytest.raises(asyncio.CancelledError),
        ):
            await batch.sync_directory(str(src_dir), "user@192.0.2.10:/remote/", "node-1")
        p3.kill.assert_called_once()
        p3.wait.assert_awaited_once()
