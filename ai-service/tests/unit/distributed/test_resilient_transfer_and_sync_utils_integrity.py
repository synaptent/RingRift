"""Regression tests for data integrity in ResilientTransfer and sync_utils."""

from __future__ import annotations

import base64
import hashlib
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.sync_integrity import IntegrityStatus, SqliteIntegrityResult
from app.distributed import resilient_transfer, sync_utils
from app.distributed.resilient_transfer import ResilientTransfer, TransferRequest
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _sandbox_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(sync_utils, "QUARANTINE_DIR", tmp_path / "quarantine")
    monkeypatch.setattr(resilient_transfer, "MAX_RETRIES", 1)
    monkeypatch.setattr(resilient_transfer, "RETRY_DELAY_SECONDS", 0)


def _make_host() -> SimpleNamespace:
    return SimpleNamespace(
        name="node-1",
        ip="192.0.2.10",
        ssh_host="192.0.2.10",
        ssh_user="syncuser",
        ssh_key=None,
        ssh_port=22,
        ssh_target="syncuser@192.0.2.10",
    )


def _make_db(path: Path, game_id: str) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES (?)", (game_id,))
        conn.commit()
    return path.read_bytes()


class TestResilientTransferIntegrity:
    """Tests for structural validation, strict base64, atomic staging, and checksum case handling."""

    @pytest.mark.asyncio
    async def test_transfer_validates_file_type_when_remote_checksum_unavailable(
        self, tmp_path: Path
    ) -> None:
        """Corrupt NPZ transferred without a remote checksum must fail type validation and keep target."""
        target = tmp_path / "training" / "hex8_2p.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"original-good-npz")
        corrupt_payload = b"not-a-valid-npz-archive"

        async def fake_download(output_path: str, **_kwargs) -> bool:
            Path(output_path).write_bytes(corrupt_payload)
            return True

        transfer = ResilientTransfer()
        downloads = MagicMock(download_file=fake_download)

        with (
            patch.object(transfer, "_get_host_config", new=AsyncMock(return_value=_make_host())),
            patch.object(transfer, "_get_aria2_transport", new=AsyncMock(return_value=downloads)),
            patch.object(transfer, "_fetch_remote_checksum", new=AsyncMock(return_value=None)),
            patch.object(transfer, "_fetch_remote_size", new=AsyncMock(return_value=len(corrupt_payload))),
        ):
            result = await transfer.transfer(
                TransferRequest(
                    source_node="node-1",
                    source_path="/remote/hex8_2p.npz",
                    target_path=target,
                    expected_checksum=None,
                    file_type="npz",
                ),
                transports=["aria2"],
            )

        assert result.success is False
        assert "type validation" in result.error.lower()
        assert target.read_bytes() == b"original-good-npz"

    @pytest.mark.asyncio
    async def test_unverified_and_unchecked_db_is_not_installed(self, tmp_path: Path) -> None:
        """When neither checksum nor SQLite integrity could be verified, do not install into empty target."""
        target = tmp_path / "games" / "fresh.db"
        payload = _make_db(tmp_path / "src.db", "g1")

        async def fake_download(output_path: str, **_kwargs) -> bool:
            Path(output_path).write_bytes(payload)
            return True

        transfer = ResilientTransfer()
        downloads = MagicMock(download_file=fake_download)

        with (
            patch.object(transfer, "_get_host_config", new=AsyncMock(return_value=_make_host())),
            patch.object(transfer, "_get_aria2_transport", new=AsyncMock(return_value=downloads)),
            patch.object(transfer, "_fetch_remote_checksum", new=AsyncMock(return_value=None)),
            patch.object(transfer, "_fetch_remote_size", new=AsyncMock(return_value=len(payload))),
            patch(
                "app.coordination.sync_integrity.check_sqlite_integrity",
                return_value=SqliteIntegrityResult(False, ["timed out"], IntegrityStatus.NOT_CHECKED),
            ),
        ):
            result = await transfer.transfer(
                TransferRequest(
                    source_node="node-1",
                    source_path="/remote/fresh.db",
                    target_path=target,
                    expected_checksum=None,
                    file_type="db",
                ),
                transports=["aria2"],
            )

        assert result.success is False
        assert result.not_checked is False
        assert not target.exists()

    @pytest.mark.asyncio
    async def test_base64_and_chunked_reject_non_base64_garbage(self, tmp_path: Path) -> None:
        """SSH banners or corrupted non-base64 bytes must raise a decode failure instead of silently decoding."""
        transfer = ResilientTransfer()
        target = tmp_path / "model.bin"
        target.write_bytes(b"existing-good-model")

        bad_stdout = b"WARN: data!!\n"
        with (
            patch.object(transfer, "_get_host_config", new=AsyncMock(return_value=_make_host())),
            patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=bad_stdout, stderr=b"")),
        ):
            res_b64 = await transfer._transfer_via_base64(
                TransferRequest(
                    source_node="node-1",
                    source_path="/remote/model.bin",
                    target_path=target,
                )
            )
            res_chunked = await transfer._transfer_via_chunked(
                TransferRequest(
                    source_node="node-1",
                    source_path="/remote/model.bin",
                    target_path=target,
                    expected_size=6 * 1024 * 1024,
                )
            )

        assert res_b64.success is False
        assert "decode" in res_b64.error.lower()
        assert res_chunked.success is False
        assert "decode" in res_chunked.error.lower()
        assert target.read_bytes() == b"existing-good-model"

        # Positive control: standard wrapped base64 with newlines succeeds
        wrapped = b"SGVs\r\nbG8=\n"
        with (
            patch.object(transfer, "_get_host_config", new=AsyncMock(return_value=_make_host())),
            patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=wrapped, stderr=b"")),
        ):
            res_ok = await transfer._transfer_via_base64(
                TransferRequest(
                    source_node="node-1",
                    source_path="/remote/hello.bin",
                    target_path=target,
                )
            )
        assert res_ok.success is True
        assert target.read_bytes() == b"Hello"

    @pytest.mark.asyncio
    async def test_base64_and_chunked_preserve_existing_target_on_checksum_mismatch(
        self, tmp_path: Path
    ) -> None:
        """Direct base64 and chunked transfers must validate before replacing target_path."""
        transfer = ResilientTransfer()
        target = tmp_path / "weights.bin"
        target.write_bytes(b"original-live-weights")

        bad_payload = b"corrupted-payload"
        with (
            patch.object(transfer, "_get_host_config", new=AsyncMock(return_value=_make_host())),
            patch(
                "subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout=base64.b64encode(bad_payload), stderr=b""),
            ),
        ):
            res_b64 = await transfer._transfer_via_base64(
                TransferRequest(
                    source_node="node-1",
                    source_path="/remote/weights.bin",
                    target_path=target,
                    expected_checksum="0" * 64,
                    expected_size=len(bad_payload),
                )
            )

        assert res_b64.success is False
        assert "mismatch" in res_b64.error.lower()
        assert target.read_bytes() == b"original-live-weights"

        chunked_payload = b"B" * (6 * 1024 * 1024)

        def fake_chunk_run(command, **_kwargs):
            match = re.search(r"skip=(\d+) count=(\d+)", command[-1])
            assert match is not None
            start, count = map(int, match.groups())
            return SimpleNamespace(
                returncode=0,
                stdout=base64.b64encode(chunked_payload[start : start + count]),
                stderr=b"",
            )

        with (
            patch.object(transfer, "_get_host_config", new=AsyncMock(return_value=_make_host())),
            patch("subprocess.run", side_effect=fake_chunk_run),
        ):
            res_chunked = await transfer._transfer_via_chunked(
                TransferRequest(
                    source_node="node-1",
                    source_path="/remote/weights.bin",
                    target_path=target,
                    expected_checksum="0" * 64,
                    expected_size=len(chunked_payload),
                )
            )

        assert res_chunked.success is False
        assert "mismatch" in res_chunked.error.lower()
        assert target.read_bytes() == b"original-live-weights"

    @pytest.mark.asyncio
    async def test_checksum_comparison_accepts_uppercase_expected_checksum(
        self, tmp_path: Path
    ) -> None:
        """Expected checksums in uppercase hex must match lowercase computed SHA-256."""
        transfer = ResilientTransfer()
        payload = b"valid-data-payload"
        upper_sha = hashlib.sha256(payload).hexdigest().upper()
        target_b64 = tmp_path / "b64.bin"
        target_aria = tmp_path / "aria.bin"

        async def fake_download(output_path: str, **_kwargs) -> bool:
            Path(output_path).write_bytes(payload)
            return True

        downloads = MagicMock(download_file=fake_download)

        with (
            patch.object(transfer, "_get_host_config", new=AsyncMock(return_value=_make_host())),
            patch.object(transfer, "_get_aria2_transport", new=AsyncMock(return_value=downloads)),
            patch(
                "subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout=base64.b64encode(payload), stderr=b""),
            ),
        ):
            res_b64 = await transfer._transfer_via_base64(
                TransferRequest(
                    source_node="node-1",
                    source_path="/remote/b64.bin",
                    target_path=target_b64,
                    expected_checksum=upper_sha,
                    expected_size=len(payload),
                )
            )
            res_aria = await transfer._transfer_via_aria2(
                TransferRequest(
                    source_node="node-1",
                    source_path="/remote/aria.bin",
                    target_path=target_aria,
                    expected_checksum=upper_sha,
                    expected_size=len(payload),
                )
            )

        assert res_b64.success is True and res_b64.verification_passed is True
        assert res_aria.success is True and res_aria.verification_passed is True


class TestSyncUtilsIntegrity:
    """Tests for SQLite sidecar quarantine and async partial-dir safety in sync_utils."""

    def test_quarantine_file_moves_sqlite_wal_shm_journal_sidecars(self, tmp_path: Path) -> None:
        """Quarantining a DB must move its SQLite sidecars so none stay orphaned at the live path."""
        db_path = tmp_path / "live" / "corrupt.db"
        _make_db(db_path, "g1")
        wal = Path(f"{db_path}-wal")
        shm = Path(f"{db_path}-shm")
        journal = Path(f"{db_path}-journal")
        wal.write_bytes(b"wal-bytes")
        shm.write_bytes(b"shm-bytes")
        journal.write_bytes(b"journal-bytes")

        q_path = sync_utils._quarantine_file(db_path, "checksum_mismatch")

        assert q_path is not None and q_path.exists()
        assert not db_path.exists()
        assert not wal.exists()
        assert not shm.exists()
        assert not journal.exists()
        assert Path(f"{q_path}-wal").read_bytes() == b"wal-bytes"
        assert Path(f"{q_path}-shm").read_bytes() == b"shm-bytes"
        assert Path(f"{q_path}-journal").read_bytes() == b"journal-bytes"

    @pytest.mark.asyncio
    async def test_rsync_directory_verified_async_uses_partial_dir(self, tmp_path: Path) -> None:
        """Async directory sync must stage partial files in .rsync-partial like its sync counterpart."""
        local_dir = tmp_path / "synced"
        local_dir.mkdir()
        captured_cmd: list[str] = []

        async def fake_exec(*args, **_kwargs):
            captured_cmd.extend(args)
            proc = AsyncMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
            result = await sync_utils.rsync_directory_verified_async(
                _make_host(), "/remote/games/", local_dir
            )

        assert result.success is True
        assert "--partial-dir=.rsync-partial" in captured_cmd
        assert "--partial" not in captured_cmd
