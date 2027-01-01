"""Regression tests for data integrity in TransferVerifier and P2PSyncClient."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import aiohttp
import pytest

import app.coordination.transfer_verification as transfer_verification_module
from app.coordination.transfer_verification import TransferVerifier
from app.distributed import p2p_sync_client
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _isolate_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)
    monkeypatch.setattr(
        transfer_verification_module,
        "DEFAULT_VERIFIER_DB",
        tmp_path / "coordination" / "transfer_verification.db",
    )
    monkeypatch.setattr(
        transfer_verification_module,
        "QUARANTINE_DIR",
        tmp_path / "quarantine",
    )


@pytest.fixture
def verifier(tmp_path: Path) -> TransferVerifier:
    TransferVerifier.reset_instance()
    v = TransferVerifier(db_path=tmp_path / "verify.db")
    yield v
    TransferVerifier.reset_instance()


class TestTransferVerifierIntegrity:
    """Tests for missing-file verification and quarantine preservation."""

    def test_missing_dest_and_empty_source_checksum_never_verify_true(
        self, verifier: TransferVerifier, tmp_path: Path
    ) -> None:
        """Missing destination files must fail verification even when source_checksum is empty."""
        missing = tmp_path / "does_not_exist.db"
        assert verifier.quick_verify("", missing) is False

        transfer_id = verifier.record_transfer(
            source_path="/src/missing.db",
            dest_path=str(missing),
            source_checksum="",
        )
        assert verifier.verify_transfer(transfer_id, missing) is False

        conn = verifier._get_connection()
        row = conn.execute(
            "SELECT verified, error_message FROM transfer_records WHERE transfer_id = ?",
            (transfer_id,),
        ).fetchone()
        assert row is not None
        assert row["verified"] == 0
        assert row["error_message"]

        # Positive control: an actual empty file has a non-empty SHA-256 and verifies True.
        empty_file = tmp_path / "empty.txt"
        empty_file.touch()
        empty_sha = hashlib.sha256(b"").hexdigest()
        assert verifier.quick_verify(empty_sha, empty_file) is True
        assert verifier.quick_verify("", empty_file) is False

    def test_same_second_quarantine_preserves_earlier_files(
        self, verifier: TransferVerifier, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Quarantining two files with the same basename in the same second must not overwrite."""

        class _FixedDateTime:
            @classmethod
            def now(cls) -> Any:
                class _Stamp:
                    def strftime(self, _fmt: str) -> str:
                        return "20270101_120000"

                return _Stamp()

        monkeypatch.setattr(transfer_verification_module, "datetime", _FixedDateTime)

        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        first = dir_a / "games.db"
        second = dir_b / "games.db"
        first.write_bytes(b"first-corrupt-payload")
        second.write_bytes(b"second-corrupt-payload")

        q1 = Path(verifier.quarantine(first, reason="corrupt_1"))
        q2 = Path(verifier.quarantine(second, reason="corrupt_2"))

        assert q1 != q2
        assert q1.exists() and q1.read_bytes() == b"first-corrupt-payload"
        assert q2.exists() and q2.read_bytes() == b"second-corrupt-payload"
        assert q1.suffix == ".db" and q2.suffix == ".db"

    def test_quarantine_moves_sqlite_wal_shm_journal_sidecars(
        self, verifier: TransferVerifier, tmp_path: Path
    ) -> None:
        """Quarantining a WAL SQLite DB must move its sidecars so none remain orphaned at the live path."""
        db_path = tmp_path / "corrupt.db"
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute("CREATE TABLE t (x TEXT)")
        conn.execute("INSERT INTO t VALUES ('wal-only-row')")
        conn.commit()
        wal_path = Path(f"{db_path}-wal")
        shm_path = Path(f"{db_path}-shm")
        journal_path = Path(f"{db_path}-journal")
        assert wal_path.exists()
        # Simulate an extra stale rollback journal alongside WAL/SHM
        wal_bytes = wal_path.read_bytes()
        conn.close()
        # Ensure WAL and journal files exist before quarantine
        wal_path.write_bytes(wal_bytes)
        shm_path.write_bytes(b"shm-marker")
        journal_path.write_bytes(b"journal-marker")

        q_path = Path(verifier.quarantine(db_path, reason="wal_corruption"))

        assert not db_path.exists()
        assert not wal_path.exists()
        assert not shm_path.exists()
        assert not journal_path.exists()
        assert q_path.exists()
        assert Path(f"{q_path}-wal").read_bytes() == wal_bytes
        assert Path(f"{q_path}-shm").read_bytes() == b"shm-marker"
        assert Path(f"{q_path}-journal").read_bytes() == b"journal-marker"


class _FailingStreamContent:
    def __init__(self, first_chunk: bytes, exc: BaseException) -> None:
        self._first_chunk = first_chunk
        self._exc = exc

    async def iter_chunked(self, _chunk_size: int):
        yield self._first_chunk
        raise self._exc


class _OkStreamContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def iter_chunked(self, _chunk_size: int):
        for chunk in self._chunks:
            yield chunk


class _FakeResponse:
    def __init__(self, content: Any, headers: dict[str, str] | None = None) -> None:
        self.status = 200
        self.headers = headers or {}
        self.content = content

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


class _FakeSession:
    def __init__(self, response: _FakeResponse) -> None:
        self._response = response

    def get(self, *args: Any, **kwargs: Any) -> _FakeResponse:
        return self._response


async def _async_return(value: Any) -> Any:
    return value


class TestP2PSyncClientIntegrity:
    """Tests for temp cleanup, durability/permissions, and safe remote paths in P2PSyncClient."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc",
        [
            aiohttp.ClientPayloadError("truncated stream"),
            asyncio.TimeoutError(),
            OSError("disk full"),
        ],
    )
    async def test_download_file_cleans_partial_tmp_on_stream_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: BaseException
    ) -> None:
        """Interrupted streaming downloads must delete partial *.tmp files instead of leaking them."""
        monkeypatch.setattr(p2p_sync_client, "HAS_CIRCUIT_BREAKER", False)
        local_path = tmp_path / "games.db"
        resp = _FakeResponse(_FailingStreamContent(b"partial-bytes", exc))
        client = p2p_sync_client.P2PSyncClient()
        monkeypatch.setattr(client, "_get_session", lambda: _async_return(_FakeSession(resp)))

        ok, nbytes, checksum = await client._download_file("192.0.2.10", 8770, "data/games/games.db", local_path)

        assert (ok, nbytes, checksum) == (False, 0, "")
        assert not local_path.exists()
        assert not (tmp_path / "games.db.tmp").exists()

    @pytest.mark.asyncio
    async def test_download_file_cleans_partial_tmp_on_cancellation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Task cancellation mid-stream must clean up the partial *.tmp file and re-raise."""
        monkeypatch.setattr(p2p_sync_client, "HAS_CIRCUIT_BREAKER", False)
        local_path = tmp_path / "games.db"
        resp = _FakeResponse(_FailingStreamContent(b"partial-bytes", asyncio.CancelledError()))
        client = p2p_sync_client.P2PSyncClient()
        monkeypatch.setattr(client, "_get_session", lambda: _async_return(_FakeSession(resp)))

        with pytest.raises(asyncio.CancelledError):
            await client._download_file("192.0.2.10", 8770, "data/games/games.db", local_path)

        assert not local_path.exists()
        assert not (tmp_path / "games.db.tmp").exists()

    @pytest.mark.asyncio
    async def test_download_file_fsyncs_and_preserves_existing_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-DB atomic replacement must fsync temp data and preserve existing file permissions."""
        monkeypatch.setattr(p2p_sync_client, "HAS_CIRCUIT_BREAKER", False)
        local_path = tmp_path / "checkpoint.bin"
        local_path.write_bytes(b"old-checkpoint")
        os.chmod(local_path, 0o640)

        payload = b"new-checkpoint-payload"
        expected_sha = hashlib.sha256(payload).hexdigest()
        resp = _FakeResponse(_OkStreamContent([payload]), {"X-Checksum": expected_sha})

        fsync_calls: list[int] = []
        real_fsync = os.fsync

        def tracking_fsync(fd: int) -> None:
            fsync_calls.append(fd)
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", tracking_fsync)

        client = p2p_sync_client.P2PSyncClient()
        monkeypatch.setattr(client, "_get_session", lambda: _async_return(_FakeSession(resp)))

        ok, nbytes, got_sha = await client._download_file("192.0.2.10", 8770, "models/checkpoint.bin", local_path)

        assert ok is True
        assert nbytes == len(payload)
        assert got_sha == expected_sha
        assert fsync_calls, "Expected os.fsync() to be called before replacing destination"
        assert local_path.read_bytes() == payload
        assert stat.S_IMODE(local_path.stat().st_mode) == 0o640
        assert not (tmp_path / "checkpoint.bin.tmp").exists()

    @pytest.mark.asyncio
    async def test_sync_from_peer_rejects_empty_and_escaping_remote_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """sync_from_peer must reject malformed or path-escaping remote paths while syncing valid ones."""
        client = p2p_sync_client.P2PSyncClient()
        monkeypatch.setattr(client, "check_peer_health", lambda _h, _p: _async_return(True))

        synced_targets: list[tuple[str, Path]] = []

        async def fake_sync_file(
            _host: str, _port: int, remote_path: str, local_path: Path
        ) -> p2p_sync_client.SyncResult:
            synced_targets.append((remote_path, local_path))
            return p2p_sync_client.SyncResult(
                success=True,
                files_synced=1,
                bytes_transferred=10,
                checksums={remote_path: "a" * 64},
            )

        monkeypatch.setattr(client, "sync_file", fake_sync_file)

        dest_dir = tmp_path / "synced"
        bad_paths = ["", "/", ".", "..", "data/games/..", "data/games/", "../escape.db", "bad\x00.db"]
        good_path = "data/games/canonical_hex8_2p.db"

        result = await client.sync_from_peer(
            peer_host="192.0.2.10",
            peer_port=8770,
            files=[*bad_paths, good_path],
            local_dir=dest_dir,
        )

        assert synced_targets == [(good_path, dest_dir / "canonical_hex8_2p.db")]
        assert result.files_synced == 1
        assert result.success is False
        assert len(result.errors) == len(bad_paths)

    @pytest.mark.asyncio
    async def test_sync_from_peer_keep_existing_skips_linked_database_to_other_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """keep_existing=True must quietly skip a local symlink pointing to another drive/directory."""
        client = p2p_sync_client.P2PSyncClient()
        monkeypatch.setattr(client, "check_peer_health", lambda _h, _p: _async_return(True))

        synced_targets: list[tuple[str, Path]] = []

        async def fake_sync_file(
            _host: str, _port: int, remote_path: str, local_path: Path
        ) -> p2p_sync_client.SyncResult:
            synced_targets.append((remote_path, local_path))
            return p2p_sync_client.SyncResult(success=True, files_synced=1, bytes_transferred=10)

        monkeypatch.setattr(client, "sync_file", fake_sync_file)

        other_drive = tmp_path / "external_drive"
        other_drive.mkdir()
        external_db = other_drive / "canonical_hex8_2p.db"
        conn = sqlite3.connect(external_db)
        conn.execute("CREATE TABLE games (game_id TEXT)")
        conn.close()

        dest_dir = tmp_path / "synced"
        dest_dir.mkdir()
        (dest_dir / "canonical_hex8_2p.db").symlink_to(external_db)

        result = await client.sync_from_peer(
            peer_host="192.0.2.10",
            peer_port=8770,
            files=["data/games/canonical_hex8_2p.db"],
            local_dir=dest_dir,
            keep_existing=True,
        )

        assert result.success is True
        assert result.errors == []
        assert result.files_synced == 0
        assert synced_targets == []
