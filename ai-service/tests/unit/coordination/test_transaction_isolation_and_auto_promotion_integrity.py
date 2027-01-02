"""Regression tests for ACID integrity in TransactionIsolation and atomic promotion in AutoPromotionEngine."""

from __future__ import annotations

import asyncio
import os
import shutil
import sqlite3
import stat
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

import app.coordination.transaction_isolation as txn_mod
from app.coordination.transaction_isolation import TransactionIsolation, TransactionState
from app.training.auto_promotion import AutoPromotionEngine
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _sandbox_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


@pytest.fixture
def isolation(tmp_path: Path) -> TransactionIsolation:
    TransactionIsolation.reset_instance()
    iso = TransactionIsolation(
        db_path=tmp_path / "txn.db",
        wal_dir=tmp_path / "wal",
        backup_dir=tmp_path / "backups",
    )
    yield iso
    TransactionIsolation.reset_instance()


class TestTransactionIsolationAcidIntegrity:
    """Tests for backup collision safety, missing-file prepare checks, and commit/rollback durability."""

    def test_add_operation_preserves_distinct_backups_for_same_basename_and_repeated_file(
        self, isolation: TransactionIsolation, tmp_path: Path
    ) -> None:
        """Multiple operations with the same basename or same file must not overwrite earlier pre-images."""
        dir_a = tmp_path / "node_a"
        dir_b = tmp_path / "node_b"
        dir_a.mkdir()
        dir_b.mkdir()
        file_a = dir_a / "games.db"
        file_b = dir_b / "games.db"
        file_a.write_bytes(b"alpha-original")
        file_b.write_bytes(b"beta-original")

        txn_id = isolation.begin_transaction("src", "dst", "games")
        isolation.add_operation(txn_id, "update", str(file_a))
        file_a.write_bytes(b"alpha-v1")
        # Second update to the same file in one transaction + same basename in another dir
        isolation.add_operation(txn_id, "update", str(file_a))
        file_a.write_bytes(b"alpha-v2")
        isolation.add_operation(txn_id, "update", str(file_b))
        file_b.write_bytes(b"beta-mutated")

        assert isolation.rollback(txn_id) is True
        assert file_a.read_bytes() == b"alpha-original"
        assert file_b.read_bytes() == b"beta-original"

    def test_prepare_commit_rejects_deleted_destination_file(
        self, isolation: TransactionIsolation, tmp_path: Path
    ) -> None:
        """prepare_commit must return False if a destination with checksum_after was deleted."""
        target = tmp_path / "merged.db"
        target.write_bytes(b"before")

        txn_id = isolation.begin_transaction("src", "dst", "games")
        op_id = isolation.add_operation(txn_id, "update", str(target))
        target.write_bytes(b"after")
        isolation.complete_operation(txn_id, op_id)

        # File disappears before prepare_commit validation
        target.unlink()

        assert isolation.prepare_commit(txn_id) is False

    def test_commit_preserves_backups_and_rolls_back_if_db_commit_fails(
        self, isolation: TransactionIsolation, tmp_path: Path
    ) -> None:
        """If updating state to COMMITTED fails in SQLite, backups must still exist for rollback."""
        target = tmp_path / "canonical.db"
        target.write_bytes(b"original-good-data")

        txn_id = isolation.begin_transaction("src", "dst", "games")
        op_id = isolation.add_operation(txn_id, "update", str(target))
        target.write_bytes(b"uncommitted-data")
        isolation.complete_operation(txn_id, op_id)
        assert isolation.prepare_commit(txn_id) is True

        real_conn = isolation._get_conn()

        class _FailOnCommittedProxy:
            def __init__(self, conn: sqlite3.Connection) -> None:
                self._conn = conn
                self._failed_once = False

            def execute(self, sql: str, params=()):
                if (
                    not self._failed_once
                    and "SET state = ?, updated_at = ?, committed_at = ?" in sql
                    and params
                    and params[0] == TransactionState.COMMITTED.value
                ):
                    self._failed_once = True
                    raise sqlite3.OperationalError("simulated DB commit failure")
                return self._conn.execute(sql, params)

            def __enter__(self):
                return self._conn.__enter__()

            def __exit__(self, *args):
                return self._conn.__exit__(*args)

            def __getattr__(self, name: str):
                return getattr(self._conn, name)

        proxy = _FailOnCommittedProxy(real_conn)
        with patch.object(isolation, "_get_conn", return_value=proxy):
            committed = isolation.commit(txn_id)

        assert committed is False
        assert target.read_bytes() == b"original-good-data"

    def test_rollback_failure_keeps_backups_and_marks_transaction_failed(
        self, isolation: TransactionIsolation, tmp_path: Path
    ) -> None:
        """If restoring a backup fails during rollback, backups must stay on disk and rollback must return False."""
        target = tmp_path / "canonical.db"
        target.write_bytes(b"original-data")

        txn_id = isolation.begin_transaction("src", "dst", "games")
        isolation.add_operation(txn_id, "update", str(target))
        target.write_bytes(b"broken-write")

        with patch.object(txn_mod, "atomic_copy", side_effect=OSError("simulated restore I/O error")):
            ok = isolation.rollback(txn_id)

        assert ok is False
        row = isolation._get_conn().execute(
            "SELECT state FROM transactions WHERE transaction_id = ?", (txn_id,)
        ).fetchone()
        assert row is not None
        assert row["state"] == TransactionState.FAILED.value
        backup_dir = isolation.backup_dir / f"txn_{txn_id}"
        assert backup_dir.exists()
        assert any(p.read_bytes() == b"original-data" for p in backup_dir.iterdir() if p.is_file())

    def test_cleanup_old_transactions_keeps_failed_rows_while_backup_dir_exists(
        self, isolation: TransactionIsolation, tmp_path: Path
    ) -> None:
        """cleanup_old_transactions must keep FAILED rows and operations while txn_<id> backups still exist."""
        target = tmp_path / "canonical.db"
        target.write_bytes(b"original-data")
        committed_target = tmp_path / "committed.db"
        committed_target.write_bytes(b"committed-before")

        failed_txn = isolation.begin_transaction("src", "dst", "games")
        isolation.add_operation(failed_txn, "update", str(target))
        target.write_bytes(b"broken")
        with patch.object(txn_mod, "atomic_copy", side_effect=OSError("restore failed")):
            assert isolation.rollback(failed_txn) is False

        committed_txn = isolation.begin_transaction("src", "dst", "games")
        op_id = isolation.add_operation(committed_txn, "update", str(committed_target))
        committed_target.write_bytes(b"committed-after")
        isolation.complete_operation(committed_txn, op_id)
        assert isolation.prepare_commit(committed_txn) is True
        assert isolation.commit(committed_txn) is True

        # Age both transactions past the 7-day cutoff
        old_ts = "2020-01-01T00:00:00"
        conn = isolation._get_conn()
        with conn:
            conn.execute("UPDATE transactions SET created_at = ?", (old_ts,))

        removed = isolation.cleanup_old_transactions(max_age_days=7)
        assert removed == 1  # committed_txn removed; failed_txn kept

        failed_row = conn.execute(
            "SELECT state FROM transactions WHERE transaction_id = ?", (failed_txn,)
        ).fetchone()
        failed_ops = conn.execute(
            "SELECT backup_path, dest_path FROM operations WHERE transaction_id = ?",
            (failed_txn,),
        ).fetchall()
        assert failed_row is not None and failed_row["state"] == TransactionState.FAILED.value
        assert len(failed_ops) == 1
        assert failed_ops[0]["dest_path"] == str(target)

        # Once manual recovery removes txn_<id> backups, cleanup can prune the old FAILED row
        shutil.rmtree(isolation.backup_dir / f"txn_{failed_txn}")
        removed_after = isolation.cleanup_old_transactions(max_age_days=7)
        assert removed_after == 1
        assert conn.execute(
            "SELECT 1 FROM transactions WHERE transaction_id = ?", (failed_txn,)
        ).fetchone() is None


class TestAutoPromotionAtomicIntegrity:
    """Tests for atomic backup, permission preservation, and BaseException temp cleanup in AutoPromotionEngine."""

    @pytest.mark.asyncio
    async def test_execute_promotion_atomic_backup_mode_preservation_and_cancel_cleanup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_execute_promotion must not truncate .pth.bak on error, must preserve mode, and clean up on cancel."""
        monkeypatch.chdir(tmp_path)
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        canonical = models_dir / "canonical_hex8_2p.pth"
        canonical.write_bytes(b"old-canonical")
        os.chmod(canonical, 0o640)
        backup = models_dir / "canonical_hex8_2p.pth.bak"
        backup.write_bytes(b"prior-good-backup")

        candidate = tmp_path / "cand.pth"
        candidate.write_bytes(b"new-canonical")

        engine = AutoPromotionEngine()

        # 1. Mid-copy failure while writing backup must leave prior backup AND live canonical intact
        monkeypatch.setattr(shutil, "_HAS_FCOPYFILE", False, raising=False)
        monkeypatch.setattr(shutil, "_USE_CP_SENDFILE", False, raising=False)

        def fail_copyfileobj(fsrc, fdst, length=0):
            fdst.write(b"partial-corrupt")
            raise OSError("disk full during backup")

        with patch.object(shutil, "copyfileobj", side_effect=fail_copyfileobj):
            res_fail = await engine._execute_promotion(
                str(candidate), "hex8", 2, sync_to_cluster=False
            )

        assert res_fail is None
        assert backup.read_bytes() == b"prior-good-backup"
        assert canonical.read_bytes() == b"old-canonical"
        assert [p.name for p in models_dir.iterdir() if p.name.endswith(".tmp")] == []

        # 2. CancelledError while copying to canonical temp must clean up temp and preserve canonical
        real_copy2 = shutil.copy2
        copy_calls = 0

        def cancel_on_second_copy(src, dst, *args, **kwargs):
            nonlocal copy_calls
            copy_calls += 1
            if copy_calls == 2:
                Path(dst).write_bytes(b"partial-canonical")
                raise asyncio.CancelledError()
            return real_copy2(src, dst, *args, **kwargs)

        with (
            patch.object(shutil, "copy2", side_effect=cancel_on_second_copy),
            pytest.raises(asyncio.CancelledError),
        ):
            await engine._execute_promotion(str(candidate), "hex8", 2, sync_to_cluster=False)

        assert canonical.read_bytes() == b"old-canonical"
        assert [p.name for p in models_dir.iterdir() if p.name.endswith(".tmp")] == []

        # 3. Successful promotion preserves existing 0o640 permissions and updates backup atomically
        promoted = await engine._execute_promotion(str(candidate), "hex8", 2, sync_to_cluster=False)
        assert promoted == "models/canonical_hex8_2p.pth"
        assert canonical.read_bytes() == b"new-canonical"
        assert backup.read_bytes() == b"old-canonical"
        assert stat.S_IMODE(canonical.stat().st_mode) == 0o640
        assert [p.name for p in models_dir.iterdir() if p.name.endswith(".tmp")] == []
