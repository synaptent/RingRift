"""Regression tests for SQLite transaction rollback in RegistryDatabase.

Verifies that all RegistryDatabase write methods roll back cleanly on
sqlite3.Error (no leaked conn.in_transaction == True, and multi-statement
writes like create_version and update_stage roll back atomically).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.training.model_registry import (
    ModelMetrics,
    ModelStage,
    ModelType,
    RegistryDatabase,
    TrainingConfig,
)


def _install_abort_trigger(
    conn: sqlite3.Connection,
    name: str,
    event: str,
    table: str,
    message: str = "injected write failure",
) -> None:
    """Install a real SQLite BEFORE trigger that aborts DML statements."""
    with conn:
        conn.execute(
            f"""
            CREATE TRIGGER {name}
            BEFORE {event} ON {table}
            BEGIN
                SELECT RAISE(ABORT, '{message}');
            END;
            """
        )


class TestRegistryDatabaseTransactionRollback:
    """RegistryDatabase writes must not leak open SQLite transactions."""

    def test_create_model_rolls_back_on_duplicate_primary_key(
        self, tmp_path: Path
    ) -> None:
        db = RegistryDatabase(tmp_path / "registry.db")
        try:
            db.create_model("m1", "Model 1", ModelType.POLICY_VALUE)
            with pytest.raises(sqlite3.IntegrityError):
                db.create_model("m1", "Model 1 dup", ModelType.POLICY_VALUE)
            assert db.conn.in_transaction is False
        finally:
            db.close()

    def test_create_version_rolls_back_atomically_when_transition_insert_fails(
        self, tmp_path: Path
    ) -> None:
        db = RegistryDatabase(tmp_path / "registry.db")
        try:
            db.create_model("m1", "Model 1", ModelType.POLICY_VALUE)
            _install_abort_trigger(
                db.conn, "fail_insert_transitions", "INSERT", "stage_transitions"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                db.create_version(
                    "m1",
                    1,
                    ModelStage.DEVELOPMENT,
                    "models/m1_v1.pth",
                    "abc123",
                    1024,
                    ModelMetrics(),
                    TrainingConfig(),
                )
            assert db.conn.in_transaction is False
            assert db.get_version("m1", 1) is None
        finally:
            db.close()

    def test_update_stage_rolls_back_atomically_when_transition_insert_fails(
        self, tmp_path: Path
    ) -> None:
        db = RegistryDatabase(tmp_path / "registry.db")
        try:
            db.create_model("m1", "Model 1", ModelType.POLICY_VALUE)
            db.create_version(
                "m1",
                1,
                ModelStage.DEVELOPMENT,
                "models/m1_v1.pth",
                "abc123",
                1024,
                ModelMetrics(),
                TrainingConfig(),
            )
            _install_abort_trigger(
                db.conn, "fail_insert_transitions", "INSERT", "stage_transitions"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                db.update_stage("m1", 1, ModelStage.STAGING, reason="promote")
            assert db.conn.in_transaction is False
            ver = db.get_version("m1", 1)
            assert ver is not None
            assert ver["stage"] == ModelStage.DEVELOPMENT.value
        finally:
            db.close()

    def test_metrics_tags_comparisons_and_validations_roll_back_on_error(
        self, tmp_path: Path
    ) -> None:
        db = RegistryDatabase(tmp_path / "registry.db")
        try:
            db.create_model("m1", "Model 1", ModelType.POLICY_VALUE)
            db.create_version(
                "m1",
                1,
                ModelStage.DEVELOPMENT,
                "models/m1_v1.pth",
                "abc123",
                1024,
                ModelMetrics(),
                TrainingConfig(),
            )
            db.add_tag("m1", 1, "v1")
            db.create_validation("m1", 1, baselines=["random"])

            _install_abort_trigger(
                db.conn, "fail_update_versions", "UPDATE", "versions"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                db.update_metrics("m1", 1, ModelMetrics(elo=1550.0))
            assert db.conn.in_transaction is False

            _install_abort_trigger(db.conn, "fail_delete_tags", "DELETE", "tags")
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                db.remove_tag("m1", 1, "v1")
            assert db.conn.in_transaction is False

            _install_abort_trigger(
                db.conn, "fail_insert_comparisons", "INSERT", "comparisons"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                db.record_comparison("m1", 1, "m1", 1, 10, 5, 4, 1)
            assert db.conn.in_transaction is False

            _install_abort_trigger(
                db.conn, "fail_update_validations", "UPDATE", "validations"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                db.create_validation("m1", 1, baselines=["heuristic"])
            assert db.conn.in_transaction is False

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                db.update_validation_status("m1", 1, "running")
            assert db.conn.in_transaction is False
        finally:
            db.close()

    def test_two_writes_in_a_row_survive_auto_closing_connect_patch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_connect = sqlite3.connect

        class _AutoClosingConnection(sqlite3.Connection):
            def __exit__(self, exc_type, exc_val, exc_tb):
                try:
                    return super().__exit__(exc_type, exc_val, exc_tb)
                finally:
                    self.close()

        def _patched_connect(*args, **kwargs):
            kwargs.setdefault("factory", _AutoClosingConnection)
            return real_connect(*args, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", _patched_connect)

        db = RegistryDatabase(tmp_path / "registry_auto_close.db")
        try:
            db.create_model("m1", "Model 1", ModelType.POLICY_VALUE)
            db.create_version(
                "m1",
                1,
                ModelStage.DEVELOPMENT,
                "models/m1_v1.pth",
                "abc123",
                1024,
                ModelMetrics(),
                TrainingConfig(),
            )
            db.update_stage("m1", 1, ModelStage.STAGING, reason="promote")
            ver = db.get_version("m1", 1)
            assert ver is not None
            assert ver["stage"] == ModelStage.STAGING.value
        finally:
            db.close()
