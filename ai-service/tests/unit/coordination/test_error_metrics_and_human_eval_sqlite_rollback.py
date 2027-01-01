"""Regression tests for SQLite transaction rollback in error_metrics and human_eval.

Verifies:
1. error_metrics.record_error() rolls back the persistent SQLite connection on
   caught write failures instead of leaving _conn.in_transaction == True.
2. EvaluationDatabase.create_evaluator() and create_task() roll back the reused
   thread-local connection on IntegrityError (duplicate primary key) instead of
   leaving self.conn.in_transaction == True.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.coordination import error_metrics
from app.evaluation.human_eval import (
    EvaluationDatabase,
    EvaluationTask,
    EvaluationType,
    EvaluatorProfile,
)


class TestErrorMetricsTransactionRollback:
    """error_metrics.record_error must not leak open transactions on failure."""

    def test_record_error_rolls_back_on_caught_write_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(error_metrics, "_DB_PATH", tmp_path / "error_metrics.db")
        monkeypatch.setattr(error_metrics, "_conn", None)
        conn = error_metrics._get_conn()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TRIGGER fail_insert_errors
                    BEFORE INSERT ON errors
                    BEGIN
                        SELECT RAISE(ABORT, 'injected write failure');
                    END;
                    """
                )

            error_metrics.record_error("sync_daemon", RuntimeError("disk full"))
            assert conn.in_transaction is False
        finally:
            conn.close()
            monkeypatch.setattr(error_metrics, "_conn", None)


class TestEvaluationDatabaseTransactionRollback:
    """EvaluationDatabase writes must roll back cleanly on IntegrityError."""

    def test_create_evaluator_rolls_back_on_duplicate_primary_key(
        self, tmp_path: Path
    ) -> None:
        with EvaluationDatabase(db_path=tmp_path / "human_eval.db") as db:
            profile = EvaluatorProfile(evaluator_id="eval-1", name="Tester")
            db.create_evaluator(profile)

            with pytest.raises(sqlite3.IntegrityError):
                db.create_evaluator(profile)

            assert db.conn.in_transaction is False

    def test_create_task_rolls_back_on_duplicate_primary_key(
        self, tmp_path: Path
    ) -> None:
        with EvaluationDatabase(db_path=tmp_path / "human_eval.db") as db:
            task = EvaluationTask(
                task_id="task-1",
                eval_type=EvaluationType.MOVE_QUALITY,
                model_id="model-1",
                position_data={"board": "hex8"},
            )
            db.create_task(task)

            with pytest.raises(sqlite3.IntegrityError):
                db.create_task(task)

            assert db.conn.in_transaction is False
