"""Regression tests for SQLite transaction rollback and atomicity on write errors.

Verifies that reused thread-local SQLite connections in GauntletResultsDB,
EvaluationStatusTracker, and CrossProcessEventQueue roll back cleanly
(conn.in_transaction is False, and multi-statement writes are atomic) when
a write fails with sqlite3.Error.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from app.coordination.event_router import CrossProcessEventQueue
from app.training.evaluation_status import EvaluationStatus, EvaluationStatusTracker
from app.training.gauntlet_results_db import GauntletResultsDB


def _install_abort_trigger(
    conn: sqlite3.Connection,
    name: str,
    event: str,
    table: str,
    message: str = "injected write failure",
) -> None:
    """Install a real SQLite BEFORE trigger that aborts DML statements."""
    if conn.isolation_level is None:
        conn.execute(
            f"""
            CREATE TRIGGER {name}
            BEFORE {event} ON {table}
            BEGIN
                SELECT RAISE(ABORT, '{message}');
            END;
            """
        )
    else:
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


class TestGauntletResultsDBTransactionRollback:
    """GauntletResultsDB.store_result must be atomic across match + summary tables."""

    def test_store_result_rolls_back_match_when_summary_upsert_fails(
        self, tmp_path: Path
    ) -> None:
        db = GauntletResultsDB(db_path=tmp_path / "gauntlet.db")
        with db._get_conn() as conn:
            try:
                _install_abort_trigger(
                    conn,
                    "fail_insert_summary",
                    "INSERT",
                    "model_gauntlet_summary",
                )
                with pytest.raises(
                    sqlite3.IntegrityError, match="injected write failure"
                ):
                    db.store_result(
                        model_id="m1",
                        board_type="hex8",
                        num_players=2,
                        opponent="random",
                        wins=7,
                        losses=3,
                    )

                assert conn.in_transaction is False
                match_count = conn.execute(
                    "SELECT COUNT(*) FROM gauntlet_matches"
                ).fetchone()[0]
                summary_count = conn.execute(
                    "SELECT COUNT(*) FROM model_gauntlet_summary"
                ).fetchone()[0]
                assert match_count == 0
                assert summary_count == 0

                # A subsequent successful write must not commit any orphaned row.
                with conn:
                    conn.execute("DROP TRIGGER fail_insert_summary")
                db.store_result(
                    model_id="m2",
                    board_type="hex8",
                    num_players=2,
                    opponent="random",
                    wins=5,
                    losses=5,
                )
                assert (
                    conn.execute("SELECT COUNT(*) FROM gauntlet_matches").fetchone()[0]
                    == 1
                )
                assert (
                    conn.execute(
                        "SELECT COUNT(*) FROM model_gauntlet_summary"
                    ).fetchone()[0]
                    == 1
                )
            finally:
                conn.close()


class TestEvaluationStatusTrackerTransactionRollback:
    """EvaluationStatusTracker update methods must not leak open transactions."""

    def test_update_record_and_mark_stale_roll_back_on_error(
        self, tmp_path: Path
    ) -> None:
        tracker = EvaluationStatusTracker(db_path=tmp_path / "eval_status.db")
        try:
            sha = "a" * 64
            tracker.register_model(
                model_path="models/test.pth",
                board_type="hex8",
                num_players=2,
                model_sha256=sha,
            )
            tracker.record_evaluation_result(
                model_sha256=sha,
                board_type="hex8",
                num_players=2,
                harness_type="default",
                elo_rating=1550.0,
                games_evaluated=10,
            )
            conn = tracker._get_connection()
            with conn:
                conn.execute(
                    "UPDATE model_evaluation_status SET last_evaluated_at = ?",
                    (time.time() - 60 * 86400,),
                )

            _install_abort_trigger(
                conn,
                "fail_update_eval_status",
                "UPDATE",
                "model_evaluation_status",
            )

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                tracker.update_status(
                    model_sha256=sha,
                    board_type="hex8",
                    num_players=2,
                    harness_type="default",
                    new_status=EvaluationStatus.FAILED,
                    error_message="boom",
                )
            assert conn.in_transaction is False

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                tracker.record_evaluation_result(
                    model_sha256=sha,
                    board_type="hex8",
                    num_players=2,
                    harness_type="default",
                    elo_rating=1600.0,
                    games_evaluated=5,
                )
            assert conn.in_transaction is False

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                tracker.mark_stale_evaluations(max_age_days=7.0)
            assert conn.in_transaction is False
        finally:
            tracker.close()


class TestCrossProcessEventQueueTransactionAtomicity:
    """CrossProcessEventQueue multi-statement deletes must roll back atomically."""

    def test_cleanup_rolls_back_earlier_deletes_when_ack_delete_fails(
        self, tmp_path: Path
    ) -> None:
        queue = CrossProcessEventQueue(
            db_path=tmp_path / "events.db",
            retention_hours=1.0,
            maintenance_publish_interval=0,
        )
        try:
            sub_id = queue.subscribe("worker-1")
            event_id = queue.publish("OLD_EVENT", {"k": 1}, source="host-1")
            queue.ack(sub_id, event_id)
            conn = queue._get_connection()
            old_ts = time.time() - 7200.0
            conn.execute("UPDATE events SET created_at = ?", (old_ts,))
            conn.execute("UPDATE subscribers SET last_poll_at = ?", (old_ts,))

            _install_abort_trigger(conn, "fail_delete_acks", "DELETE", "acks")
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                queue.cleanup()

            assert conn.in_transaction is False
            assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM subscribers").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM acks").fetchone()[0] == 1
        finally:
            queue.close()

    def test_unsubscribe_rolls_back_subscriber_delete_when_ack_delete_fails(
        self, tmp_path: Path
    ) -> None:
        queue = CrossProcessEventQueue(
            db_path=tmp_path / "events.db",
            maintenance_publish_interval=0,
        )
        try:
            sub_id = queue.subscribe("worker-1")
            event_id = queue.publish("TEST_EVENT", {"k": 1}, source="host-1")
            queue.ack(sub_id, event_id)
            conn = queue._get_connection()

            _install_abort_trigger(conn, "fail_delete_acks", "DELETE", "acks")
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                queue.unsubscribe(sub_id)

            assert conn.in_transaction is False
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM subscribers WHERE subscriber_id = ?",
                    (sub_id,),
                ).fetchone()[0]
                == 1
            )
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM acks WHERE subscriber_id = ?",
                    (sub_id,),
                ).fetchone()[0]
                == 1
            )
        finally:
            queue.close()
