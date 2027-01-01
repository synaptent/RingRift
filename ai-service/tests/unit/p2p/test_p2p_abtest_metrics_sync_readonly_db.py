"""Regression tests for read_only=True p2p_db_connection calls in abtest, metrics_manager, and sync_orchestrator."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

from scripts.p2p.handlers.abtest import ABTestHandlersMixin
from scripts.p2p.metrics_manager import MetricsManager
from scripts.p2p.orchestrators.sync_orchestrator import SyncOrchestrator


def test_abtest_get_status_and_list_read_readonly_db(tmp_path: Path) -> None:
    db_path = tmp_path / "p2p.db"
    now = time.time()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE ab_tests (
                test_id TEXT PRIMARY KEY,
                name TEXT,
                description TEXT,
                board_type TEXT,
                num_players INTEGER,
                model_a TEXT,
                model_b TEXT,
                target_games INTEGER,
                confidence_threshold REAL,
                status TEXT,
                winner TEXT,
                created_at REAL,
                completed_at REAL,
                metadata TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "test-1",
                "hex8_ab",
                "desc",
                "hex8",
                2,
                "m_a",
                "m_b",
                20,
                0.95,
                "running",
                None,
                now,
                None,
                "{}",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    class _DummyABTest(ABTestHandlersMixin):
        def __init__(self, path: Path) -> None:
            self.db_path = path

        def _calculate_ab_test_stats(self, test_id: str) -> dict[str, object]:
            return {"games_played": 4, "model_a_winrate": 0.5, "model_b_winrate": 0.5, "confidence": 0.1}

    handler = _DummyABTest(db_path)
    db_path.chmod(0o444)
    try:
        status_resp = asyncio.run(handler.handle_abtest_status(SimpleNamespace(query={"test_id": "test-1"})))
        list_resp = asyncio.run(handler.handle_abtest_list(SimpleNamespace(query={"status": "running", "limit": "10"})))
    finally:
        db_path.chmod(0o644)

    assert status_resp.status == 200
    assert json.loads(status_resp.text)["name"] == "hex8_ab"
    assert list_resp.status == 200
    assert json.loads(list_resp.text)["count"] == 1


def test_metrics_manager_get_history_and_summary_read_readonly_db(tmp_path: Path) -> None:
    db_path = tmp_path / "metrics.db"
    now = time.time()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE metrics_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                metric_type TEXT NOT NULL,
                board_type TEXT,
                num_players INTEGER,
                value REAL NOT NULL,
                metadata TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO metrics_history (timestamp, metric_type, board_type, num_players, value, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (now - 10.0, "elo", "hex8", 2, 1650.0, "{}"),
        )
        conn.commit()
    finally:
        conn.close()

    mgr = MetricsManager.__new__(MetricsManager)
    mgr.db_path = db_path
    db_path.chmod(0o444)
    try:
        history = mgr.get_history("elo", hours=1)
        summary = mgr.get_summary(hours=1)
    finally:
        db_path.chmod(0o644)

    assert len(history) == 1
    assert history[0]["value"] == 1650.0
    assert "elo" in summary["metrics"]


def test_sync_orchestrator_import_gpu_selfplay_reads_readonly_source_db(tmp_path: Path) -> None:
    src_db = tmp_path / "validated.db"
    dst_db = tmp_path / "canonical.db"

    conn = sqlite3.connect(src_db)
    try:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                winner INTEGER,
                move_count INTEGER,
                game_time_ms INTEGER,
                created_at REAL,
                source TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES ('g1', 'hex8', 2, 1, 24, 1200, 1700000000.0, 'selfplay')"
        )
        conn.commit()
    finally:
        conn.close()

    orch = SyncOrchestrator.__new__(SyncOrchestrator)
    src_db.chmod(0o444)
    try:
        imported = orch.import_gpu_selfplay_sync(src_db, dst_db)
    finally:
        src_db.chmod(0o644)

    assert imported == 1
    with sqlite3.connect(dst_db) as check_conn:
        ids = [row[0] for row in check_conn.execute("SELECT game_id FROM games")]
    assert ids == ["g1"]
