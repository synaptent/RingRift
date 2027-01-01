"""Regression tests for read_only=True p2p_db_connection calls on read-only P2P inspection paths."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_model_elo_tournament
from scripts.p2p.handlers.delivery import DeliveryHandlersMixin
from scripts.p2p.handlers.metrics import MetricsHandlersMixin
from scripts.p2p.managers.data_sync_coordinator import DataSyncCoordinator
from scripts.p2p.managers.sync_planner import SyncPlanner


def test_delivery_validate_file_type_reads_readonly_game_db(tmp_path: Path) -> None:
    class _DummyDelivery(DeliveryHandlersMixin):
        pass

    db_path = tmp_path / "delivered.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g1')")
        conn.execute("INSERT INTO games VALUES ('g2')")
        conn.commit()
    finally:
        conn.close()

    db_path.chmod(0o444)
    try:
        result = asyncio.run(_DummyDelivery()._validate_file_type(db_path, "games"))
    finally:
        db_path.chmod(0o644)

    assert result["valid"] is True
    assert result["has_games_table"] is True
    assert result["game_count"] == 2


def test_metrics_prometheus_reads_readonly_unified_elo_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_model_elo_tournament, "ELO_DB_PATH", tmp_path / "nonexistent_elo.db")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    elo_db = data_dir / "unified_elo.db"
    conn = sqlite3.connect(elo_db)
    try:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                games_played INTEGER
            )
            """
        )
        conn.execute("INSERT INTO elo_ratings VALUES ('nn_hex8_v1', 'hex8', 2, 1715.0, 20)")
        conn.commit()
    finally:
        conn.close()

    class _DummyMetrics(MetricsHandlersMixin):
        def __init__(self, root: Path) -> None:
            self._root = root
            self.node_id = "host-1"
            self.role = None
            self.is_leader = False
            self.start_time = 0.0
            self.self_info = SimpleNamespace(has_gpu=False)
            self.jobs_lock = threading.Lock()
            self.local_jobs: dict[str, object] = {}
            self.diversity_metrics: dict[str, object] = {}
            self.training_metrics: dict[str, object] = {}
            self.selfplay_throughput: dict[str, object] = {}
            self.cost_metrics: dict[str, object] = {}
            self.promotion_metrics: dict[str, object] = {}

        def get_peers_list_ro(self) -> list[object]:
            return []

        def get_peers_ro(self) -> dict[str, object]:
            return {}

        def get_metrics_summary(self, hours: int = 1) -> dict[str, object]:
            return {}

        def _get_ai_service_path(self) -> str:
            return str(self._root)

    elo_db.chmod(0o444)
    try:
        resp = asyncio.run(_DummyMetrics(tmp_path).handle_metrics_prometheus(SimpleNamespace()))
    finally:
        elo_db.chmod(0o644)

    assert resp.status == 200
    assert 'ringrift_best_elo{board_type="hex8",num_players="2",model="nn_hex8_v1"} 1715.0' in resp.text
    assert 'ringrift_elo_games_played{board_type="hex8",num_players="2",model="nn_hex8_v1"} 20' in resp.text


def test_sync_planner_count_sqlite_games_reads_readonly_db(tmp_path: Path) -> None:
    db_path = tmp_path / "canonical_hex8_2p.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g1')")
        conn.execute("INSERT INTO games VALUES ('g2')")
        conn.commit()
    finally:
        conn.close()

    planner = SyncPlanner.__new__(SyncPlanner)
    db_path.chmod(0o444)
    try:
        count = planner._count_sqlite_games(db_path)
    finally:
        db_path.chmod(0o644)

    assert count == 2


def test_data_sync_coordinator_scan_owc_local_reads_readonly_db(tmp_path: Path) -> None:
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)
    db_path = games_dir / "canonical_hex8_2p.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, status TEXT)")
        conn.execute("INSERT INTO games VALUES ('g1', 'completed')")
        conn.execute("INSERT INTO games VALUES ('g2', 'completed')")
        conn.commit()
    finally:
        conn.close()

    coordinator = DataSyncCoordinator.__new__(DataSyncCoordinator)
    db_path.chmod(0o444)
    try:
        result = coordinator._scan_owc_local(str(tmp_path))
    finally:
        db_path.chmod(0o644)

    assert result["total_games"] == 2
    assert result["games_by_config"] == {"hex8_2p": 2}
