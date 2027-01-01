"""Regression tests for read-only SQLite handling in queue_strategies mixins."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.coordination.queue_strategies.population_health import (
    QueuePopulationHealthMixin,
)
from app.coordination.queue_strategies.population_state import (
    QueuePopulationStateMixin,
)


class _DummyHealthPopulator(QueuePopulationHealthMixin):
    def __init__(self, db_path: Path) -> None:
        self._work_queue = SimpleNamespace(db_path=db_path)


class _DummyTarget:
    def __init__(self, config_key: str) -> None:
        self.config_key = config_key
        self.current_best_elo = 1500.0
        self.best_model_id: str | None = None
        self.games_played = 0
        self.target_met = False
        self.recorded_elos: list[float] = []

    def record_elo(self, elo: float) -> None:
        self.recorded_elos.append(elo)


class _DummyStatePopulator(QueuePopulationStateMixin):
    def __init__(self, elo_db_path: Path) -> None:
        self._elo_db_path = elo_db_path
        self._targets = {"hex8_2p": _DummyTarget("hex8_2p")}


def _create_work_queue_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE work_items (
                work_id TEXT PRIMARY KEY,
                work_type TEXT NOT NULL,
                status TEXT NOT NULL,
                config TEXT NOT NULL,
                created_at REAL NOT NULL,
                timeout_seconds REAL NOT NULL,
                max_attempts INTEGER NOT NULL
            )
            """
        )
        now = time.time()
        conn.execute(
            "INSERT INTO work_items VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("w1", "selfplay", "pending", '{"board_type": "hex8", "num_players": 2}', now, 600.0, 3),
        )
        conn.execute(
            "INSERT INTO work_items VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("w2", "tournament", "pending", '{"board_type": "hex8", "num_players": 2}', now, 600.0, 3),
        )
        conn.commit()
    finally:
        conn.close()


def _create_elo_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                rating REAL NOT NULL,
                games_played INTEGER NOT NULL,
                archived_at REAL
            )
            """
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, ?)",
            ("model_v1:gumbel_mcts:default", "hex8", 2, 1680.0, 42, None),
        )
        conn.commit()
    finally:
        conn.close()


def test_population_health_does_not_create_missing_work_queue_db(tmp_path: Path) -> None:
    """Missing work_queue DB must return empty counts without creating an empty file."""
    missing_db = tmp_path / "missing_work_queue.db"
    populator = _DummyHealthPopulator(missing_db)

    assert populator.get_pending_by_type() == {}
    assert not missing_db.exists()

    assert populator._get_pending_tournament_by_config() == {}
    assert not missing_db.exists()


def test_queue_strategies_preserve_wal_beside_empty_db(tmp_path: Path) -> None:
    """Read-only queue and Elo queries must never delete a -wal file beside a 0-byte DB."""
    wq_db = tmp_path / "work_queue.db"
    wq_wal = Path(f"{wq_db}-wal")
    wq_db.write_bytes(b"")
    wq_wal_bytes = b"pending-work-queue-wal-frames"
    wq_wal.write_bytes(wq_wal_bytes)

    health_populator = _DummyHealthPopulator(wq_db)
    assert health_populator.get_pending_by_type() == {}
    assert wq_wal.exists()
    assert wq_wal.read_bytes() == wq_wal_bytes

    assert health_populator._get_pending_tournament_by_config() == {}
    assert wq_wal.exists()
    assert wq_wal.read_bytes() == wq_wal_bytes

    elo_db = tmp_path / "unified_elo.db"
    elo_wal = Path(f"{elo_db}-wal")
    elo_db.write_bytes(b"")
    elo_wal_bytes = b"pending-elo-wal-frames"
    elo_wal.write_bytes(elo_wal_bytes)

    state_populator = _DummyStatePopulator(elo_db)
    state_populator._load_existing_elo()
    assert elo_wal.exists()
    assert elo_wal.read_bytes() == elo_wal_bytes


def test_queue_strategies_close_sqlite_connections(tmp_path: Path) -> None:
    """SQLite connections opened by queue_strategies must be closed immediately after reads."""
    wq_db = tmp_path / "work_queue.db"
    _create_work_queue_db(wq_db)
    elo_db = tmp_path / "unified_elo.db"
    _create_elo_db(elo_db)

    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    health_populator = _DummyHealthPopulator(wq_db)
    state_populator = _DummyStatePopulator(elo_db)

    with patch("sqlite3.connect", side_effect=_recording_connect):
        assert health_populator.get_pending_by_type() == {"selfplay": 1, "tournament": 1}
        assert health_populator._get_pending_tournament_by_config() == {"hex8_2p": 1}
        state_populator._load_existing_elo()

    assert state_populator._targets["hex8_2p"].current_best_elo == 1680.0
    assert state_populator._targets["hex8_2p"].best_model_id == "model_v1:gumbel_mcts:default"
    assert len(opened) >= 3
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            conn.execute("SELECT 1")


def test_queue_strategies_recover_delete_mode_hot_journal(tmp_path: Path) -> None:
    """Read-only Elo loading must still read a DELETE-mode DB with a crashed hot -journal."""
    elo_db = tmp_path / "hot_elo.db"
    journal_path = Path(f"{elo_db}-journal")

    helper = (
        "import os, sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
        "conn.execute('PRAGMA journal_mode=DELETE')\n"
        "conn.execute('CREATE TABLE elo_ratings ("
        "participant_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
        "rating REAL, games_played INTEGER, archived_at REAL)')\n"
        "conn.execute(\"INSERT INTO elo_ratings VALUES ('committed:gumbel_mcts:x', 'hex8', 2, 1625.0, 30, NULL)\")\n"
        "conn.execute('BEGIN IMMEDIATE')\n"
        "conn.execute(\"INSERT INTO elo_ratings VALUES ('uncommitted:gumbel_mcts:x', 'hex8', 2, 1999.0, 50, NULL)\")\n"
        "os._exit(0)\n"
    )
    proc = subprocess.run([sys.executable, "-c", helper, str(elo_db)], check=False)
    assert proc.returncode == 0
    assert journal_path.exists() and journal_path.stat().st_size > 0

    state_populator = _DummyStatePopulator(elo_db)
    state_populator._load_existing_elo()
    assert state_populator._targets["hex8_2p"].best_model_id == "committed:gumbel_mcts:x"
    assert state_populator._targets["hex8_2p"].current_best_elo == 1625.0
