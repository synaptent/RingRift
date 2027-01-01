"""Regression tests for read_only=True p2p_db_connection calls in P2P managers and loops."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from scripts.p2p.managers.analytics_cache_manager import AnalyticsCacheManager
from scripts.p2p.managers.data_pipeline_manager import DataPipelineManager
from scripts.p2p.managers.training_coordinator import TrainingCoordinator


def test_analytics_cache_manager_reads_readonly_elo_history_and_rollback_db(tmp_path: Path) -> None:
    elo_db = tmp_path / "unified_elo.db"
    now = time.time()
    conn = sqlite3.connect(elo_db)
    try:
        conn.execute(
            """
            CREATE TABLE rating_history (
                board_type TEXT,
                num_players INTEGER,
                participant_id TEXT,
                rating REAL,
                timestamp REAL
            )
            """
        )
        conn.execute(
            "INSERT INTO rating_history VALUES ('hex8', 2, 'nn_hex8_v1', 1710.0, ?)",
            (now - 30.0,),
        )
        conn.commit()
    finally:
        conn.close()

    mgr = AnalyticsCacheManager.__new__(AnalyticsCacheManager)
    elo_db.chmod(0o444)
    try:
        history = mgr._get_elo_history_sync(elo_db, now - 3600.0)
        rollback = mgr._get_rollback_elo_data_sync(elo_db)
    finally:
        elo_db.chmod(0o644)

    assert history["hex8_2p"]["ratings"] == [1710.0]
    assert rollback["hex8_2p"][0]["model"] == "nn_hex8_v1"
    assert rollback["hex8_2p"][0]["rating"] == 1710.0


def test_data_pipeline_manager_counts_readonly_game_db(tmp_path: Path) -> None:
    selfplay_dir = tmp_path / "selfplay" / "run1"
    selfplay_dir.mkdir(parents=True)
    db_path = selfplay_dir / "games.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g1')")
        conn.execute("INSERT INTO games VALUES ('g2')")
        conn.commit()
    finally:
        conn.close()

    mgr = DataPipelineManager.__new__(DataPipelineManager)
    db_path.chmod(0o444)
    try:
        count = mgr.get_db_game_count_sync(db_path)
    finally:
        db_path.chmod(0o644)

    assert count == 2


def test_training_coordinator_reads_readonly_elo_db_for_median_and_model_path(tmp_path: Path) -> None:
    ai_dir = tmp_path / "ai-service"
    (ai_dir / "data").mkdir(parents=True)
    elo_db = ai_dir / "data" / "unified_elo.db"
    conn = sqlite3.connect(elo_db)
    try:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                archived_at REAL
            )
            """
        )
        conn.execute("CREATE TABLE participants (participant_id TEXT, model_path TEXT)")
        conn.executemany(
            "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?)",
            [
                ("p_low", "hex8", 2, 1400.0, None),
                ("p_mid", "hex8", 2, 1550.0, None),
                ("p_high", "hex8", 2, 1700.0, None),
            ],
        )
        conn.execute("INSERT INTO participants VALUES ('p_mid', 'models/canonical_hex8_2p.pth')")
        conn.commit()
    finally:
        conn.close()

    coord = TrainingCoordinator.__new__(TrainingCoordinator)
    coord.ringrift_path = tmp_path
    elo_db.chmod(0o444)
    try:
        median = coord._get_median_model("hex8_2p")
        model_path = coord._get_model_path_from_participant("p_mid", "hex8_2p")
    finally:
        elo_db.chmod(0o644)

    assert median == "p_mid"
    assert model_path == str(ai_dir / "models/canonical_hex8_2p.pth")
