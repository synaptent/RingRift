"""Regression tests for EloSyncManager recalculation of 3P/4P whole rows, shared-DB draws, and mixed timestamps (EXT24-RR-02)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

from app.tournament.elo_sync_manager import EloSyncManager
from app.tournament.unified_elo_db import EloDatabase
from app.training.elo_service import EloService


def _ratings_by_id(db_path: Path) -> dict[str, tuple[float, int, int, int, int]]:
    conn = sqlite3.connect(db_path)
    try:
        return {
            row[0]: (row[1], row[2], row[3], row[4], row[5])
            for row in conn.execute(
                "SELECT participant_id, rating, games_played, wins, losses, draws FROM elo_ratings"
            )
        }
    finally:
        conn.close()


def test_recalculate_rates_whole_3p_and_4p_matches_including_seat3_winner(tmp_path: Path) -> None:
    """Whole 3P/4P rows written by EloDatabase must rate every seat (even when seat 3/4 wins)."""
    db_path = tmp_path / "elo_3p.db"
    edb = EloDatabase(db_path)
    edb.record_match_and_update(
        ["m1", "m2", "m3"],
        [2, 1, 0],  # m3 won, m2 second, m1 third
        "square8",
        3,
        "t1",
        game_id="g-3p-seat3-win",
    )
    edb.close()

    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="test", sync_interval=60)

    conn = sqlite3.connect(db_path)
    try:
        assert mgr._recalculate_ratings_from_history_sync(conn) is True
    finally:
        conn.close()

    rows = _ratings_by_id(db_path)
    assert set(rows) == {"m1", "m2", "m3"}
    # In a 3-player game each seat plays 2 pairings: m3 (2-0), m2 (1-1), m1 (0-2)
    assert rows["m3"][1:] == (2, 2, 0, 0)
    assert rows["m2"][1:] == (2, 1, 1, 0)
    assert rows["m1"][1:] == (2, 0, 2, 0)
    assert rows["m3"][0] > rows["m2"][0] > rows["m1"][0]


def test_recalculate_preserves_preexisting_elo_service_draws_in_shared_db(tmp_path: Path) -> None:
    """Pre-existing EloService TEXT-id 2P draws must not be dropped after EloDatabase adds pair columns."""
    db_path = tmp_path / "shared.db"
    svc = EloService(db_path=db_path, enforce_single_writer=False, use_raft=False)
    svc.record_match("alpha", "beta", "alpha", "square8", 2, tournament_id="t1")
    svc.record_match("alpha", "gamma", None, "square8", 2, tournament_id="t1")

    # Shared DB schema after EloDatabase migration adds pair columns to an EloService DB:
    # pre-existing EloService TEXT-id rows retain NULL participant_a/b/winner/rankings.
    conn = sqlite3.connect(db_path)
    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(match_history)")}
    for col in ("participant_a", "participant_b", "winner", "rankings"):
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE match_history ADD COLUMN {col} TEXT")
    conn.execute(
        "UPDATE match_history SET participant_a = NULL, participant_b = NULL, "
        "winner = NULL, rankings = NULL WHERE winner_id IS NULL"
    )
    conn.commit()

    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="test", sync_interval=60)

    try:
        assert mgr._recalculate_ratings_from_history_sync(conn) is True
    finally:
        conn.close()

    rows = _ratings_by_id(db_path)
    assert set(rows) == {"alpha", "beta", "gamma"}
    assert rows["gamma"][1:] == (1, 0, 0, 1)
    assert rows["alpha"][1:] == (2, 1, 0, 1)


def test_recalculate_orders_mixed_iso_and_epoch_timestamps_chronologically(tmp_path: Path) -> None:
    """Mixed ISO text and numeric epoch timestamps must replay in true chronological order."""
    def _run_with_timestamps(
        ts1: float | str, ts2: float | str, path: Path
    ) -> dict[str, tuple[float, int, int, int, int]]:
        conn = sqlite3.connect(path)
        conn.executescript("""
            CREATE TABLE match_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_a TEXT, participant_b TEXT, winner TEXT,
                board_type TEXT NOT NULL, num_players INTEGER NOT NULL,
                timestamp TEXT NOT NULL, participant_ids TEXT, winner_id TEXT, rankings TEXT
            );
            CREATE TABLE elo_ratings (
                participant_id TEXT NOT NULL, board_type TEXT NOT NULL, num_players INTEGER NOT NULL,
                rating REAL, peak_rating REAL, games_played INTEGER, wins INTEGER, losses INTEGER,
                draws INTEGER, rating_deviation REAL, last_update REAL,
                PRIMARY KEY (participant_id, board_type, num_players)
            );
        """)
        # Match 1 (earlier): alpha beats beta (alpha rises, beta falls)
        # Match 2 (later): alpha beats gamma (higher-rated alpha gains less from gamma)
        conn.execute(
            "INSERT INTO match_history (participant_a, participant_b, winner, board_type, num_players, timestamp, participant_ids) "
            "VALUES (?, ?, ?, 'square8', 2, ?, ?)",
            ("alpha", "beta", "alpha", ts1, json.dumps(["alpha", "beta"])),
        )
        conn.execute(
            "INSERT INTO match_history (participant_a, participant_b, winner, board_type, num_players, timestamp, participant_ids) "
            "VALUES (?, ?, ?, 'square8', 2, ?, ?)",
            ("alpha", "gamma", "alpha", ts2, json.dumps(["alpha", "gamma"])),
        )
        conn.commit()
        with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", path.with_suffix(".state.json")):
            mgr = EloSyncManager(db_path=path, coordinator_host="test", sync_interval=60)
        try:
            assert mgr._recalculate_ratings_from_history_sync(conn) is True
        finally:
            conn.close()
        return _ratings_by_id(path)

    # 2026-01-01T00:00:00Z = 1767225600; 2026-01-02T00:00:00Z = 1767312000.
    # Lexicographically "2026-..." > "1767312000", so SQL ORDER BY timestamp puts ISO AFTER numeric!
    mixed = _run_with_timestamps("2026-01-01T00:00:00Z", 1767312000.0, tmp_path / "mixed.db")
    canonical = _run_with_timestamps(1767225600.0, 1767312000.0, tmp_path / "canonical.db")
    assert mixed["beta"][0] == canonical["beta"][0]
    assert mixed["gamma"][0] == canonical["gamma"][0]
    assert mixed["alpha"][0] == canonical["alpha"][0]
