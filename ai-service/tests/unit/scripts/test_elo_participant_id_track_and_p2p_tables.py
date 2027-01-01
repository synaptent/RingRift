"""Regression tests for unified_elo.db participant_id queries in track_elo_improvement and p2p tables handler."""

from __future__ import annotations

import asyncio
import csv
import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

from scripts import track_elo_improvement
from scripts.p2p.handlers.tables import TableHandlersMixin


def _create_unified_elo_db(db_path: Path, *, with_history: bool = True, games_played: int = 20) -> None:
    now = time.time()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT NOT NULL,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                rating REAL NOT NULL,
                games_played INTEGER NOT NULL,
                wins INTEGER NOT NULL,
                losses INTEGER NOT NULL,
                draws INTEGER NOT NULL,
                last_update REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE rating_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_id TEXT NOT NULL,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                rating REAL NOT NULL,
                rating_change REAL,
                games_played INTEGER NOT NULL,
                timestamp REAL NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("nn_hex8_2p_baseline_20251201", "hex8", 2, 1680.5, games_played, 15, 5, 0, now),
                ("nn_hex8_2p_baseline_20251215", "hex8", 2, 1745.0, games_played, 17, 3, 0, now),
                ("random_bot", "hex8", 2, 1200.0, games_played, 2, 18, 0, now),
            ],
        )
        if with_history:
            for idx in range(10):
                conn.execute(
                    "INSERT INTO rating_history (participant_id, board_type, num_players, rating, rating_change, games_played, timestamp) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        "nn_hex8_2p_baseline_20251215",
                        "hex8",
                        2,
                        1600.0 + idx * 15.0,
                        15.0,
                        idx + 1,
                        now - (10 - idx) * 60.0,
                    ),
                )
        conn.commit()
    finally:
        conn.close()


def test_track_elo_improvement_cli_and_export_work_on_unified_participant_id_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    elo_db = data_dir / "unified_elo.db"
    _create_unified_elo_db(elo_db)

    monkeypatch.setattr(track_elo_improvement, "AI_SERVICE_ROOT", tmp_path)

    # Full analytics run on unified schema (participant_id only, no model_id column)
    monkeypatch.setattr(sys, "argv", ["track_elo_improvement.py", "--db", "data/unified_elo.db", "--hours", "24"])
    track_elo_improvement.main()
    out = capsys.readouterr().out
    assert "nn_hex8_2p_baseline_20251215" in out
    assert "1745.0" in out
    assert "Total Models:      3" in out

    # CSV export on unified schema produces non-duplicated rows with board_type/num_players
    out_csv = tmp_path / "history.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        ["track_elo_improvement.py", "--db", "data/unified_elo.db", "--export", str(out_csv)],
    )
    track_elo_improvement.main()
    with open(out_csv, newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["model_id", "rating", "games_played", "timestamp", "board_type", "num_players"]
    assert len(rows) == 11
    assert rows[1][0] == "nn_hex8_2p_baseline_20251215"
    assert rows[1][4] == "hex8"
    assert rows[1][5] == "2"

    # Negative/edge control: DB with <10 games (empty MAX(rating) / empty history) must not crash on None
    sparse_db = data_dir / "sparse_elo.db"
    _create_unified_elo_db(sparse_db, with_history=False, games_played=5)
    monkeypatch.setattr(sys, "argv", ["track_elo_improvement.py", "--db", "data/sparse_elo.db"])
    track_elo_improvement.main()
    sparse_out = capsys.readouterr().out
    assert "Peak Elo:" in sparse_out


def test_p2p_tables_elo_trained_reads_unified_participant_id_and_preserves_pending_wal(
    tmp_path: Path,
) -> None:
    class _DummyHandler(TableHandlersMixin):
        pass

    handler = _DummyHandler()

    # Positive control: unified_elo.db with participant_id only + nn_only filter
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    elo_db = data_dir / "unified_elo.db"
    _create_unified_elo_db(elo_db)

    resp = asyncio.run(handler._handle_elo_table_trained(tmp_path, limit=10, nn_only=True))
    payload = json.loads(resp.text)
    assert isinstance(payload, list) and len(payload) == 2
    assert payload[0]["Model"] == "nn_hex8_2p_baseline_20251215"
    assert payload[0]["Elo"] == 1745.0
    assert payload[1]["Model"] == "nn_hex8_2p_baseline_20251201"

    # Negative control: empty DB beside pending -wal preserves -wal and raises OperationalError
    pending_root = tmp_path / "pending_root"
    (pending_root / "data").mkdir(parents=True)
    empty_db = pending_root / "data" / "unified_elo.db"
    empty_db.write_bytes(b"")
    wal = pending_root / "data" / "unified_elo.db-wal"
    wal.write_bytes(b"pending-p2p-tables-wal")

    with pytest.raises(sqlite3.OperationalError):
        asyncio.run(handler._handle_elo_table_trained(pending_root, limit=10, nn_only=False))
    assert wal.exists() and wal.read_bytes() == b"pending-p2p-tables-wal"
