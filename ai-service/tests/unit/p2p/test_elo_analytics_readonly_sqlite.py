"""Regression tests for read-only SQLite reads in P2P Elo analytics handler."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

from scripts.p2p.handlers.elo_analytics import EloAnalyticsHandlersMixin


def test_elo_analytics_handle_elo_history_reads_readonly_and_preserves_pending_wal(
    tmp_path: Path,
) -> None:
    class _DummyAnalytics(EloAnalyticsHandlersMixin):
        def __init__(self, root: Path) -> None:
            self._root = root

        def _get_ai_service_path(self) -> str:
            return str(self._root)

    # Positive control: reads 0444 read-only unified rating_history cleanly
    good_root = tmp_path / "good"
    (good_root / "data").mkdir(parents=True)
    good_db = good_root / "data" / "unified_elo.db"
    now = time.time()
    conn = sqlite3.connect(good_db)
    try:
        conn.execute(
            """
            CREATE TABLE rating_history (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                games_played INTEGER,
                timestamp REAL
            )
            """
        )
        conn.execute(
            "INSERT INTO rating_history VALUES ('nn_hex8_v1', 'hex8', 2, 1712.4, 25, ?)",
            (now - 60.0,),
        )
        conn.commit()
    finally:
        conn.close()

    req = SimpleNamespace(query={"config": "hex8_2p", "nn_only": "true", "hours": "24", "limit": "10"})
    good_db.chmod(0o444)
    try:
        resp = asyncio.run(_DummyAnalytics(good_root).handle_elo_history(req))
    finally:
        good_db.chmod(0o644)
    payload = json.loads(resp.text)
    assert len(payload) == 1
    assert payload[0]["model"] == "nn_hex8_v1"
    assert payload[0]["config"] == "hex8_2p"
    assert payload[0]["elo"] == 1712.4

    # Negative control: empty DB beside pending -wal must NOT unlink -wal
    pending_root = tmp_path / "pending"
    (pending_root / "data").mkdir(parents=True)
    empty_db = pending_root / "data" / "unified_elo.db"
    empty_db.write_bytes(b"")
    wal = pending_root / "data" / "unified_elo.db-wal"
    wal.write_bytes(b"pending-elo-analytics-wal")

    resp_empty = asyncio.run(_DummyAnalytics(pending_root).handle_elo_history(req))
    assert json.loads(resp_empty.text) == []
    assert wal.exists() and wal.read_bytes() == b"pending-elo-analytics-wal"
