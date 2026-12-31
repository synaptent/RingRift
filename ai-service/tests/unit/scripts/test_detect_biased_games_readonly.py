"""Regression tests for read-only/closing SQLite and dry-run safety in detect_biased_games.py."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import detect_biased_games


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(detect_biased_games.sqlite3, "connect", _tracking_connect)
    monkeypatch.setattr(sqlite_utils.sqlite3, "connect", _tracking_connect)
    return opened


def test_detect_biased_games_dry_run_is_readonly_and_apply_quarantines_exact_games(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "selfplay.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE games (
            game_id TEXT,
            engine_mode TEXT,
            board_type TEXT,
            num_players INTEGER,
            game_status TEXT,
            winner INTEGER
        )
        """
    )
    conn.executemany(
        "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("h1", "heuristic-only", "hex8", 2, "completed", 2),
            ("h2", "heuristic-only", "hex8", 2, "completed", 2),
            ("g1", "gumbel-mcts", "hex8", 2, "completed", 1),
            ("g2", "gumbel-mcts", "hex8", 2, "completed", 2),
        ],
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch)

    # Positive control: scan returns exact per-engine counts
    scanned = detect_biased_games.scan_database(str(db_path))
    assert scanned["heuristic-only"]["hex8_2p"] == {"p1": 0, "p2": 2, "other": 0, "total": 2}
    assert scanned["gumbel-mcts"]["hex8_2p"] == {"p1": 1, "p2": 1, "other": 0, "total": 2}

    # Dry-run MUST NOT mutate schema (must NOT add excluded_from_training column)
    dry_res = detect_biased_games.quarantine_by_engine(str(db_path), "heuristic-only", dry_run=True)
    assert dry_res["games_to_quarantine"] == 2
    assert dry_res["dry_run"] is True
    verify_before = detect_biased_games.verify_database(str(db_path))
    assert verify_before == {"error": "no excluded_from_training column"}

    # Positive control: apply (dry_run=False) adds column and quarantines exact 2 heuristic-only games
    apply_res = detect_biased_games.quarantine_by_engine(str(db_path), "heuristic-only", dry_run=False)
    assert apply_res["games_quarantined"] == 2
    verify_after = detect_biased_games.verify_database(str(db_path))
    assert verify_after["heuristic-only"] == {"active": 0, "quarantined": 2}
    assert verify_after["gumbel-mcts"] == {"active": 2, "quarantined": 0}

    assert len(opened) == 5
    assert all(c.closed_by_caller for c in opened)

    # Negative control: empty DB beside pending -wal preserves -wal across scan/dry-run/verify
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-bias-wal")

    scan_err = detect_biased_games.scan_database(str(empty_db))
    assert "error" in scan_err
    with pytest.raises(sqlite3.OperationalError):
        detect_biased_games.quarantine_by_engine(str(empty_db), "heuristic-only", dry_run=True)
    with pytest.raises(sqlite3.OperationalError):
        detect_biased_games.verify_database(str(empty_db))
    assert wal.exists() and wal.read_bytes() == b"pending-bias-wal"
