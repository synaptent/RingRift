"""Regression tests for read-only/closing SQLite handles in monitor_elo, elo_progress, and elo_reconciliation_cli."""

from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import elo_progress, elo_reconciliation_cli, monitor_elo


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch, *modules: Any) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    for mod in (*modules, sqlite_utils):
        if hasattr(mod, "sqlite3"):
            monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_monitor_elo_closes_on_error_preserves_wal_and_returns_expected_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken_elo.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, monitor_elo)
    with pytest.raises(sqlite3.Error):
        monitor_elo.get_elo_data(broken_db)
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Pending -wal beside empty DB must survive both get_elo_data() and get_game_counts()
    elo_dir = tmp_path / "elo"
    elo_dir.mkdir()
    empty_elo = elo_dir / "unified_elo.db"
    empty_elo.write_bytes(b"")
    elo_wal = elo_dir / "unified_elo.db-wal"
    elo_wal.write_bytes(b"pending-mon-elo-wal")

    with pytest.raises(sqlite3.OperationalError):
        monitor_elo.get_elo_data(empty_elo)
    assert elo_wal.exists() and elo_wal.read_bytes() == b"pending-mon-elo-wal"

    sp_dir = tmp_path / "selfplay" / "hex8_2p"
    sp_dir.mkdir(parents=True)
    empty_sp = sp_dir / "pending.db"
    empty_sp.write_bytes(b"")
    sp_wal = sp_dir / "pending.db-wal"
    sp_wal.write_bytes(b"pending-mon-sp-wal")

    valid_sp = sp_dir / "valid.db"
    conn = sqlite3.connect(valid_sp)
    conn.execute("CREATE TABLE games (game_id TEXT, outcome TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1', 'win')")
    conn.commit()
    conn.close()

    opened.clear()
    counts = monitor_elo.get_game_counts(empty_elo)
    assert counts == {"hex8_2p": 1}
    assert sp_wal.exists() and sp_wal.read_bytes() == b"pending-mon-sp-wal"
    assert len(opened) >= 1 and all(c.closed_by_caller for c in opened)

    # Positive control for get_elo_data
    valid_elo = elo_dir / "valid_elo.db"
    conn = sqlite3.connect(valid_elo)
    conn.execute(
        "CREATE TABLE elo_ratings (participant_id TEXT, board_type TEXT, num_players INTEGER, rating REAL, games_played INTEGER)"
    )
    conn.execute("INSERT INTO elo_ratings VALUES ('canonical_hex8_2p', 'hex8', 2, 1680.0, 30)")
    conn.commit()
    conn.close()

    opened.clear()
    data = monitor_elo.get_elo_data(valid_elo)
    assert data == {"hex8_2p": {"rating": 1680.0, "games": 30}}
    assert len(opened) == 1 and opened[0].closed_by_caller


def test_elo_progress_print_training_stats_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_db = tmp_path / "training_coordination.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "training_coordination.db-wal"
    wal.write_bytes(b"pending-progress-wal")

    monkeypatch.setattr("app.utils.paths.DATA_DIR", tmp_path)
    with pytest.raises(sqlite3.OperationalError):
        elo_progress.print_training_stats(config_key="hex8_2p", days=7.0)
    assert wal.exists() and wal.read_bytes() == b"pending-progress-wal"

    # Positive control on valid training_coordination.db
    wal.unlink()
    valid_db = tmp_path / "training_coordination.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE training_history ("
        "job_id TEXT, board_type TEXT, num_players INTEGER, node_name TEXT, "
        "started_at REAL, completed_at REAL, status TEXT, final_val_loss REAL, "
        "final_elo REAL, before_elo REAL, epochs_completed INTEGER)"
    )
    now = time.time()
    conn.execute(
        "INSERT INTO training_history VALUES ('j1', 'hex8', 2, 'host-1', ?, ?, 'completed', 0.4, 1560.0, 1520.0, 5)",
        (now - 60, now),
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch)
    elo_progress.print_training_stats(config_key="hex8_2p", days=7.0)
    out = capsys.readouterr().out
    assert "hex8_2p" in out and "host-1" in out
    assert len(opened) == 1 and opened[0].closed_by_caller


def test_elo_reconciliation_cli_status_preserves_wal_and_reports_valid_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_db = tmp_path / "empty_elo.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "empty_elo.db-wal"
    wal.write_bytes(b"pending-recon-wal")

    monkeypatch.setattr(
        elo_reconciliation_cli.EloReconciler,
        "_load_p2p_hosts",
        lambda self: [],
    )
    args = argparse.Namespace(local_db=str(empty_db), json=True)
    rc = elo_reconciliation_cli.cmd_status(args)
    assert rc == 0
    assert wal.exists() and wal.read_bytes() == b"pending-recon-wal"

    valid_db = tmp_path / "valid_elo.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE participants (participant_id TEXT)")
    conn.execute("CREATE TABLE match_history (game_id TEXT)")
    conn.execute("INSERT INTO participants VALUES ('p1')")
    conn.execute("INSERT INTO match_history VALUES ('g1')")
    conn.execute("INSERT INTO match_history VALUES ('g2')")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch)
    capsys.readouterr()
    rc2 = elo_reconciliation_cli.cmd_status(argparse.Namespace(local_db=str(valid_db), json=True))
    assert rc2 == 0
    out = capsys.readouterr().out
    assert '"total_participants": 1' in out
    assert '"total_matches": 2' in out
    assert len(opened) == 1 and opened[0].closed_by_caller
