"""Regression tests for read-only SQLite and connection closing in quality_analysis, selfplay_campaign_hex8_2p, and hyperparameter_ab_testing.

Verifies:
1. app.coordination.quality_analysis.assess_selfplay_quality() closes its SQLite
   connection deterministically (on success and error) and preserves a pending
   -wal sidecar beside a 0-byte database.
2. scripts.selfplay_campaign_hex8_2p.get_game_count() closes its SQLite
   connection on error and preserves a pending -wal sidecar beside a 0-byte DB.
3. scripts.hyperparameter_ab_testing.get_db_connection() closes the connection
   when schema initialization fails.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from app.coordination import quality_analysis
from app.utils import sqlite_utils
from scripts import hyperparameter_ab_testing, selfplay_campaign_hex8_2p


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass tracking explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(
    monkeypatch: pytest.MonkeyPatch, *modules: Any
) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        if kwargs.get("factory") in (None, sqlite3.Connection):
            kwargs["factory"] = _TrackingConnection
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    for mod in (*modules, sqlite_utils):
        if hasattr(mod, "sqlite3"):
            monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_quality_analysis_closes_connection_and_preserves_pending_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    valid_db = tmp_path / "valid_games.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        """
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            game_status TEXT,
            winner INTEGER,
            termination_reason TEXT,
            total_moves INTEGER,
            created_at REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO games VALUES ('g1', 'complete', 1, 'ring_elimination', 42, 1700000000.0)"
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, quality_analysis)
    result = quality_analysis.assess_selfplay_quality(valid_db, games_count=1)
    assert result.games_assessed == 1
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control: 0-byte DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending_quality.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending_quality.db-wal"
    wal.write_bytes(b"pending-quality-wal")

    err_result = quality_analysis.assess_selfplay_quality(empty_db, games_count=1)
    assert err_result.games_assessed == 0
    assert wal.exists() and wal.read_bytes() == b"pending-quality-wal"


def test_selfplay_campaign_get_game_count_closes_on_error_and_preserves_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Valid DB returns count and closes handle
    valid_db = tmp_path / "valid_campaign.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE games (game_id TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1')")
    conn.execute("INSERT INTO games VALUES ('g2')")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, selfplay_campaign_hex8_2p)
    assert selfplay_campaign_hex8_2p.get_game_count(valid_db) == 2
    assert len(opened) == 1 and opened[0].closed_by_caller

    # 2. Missing games table closes handle cleanly
    broken_db = tmp_path / "broken_campaign.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened.clear()
    assert selfplay_campaign_hex8_2p.get_game_count(broken_db) == 0
    assert len(opened) == 1 and opened[0].closed_by_caller

    # 3. 0-byte DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending_campaign.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending_campaign.db-wal"
    wal.write_bytes(b"pending-campaign-wal")

    assert selfplay_campaign_hex8_2p.get_game_count(empty_db) == 0
    assert wal.exists() and wal.read_bytes() == b"pending-campaign-wal"


def test_selfplay_campaign_cli_status_runs_without_pythonpath_on_empty_data_dir(
    tmp_path: Path,
) -> None:
    real_ai_root = Path(selfplay_campaign_hex8_2p.__file__).resolve().parent.parent
    fake_ai_root = tmp_path / "ai-service"
    (fake_ai_root / "scripts").mkdir(parents=True)
    (fake_ai_root / "data").mkdir(parents=True)
    (fake_ai_root / "app").symlink_to(real_ai_root / "app", target_is_directory=True)
    script_copy = fake_ai_root / "scripts" / "selfplay_campaign_hex8_2p.py"
    shutil.copy2(Path(selfplay_campaign_hex8_2p.__file__), script_copy)

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(script_copy), "--status"],
        cwd=fake_ai_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined
    assert "Hex8 2P Selfplay Campaign Status" in combined
    assert "Current: 0 games" in combined


def test_hyperparameter_ab_testing_get_db_connection_closes_on_init_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed_flags: list[bool] = []

    class _FailingSchemaConn(sqlite3.Connection):
        def executescript(self, sql_script: str) -> sqlite3.Cursor:
            raise sqlite3.OperationalError("simulated schema init failure")

        def close(self) -> None:
            closed_flags.append(True)
            super().close()

    real_connect = sqlite3.connect

    def _connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs["factory"] = _FailingSchemaConn
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(hyperparameter_ab_testing, "EXPERIMENTS_DB", tmp_path / "exp.db")
    monkeypatch.setattr(hyperparameter_ab_testing.sqlite3, "connect", _connect)

    with pytest.raises(sqlite3.OperationalError, match="simulated schema init failure"):
        hyperparameter_ab_testing.get_db_connection()

    assert closed_flags == [True]
