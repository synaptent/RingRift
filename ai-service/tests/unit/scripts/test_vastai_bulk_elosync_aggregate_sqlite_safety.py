"""Regression tests for read-only/closing SQLite handles and WAL guards across sync, bulk-gen, Elo-sync, and stats scripts."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    aggregate_games,
    run_bulk_canonical_generation,
    vastai_termination_guard,
)
from scripts.p2p.loops.elo_sync_loop import EloSyncLoop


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


def test_vastai_termination_guard_counts_and_sync_close_handles_and_preserve_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games_dir = tmp_path / "games"
    games_dir.mkdir()

    good_db = games_dir / "good.db"
    conn = sqlite3.connect(good_db)
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
    conn.execute("INSERT INTO games VALUES ('g1')")
    conn.execute("INSERT INTO games VALUES ('g2')")
    conn.commit()
    conn.close()

    broken_db = games_dir / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    empty_db = games_dir / "pending.db"
    empty_db.write_bytes(b"")
    wal = games_dir / "pending.db-wal"
    wal.write_bytes(b"pending-vastai-guard-wal")

    cfg = vastai_termination_guard.GuardConfig(
        instance_id="host-1",
        data_dir=str(games_dir),
        sync_target=str(tmp_path / "dest"),
    )
    guard = vastai_termination_guard.VastaiTerminationGuard(cfg)

    opened = _install_tracker(monkeypatch, vastai_termination_guard)
    assert guard._count_local_games() == 2
    assert guard._count_games_in_db(good_db) == 2
    assert guard._count_games_in_db(broken_db) == 0
    assert guard._count_games_in_db(empty_db) == 0
    assert wal.exists() and wal.read_bytes() == b"pending-vastai-guard-wal"

    # Incremental sync reads game_ids read-only and preserves pending -wal
    async def _fake_sync(_db_path: Path, timeout: int = 120) -> bool:
        return True

    monkeypatch.setattr(guard, "_sync_database", _fake_sync)
    synced = asyncio.run(guard._sync_incremental())
    assert synced == 2
    assert wal.exists() and wal.read_bytes() == b"pending-vastai-guard-wal"
    assert len(opened) >= 6
    assert all(c.closed_by_caller for c in opened)


def test_run_bulk_canonical_generation_get_db_game_count_closes_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_db = tmp_path / "canonical_hex8_2p.db"
    conn = sqlite3.connect(good_db)
    conn.execute("CREATE TABLE games (game_id TEXT, num_players INTEGER)")
    conn.execute("INSERT INTO games VALUES ('g1', 2)")
    conn.execute("INSERT INTO games VALUES ('g2', 3)")
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-bulk-gen-wal")

    opened = _install_tracker(monkeypatch, run_bulk_canonical_generation)
    assert run_bulk_canonical_generation.get_db_game_count(good_db, num_players=2) == 1
    assert run_bulk_canonical_generation.get_db_game_count(good_db) == 2
    with pytest.raises(sqlite3.OperationalError):
        run_bulk_canonical_generation.get_db_game_count(broken_db, num_players=2)
    with pytest.raises(sqlite3.OperationalError):
        run_bulk_canonical_generation.get_db_game_count(empty_db, num_players=2)
    assert wal.exists() and wal.read_bytes() == b"pending-bulk-gen-wal"
    assert len(opened) == 3
    assert all(c.closed_by_caller for c in opened)


def test_elo_sync_loop_reconciliation_preserves_wal_beside_empty_db_and_reconciles_valid_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    elo_db = data_dir / "unified_elo.db"
    elo_db.write_bytes(b"")
    wal = data_dir / "unified_elo.db-wal"
    wal.write_bytes(b"pending-elo-sync-wal")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RINGRIFT_IS_COORDINATOR", "true")
    loop = EloSyncLoop(
        get_elo_sync_manager=lambda: None,
        get_sync_in_progress=lambda: False,
    )
    asyncio.run(loop._reconcile_participant_ids())
    assert wal.exists() and wal.read_bytes() == b"pending-elo-sync-wal"

    # Positive control: valid DB with canonical_ entry is normalized cleanly
    wal.unlink()
    elo_db.unlink()
    conn = sqlite3.connect(elo_db)
    conn.execute(
        "CREATE TABLE elo_ratings (participant_id TEXT, board_type TEXT, num_players INTEGER)"
    )
    conn.execute("INSERT INTO elo_ratings VALUES ('canonical_hex8_2p', 'hex8', 2)")
    conn.commit()
    conn.close()

    loop._last_reconciliation_time = 0.0
    asyncio.run(loop._reconcile_participant_ids())
    with sqlite3.connect(elo_db) as check_conn:
        ids = [row[0] for row in check_conn.execute("SELECT participant_id FROM elo_ratings")]
    assert ids == ["ringrift_best_hex8_2p"]


def test_aggregate_games_closes_connection_on_error_and_imports_valid_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "games"
    data_dir.mkdir()
    db_path = data_dir / "selfplay_stats.db"
    jsonl_path = data_dir / "sample.jsonl"
    jsonl_path.write_text(
        json.dumps({"game_id": "g1", "board_type": "hex8", "num_players": 2, "moves": [], "winner": 1}) + "\n"
    )

    monkeypatch.setattr(aggregate_games, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(aggregate_games, "DB_PATH", str(db_path))

    opened = _install_tracker(monkeypatch, aggregate_games)
    total = aggregate_games.aggregate()
    assert total == 1
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control: error while reading JSONL still closes SQLite handle
    opened.clear()
    bad_path = data_dir / "dir_as_jsonl.jsonl"
    bad_path.mkdir()
    with pytest.raises(IsADirectoryError):
        aggregate_games.aggregate()
    assert len(opened) == 1 and opened[0].closed_by_caller
