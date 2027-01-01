"""Regression tests for read-only/closing SQLite handles in distill, benchmark, and cluster scripts."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.models import BoardType
from app.utils import sqlite_utils
from scripts import (
    benchmark_policy,
    distill_cnn_to_nnue,
    run_10hour_cluster_push,
)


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


def test_distill_cnn_to_nnue_extract_games_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "valid.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE games (game_id TEXT, winner INTEGER, total_moves INTEGER, game_status TEXT, board_type TEXT, num_players INTEGER)"
    )
    conn.execute(
        "CREATE TABLE game_initial_state (game_id TEXT, initial_state_json TEXT, compressed INTEGER)"
    )
    conn.execute(
        "CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_type TEXT, player INTEGER, move_json TEXT)"
    )
    conn.execute("INSERT INTO games VALUES ('g1', 1, 20, 'completed', 'square8', 2)")
    conn.execute(
        "INSERT INTO game_moves VALUES ('g1', 0, 'place_ring', 1, ?)",
        (json.dumps({"type": "place_ring", "player": 1, "to": {"x": 0, "y": 0}}),),
    )
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, distill_cnn_to_nnue)
    games = distill_cnn_to_nnue.extract_games_from_db(
        str(valid_db), BoardType.SQUARE8, 2, min_game_length=1
    )
    assert len(games) == 1
    assert games[0]["game_id"] == "g1"
    assert games[0]["winner"] == 1
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error closes connection
    opened.clear()
    with pytest.raises(sqlite3.Error):
        distill_cnn_to_nnue.extract_games_from_db(str(broken_db), BoardType.SQUARE8, 2)
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-distill-wal")

    with pytest.raises(sqlite3.OperationalError):
        distill_cnn_to_nnue.extract_games_from_db(str(empty_db), BoardType.SQUARE8, 2)
    assert wal.exists() and wal.read_bytes() == b"pending-distill-wal"


def test_benchmark_policy_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "valid.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE games (game_id TEXT, winner INTEGER, total_moves INTEGER, game_status TEXT, board_type TEXT, num_players INTEGER)"
    )
    conn.execute(
        "CREATE TABLE game_initial_state (game_id TEXT, initial_state_json TEXT, compressed INTEGER)"
    )
    conn.execute("INSERT INTO games VALUES ('g1', 1, 12, 'completed', 'square8', 2)")
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, benchmark_policy)
    rng = np.random.default_rng(0)
    res = benchmark_policy.benchmark_on_database(
        model=None,  # type: ignore[arg-type]
        db_path=str(valid_db),
        board_type=BoardType.SQUARE8,
        num_players=2,
        max_games=5,
        max_positions=10,
        rng=rng,
    )
    assert res["total_positions"] == 0
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error closes connection
    opened.clear()
    with pytest.raises(sqlite3.Error):
        benchmark_policy.benchmark_on_database(
            model=None,  # type: ignore[arg-type]
            db_path=str(broken_db),
            board_type=BoardType.SQUARE8,
            num_players=2,
            max_games=5,
            max_positions=10,
            rng=rng,
        )
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-benchmark-policy-wal")

    with pytest.raises(sqlite3.OperationalError):
        benchmark_policy.benchmark_on_database(
            model=None,  # type: ignore[arg-type]
            db_path=str(empty_db),
            board_type=BoardType.SQUARE8,
            num_players=2,
            max_games=5,
            max_positions=10,
            rng=rng,
        )
    assert wal.exists() and wal.read_bytes() == b"pending-benchmark-policy-wal"


def test_run_10hour_cluster_push_check_elo_status_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    elo_db = data_dir / "unified_elo.db"
    conn = sqlite3.connect(elo_db)
    conn.execute(
        "CREATE TABLE elo_ratings (board_type TEXT, num_players INTEGER, rating REAL, games_played INTEGER)"
    )
    conn.execute("INSERT INTO elo_ratings VALUES ('hex8', 2, 1850.5, 42)")
    conn.commit()
    conn.close()

    monkeypatch.chdir(tmp_path)
    opened = _install_tracker(monkeypatch, run_10hour_cluster_push)
    status = asyncio.run(run_10hour_cluster_push.check_elo_status())
    assert status == {"hex8_2p": {"elo": 1850.5, "games": 42}}
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error closes connection
    elo_db.unlink()
    conn = sqlite3.connect(elo_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()
    opened.clear()
    with pytest.raises(sqlite3.Error):
        asyncio.run(run_10hour_cluster_push.check_elo_status())
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    elo_db.unlink()
    elo_db.write_bytes(b"")
    wal = data_dir / "unified_elo.db-wal"
    wal.write_bytes(b"pending-cluster-push-wal")

    with pytest.raises(sqlite3.OperationalError):
        asyncio.run(run_10hour_cluster_push.check_elo_status())
    assert wal.exists() and wal.read_bytes() == b"pending-cluster-push-wal"
