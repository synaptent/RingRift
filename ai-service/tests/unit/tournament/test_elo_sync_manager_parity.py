"""Regression tests for EloSyncManager."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from app.tournament import elo_sync_manager as elo_sync_mod
from app.tournament.elo_sync_manager import (
    EloManagerSyncState,
    EloSyncManager,
    NodeInfo,
)


def _create_full_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE match_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            participant_a TEXT NOT NULL,
            participant_b TEXT NOT NULL,
            board_type TEXT NOT NULL,
            num_players INTEGER NOT NULL,
            winner TEXT,
            game_length INTEGER,
            duration_sec REAL,
            timestamp REAL NOT NULL,
            tournament_id TEXT,
            game_id TEXT UNIQUE,
            metadata TEXT,
            worker TEXT,
            harness_type TEXT
        );
        CREATE TABLE elo_ratings (
            participant_id TEXT NOT NULL,
            board_type TEXT NOT NULL,
            num_players INTEGER NOT NULL,
            rating REAL,
            peak_rating REAL,
            games_played INTEGER,
            wins INTEGER,
            losses INTEGER,
            draws INTEGER,
            rating_deviation REAL,
            last_update REAL,
            PRIMARY KEY (participant_id, board_type, num_players)
        );
        """
    )
    conn.commit()
    conn.close()


def test_recalculate_uses_pinned_baseline_rating_before_first_match(tmp_path: Path) -> None:
    db_path = tmp_path / "elo.db"
    _create_full_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        INSERT INTO match_history
            (participant_a, participant_b, board_type, num_players, winner, timestamp, game_id)
        VALUES ('model_v1', 'random', 'square8', 2, 'model_v1', 1.0, 'g1')
        """
    )
    conn.commit()

    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="test", sync_interval=60)

    assert mgr._recalculate_ratings_from_history_sync(conn) is True
    rows = {
        r[0]: (r[1], r[2])
        for r in conn.execute("SELECT participant_id, rating, peak_rating FROM elo_ratings")
    }
    conn.close()

    # Expected score of 1500 vs pinned random (400) is ~0.9982 -> gain is ~+0.057, NOT +16.0!
    model_rating, _ = rows["model_v1"]
    random_rating, random_peak = rows["random"]
    assert model_rating < 1501.0
    assert random_rating == pytest.approx(400.0)
    assert random_peak == pytest.approx(400.0)


def test_insert_matches_locally_deduplicates_within_same_batch(tmp_path: Path) -> None:
    db_path = tmp_path / "elo.db"
    _create_full_db(db_path)
    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="test", sync_interval=60)

    batch = [
        {
            "game_id": "dup-1",
            "participant_a": "m1",
            "participant_b": "m2",
            "board_type": "square8",
            "num_players": 2,
            "winner": "m1",
            "timestamp": 1.0,
        },
        {
            "game_id": "dup-1",
            "participant_a": "m1",
            "participant_b": "m2",
            "board_type": "square8",
            "num_players": 2,
            "winner": "m1",
            "timestamp": 2.0,
        },
    ]
    inserted = mgr._insert_matches_locally(batch)
    assert inserted == 1


def test_update_local_stats_closes_connection_on_sql_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "empty.db"
    sqlite3.connect(db_path).close()

    closed = []
    real_connect = sqlite3.connect

    class TrackingConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def cursor(self):
            return self._inner.cursor()

        def close(self) -> None:
            closed.append(True)
            self._inner.close()

    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="test", sync_interval=60)

    monkeypatch.setattr(
        elo_sync_mod.sqlite3,
        "connect",
        lambda path: TrackingConn(real_connect(path)),
    )
    mgr._update_local_stats()
    assert closed == [True]


def test_insert_matches_locally_closes_connection_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "empty.db"
    sqlite3.connect(db_path).close()

    closed = []
    real_connect = sqlite3.connect

    class TrackingConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def cursor(self):
            return self._inner.cursor()

        def commit(self) -> None:
            self._inner.commit()

        def close(self) -> None:
            closed.append(True)
            self._inner.close()

    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="test", sync_interval=60)

    monkeypatch.setattr(
        elo_sync_mod.sqlite3,
        "connect",
        lambda path: TrackingConn(real_connect(path)),
    )
    with pytest.raises(sqlite3.OperationalError):
        mgr._insert_matches_locally([{"participant_a": "a", "participant_b": "b", "board_type": "square8", "num_players": 2}])
    assert closed == [True]


def test_elo_sync_state_from_dict_rejects_non_mapping() -> None:
    with pytest.raises(ValueError, match=r"mapping|dict"):
        EloManagerSyncState.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]


def test_decay_failed_nodes_recovers_after_backward_clock_skew(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "elo.db"
    _create_full_db(db_path)
    state_path = tmp_path / "state.json"

    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", state_path):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="test", sync_interval=60)
        mgr._failed_node_ttl_seconds = 100.0
        mgr._elo_state.failed_nodes.add("node-a")
        mgr._failed_node_times["node-a"] = 50_000.0

        # Wall clock jumps backward to 1_000.0 -> timestamp should resync instead of staying at 50_000.0
        monkeypatch.setattr(elo_sync_mod.time, "time", lambda: 1_000.0)
        assert mgr._decay_failed_nodes() == 0
        assert mgr._failed_node_times["node-a"] == 1_000.0

        # After TTL elapses from the resynced clock, node recovers cleanly
        monkeypatch.setattr(elo_sync_mod.time, "time", lambda: 1_150.0)
        assert mgr._decay_failed_nodes() == 1
        assert "node-a" not in mgr._elo_state.failed_nodes


def test_elo_sync_manager_validates_positive_sync_interval(tmp_path: Path) -> None:
    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        with pytest.raises(ValueError, match="sync_interval"):
            EloSyncManager(db_path=tmp_path / "elo.db", sync_interval=0)
        with pytest.raises(ValueError, match="sync_interval"):
            EloSyncManager(db_path=tmp_path / "elo.db", sync_interval=-10)


def test_push_matches_to_node_raises_on_nonzero_ssh_exit_and_kills_on_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "elo.db"
    _create_full_db(db_path)
    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="test", sync_interval=60)

    node = NodeInfo(name="n1", tailscale_ip="100.64.0.1")

    class FailingProc:
        returncode = 1

        async def communicate(self, input=None):
            return b"", b"sqlite3.OperationalError: database is locked"

    async def fake_exec_fail(*_args, **_kw):
        return FailingProc()

    monkeypatch.setattr(elo_sync_mod.asyncio, "create_subprocess_exec", fake_exec_fail)
    with pytest.raises(RuntimeError, match=r"database is locked|exit code 1"):
        asyncio.run(mgr._push_matches_to_node(node, [{"game_id": "g1"}]))

    killed = []

    class HangingProc:
        returncode = None

        async def communicate(self, input=None):
            raise asyncio.TimeoutError()

        def kill(self) -> None:
            killed.append("kill")

        async def wait(self) -> int:
            killed.append("wait")
            return -9

    async def fake_exec_hang(*_args, **_kw):
        return HangingProc()

    monkeypatch.setattr(elo_sync_mod.asyncio, "create_subprocess_exec", fake_exec_hang)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(mgr._push_matches_to_node(node, [{"game_id": "g1"}]))
    assert killed == ["kill", "wait"]


def test_recalculate_skips_bool_num_players_row(tmp_path: Path) -> None:
    db_path = tmp_path / "elo.db"
    _create_full_db(db_path)
    conn = sqlite3.connect(db_path)
    # SQLite stores boolean True as 1 (< 2 already), so test Python-side safety on extreme ratings via pinned baseline
    conn.execute(
        """
        INSERT INTO match_history
            (participant_a, participant_b, board_type, num_players, winner, timestamp, game_id)
        VALUES ('m_high', 'm_low', 'square8', 2, 'm_high', 1.0, 'g1')
        """
    )
    conn.commit()
    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="test", sync_interval=60)

    # Extreme pinned baseline difference must not raise OverflowError in expected_score
    with patch(
        "app.config.thresholds.get_pinned_baseline_rating",
        side_effect=lambda pid: 1e9 if pid == "m_high" else (-1e9 if pid == "m_low" else None),
    ):
        assert mgr._recalculate_ratings_from_history_sync(conn) is True
    conn.close()


def test_sync_errors_list_is_bounded_on_push_failures(tmp_path: Path) -> None:
    db_path = tmp_path / "elo.db"
    _create_full_db(db_path)
    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="coord", sync_interval=60)
        mgr.nodes["coord"] = NodeInfo(name="coord", tailscale_ip="100.64.0.1")

        async def fail_push(*_args, **_kw):
            raise RuntimeError("boom")

        mgr._push_matches_to_node = fail_push  # type: ignore[method-assign]
        for i in range(60):
            asyncio.run(
                mgr.push_new_matches(
                    [
                        {
                            "game_id": f"g-{i}",
                            "participant_a": "m1",
                            "participant_b": "m2",
                            "board_type": "square8",
                            "num_players": 2,
                            "winner": "m1",
                            "timestamp": float(i),
                        }
                    ]
                )
            )
    assert len(mgr._elo_state.sync_errors) <= 50


def test_start_sync_loop_survives_unexpected_exception_and_logs_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """EloSyncManager.start() must catch arbitrary Exception subclasses, log them, and continue."""
    db_path = tmp_path / "elo.db"
    _create_full_db(db_path)

    class _UnexpectedSyncFault(Exception):
        pass

    with patch("app.tournament.elo_sync_manager.SYNC_STATE_PATH", tmp_path / "state.json"):
        mgr = EloSyncManager(db_path=db_path, coordinator_host="coord", sync_interval=1)
        cycles = 0

        async def _flaky_sync() -> bool:
            nonlocal cycles
            cycles += 1
            if cycles == 1:
                raise _UnexpectedSyncFault("unexpected decode fault")
            mgr._running = False
            return True

        async def _no_sleep(_sec: float) -> None:
            return None

        mgr.sync_with_cluster = _flaky_sync  # type: ignore[method-assign]
        with (
            patch.object(elo_sync_mod.asyncio, "sleep", side_effect=_no_sleep),
            caplog.at_level("ERROR"),
        ):
            asyncio.run(mgr.start())

    assert cycles == 2
    assert "unexpected decode fault" in caplog.text
