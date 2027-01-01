"""Tests for explicit SQLite transaction rollback in distributed_gauntlet and model_culling."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path

import pytest

from app.tournament import distributed_gauntlet, model_culling


class _TrackingConnection(sqlite3.Connection):
    """Real SQLite connection that records whether a transaction was open at close()."""

    in_transaction_at_close: bool = False

    def close(self) -> None:
        self.in_transaction_at_close = self.in_transaction
        super().close()


def _install_tracking_connect(monkeypatch: pytest.MonkeyPatch, module) -> list[_TrackingConnection]:
    created: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args, **kwargs):
        kwargs["factory"] = _TrackingConnection
        conn = real_connect(*args, **kwargs)
        created.append(conn)
        return conn

    monkeypatch.setattr(module.sqlite3, "connect", _tracking_connect)
    return created


def test_distributed_gauntlet_aggregate_results_rolls_back_on_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_aggregate_results must roll back explicitly if inserting a second model result fails."""
    db_path = tmp_path / "elo.db"
    gauntlet = distributed_gauntlet.DistributedNNGauntlet(elo_db_path=db_path, model_dir=tmp_path)
    gauntlet._init_gauntlet_tables()

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TRIGGER abort_second_result
            BEFORE INSERT ON gauntlet_results
            WHEN NEW.model_id = 'm_bad'
            BEGIN
                SELECT RAISE(ABORT, 'simulated insert failure');
            END
            """
        )
        conn.commit()

    gauntlet._current_run = distributed_gauntlet.GauntletResult(
        run_id="run-1", config_key="square8_2p", started_at=time.time()
    )
    results = [
        distributed_gauntlet.DistributedGameResult(
            task_id="t1",
            model_id="m_good",
            baseline_id="random",
            model_won=True,
            baseline_won=False,
            draw=False,
            game_length=20,
            duration_sec=1.0,
        ),
        distributed_gauntlet.DistributedGameResult(
            task_id="t2",
            model_id="m_bad",
            baseline_id="random",
            model_won=True,
            baseline_won=False,
            draw=False,
            game_length=20,
            duration_sec=1.0,
        ),
    ]

    created = _install_tracking_connect(monkeypatch, distributed_gauntlet)
    with pytest.raises(sqlite3.IntegrityError, match="simulated insert failure"):
        gauntlet._aggregate_results(results)

    assert len(created) == 1
    assert created[0].in_transaction_at_close is False
    with sqlite3.connect(db_path) as check:
        assert check.execute("SELECT COUNT(*) FROM gauntlet_results").fetchone()[0] == 0


def test_distributed_gauntlet_update_elo_rolls_back_on_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_update_elo_from_results must roll back explicitly if a second model UPDATE fails."""
    db_path = tmp_path / "elo.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                games_played INTEGER,
                wins INTEGER,
                losses INTEGER,
                draws INTEGER,
                peak_rating REAL,
                last_update REAL
            )
            """
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES ('m_good', 'square8', 2, 1500.0, 0, 0, 0, 0, 1500.0, 0.0)"
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES ('m_bad', 'square8', 2, 1500.0, 0, 0, 0, 0, 1500.0, 0.0)"
        )
        conn.execute(
            """
            CREATE TRIGGER abort_bad_model_update
            BEFORE UPDATE ON elo_ratings
            WHEN NEW.participant_id = 'm_bad'
            BEGIN
                SELECT RAISE(ABORT, 'simulated elo update failure');
            END
            """
        )
        conn.commit()

    gauntlet = distributed_gauntlet.DistributedNNGauntlet(elo_db_path=db_path, model_dir=tmp_path)
    results = [
        distributed_gauntlet.DistributedGameResult(
            task_id="t1",
            model_id="m_good",
            baseline_id="baseline_random",
            model_won=True,
            baseline_won=False,
            draw=False,
            game_length=20,
            duration_sec=1.0,
        ),
        distributed_gauntlet.DistributedGameResult(
            task_id="t2",
            model_id="m_bad",
            baseline_id="baseline_random",
            model_won=True,
            baseline_won=False,
            draw=False,
            game_length=20,
            duration_sec=1.0,
        ),
    ]

    created = _install_tracking_connect(monkeypatch, distributed_gauntlet)
    asyncio.run(gauntlet._update_elo_from_results("square8_2p", results))

    assert len(created) == 1
    assert created[0].in_transaction_at_close is False
    with sqlite3.connect(db_path) as check:
        rating_good = check.execute(
            "SELECT rating FROM elo_ratings WHERE participant_id = 'm_good'"
        ).fetchone()[0]
        assert rating_good == 1500.0


def test_distributed_gauntlet_cleanup_stale_runs_rolls_back_on_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_cleanup_stale_runs must roll back explicitly if updating a second stale run fails."""
    db_path = tmp_path / "elo.db"
    gauntlet = distributed_gauntlet.DistributedNNGauntlet(elo_db_path=db_path, model_dir=tmp_path)
    gauntlet._init_gauntlet_tables()

    old_ts = time.time() - 10_000.0
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO gauntlet_runs (run_id, config_key, started_at, status) VALUES ('r1', 'square8_2p', ?, 'running')",
            (old_ts,),
        )
        conn.execute(
            "INSERT INTO gauntlet_runs (run_id, config_key, started_at, status) VALUES ('r2', 'square8_2p', ?, 'running')",
            (old_ts,),
        )
        conn.execute(
            """
            CREATE TRIGGER abort_r2_cleanup
            BEFORE UPDATE ON gauntlet_runs
            WHEN NEW.run_id = 'r2'
            BEGIN
                SELECT RAISE(ABORT, 'simulated cleanup failure');
            END
            """
        )
        conn.commit()

    created = _install_tracking_connect(monkeypatch, distributed_gauntlet)
    with pytest.raises(sqlite3.IntegrityError, match="simulated cleanup failure"):
        gauntlet._cleanup_stale_runs("square8_2p")

    assert len(created) == 1
    assert created[0].in_transaction_at_close is False
    with sqlite3.connect(db_path) as check:
        statuses = {
            row[0]: row[1]
            for row in check.execute("SELECT run_id, status FROM gauntlet_runs").fetchall()
        }
        assert statuses == {"r1": "running", "r2": "running"}


def test_model_culler_mark_archived_rolls_back_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ModelCuller._mark_archived must roll back explicitly if UPDATE fails."""
    db_path = tmp_path / "elo.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                games_played INTEGER,
                archived_at REAL,
                archive_reason TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES ('m1', 'square8', 2, 1400.0, 10, NULL, NULL)"
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES ('m1', 'square8', 2, 1400.0, 10, NULL, NULL)"
        )
        conn.execute(
            """
            CREATE TRIGGER abort_second_archive
            BEFORE UPDATE ON elo_ratings
            WHEN OLD.rowid = 2
            BEGIN
                SELECT RAISE(ABORT, 'simulated archive failure');
            END
            """
        )
        conn.commit()

    culler = model_culling.ModelCullingController(elo_db_path=db_path, model_dir=tmp_path)
    model = model_culling.ModelInfo(
        model_id="m1", filename="m1.pth", elo=1400.0, games_played=10, config_key="square8_2p"
    )

    created = _install_tracking_connect(monkeypatch, model_culling)
    with pytest.raises(sqlite3.IntegrityError, match="simulated archive failure"):
        culler._mark_archived(model, "square8_2p")

    assert len(created) == 1
    assert created[0].in_transaction_at_close is False
    with sqlite3.connect(db_path) as check:
        archived_rows = check.execute(
            "SELECT COUNT(*) FROM elo_ratings WHERE archived_at IS NOT NULL"
        ).fetchone()[0]
        assert archived_rows == 0
