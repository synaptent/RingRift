"""Regression tests for SQLite connection closure in generation/Elo/evaluation trackers."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.coordination import elo_progress_tracker, evaluation_queue, generation_tracker


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(module.sqlite3, "connect", _tracking_connect)
    return opened


def test_generation_tracker_closes_all_sqlite_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_tracker(monkeypatch, generation_tracker)

    tracker = generation_tracker.GenerationTracker(db_path=tmp_path / "gen.db")
    gen_a = tracker.record_generation(
        model_path="models/canonical_hex8_2p_v1.pth",
        board_type="hex8",
        num_players=2,
        training_games=10,
        training_samples=100,
    )
    gen_b = tracker.record_generation(
        model_path="models/canonical_hex8_2p_v2.pth",
        board_type="hex8",
        num_players=2,
        parent_generation_id=gen_a,
        training_games=20,
        training_samples=200,
    )
    tracker.record_tournament(
        gen_a=gen_b,
        gen_b=gen_a,
        gen_a_wins=6,
        gen_b_wins=4,
        draws=0,
        gen_a_elo=1520.0,
        gen_b_elo=1480.0,
    )
    tracker.record_elo_snapshot(generation_id=gen_b, elo=1520.0, games_played=10)

    assert tracker.get_generation(gen_b) is not None
    latest = tracker.get_latest_generation("hex8", 2)
    assert latest is not None and latest.generation_id in (gen_a, gen_b)
    assert len(tracker.get_all_generations("hex8", 2)) == 2
    assert len(tracker.get_tournaments_for_generation(gen_b)) == 1
    assert len(tracker.get_elo_history(gen_b)) == 1
    stats = tracker.get_stats()
    assert stats["total_generations"] == 2

    assert len(opened) >= 10
    leaked = [conn for conn in opened if not conn.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} GenerationTracker SQLite connections"


def test_elo_progress_tracker_closes_all_sqlite_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_tracker(monkeypatch, elo_progress_tracker)

    tracker = elo_progress_tracker.EloProgressTracker(db_path=tmp_path / "elo_progress.db")
    tracker.record_snapshot(
        config_key="hex8_2p",
        best_model_id="canonical_hex8_2p",
        best_elo=1550.0,
        games_played=25,
    )
    snapshots = tracker.get_snapshots("hex8_2p")
    latest = tracker.get_latest_snapshot("hex8_2p")

    assert len(snapshots) == 1
    assert latest is not None and latest.best_elo == 1550.0

    assert len(opened) >= 4
    leaked = [conn for conn in opened if not conn.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} EloProgressTracker SQLite connections"


def test_evaluation_queue_init_closes_sqlite_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_tracker(monkeypatch, evaluation_queue)

    queue = evaluation_queue.PersistentEvaluationQueue(db_path=tmp_path / "eval_queue.db")
    req_id = queue.add_request(
        model_path="models/canonical_hex8_2p.pth",
        board_type="hex8",
        num_players=2,
    )
    assert req_id is not None

    assert len(opened) >= 2
    leaked = [conn for conn in opened if not conn.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} PersistentEvaluationQueue SQLite connections"
