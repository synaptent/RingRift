"""Regression tests for non-blocking ThreadPoolExecutor shutdown on tournament timeouts."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

from scripts.run_distributed_tournament import DistributedTournament, MatchResult
from scripts.run_model_elo_tournament import _run_matchups_parallel


def test_distributed_tournament_does_not_block_on_hung_worker_after_timeout(
    tmp_path: Path,
) -> None:
    """Tournament timeout must return promptly instead of blocking in executor.__exit__."""
    release_worker = threading.Event()
    timer = threading.Timer(0.9, release_worker.set)
    timer.start()
    try:
        runner = DistributedTournament(
            tiers=["D1", "D2"],
            games_per_matchup=1,
            max_workers=1,
            output_dir=str(tmp_path),
            matchup_timeout=0.05,
            tournament_timeout=0.12,
            record_replay_db=False,
        )

        def _hung_matchup(_tier_a: str, _tier_b: str, _worker: str):
            release_worker.wait(timeout=3.0)
            return []

        with patch.object(runner, "run_matchup", side_effect=_hung_matchup):
            t0 = time.monotonic()
            runner.run()
            elapsed = time.monotonic() - t0

        assert elapsed < 0.6, f"Expected prompt return after timeout, took {elapsed:.2f}s"
    finally:
        release_worker.set()
        timer.cancel()


def test_distributed_tournament_normal_completion_records_matchup(tmp_path: Path) -> None:
    """Normal non-timed-out completion still waits cleanly and records completed matchups."""
    runner = DistributedTournament(
        tiers=["D1", "D2"],
        games_per_matchup=1,
        max_workers=1,
        output_dir=str(tmp_path),
        matchup_timeout=5.0,
        tournament_timeout=10.0,
        record_replay_db=False,
    )

    sample = [
        MatchResult(
            tier_a="D1",
            tier_b="D2",
            winner=1,
            game_length=10,
            duration_sec=0.01,
            worker="worker_0",
            game_id="g1",
            timestamp="2026-12-31T00:00:00Z",
            seed=1,
            game_index=0,
        )
    ]

    with patch.object(runner, "run_matchup", return_value=sample):
        report = runner.run()

    assert runner.state.completed_matchups == [("D1", "D2")]
    assert report is not None


def test_model_elo_parallel_runner_does_not_block_on_hung_worker() -> None:
    """_run_matchups_parallel must return promptly on timeout instead of hanging on shutdown."""
    release_worker = threading.Event()
    timer = threading.Timer(0.9, release_worker.set)
    timer.start()
    try:
        matchups = [({"model_id": "m1"}, {"model_id": "m2"})]

        def _hung_matchup(data):
            idx, m1, m2 = data
            release_worker.wait(timeout=3.0)
            return (idx, m1, m2, None, "hung")

        t0 = time.monotonic()
        completed = _run_matchups_parallel(
            matchups=matchups,
            run_single_matchup=_hung_matchup,
            max_workers=1,
            games_per_matchup=2,
            total_games=2,
            matchup_timeout=0.05,
            tournament_timeout=0.12,
            start_time=time.time(),
        )
        elapsed = time.monotonic() - t0

        assert completed == 0
        assert elapsed < 0.6, f"Expected prompt return after timeout, took {elapsed:.2f}s"
    finally:
        release_worker.set()
        timer.cancel()


def test_model_elo_parallel_runner_normal_completion() -> None:
    """_run_matchups_parallel returns completed game count on normal completion."""
    matchups = [({"model_id": "m1"}, {"model_id": "m2"})]

    def _ok_matchup(data):
        idx, m1, m2 = data
        return (
            idx,
            m1,
            m2,
            {"model_a_wins": 2, "model_b_wins": 0, "draws": 0, "errors": 0},
            None,
        )

    completed = _run_matchups_parallel(
        matchups=matchups,
        run_single_matchup=_ok_matchup,
        max_workers=1,
        games_per_matchup=2,
        total_games=2,
        matchup_timeout=5.0,
        tournament_timeout=10.0,
        start_time=time.time(),
    )
    assert completed == 2
