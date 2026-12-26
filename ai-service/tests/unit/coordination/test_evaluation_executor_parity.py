"""Parity & regression tests for EvaluationExecutorMixin hardening."""

from __future__ import annotations

import asyncio
import math
import os
import time
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.evaluation_daemon import EvaluationConfig, EvaluationDaemon


@pytest.fixture(autouse=True)
def _governor_always_grants():
    """The real governor refuses evaluations when the test machine has little free RAM."""
    with patch("app.utils.coordinator_governor.get_governor", return_value=MagicMock()):
        yield


@pytest.mark.asyncio
async def test_compute_elo_from_gauntlet_preserves_zero_wins_and_guards_nan_bounds():
    """Explicit wins=0 must NOT be overwritten by win_rate*games, and NaN/over-bound values must not corrupt Elo."""
    daemon = EvaluationDaemon()

    # 1) Multi-harness NaN best_elo must return None, not NaN
    nan_res = await daemon._compute_elo_from_gauntlet(
        model_path="models/candidate_hex8_2p.pth",
        board_type="hex8",
        num_players=2,
        result={"is_multi_harness": True, "best_elo": float("nan")},
    )
    assert nan_res is None

    # 2) Explicit wins=0 with non-zero win_rate (e.g. draw-adjusted) must record 0 wins, not 10
    recorded: list[tuple[str, str, str]] = []

    class FakeEloService:
        def record_match(self, participant_a, participant_b, winner, **_kwargs):
            recorded.append((participant_a, participant_b, winner))

        def get_rating(self, *_args, **_kwargs):
            return SimpleNamespace(rating=1150.0)

        def close(self):
            pass

    with patch("app.training.elo_service.EloService", FakeEloService):
        elo = await daemon._compute_elo_from_gauntlet(
            model_path="models/candidate_hex8_2p.pth",
            board_type="hex8",
            num_players=2,
            result={
                "opponent_results": {
                    "heuristic": {"wins": 0, "win_rate": 0.5, "games_played": 4},
                    "random": {"wins": 10, "win_rate": float("nan"), "games_played": 4},
                }
            },
        )

    assert elo == 1150.0
    heur_matches = [m for m in recorded if m[1] == "heuristic"]
    assert len(heur_matches) == 4
    assert all(m[2] == "heuristic" for m in heur_matches)
    rand_matches = [m for m in recorded if m[1] == "random"]
    assert len(rand_matches) == 4
    assert all(m[2] == "candidate_hex8_2p" for m in rand_matches)


@pytest.mark.asyncio
async def test_run_evaluation_fails_persistent_queue_on_sync_and_distribution_failure():
    """Persistent request + siblings must be failed (not left RUNNING forever) when sync or distribution fails."""
    daemon = EvaluationDaemon()
    daemon._persistent_queue = MagicMock()
    request = {
        "model_path": "models/missing_hex8_2p.pth",
        "board_type": "hex8",
        "num_players": 2,
        "_persistent_request_id": "req-1",
        "_sibling_request_ids": ["sib-1", "sib-2"],
    }

    with (
        patch.object(daemon, "_ensure_model_local", new=AsyncMock(return_value=None)),
        patch.object(daemon, "_emit_evaluation_failed", new=AsyncMock()),
    ):
        await daemon._run_evaluation(request)

    daemon._persistent_queue.fail.assert_called_once_with("req-1", "model_sync_failed")
    daemon._persistent_queue.fail_batch.assert_called_once_with(
        ["sib-1", "sib-2"], "model_sync_failed"
    )


@pytest.mark.asyncio
async def test_lightweight_local_gauntlet_restores_force_cpu_env_var(tmp_path: Path, monkeypatch):
    """_run_lightweight_local_gauntlet must restore RINGRIFT_FORCE_CPU in finally instead of leaking globally."""
    model_file = tmp_path / "candidate_hex8_2p.pth"
    model_file.write_bytes(b"weights")
    monkeypatch.delenv("RINGRIFT_FORCE_CPU", raising=False)

    daemon = EvaluationDaemon()
    fake_env = SimpleNamespace(is_standby_coordinator=False)

    with (
        patch("app.config.env.env", fake_env),
        patch.object(daemon, "_record_gauntlet_start"),
        patch.object(daemon, "_record_gauntlet_complete"),
        patch.object(daemon, "_emit_evaluation_started", new=AsyncMock()),
        patch.object(daemon, "_emit_evaluation_failed", new=AsyncMock()),
        patch(
            "app.coordination.evaluation_executor.run_baseline_gauntlet",
            side_effect=RuntimeError("boom"),
        ),
    ):
        await daemon._run_lightweight_local_gauntlet(
            str(model_file), "hex8", 2, {"model_path": str(model_file)}
        )

    assert "RINGRIFT_FORCE_CPU" not in os.environ


@pytest.mark.asyncio
async def test_download_owc_model_kills_subprocess_on_timeout_and_rejects_empty_cached_file(
    tmp_path: Path, monkeypatch
):
    """OWC download must kill+wait timed-out rsync, ignore/remove 0-byte cached files, and use '--' separator."""
    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path / "models" / "owc_downloads"
    cache_dir.mkdir(parents=True)
    empty_file = cache_dir / "candidate_hex8_2p.pth"
    empty_file.write_bytes(b"")  # Corrupt 0-byte leftover from earlier failure

    daemon = EvaluationDaemon()
    captured_cmd: list[str] = []

    class FakeProc:
        returncode = None

        def __init__(self):
            self.killed = False
            self.waited = False

        async def communicate(self):
            raise asyncio.TimeoutError()

        def kill(self):
            self.killed = True

        async def wait(self):
            self.waited = True
            return -9

    fake_proc = FakeProc()

    async def fake_exec(*args, **_kwargs):
        captured_cmd.extend(args)
        return fake_proc

    with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
        res = await daemon._download_owc_model("models/candidate_hex8_2p.pth")

    assert res is None
    assert "--" in captured_cmd
    assert fake_proc.killed is True
    assert fake_proc.waited is True
    assert not empty_file.exists()


@pytest.mark.asyncio
async def test_multi_harness_gauntlet_handles_mismatched_best_harness_key_and_nan_elo():
    """_run_multi_harness_gauntlet must not KeyError if best_harness is string vs enum or contains NaN Elo."""
    daemon = EvaluationDaemon()

    class FakeHarness(Enum):
        GUMBEL_MCTS = "gumbel_mcts"
        POLICY_ONLY = "policy_only"

    fake_result = SimpleNamespace(
        harness_results={
            FakeHarness.GUMBEL_MCTS: SimpleNamespace(elo=1550.0, win_rate=0.72, games_played=20),
            FakeHarness.POLICY_ONLY: SimpleNamespace(elo=float("nan"), win_rate=0.5, games_played=10),
        },
        best_harness="gumbel_mcts",  # String key while dict is keyed by enum object!
        total_games=30,
    )

    class FakeGauntlet:
        def __init__(self, **_kwargs):
            pass

        async def evaluate_model(self, **_kwargs):
            return fake_result

    fake_env = SimpleNamespace(is_coordinator=False)
    with (
        patch("app.training.multi_harness_gauntlet.MultiHarnessGauntlet", FakeGauntlet),
        patch("app.config.env.env", fake_env),
        patch(
            "app.training.composite_participant.make_composite_participant_id",
            side_effect=lambda nn_id, ai_type, config=None: f"{nn_id}:{ai_type}",
        ),
    ):
        out = await daemon._run_multi_harness_gauntlet(
            "models/candidate_hex8_2p.pth", "hex8", 2
        )

    assert out["best_harness"] == "gumbel_mcts"
    assert out["best_elo"] == 1550.0
    assert out["overall_win_rate"] == 0.72


def test_update_average_time_guards_non_finite_and_negative_elapsed():
    """_update_average_time must never poison avg_evaluation_duration with NaN/Inf/negative values."""
    daemon = EvaluationDaemon()
    daemon._eval_stats.evaluations_completed = 1
    daemon._update_average_time(25.0)
    assert daemon._eval_stats.avg_evaluation_duration == 25.0

    daemon._eval_stats.evaluations_completed = 2
    daemon._update_average_time(float("nan"))
    assert math.isfinite(daemon._eval_stats.avg_evaluation_duration)
    assert daemon._eval_stats.avg_evaluation_duration == 25.0

    daemon._eval_stats.evaluations_completed = 3
    daemon._update_average_time(-10.0)
    assert daemon._eval_stats.avg_evaluation_duration == 25.0


def test_backpressure_hysteresis_recovers_from_backward_clock_skew():
    """Backward NTP clock skew must not lock backpressure activation or release forever."""
    cfg = EvaluationConfig(
        backpressure_reactivation_cooldown=30.0,
        backpressure_stable_release_time=15.0,
    )
    daemon = EvaluationDaemon(config=cfg)

    # Future release timestamp from clock stepping backward -> must allow activation and reset
    daemon._last_backpressure_release_time = time.time() + 3600.0
    assert daemon._should_activate_backpressure() is True

    # Future below-threshold timestamp -> must reset to now instead of negative elapsed forever
    future = time.time() + 3600.0
    daemon._below_threshold_since = future
    assert daemon._should_release_backpressure() is False
    assert daemon._below_threshold_since <= time.time() + 1.0


@pytest.mark.asyncio
async def test_evaluate_vs_previous_counts_draws_as_half_point_in_win_rate(tmp_path: Path, monkeypatch):
    """Head-to-head score must count draws as 0.5 points: 60W-40L-100D is 55% (+35 Elo), not 30% (-147 Elo)."""
    monkeypatch.chdir(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    canonical = models_dir / "canonical_hex8_2p.pth"
    candidate = models_dir / "candidate_hex8_2p.pth"
    canonical.write_bytes(b"canon")
    candidate.write_bytes(b"cand")

    daemon = EvaluationDaemon()
    emitted: list[tuple] = []

    class FakeTournament:
        def __init__(self, **_kwargs):
            pass

        def run(self):
            return {"A": 60, "B": 40, "Draw": 100}

    with (
        patch("app.coordination.evaluation_executor.Tournament", FakeTournament),
        patch(
            "app.coordination.evaluation_executor.safe_emit_event",
            side_effect=lambda et, payload: emitted.append((et, payload)),
        ),
    ):
        await daemon._evaluate_vs_previous(str(candidate), "hex8", 2)

    assert len(emitted) == 1
    payload = emitted[0][1]
    assert payload["new_win_rate"] == pytest.approx(0.55)
    assert payload["elo_diff_estimate"] > 0.0
    assert payload["improved"] is True


@pytest.mark.asyncio
async def test_emit_evaluation_completed_survives_none_opponent_results_and_games_played():
    """_emit_evaluation_completed must handle opponent_results=None or games_played=None without TypeError."""
    daemon = EvaluationDaemon()
    mock_emit = AsyncMock()

    with (
        patch("app.coordination.event_router.emit_evaluation_completed", mock_emit),
        patch.object(daemon, "_submit_to_hashgraph_consensus", new=AsyncMock()),
    ):
        await daemon._emit_evaluation_completed(
            model_path="models/candidate_hex8_2p.pth",
            board_type="hex8",
            num_players=2,
            result={
                "overall_win_rate": None,
                "opponent_results": None,
                "estimated_elo": float("nan"),
            },
        )

    mock_emit.assert_awaited_once()
    kwargs = mock_emit.call_args.kwargs
    assert kwargs["games_played"] == 0
    assert kwargs["win_rate"] == 0.0
    assert kwargs["opponent_results"] == {}
    assert kwargs["estimated_elo"] is None


@pytest.mark.asyncio
async def test_oom_recovery_restores_from_parallel_games_one_instead_of_staying_stuck(tmp_path: Path):
    """After OOM reduces parallel_games to 1, a successful eval must step up to 2 (not 1 + 1//2 == 1 forever)."""
    model_file = tmp_path / "candidate_hex8_2p.pth"
    model_file.write_bytes(b"weights")

    daemon = EvaluationDaemon()
    daemon._oom_parallel_games["hex8_2p"] = 1

    fake_env = SimpleNamespace(gauntlet_enabled=True)
    with (
        patch("app.config.env.env", fake_env),
        patch.object(daemon, "_ensure_model_local", new=AsyncMock(return_value=str(model_file))),
        patch.object(daemon, "_dispatch_gauntlet_to_cluster_with_fallback", new=AsyncMock(return_value=False)),
        patch.object(daemon, "_check_model_availability", new=AsyncMock(return_value=(True, 1))),
        patch.object(daemon, "_record_gauntlet_start"),
        patch.object(daemon, "_record_gauntlet_complete"),
        patch.object(daemon, "_emit_evaluation_started", new=AsyncMock()),
        patch.object(daemon, "_emit_evaluation_completed", new=AsyncMock()),
        patch.object(daemon, "_compute_elo_from_gauntlet", new=AsyncMock(return_value=1420.0)),
        patch.object(daemon, "_safe_create_task", side_effect=lambda coro, **_kw: coro.close()),
        patch.object(
            daemon,
            "_run_gauntlet",
            new=AsyncMock(return_value={"overall_win_rate": 0.8, "opponent_results": {"random": {"games_played": 10}}}),
        ),
    ):
        await daemon._run_evaluation(
            {"model_path": str(model_file), "board_type": "hex8", "num_players": 2}
        )

    assert daemon._oom_parallel_games["hex8_2p"] > 1


@pytest.mark.asyncio
async def test_run_evaluation_sanitizes_none_nan_elo_for_persistent_queue_completion(tmp_path: Path):
    """Persistent queue completion must receive finite float Elo (never None or NaN) and survive None opponent_results."""
    model_file = tmp_path / "candidate_hex8_2p.pth"
    model_file.write_bytes(b"weights")

    daemon = EvaluationDaemon()
    daemon._persistent_queue = MagicMock()
    fake_env = SimpleNamespace(gauntlet_enabled=True)

    with (
        patch("app.config.env.env", fake_env),
        patch.object(daemon, "_ensure_model_local", new=AsyncMock(return_value=str(model_file))),
        patch.object(daemon, "_dispatch_gauntlet_to_cluster_with_fallback", new=AsyncMock(return_value=False)),
        patch.object(daemon, "_check_model_availability", new=AsyncMock(return_value=(True, 1))),
        patch.object(daemon, "_record_gauntlet_start"),
        patch.object(daemon, "_record_gauntlet_complete"),
        patch.object(daemon, "_emit_evaluation_started", new=AsyncMock()),
        patch.object(daemon, "_emit_evaluation_completed", new=AsyncMock()),
        patch.object(daemon, "_compute_elo_from_gauntlet", new=AsyncMock(return_value=None)),
        patch.object(daemon, "_safe_create_task", side_effect=lambda coro, **_kw: coro.close()),
        patch.object(
            daemon,
            "_run_gauntlet",
            new=AsyncMock(
                return_value={
                    "overall_win_rate": None,
                    "opponent_results": None,
                    "estimated_elo": None,
                    "best_elo": float("nan"),
                }
            ),
        ),
    ):
        await daemon._run_evaluation(
            {
                "model_path": str(model_file),
                "board_type": "hex8",
                "num_players": 2,
                "_persistent_request_id": "req-nan",
                "_sibling_request_ids": ["sib-nan"],
            }
        )

    daemon._persistent_queue.complete.assert_called_once_with("req-nan", elo=0.0)
    daemon._persistent_queue.complete_batch.assert_called_once_with(["sib-nan"], elo=0.0)


@pytest.mark.asyncio
async def test_evaluation_worker_fails_persistent_queue_when_model_file_missing():
    """When a claimed persistent-queue model file does not exist locally, worker must fail primary + siblings."""
    daemon = EvaluationDaemon()
    daemon._running = True
    daemon._persistent_queue = MagicMock()
    await daemon._evaluation_queue.put(
        {
            "model_path": "/nonexistent/path/model_hex8_2p.pth",
            "board_type": "hex8",
            "num_players": 2,
            "config_key": "hex8_2p",
            "source": "startup_scan",
            "_persistent_request_id": "req-missing",
            "_sibling_request_ids": ["sib-missing"],
        }
    )

    def stop_on_emit(_event_type, _payload):
        daemon._running = False

    with (
        patch.object(daemon, "_process_retry_queue", new=AsyncMock()),
        patch("os.getloadavg", return_value=(1.0, 1.0, 1.0)),
        patch("app.coordination.evaluation_executor.safe_emit_event", side_effect=stop_on_emit),
    ):
        await asyncio.wait_for(daemon._evaluation_worker(), timeout=2.0)

    daemon._persistent_queue.fail.assert_called_once_with("req-missing", "model_not_found")
    daemon._persistent_queue.fail_batch.assert_called_once_with(
        ["sib-missing"], "model_not_found"
    )


def test_evaluation_runs_are_recorded(tmp_path):
    """The start and the end of an evaluation have to reach the gauntlet_runs table."""
    from app.tournament.unified_elo_db import EloDatabase

    daemon = EvaluationDaemon()
    database = EloDatabase(tmp_path / "elo.db")
    with patch("app.tournament.unified_elo_db.get_elo_database", return_value=database):
        daemon._record_gauntlet_start("run-1", "hex8_2p")
        daemon._record_gauntlet_start("run-2", "hex8_3p")
        daemon._record_gauntlet_complete("run-1", 1, 40, "completed")

    rows = database._get_connection().execute(
        "SELECT run_id, config_key, models_evaluated, total_games, status, completed_at IS NOT NULL "
        "FROM gauntlet_runs ORDER BY run_id"
    ).fetchall()
    database.close()
    assert [tuple(row) for row in rows] == [
        ("run-1", "hex8_2p", 1, 40, "completed", 1),
        ("run-2", "hex8_3p", 0, 0, "running", 0),
    ]
