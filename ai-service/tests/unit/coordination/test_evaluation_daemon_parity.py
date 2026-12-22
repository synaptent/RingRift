"""Parity & regression tests for EvaluationDaemon hardening."""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination import evaluation_daemon as ed_mod
from app.coordination.evaluation_daemon import (
    EvaluationConfig,
    EvaluationDaemon,
    get_evaluation_daemon,
)


def test_config_invalid_or_non_positive_env_falls_back_safely(monkeypatch):
    """Malformed or <=0 RINGRIFT_MAX_CONCURRENT_EVALUATIONS must not crash or deadlock."""
    monkeypatch.setenv("RINGRIFT_MAX_CONCURRENT_EVALUATIONS", "not-an-int")
    cfg_invalid = EvaluationConfig()
    assert cfg_invalid.max_concurrent_evaluations == 1

    monkeypatch.setenv("RINGRIFT_MAX_CONCURRENT_EVALUATIONS", "0")
    cfg_zero = EvaluationConfig()
    assert cfg_zero.max_concurrent_evaluations >= 1

    monkeypatch.setenv("RINGRIFT_MAX_CONCURRENT_EVALUATIONS", "-3")
    cfg_neg = EvaluationConfig()
    assert cfg_neg.max_concurrent_evaluations >= 1


def test_timeout_lookup_is_case_insensitive_and_guards_non_finite_fallback():
    """get_timeout_for_board normalizes board_type case and guards non-finite fallbacks."""
    cfg = EvaluationConfig(evaluation_timeout_seconds=float("nan"))
    assert cfg.get_timeout_for_board("HEX8", 4) == 3600.0
    fallback = cfg.get_timeout_for_board("unknown_board", 2)
    assert math.isfinite(fallback) and fallback > 0.0


@pytest.mark.asyncio
async def test_queue_full_or_cooldown_rejection_does_not_poison_event_hash():
    """Events rejected due to queue-full or cooldown must NOT be permanently dropped later."""
    cfg = EvaluationConfig(max_queue_depth=1, dedup_cooldown_seconds=30.0)
    daemon = EvaluationDaemon(config=cfg)
    await daemon._evaluation_queue.put({"model_path": "models/other.pth"})

    event = {
        "model_path": "models/candidate_hex8_2p.pth",
        "board_type": "hex8",
        "num_players": 2,
    }
    # Rejected because queue is full
    await daemon._on_training_complete(event)
    assert daemon._backpressure_stats["queue_full_rejections"] == 1
    assert daemon._eval_stats.evaluations_triggered == 0

    # Drain queue and retry same event -> MUST be accepted, not dropped as duplicate!
    await daemon._evaluation_queue.get()
    await daemon._on_training_complete(event)
    assert daemon._dedup_stats["content_hash_skips"] == 0
    assert daemon._eval_stats.evaluations_triggered == 1
    assert daemon._evaluation_queue.qsize() == 1


def test_seen_event_hashes_evicts_oldest_fifo_while_preserving_set_type():
    """_is_duplicate_event evicts oldest hash deterministically and keeps _seen_event_hashes a set."""
    cfg = EvaluationConfig(dedup_max_tracked_models=3)
    daemon = EvaluationDaemon(config=cfg)
    assert isinstance(daemon._seen_event_hashes, set)

    for idx in range(1, 5):
        assert daemon._is_duplicate_event(f"hash-{idx}") is False

    assert isinstance(daemon._seen_event_hashes, set)
    assert len(daemon._seen_event_hashes) == 3
    # Oldest ("hash-1") evicted; newest ("hash-2", "hash-3", "hash-4") retained
    assert "hash-1" not in daemon._seen_event_hashes
    assert {"hash-2", "hash-3", "hash-4"} == daemon._seen_event_hashes


@pytest.mark.asyncio
async def test_on_training_complete_handles_none_source_without_attribute_error():
    """metadata={'source': None} must default to 'training' instead of crashing .startswith()."""
    daemon = EvaluationDaemon()
    event = {
        "model_path": "models/candidate_hex8_2p.pth",
        "board_type": "hex8",
        "num_players": 2,
        "source": None,
    }
    await daemon._on_training_complete(event)
    assert daemon._eval_stats.evaluations_triggered == 1
    queued = await daemon._evaluation_queue.get()
    assert queued["source"] == "training"


def test_is_in_cooldown_handles_backward_clock_skew():
    """A future timestamp from backward NTP skew must not trap a model in cooldown forever."""
    cfg = EvaluationConfig(dedup_cooldown_seconds=30.0)
    daemon = EvaluationDaemon(config=cfg)
    daemon._recently_evaluated["models/skew.pth"] = time.time() + 3600.0
    assert daemon._is_in_cooldown("models/skew.pth") is False
    assert "models/skew.pth" not in daemon._recently_evaluated


@pytest.mark.asyncio
async def test_on_evaluation_requested_accepts_checkpoint_path_and_coerces_fields():
    """EVALUATION_REQUESTED supports checkpoint_path fallback, string num_players, and queue-full retry."""
    cfg = EvaluationConfig(max_queue_depth=1)
    daemon = EvaluationDaemon(config=cfg)
    await daemon._evaluation_queue.put({"model_path": "models/blocker.pth"})

    event = {
        "checkpoint_path": "models/candidate_hex8_4p.pth",
        "board_type": "HEX8",
        "num_players": "4",
        "source": None,
    }
    await daemon._on_evaluation_requested(event)
    assert daemon._backpressure_stats["queue_full_rejections"] == 1
    assert daemon._eval_stats.evaluations_triggered == 0

    await daemon._evaluation_queue.get()
    await daemon._on_evaluation_requested(event)
    assert daemon._eval_stats.evaluations_triggered == 1
    queued = await daemon._evaluation_queue.get()
    assert queued["model_path"] == "models/candidate_hex8_4p.pth"
    assert queued["board_type"] == "hex8"
    assert queued["num_players"] == 4
    assert queued["source"] == "unknown"


@pytest.mark.asyncio
async def test_on_work_completed_handles_none_and_nan_payload_fields():
    """WORK_COMPLETED with result=None, config=None, or NaN/None Elo must not crash or poison DB."""
    daemon = EvaluationDaemon()
    daemon._persistent_queue = MagicMock()
    daemon._dispatched_evaluations["w-none"] = ("req-none", ["sib-1"])
    daemon._dispatched_evaluations["w-nan"] = ("req-nan", [])

    payload_none = {
        "work_id": "w-none",
        "work_type": "evaluation",
        "result": None,
        "config": None,
    }
    with patch("app.coordination.event_router.get_event_payload", return_value=payload_none):
        await daemon._on_work_completed(MagicMock())

    daemon._persistent_queue.complete.assert_any_call("req-none", elo=0.0)
    daemon._persistent_queue.complete.assert_any_call("sib-1", elo=0.0)

    payload_nan = {
        "work_id": "w-nan",
        "work_type": "evaluation",
        "result": {"estimated_elo": float("nan")},
        "config": None,
    }
    with patch("app.coordination.event_router.get_event_payload", return_value=payload_nan):
        await daemon._on_work_completed(MagicMock())

    daemon._persistent_queue.complete.assert_any_call("req-nan", elo=0.0)


@pytest.mark.asyncio
async def test_poll_cluster_completions_handles_none_nested_fields_and_fifo_eviction():
    """Polling must survive null config/result/elo fields and evict oldest work_ids FIFO."""
    daemon = EvaluationDaemon()
    daemon._persistent_queue = MagicMock()
    daemon._dispatched_evaluations["work-null"] = ("req-null", [])

    # Pre-seed 500 ordered work_ids so adding "work-null" triggers >500 trim
    for i in range(500):
        wid = f"old-{i:04d}"
        daemon._polled_work_ids.add(wid)
        if hasattr(daemon, "_polled_work_id_order"):
            daemon._polled_work_id_order.append(wid)

    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.json = AsyncMock(
        return_value={
            "history": [
                None,
                {
                    "work_id": "work-null",
                    "work_type": "evaluation",
                    "config": None,
                    "result": {"estimated_elo": None},
                },
            ]
        }
    )
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)

    mock_session = AsyncMock()
    mock_session.get = MagicMock(return_value=mock_resp)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)

    with patch("aiohttp.ClientSession", return_value=mock_session):
        await daemon._poll_cluster_completions()

    daemon._persistent_queue.complete.assert_called_once_with("req-null", elo=0.0)
    assert daemon._poll_completions_stats["errors"] == 0
    assert "work-null" in daemon._polled_work_ids
    assert "old-0000" not in daemon._polled_work_ids
    assert len(daemon._polled_work_ids) == 200


@pytest.mark.asyncio
async def test_start_is_idempotent_and_run_cycle_does_not_respawn_worker_when_stopped():
    """Double start() must not leak tasks, and _run_cycle() must not respawn worker when stopped."""
    daemon = EvaluationDaemon(config=EvaluationConfig(startup_scan_enabled=False))

    async def fake_worker():
        await asyncio.sleep(60)

    async def fake_stuck():
        await asyncio.sleep(60)

    async def mock_parent_start():
        daemon._running = True

    with (
        patch.object(EvaluationDaemon.__bases__[0], "start", side_effect=mock_parent_start),
        patch.object(daemon, "_evaluation_worker", side_effect=fake_worker),
        patch.object(daemon, "_stuck_evaluation_check_loop", side_effect=fake_stuck),
        patch("app.coordination.evaluation_daemon.get_evaluation_queue", return_value=MagicMock()),
    ):
        await daemon.start()
        first_worker = daemon._worker_task
        first_stuck = daemon._stuck_check_task
        await daemon.start()
        assert daemon._worker_task is first_worker
        assert daemon._stuck_check_task is first_stuck

    # Now stop daemon and ensure _run_cycle() does NOT respawn a zombie worker
    async def mock_parent_stop():
        daemon._running = False

    with patch.object(EvaluationDaemon.__bases__[0], "stop", side_effect=mock_parent_stop):
        await daemon.stop()

    assert daemon._running is False
    assert daemon._worker_task.done()
    old_worker = daemon._worker_task

    with (
        patch.object(daemon, "_poll_cluster_completions", new_callable=AsyncMock),
        patch.object(daemon, "_startup_scan_for_unevaluated_models", new_callable=AsyncMock),
    ):
        await daemon._run_cycle()

    assert daemon._worker_task is old_worker


@pytest.mark.asyncio
async def test_startup_scan_deduplicates_relative_symlink_and_parses_prefixed_candidates(
    tmp_path: Path, monkeypatch
):
    """Startup scan resolves both target and symlink identically and parses multi-segment candidate names."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    real_model = models_dir / "candidate_v5_hex8_2p.pth"
    real_model.write_bytes(b"weights")
    link_model = models_dir / "candidate_latest_hex8_2p.pth"
    link_model.symlink_to(real_model.resolve())

    monkeypatch.chdir(tmp_path)
    daemon = EvaluationDaemon()
    daemon._persistent_queue = MagicMock()
    daemon._persistent_queue.add_request.return_value = "req-1"

    fake_harness = SimpleNamespace(value="gumbel_mcts")
    with (
        patch.object(daemon, "_needs_harness_evaluation", return_value=True),
        patch(
            "app.ai.harness.harness_registry.get_harnesses_for_model_and_players",
            return_value=[fake_harness],
        ),
    ):
        await daemon._startup_scan_for_unevaluated_models()

    # Exactly ONE model queued despite symlink + multi-segment prefix ("v5")
    assert daemon._persistent_queue.add_request.call_count == 1
    kwargs = daemon._persistent_queue.add_request.call_args.kwargs
    assert kwargs["board_type"] == "hex8"
    assert kwargs["num_players"] == 2


@pytest.mark.asyncio
async def test_stuck_check_handles_none_started_at_and_query_handles_no_persistent_queue():
    """Stuck loop must survive started_at=None/future skew, and _query_running_evaluations handles None queue."""
    cfg = EvaluationConfig(stuck_check_interval_seconds=0.0)
    daemon = EvaluationDaemon(config=cfg)
    assert daemon._query_running_evaluations("hex8_2p") == []

    stuck_req = SimpleNamespace(
        request_id="req-stuck",
        model_path="models/candidate_hex8_2p.pth",
        config_key="hex8_2p",
        attempts=1,
        max_attempts=3,
        started_at=None,
    )
    pq = MagicMock()
    pq.get_stuck_evaluations.return_value = [stuck_req]
    daemon._persistent_queue = pq
    daemon._running = True

    emitted: list[tuple] = []

    def capture_emit(event_type, payload):
        emitted.append((event_type, payload))
        daemon._running = False

    with patch("app.coordination.evaluation_daemon.safe_emit_event", side_effect=capture_emit):
        await asyncio.wait_for(daemon._stuck_evaluation_check_loop(), timeout=2.0)

    pq.reset_stuck.assert_called_once_with("req-stuck")
    assert len(emitted) == 1
    assert emitted[0][1]["stuck_duration_seconds"] == 0.0

    # Verify reset_evaluation_daemon helper exists and cleanly resets singleton
    assert hasattr(ed_mod, "reset_evaluation_daemon")
    d1 = get_evaluation_daemon()
    ed_mod.reset_evaluation_daemon()
    d2 = get_evaluation_daemon()
    assert d1 is not d2
    ed_mod.reset_evaluation_daemon()
