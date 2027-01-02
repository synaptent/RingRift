"""Regression tests for AI service search-tree release, lifespan cleanup, and route validation."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import HTTPException, Response
from fastapi.testclient import TestClient

from app import main as app_main
from app.ai.move_capacity import MoveCapacity
from app.config.ladder_config import LadderTierConfig
from app.game_engine import GameEngine
from app.models import AIType, BoardType
from app.training.initial_state import create_initial_state


def _hex_d7_request() -> app_main.MoveRequest:
    state = create_initial_state(BoardType.HEXAGONAL, 2)
    state.id = str(uuid4())
    return app_main.MoveRequest(game_state=state, player_number=1, difficulty=7)


@pytest.mark.asyncio
async def test_get_ai_move_releases_tree_when_move_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evicting a failed cached search AI must release its cyclic search tree."""
    ai = SimpleNamespace(last_root=object(), rng=None)

    def _boom(_state):
        raise RuntimeError("search failed")

    ai.select_move = _boom
    released: list[object] = []

    monkeypatch.setattr(app_main, "ai_instances", {})
    monkeypatch.setattr(app_main, "_create_ai_instance", lambda *_a, **_kw: ai)
    monkeypatch.setattr(app_main, "release_player", released.append)

    with pytest.raises(HTTPException) as exc_info:
        await app_main.get_ai_move(_hex_d7_request(), Response())

    assert exc_info.value.status_code == 500
    assert app_main.ai_instances == {}
    assert released == [ai]


@pytest.mark.asyncio
async def test_get_ai_move_defers_tree_release_until_abandoned_worker_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out search must NOT release its tree while the worker runs, then release once it exits."""
    started = threading.Event()
    unblock = threading.Event()
    done = threading.Event()
    released_event = threading.Event()
    released: list[object] = []

    class SlowWorker:
        def __init__(self) -> None:
            self.last_root = object()

        def select_move(self, state):
            started.set()
            assert unblock.wait(5), "test did not unblock slow worker"
            done.set()
            return GameEngine.get_valid_moves(state, 1)[0]

        def evaluate_position(self, _state):
            return 0.0

    worker = SlowWorker()

    def _record_release(player: object) -> None:
        released.append(player)
        released_event.set()

    monkeypatch.setattr(app_main, "_move_capacity", MoveCapacity(2))
    monkeypatch.setattr(app_main, "ai_instances", {})
    monkeypatch.setattr(app_main, "_create_ai_instance", lambda *_a, **_kw: worker)
    monkeypatch.setattr(app_main, "_selection_timeout", lambda _ms: 0.1)
    monkeypatch.setattr(app_main, "release_player", _record_release)

    try:
        with pytest.raises(HTTPException) as exc_info:
            await app_main.get_ai_move(_hex_d7_request(), Response())
        assert exc_info.value.status_code == 504
        assert started.is_set()
        assert app_main.ai_instances == {}
        # Worker is still executing inside select_move — tree must not be torn down yet.
        assert released == []
    finally:
        unblock.set()

    assert await asyncio.to_thread(done.wait, 2.0)
    assert await asyncio.to_thread(released_event.wait, 2.0), "Abandoned tree was never released"
    assert released == [worker]


@pytest.mark.asyncio
async def test_prepare_vote_releases_discarded_voters_when_verification_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Failed ensemble voter preparation must release discarded voters and clear stale cache keys."""
    p1 = tmp_path / "m1.pth"
    p2 = tmp_path / "m2.pth"
    p1.write_bytes(b"a")
    p2.write_bytes(b"b")
    voter1 = SimpleNamespace(last_root=object(), rng=None)
    voter2 = SimpleNamespace(last_root=object(), rng=None)
    voters_iter = iter((voter1, voter2))
    released: list[object] = []

    monkeypatch.setattr(app_main, "ai_instances", {})
    monkeypatch.setattr(app_main, "_create_ai_for_request", lambda *_a, **_kw: next(voters_iter))
    monkeypatch.setattr(app_main, "_voters_verified", lambda *_a, **_kw: False)
    monkeypatch.setattr(app_main, "release_player", released.append)

    cap = MoveCapacity(2)
    req = _hex_d7_request()
    slot = cap.reserve(req.game_state.id, req.player_number)
    try:
        config = app_main.AIConfig(difficulty=9, num_players=2, use_neural_net=True)
        result = await app_main._prepare_vote(
            req, slot, AIType.MCTS, config, [(p1, "sha1"), (p2, "sha2")], budget=64
        )
        assert result == []
        assert app_main.ai_instances == {}
        assert slot.cache_keys == set()
    finally:
        slot.close()

    assert len(released) == 2
    assert {id(item) for item in released} == {id(voter1), id(voter2)}


def test_verify_checkpoint_releases_probed_ai_on_return_and_exception(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """verify_checkpoint() must always release the probed AI's search tree."""
    ckpt = tmp_path / "canonical_hex8_2p.pth"
    ckpt.write_bytes(b"weights")
    tier = LadderTierConfig(
        difficulty=8,
        board_type=BoardType.HEX8,
        num_players=2,
        ai_type=AIType.MCTS,
        model_id="canonical_hex8_2p",
        heuristic_profile_id="v1-heuristic-5",
        randomness=0.0,
        think_time_ms=1000,
        use_neural_net=True,
    )

    ai_ok = SimpleNamespace(
        last_root=object(),
        neural_net=None,
        select_move=lambda state: GameEngine.get_valid_moves(state, 1)[0],
    )
    ai_err = SimpleNamespace(
        last_root=object(),
        neural_net=None,
        select_move=lambda _state: (_ for _ in ()).throw(RuntimeError("probe boom")),
    )
    released: list[object] = []

    monkeypatch.setattr(app_main, "_probe_cache", {})
    monkeypatch.setattr(app_main, "release_player", released.append)

    monkeypatch.setattr(app_main, "_create_ai_instance", lambda *_a, **_kw: ai_ok)
    app_main.verify_checkpoint(ckpt, "digest-1", tier)

    monkeypatch.setattr(app_main, "_create_ai_instance", lambda *_a, **_kw: ai_err)
    app_main.verify_checkpoint(ckpt, "digest-2", tier)

    assert released == [ai_ok, ai_err]


@pytest.mark.asyncio
async def test_lifespan_shutdown_awaits_pruning_task_and_clears_ai_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Service shutdown must await the cancelled pruning task and release cached AI trees."""
    created_tasks: list[asyncio.Task] = []
    real_create_task = asyncio.create_task

    def _capture_task(coro, *args, **kwargs):
        task = real_create_task(coro, *args, **kwargs)
        created_tasks.append(task)
        return task

    idle_ai = SimpleNamespace(last_root=object())
    released: list[object] = []

    monkeypatch.setenv("RINGRIFT_ORCHESTRATION", "false")
    monkeypatch.setattr(asyncio, "create_task", _capture_task)
    monkeypatch.setattr(app_main, "ai_instances", {})
    monkeypatch.setattr(app_main, "release_player", released.append)
    monkeypatch.setattr(app_main, "_clear_model_cache", lambda: None)
    monkeypatch.setattr(app_main, "_close_replay_db", lambda: None)
    monkeypatch.setattr(app_main, "_close_db_connections", lambda: None)

    async with app_main.lifespan(app_main.app):
        app_main.ai_instances["k1"] = app_main.CachedAIInstance(
            ai=idle_ai, created_at=1.0, last_access=1.0, seat=("g1", 1)
        )

    assert len(created_tasks) == 1
    assert created_tasks[0].done(), "Idle-pruning background task was not awaited on shutdown"
    assert app_main.ai_instances == {}
    assert released == [idle_ai]


def test_model_freshness_rejects_nan_inf_and_nonpositive_threshold_via_http() -> None:
    """GET /ai/model_freshness must reject NaN, Inf, and non-positive thresholds with HTTP 422."""
    client = TestClient(app_main.app)
    for bad in ("nan", "inf", "-inf", "0", "-1"):
        resp = client.get(f"/ai/model_freshness?stale_threshold_hours={bad}")
        assert resp.status_code == 422, f"Expected 422 for stale_threshold_hours={bad}, got {resp.status_code}"

    ok = client.get("/ai/model_freshness?stale_threshold_hours=24")
    assert ok.status_code == 200
    assert ok.json()["stale_threshold_hours"] == 24.0


def test_reload_models_uses_constant_time_key_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /ai/reload_models must use secrets.compare_digest and reject missing/wrong keys."""
    client = TestClient(app_main.app)
    monkeypatch.setattr(app_main, "ADMIN_API_KEY", "unit-test-admin-key")

    compare_calls: list[tuple[str, str]] = []
    real_compare = app_main.secrets.compare_digest

    def _spy_compare(a: str, b: str) -> bool:
        compare_calls.append((a, b))
        return real_compare(a, b)

    with patch.object(app_main.secrets, "compare_digest", side_effect=_spy_compare):
        assert client.post("/ai/reload_models").status_code == 403
        assert client.post("/ai/reload_models", headers={"X-Admin-Key": "wrong"}).status_code == 403
        ok = client.post("/ai/reload_models", headers={"X-Admin-Key": "unit-test-admin-key"})
        assert ok.status_code == 200

    assert ("wrong", "unit-test-admin-key") in compare_calls
    assert ("unit-test-admin-key", "unit-test-admin-key") in compare_calls
