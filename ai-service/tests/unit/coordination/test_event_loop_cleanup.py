"""Regression tests ensuring temporary asyncio event loops are never leaked."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"


class _TrackedLoop:
    """Fake asyncio event loop tracking run_until_complete and close()."""

    def __init__(self, *, fail_run: bool = False) -> None:
        self.fail_run = fail_run
        self.closed = False

    def is_closed(self) -> bool:
        return self.closed

    def is_running(self) -> bool:
        return False

    def run_until_complete(self, coro):
        coro.close()
        if self.fail_run:
            raise RuntimeError("loop execution failed")
        return {}

    def close(self) -> None:
        self.closed = True


def _load_script_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def test_hot_data_buffer_does_not_allocate_unclosed_event_loop_outside_async(
    monkeypatch,
) -> None:
    from app.training import hot_data_buffer as mod

    created: list[_TrackedLoop] = []

    def fake_new_loop():
        loop = _TrackedLoop()
        created.append(loop)
        return loop

    class _DummyEvent:
        def __init__(self, **_kwargs) -> None:
            pass

    class _DummyBus:
        async def publish(self, _event) -> None:
            pass

    monkeypatch.setattr(mod, "HAS_EVENT_ROUTER", False)
    monkeypatch.setattr(mod, "HAS_EVENT_SYSTEM", True)
    monkeypatch.setattr(mod, "DataEvent", _DummyEvent)
    monkeypatch.setattr(mod, "get_event_bus", lambda: _DummyBus())
    monkeypatch.setattr(mod.asyncio, "new_event_loop", fake_new_loop)

    buf = mod.HotDataBuffer.__new__(mod.HotDataBuffer)
    buf.enable_events = True
    buf.buffer_name = "test_buf"
    buf._event_loop = None

    buf._try_emit_event("TEST_EVENT", {"k": 1})

    assert created == []
    assert buf._event_loop is None


def test_webhook_notifier_close_sync_closes_loop_on_error(monkeypatch) -> None:
    from scripts.p2p.utils import webhook_notifier as mod

    created: list[_TrackedLoop] = []

    def fake_new_loop():
        loop = _TrackedLoop(fail_run=True)
        created.append(loop)
        return loop

    class _FakeSession:
        closed = False

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(mod.asyncio, "new_event_loop", fake_new_loop)

    notifier = mod.WebhookNotifier.__new__(mod.WebhookNotifier)
    notifier._session = _FakeSession()

    notifier.close_sync()

    assert len(created) == 1
    assert created[0].closed is True
    assert notifier._session is None


def test_keepalive_dashboard_main_json_closes_loop_on_error(monkeypatch) -> None:
    from app.monitoring import keepalive_dashboard as mod

    created: list[_TrackedLoop] = []

    def fake_new_loop():
        loop = _TrackedLoop(fail_run=True)
        created.append(loop)
        return loop

    async def fake_status():
        return {}

    monkeypatch.setattr(sys, "argv", ["keepalive_dashboard.py", "--json"])
    monkeypatch.setattr(mod.asyncio, "new_event_loop", fake_new_loop)
    monkeypatch.setattr(mod, "get_cluster_keepalive_status", fake_status)

    with pytest.raises(RuntimeError, match="loop execution failed"):
        mod.main()

    assert len(created) == 1
    assert created[0].closed is True


def test_run_10hour_cluster_push_main_closes_loop_on_error(monkeypatch) -> None:
    mod = _load_script_module("test_run_10h_push_loop_mod", "run_10hour_cluster_push.py")

    created: list[_TrackedLoop] = []

    def fake_new_loop():
        loop = _TrackedLoop(fail_run=True)
        created.append(loop)
        return loop

    async def fake_check_elo():
        return {}

    monkeypatch.setattr(sys, "argv", ["run_10hour_cluster_push.py", "--dry-run"])
    monkeypatch.setattr(mod.asyncio, "new_event_loop", fake_new_loop)
    monkeypatch.setattr(mod, "check_elo_status", fake_check_elo)
    monkeypatch.setattr(mod, "plan_jobs", lambda **_kw: [])
    monkeypatch.setattr(mod, "print_job_plan", lambda *_a, **_kw: None)

    mod.main()

    assert len(created) == 1
    assert created[0].closed is True
