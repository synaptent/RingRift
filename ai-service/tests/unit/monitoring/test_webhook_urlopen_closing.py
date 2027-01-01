"""Regression tests ensuring webhook urlopen() response handles are closed."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import urllib.request
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"


class _TrackedHTTPResponse:
    """Fake urllib response tracking context-manager/close lifecycle."""

    def __init__(self) -> None:
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False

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


def test_alert_router_closes_urlopen_responses_for_all_channels(monkeypatch) -> None:
    from app.monitoring import alert_router as mod

    responses: list[_TrackedHTTPResponse] = []

    def fake_urlopen(_req, timeout=10):
        resp = _TrackedHTTPResponse()
        responses.append(resp)
        return resp

    monkeypatch.setattr(mod, "urlopen", fake_urlopen)

    alert = mod.Alert(
        alert_type="test_alert",
        severity=mod.AlertSeverity.WARNING,
        message="webhook test",
        node_id="node-1",
    )

    async def _run():
        slack = mod.SlackIntegration(webhook_url="https://hooks.example.test/slack")
        discord = mod.DiscordIntegration(webhook_url="https://hooks.example.test/discord")
        pd = mod.PagerDutyIntegration(routing_key="test-routing-key")

        assert await slack._send_webhook({"text": "hi"}) is True
        assert await discord.send(alert) is True
        assert await pd.page(alert) is True
        assert await pd.resolve("dedup-1") is True

    asyncio.run(_run())
    assert len(responses) == 4
    assert all(resp.closed for resp in responses)


def test_notification_config_closes_urlopen_responses(monkeypatch) -> None:
    from app.training.notification_config import (
        OpsGenieNotificationHook,
        PagerDutyNotificationHook,
    )

    responses: list[_TrackedHTTPResponse] = []

    def fake_urlopen(_req, timeout=10):
        resp = _TrackedHTTPResponse()
        responses.append(resp)
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    pd = PagerDutyNotificationHook(routing_key="pd-key")
    og = OpsGenieNotificationHook(api_key="og-key")

    assert pd._send_event(summary="test", severity="warning", dedup_key="k1") is True
    assert og._send_alert(message="test", priority="P3", alias="a1") is True
    assert og._close_alert(alias="a1") is True

    assert len(responses) == 3
    assert all(resp.closed for resp in responses)


def test_unified_cluster_monitor_closes_webhook_urlopen_response(monkeypatch) -> None:
    from app.monitoring.unified_cluster_monitor import UnifiedClusterMonitor

    responses: list[_TrackedHTTPResponse] = []

    def fake_urlopen(_req, timeout=10):
        resp = _TrackedHTTPResponse()
        responses.append(resp)
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    monitor = UnifiedClusterMonitor.__new__(UnifiedClusterMonitor)
    monitor.webhook_url = "https://hooks.example.test/cluster"
    monitor.send_webhook_alert("cluster test", level="warning")

    assert len(responses) == 1
    assert responses[0].closed is True


def test_work_queue_slack_notifier_closes_urlopen_response(monkeypatch) -> None:
    from app.coordination.work_queue import SlackWorkQueueNotifier

    responses: list[_TrackedHTTPResponse] = []

    def fake_urlopen(_req, timeout=10):
        resp = _TrackedHTTPResponse()
        responses.append(resp)
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    notifier = SlackWorkQueueNotifier(webhook_url="https://hooks.example.test/workqueue")
    assert notifier._send("queue test") is True
    assert len(responses) == 1
    assert responses[0].closed is True


def test_monitor_improvement_send_alert_closes_urlopen_response(monkeypatch) -> None:
    mod = _load_script_module("test_monitor_improvement_mod", "monitor_improvement.py")

    responses: list[_TrackedHTTPResponse] = []

    def fake_urlopen(_req, timeout=10):
        resp = _TrackedHTTPResponse()
        responses.append(resp)
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    mod.send_alert("Title", "Body", slack_url="https://hooks.example.test/monitor")
    assert len(responses) == 1
    assert responses[0].closed is True
