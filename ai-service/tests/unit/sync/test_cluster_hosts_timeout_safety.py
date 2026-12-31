"""Regression tests for timeout handling and response validation in app.sync.cluster_hosts."""

from __future__ import annotations

import threading
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.sync import cluster_hosts


def test_discover_reachable_nodes_returns_fast_nodes_when_one_stalls(
    monkeypatch,
) -> None:
    """A stalled probe must not crash discover_reachable_nodes() or block shutdown."""
    fast_node = SimpleNamespace(name="fast-1", best_ip="192.0.2.1")
    slow_node = SimpleNamespace(name="slow-1", best_ip="192.0.2.2")
    release_slow = threading.Event()

    def fake_check(ip: str, port: int, path: str = "/status", timeout: int = 5):
        if ip == "192.0.2.1":
            return {"status": "ok"}
        release_slow.wait(timeout=3.0)
        return {"status": "late"}

    monkeypatch.setattr(cluster_hosts, "get_active_nodes", lambda: [fast_node, slow_node])
    monkeypatch.setattr(cluster_hosts, "check_http_endpoint", fake_check)

    # Use timeout=-9.9 so timeout + 10 = 0.1s inside discover_reachable_nodes
    start = time.monotonic()
    try:
        reachable = cluster_hosts.discover_reachable_nodes(port=8766, timeout=-9.9)
        elapsed = time.monotonic() - start
    finally:
        release_slow.set()

    assert reachable == [(fast_node, {"status": "ok"})]
    assert elapsed < 0.8, f"discover_reachable_nodes blocked for {elapsed:.2f}s on stalled worker"


def test_discover_reachable_nodes_catches_distinct_futures_timeout_error(
    monkeypatch,
) -> None:
    """On Python 3.10 concurrent.futures.TimeoutError is distinct from built-in TimeoutError."""

    class _Py310FuturesTimeoutError(Exception):
        pass

    fast_node = SimpleNamespace(name="fast-1", best_ip="192.0.2.1")
    slow_node = SimpleNamespace(name="slow-1", best_ip="192.0.2.2")
    monkeypatch.setattr(cluster_hosts, "get_active_nodes", lambda: [fast_node, slow_node])
    monkeypatch.setattr(
        cluster_hosts,
        "check_http_endpoint",
        lambda ip, port, path="/status", timeout=5: {"status": "ok"},
    )
    monkeypatch.setattr(cluster_hosts, "FuturesTimeoutError", _Py310FuturesTimeoutError)

    def fake_as_completed(futures, timeout=None):
        iterator = iter(futures)
        first = next(iterator)
        first.result()
        yield first
        raise _Py310FuturesTimeoutError("1 (of 2) futures unfinished")

    monkeypatch.setattr(cluster_hosts, "as_completed", fake_as_completed)

    reachable = cluster_hosts.discover_reachable_nodes(port=8766, timeout=1)
    assert reachable == [(fast_node, {"status": "ok"})]


def test_check_http_endpoint_rejects_non_dict_json() -> None:
    """check_http_endpoint() must return None when an endpoint returns a JSON list or scalar."""

    class _FakeResponse(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    with patch(
        "app.sync.cluster_hosts.urllib.request.urlopen",
        return_value=_FakeResponse(b"[1, 2, 3]"),
    ):
        assert cluster_hosts.check_http_endpoint("192.0.2.1", 8766) is None


def test_load_hosts_config_returns_empty_on_non_utf8_file(
    tmp_path: Path, monkeypatch
) -> None:
    """load_hosts_config() must return {} on non-UTF-8 files instead of crashing."""
    bad_yaml = tmp_path / "distributed_hosts.yaml"
    bad_yaml.write_bytes(b"\xff\xfe\x00not-utf8")
    monkeypatch.setattr(cluster_hosts, "HOSTS_CONFIG", bad_yaml)

    assert cluster_hosts.load_hosts_config() == {}
