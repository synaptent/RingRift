"""Regression tests for DataSyncMixin._request_peer_manifest_sync()."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import scripts.p2p.mixins.data_sync_mixin as data_sync_mixin_mod
from scripts.p2p.mixins.data_sync_mixin import DataSyncMixin


class _DummyDataSync(DataSyncMixin):
    def __init__(self, peers: dict[str, object], handler) -> None:
        self._peer_snapshot = SimpleNamespace(get_snapshot=lambda: peers)
        self._handler = handler

    async def _request_peer_manifest(self, peer_info):
        return await self._handler(peer_info)


@pytest.mark.asyncio
async def test_request_peer_manifest_sync_does_not_deadlock_on_running_event_loop() -> None:
    """Calling _request_peer_manifest_sync inside a running loop must return the manifest."""
    expected = SimpleNamespace(node_id="peer-1", total_games=7)

    async def _fetch(_peer_info):
        await asyncio.sleep(0.01)
        return expected

    mixin = _DummyDataSync({"peer-1": SimpleNamespace(node_id="peer-1")}, _fetch)

    real_rcts = asyncio.run_coroutine_threadsafe

    def _fast_timeout_rcts(coro, loop):
        fut = real_rcts(coro, loop)
        real_result = fut.result

        def _capped_result(timeout=None):
            return real_result(timeout=min(timeout, 0.15) if timeout is not None else 0.15)

        fut.result = _capped_result  # type: ignore[method-assign]
        return fut

    with patch("asyncio.run_coroutine_threadsafe", side_effect=_fast_timeout_rcts):
        result = mixin._request_peer_manifest_sync("peer-1")

    assert result is expected


def test_request_peer_manifest_sync_works_without_running_event_loop() -> None:
    """Outside a running event loop, _request_peer_manifest_sync uses asyncio.run directly."""
    expected = SimpleNamespace(node_id="peer-2", total_games=3)

    async def _fetch(_peer_info):
        return expected

    mixin = _DummyDataSync({"peer-2": SimpleNamespace(node_id="peer-2")}, _fetch)
    assert mixin._request_peer_manifest_sync("peer-2") is expected


@pytest.mark.asyncio
async def test_request_peer_manifest_sync_runtime_error_not_retried_and_nonblocking_timeout() -> None:
    """RuntimeError from _request_peer_manifest must not trigger a second call; timeout must not hang."""
    calls = 0

    async def _boom(_peer_info):
        nonlocal calls
        calls += 1
        raise RuntimeError("transport failed")

    mixin_err = _DummyDataSync({"peer-1": SimpleNamespace(node_id="peer-1")}, _boom)
    assert mixin_err._request_peer_manifest_sync("peer-1") is None
    assert calls == 1

    release = threading.Event()
    timer = threading.Timer(0.8, release.set)
    timer.start()
    try:
        async def _hung(_peer_info):
            await asyncio.to_thread(release.wait, 3.0)
            return SimpleNamespace(node_id="peer-1")

        mixin_hung = _DummyDataSync({"peer-1": SimpleNamespace(node_id="peer-1")}, _hung)
        with patch.object(data_sync_mixin_mod, "_PEER_MANIFEST_SYNC_TIMEOUT", 0.1):
            t0 = time.monotonic()
            res = mixin_hung._request_peer_manifest_sync("peer-1")
            elapsed = time.monotonic() - t0

        assert res is None
        assert elapsed < 0.5, f"Expected prompt non-blocking timeout, took {elapsed:.2f}s"
    finally:
        release.set()
        timer.cancel()


@pytest.mark.asyncio
async def test_request_peer_manifest_sync_handles_distinct_py310_futures_timeout() -> None:
    """A distinct concurrent.futures.TimeoutError (Python 3.10) must trigger non-blocking shutdown."""
    class _DistinctFuturesTimeoutError(Exception):
        pass

    shutdown_calls: list[tuple[bool, bool]] = []

    class _FakeFuture:
        def result(self, timeout=None):
            raise _DistinctFuturesTimeoutError("timed out")

    class _FakeExecutor:
        def __init__(self, max_workers=1):
            self.max_workers = max_workers

        def submit(self, fn, *args, **kwargs):
            for arg in args:
                if asyncio.iscoroutine(arg):
                    arg.close()
            return _FakeFuture()

        def shutdown(self, wait=True, *, cancel_futures=False):
            shutdown_calls.append((wait, cancel_futures))

    async def _noop(_peer_info):
        return None

    mixin = _DummyDataSync({"peer-1": SimpleNamespace(node_id="peer-1")}, _noop)
    with (
        patch.object(concurrent.futures, "ThreadPoolExecutor", _FakeExecutor),
        patch.object(data_sync_mixin_mod, "ThreadPoolExecutor", _FakeExecutor, create=True),
        patch.object(
            data_sync_mixin_mod,
            "FuturesTimeoutError",
            _DistinctFuturesTimeoutError,
            create=True,
        ),
    ):
        assert mixin._request_peer_manifest_sync("peer-1") is None

    assert shutdown_calls == [(False, True)]
