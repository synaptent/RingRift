"""Regression tests for non-blocking timeout and Python 3.10 FuturesTimeoutError in train_cli."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from app.coordination import sync_facade  # Loaded here, not while the test measures time
from app.distributed import data_catalog
from app.training import train_cli


@pytest.mark.asyncio
async def test_preflight_cluster_check_does_not_block_or_crash_on_futures_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When _preflight_cluster_check runs under an active event loop and sync stalls,
    it must catch concurrent.futures.TimeoutError (even as a distinct Py3.10 class)
    and shut down the ThreadPoolExecutor without waiting for the stuck worker.
    """

    class _Py310FuturesTimeoutError(Exception):
        pass

    mock_registry = MagicMock()
    mock_registry.get_cluster_status.return_value = {
        "hex8_2p": {"local": 100, "cluster": 5000, "owc": 0, "s3": 0, "total": 5100}
    }

    release_worker = threading.Event()

    async def stuck_sync(**kwargs):
        release_worker.wait(timeout=3.0)
        return MagicMock(success=True)

    mock_facade = MagicMock()
    mock_facade.trigger_priority_sync = stuck_sync

    real_executor_cls = concurrent.futures.ThreadPoolExecutor
    shutdown_calls: list[tuple[bool, bool]] = []

    class _SpyExecutor(real_executor_cls):
        def submit(self, fn, *args, **kwargs):
            fut = super().submit(fn, *args, **kwargs)
            real_result = fut.result

            def short_result(timeout=None):
                try:
                    return real_result(timeout=0.05)
                except (TimeoutError, concurrent.futures.TimeoutError) as exc:
                    raise _Py310FuturesTimeoutError("worker stalled") from exc

            fut.result = short_result  # type: ignore[method-assign]
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))
            return super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", _SpyExecutor)
    monkeypatch.setattr(concurrent.futures, "TimeoutError", _Py310FuturesTimeoutError)

    start = time.monotonic()
    try:
        with (
            patch("app.distributed.data_catalog.get_data_registry", return_value=mock_registry),
            patch("app.coordination.sync_facade.get_sync_facade", return_value=mock_facade),
        ):
            result = train_cli._preflight_cluster_check(
                board_type="hex8",
                num_players=2,
                sync_threshold=5000,
                sync_timeout=1.0,
            )
        elapsed = time.monotonic() - start
    finally:
        release_worker.set()

    assert result["sync_triggered"] is True
    assert result["sync_completed"] is False
    assert shutdown_calls == [(False, True)]
    assert elapsed < 0.8, f"_preflight_cluster_check blocked for {elapsed:.2f}s on stuck sync"
