"""Regression tests for _wait_for_model_availability timeout and error handling in selfplay_runner."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.training.selfplay_runner import SelfplayRunner


class _StubRunner(SelfplayRunner):
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            board_type="hex8",
            num_players=2,
            engine_mode=SimpleNamespace(value="gumbel-mcts"),
            require_neural_net=True,
        )

    def setup(self) -> None:
        return None

    def run_game(self, game_idx: int):
        raise NotImplementedError


@pytest.mark.asyncio
async def test_wait_for_model_availability_does_not_block_or_crash_on_futures_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Timed-out model wait under an active event loop must not crash or block shutdown."""

    class _Py310FuturesTimeoutError(Exception):
        pass

    runner = _StubRunner()
    release_worker = threading.Event()

    async def stuck_wait(board_type: str, num_players: int, timeout: float = 300.0) -> bool:
        release_worker.wait(timeout=3.0)
        return False

    fake_module = SimpleNamespace(
        check_model_availability=lambda board_type, num_players: False,
        wait_for_model_distribution=stuck_wait,
    )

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
                    raise _Py310FuturesTimeoutError("distribution wait stalled") from exc

            fut.result = short_result  # type: ignore[method-assign]
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))
            return super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", _SpyExecutor)
    monkeypatch.setattr(concurrent.futures, "TimeoutError", _Py310FuturesTimeoutError)

    start = time.monotonic()
    try:
        with patch.dict("sys.modules", {"app.coordination.unified_distribution_daemon": fake_module}):
            runner._wait_for_model_availability()
        elapsed = time.monotonic() - start
    finally:
        release_worker.set()

    assert shutdown_calls == [(False, True)]
    assert elapsed < 0.8, f"_wait_for_model_availability blocked for {elapsed:.2f}s"


@pytest.mark.asyncio
async def test_wait_for_model_availability_does_not_rerun_on_worker_runtime_error() -> None:
    """A RuntimeError from wait_for_model_distribution must not be mistaken for 'no running loop'."""
    runner = _StubRunner()
    call_count = 0

    async def failing_wait(board_type: str, num_players: int, timeout: float = 300.0) -> bool:
        nonlocal call_count
        call_count += 1
        raise RuntimeError("distribution daemon unavailable")

    fake_module = SimpleNamespace(
        check_model_availability=lambda board_type, num_players: False,
        wait_for_model_distribution=failing_wait,
    )

    with (
        patch.dict("sys.modules", {"app.coordination.unified_distribution_daemon": fake_module}),
        patch("app.training.selfplay_runner.logger") as mock_logger,
    ):
        runner._wait_for_model_availability()

    assert call_count == 1
    warn_messages = [str(call.args[0]) for call in mock_logger.warning.call_args_list]
    assert any("distribution daemon unavailable" in msg for msg in warn_messages)
    assert not any("running event loop" in msg for msg in warn_messages)
