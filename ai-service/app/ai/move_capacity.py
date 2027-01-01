"""Bound native AI workers and prevent concurrent use of a seat's search tree."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from typing import Any, TypeVar

from .finished_trees import release_player
from .search_gc import full_collections
from .turn_budget import cancellation_signal

logger = logging.getLogger(__name__)
T = TypeVar("T")


class MoveBusy(Exception):
    """Rejected before allocating or touching an AI."""


class MoveCapacity:
    def __init__(self, limit: int):
        self.limit = limit
        self.executor = ThreadPoolExecutor(
            max_workers=limit, thread_name_prefix="ai-move"
        )
        self._lock = threading.Lock()
        self._active: set[tuple[str, int]] = set()
        self._requests = 0
        self._idle = threading.Event()
        self._idle.set()

    def wait_until_idle(self, timeout: float) -> bool:
        """Drain outstanding native work between isolated local probes."""
        return self._idle.wait(timeout)

    def is_active(self, seat: tuple[str, int] | None) -> bool:
        """Whether a request for this seat, or a worker it left behind, still runs."""
        with self._lock:
            return seat in self._active

    def reserve(self, game_id: str, player: int) -> MoveSlot:
        return self.reserve_many([(game_id, player)])

    def reserve_many(self, seats: Iterable[tuple[str, int]]) -> MoveSlot:
        """Reserve all seats atomically. A batch needs one worker slot."""
        keys = frozenset(seats)
        if not keys:
            raise ValueError("No seats to reserve")
        with self._lock:
            if not self._active.isdisjoint(keys):
                raise MoveBusy("ai_turn_in_progress")
            if self._requests >= self.limit:
                raise MoveBusy("ai_capacity_exhausted")
            self._active.update(keys)
            self._requests += 1
            self._idle.clear()
        full_collections.search_started()
        return MoveSlot(self, keys)


class MoveSlot:
    """Release after both the request and every native worker have finished.

    Cancelling an awaiting coroutine cannot stop a thread already inside a
    model. A callback on the underlying concurrent future observes its actual
    completion, even if the HTTP client's event loop has closed.
    """

    def __init__(self, owner: MoveCapacity, keys: frozenset[tuple[str, int]]):
        self.owner = owner
        self.keys = keys
        self.cache_keys: set[str] = set()
        self._workers = 0
        self._closed = False
        self._released = False
        self._deferred_releases: list[tuple[Any, Callable[[Any], None]]] = []

    def defer_release(
        self,
        player: Any,
        release: Callable[[Any], None] = release_player,
    ) -> None:
        """Release ``player`` once this slot is closed and all of its workers have exited."""
        release_now = False
        with self.owner._lock:
            if self._released:
                release_now = True
            else:
                self._deferred_releases.append((player, release))
        if release_now:
            self._run_deferred([(player, release)])

    @staticmethod
    def _run_deferred(items: list[tuple[Any, Callable[[Any], None]]]) -> None:
        for player, release in items:
            try:
                release(player)
            except Exception:
                logger.exception("Deferred AI tree release failed")

    async def run(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        with cancellation_signal() as stop:
            with self.owner._lock:
                if self._closed:
                    raise RuntimeError("closed move slot")
                future = self.owner.executor.submit(copy_context().run, fn, *args, **kwargs)
                self._workers += 1
            future.add_done_callback(self._finished)
            try:
                return await asyncio.wrap_future(future)
            except asyncio.CancelledError:
                stop.set()
                raise

    def _release_locked(self) -> list[tuple[Any, Callable[[Any], None]]]:
        self._released = True
        self.owner._active.difference_update(self.keys)
        self.owner._requests -= 1
        full_collections.search_finished()
        if not self.owner._requests:
            self.owner._idle.set()
        deferred, self._deferred_releases = self._deferred_releases, []
        return deferred

    def _finished(self, _: Future[Any]) -> None:
        deferred: list[tuple[Any, Callable[[Any], None]]] = []
        with self.owner._lock:
            self._workers -= 1
            if self._closed and not self._workers:
                deferred = self._release_locked()
        if deferred:
            self._run_deferred(deferred)

    def close(self) -> None:
        deferred: list[tuple[Any, Callable[[Any], None]]] = []
        with self.owner._lock:
            if self._closed:
                return
            self._closed = True
            if not self._workers:
                deferred = self._release_locked()
        if deferred:
            self._run_deferred(deferred)
