"""Give back the memory of search trees that no later move can use.

A player keeps the whole tree of its last search, because training code reads
the visit counts at its root. The next move only goes on from the branch of
the move that was played. In the live service the rest stayed in memory for as
long as the player did: up to 2 GB for one player of a large board.

The nodes of a tree point at their parents and back, so dropping the root
frees nothing until Python's next full garbage collection. ``take_apart`` cuts
these links, and each node is freed as it goes. That takes a while for a large
tree, so ``TreeCleaner`` does it in a thread of its own once the player has let
go of the tree. Python runs one thread at a time, so it lets the reply leave
first and then works in short slices, to leave most of the time to searches.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger(__name__)

REPLY_FIRST_SECONDS = 0.1
WORK_SECONDS = 0.002
REST_SECONDS = 0.008

_TREES = ("last_root", "last_root_lite", "_training_root", "_training_root_lite")


def take_apart(roots: Iterable[Any], keep: Iterable[Any] = (), rest: float = 0.0) -> int:
    """Cut the links of every node under ``roots``, but leave the trees in ``keep`` whole.

    With ``rest``, sleep that long after every ``WORK_SECONDS`` of work.
    Returns the number of nodes taken apart.
    """
    kept = {id(node): node for node in keep if node is not None}  # holds them, so no id is used again
    todo = [node for node in roots if node is not None]
    count = 0
    until = time.perf_counter() + WORK_SECONDS
    while todo:
        node = todo.pop()
        if id(node) in kept:
            continue
        children, node.children, node.parent = node.children, [], None
        todo += children
        count += 1
        if rest:
            del node, children  # frees the node now, so that it counts as work
            if time.perf_counter() > until:
                time.sleep(rest)
                until = time.perf_counter() + WORK_SECONDS
    return count


class TreeCleaner:
    """One background thread that takes finished trees apart, in order."""

    def __init__(self) -> None:
        self._trees: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pending = 0
        self._idle = threading.Condition(self._lock)

    def add(self, roots: list[Any], keep: list[Any]) -> None:
        with self._lock:
            self._pending += 1
            if self._thread is None or not self._thread.is_alive():  # also after a fork
                self._thread = threading.Thread(target=self._run, name="finished-trees", daemon=True)
                self._thread.start()
        self._trees.put((roots, keep))

    def _run(self) -> None:
        while True:
            work = self._trees.get()
            try:
                time.sleep(REPLY_FIRST_SECONDS)
                take_apart(*work, rest=REST_SECONDS)
            except Exception:  # the next tree must still be freed
                logger.exception("could not take a finished search tree apart")
            del work
            with self._lock:
                self._pending -= 1
                self._idle.notify_all()

    def wait(self, timeout: float = 30.0) -> bool:
        """For tests and measurements: until every tree given so far is gone."""
        with self._lock:
            return self._idle.wait_for(lambda: not self._pending, timeout)


tree_cleaner = TreeCleaner()


def release_player(player: Any) -> None:
    """Free the trees and batcher resources of a player that will not move again."""
    batcher = getattr(player, "nn_batcher", None)
    if batcher is not None:
        shutdown = getattr(batcher, "shutdown", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception:
                logger.exception("could not shut down player nn_batcher")
        with contextlib.suppress(AttributeError, TypeError):
            player.nn_batcher = None
    trees = [getattr(player, name, None) for name in _TREES]
    if any(tree is not None for tree in trees):
        tree_cleaner.add(trees, [])
