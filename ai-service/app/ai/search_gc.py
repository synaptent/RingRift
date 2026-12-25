"""Keep Python's full garbage collections out of a move's thinking time.

A full collection stops the process while it looks at every object it holds.
Search trees are kept between moves, so in a busy service that takes from a
few tenths of a second to seconds, and a search caught by one just before its
deadline answers that much late.

From the first search on, only the short collections of new objects run by
themselves. A full one follows right after a reply, once the memory blocks
Python holds have grown by a quarter. If other searches are still running it
waits until they have doubled, so memory stays bounded. After a quiet spell one
last full collection runs and Python takes over again. Python must not take
over earlier: it also counts old objects that are already gone, so it could
start a full collection as soon as the next request arrives.
"""

from __future__ import annotations

import gc
import sys
import threading

GROWTH_BETWEEN = 1.25
GROWTH_ALWAYS = 2.0
# Lets the reply leave first: a collection stops the event loop too.
DELAY_SECONDS = 0.1
QUIET_SECONDS = 30.0
NEVER = 2**31 - 1


class FullCollections:
    """Counts running searches and decides when old objects are collected."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._searches = 0
        self._usual: tuple[int, int, int] | None = None  # thresholds to put back
        self._after_last = 0
        self._waiting = False
        self._quiet: threading.Timer | None = None

    def search_started(self) -> None:
        with self._lock:
            self._searches += 1
            if self._quiet is not None:
                self._quiet.cancel()
                self._quiet = None
            if self._usual is None:
                self._usual = gc.get_threshold()
                gc.set_threshold(*self._usual[:2], NEVER)

    def search_finished(self) -> None:
        with self._lock:
            self._searches -= 1
            if self._waiting:
                return
            self._waiting = True
        _later(DELAY_SECONDS, self.collect_if_due)

    def collect_if_due(self) -> None:
        # Not under the lock: a collection may run other code's finalizers.
        if self._due():
            self._collect()
        with self._lock:
            self._waiting = False
            if not self._searches and self._usual is not None and self._quiet is None:
                self._quiet = _later(QUIET_SECONDS, self.hand_back)

    def collect_when_quiet(self) -> None:
        """Collect in a thread now, unless a search is running or one has just ended.

        Then a collection is coming anyway. Without one, objects that point at
        each other would stay until enough new requests arrive.
        """
        if self._usual is None:
            _later(0, self._collect_unless_searching)

    def _collect_unless_searching(self) -> None:
        if not self._searches:
            self._collect()

    def hand_back(self) -> None:
        """No search for a while: collect once more and let Python decide again."""
        if self._searches:
            return
        self._collect()
        with self._lock:
            if not self._searches and self._usual is not None:
                gc.set_threshold(*self._usual)
                self._usual = self._quiet = None

    def _collect(self) -> None:
        if gc.isenabled():
            gc.collect()
            self._after_last = sys.getallocatedblocks()

    def _due(self) -> bool:
        limit = (GROWTH_ALWAYS if self._searches else GROWTH_BETWEEN) * self._after_last
        # Never gc.get_objects() here: the list holds a second reference to a tuple
        # that another search is still building, and that search then fails with
        # "bad argument to internal function".
        return sys.getallocatedblocks() > limit


def _later(seconds: float, action) -> threading.Timer:
    timer = threading.Timer(seconds, action)
    timer.daemon = True
    timer.start()
    return timer


full_collections = FullCollections()
