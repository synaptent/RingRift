"""Keep Python's full garbage collections out of a move's thinking time.

A full collection stops the process while it looks at every object it holds.
Search trees are kept between moves, so in a busy service that takes from a
few tenths of a second to seconds, and a search caught by one just before its
deadline answers that much late. While searches run, only the short
collections of new objects go on. The full one follows after the last reply,
by Python's own rule: once the old objects have grown by a quarter. If
searches never leave a gap it runs anyway once they have doubled, so memory
stays bounded.
"""

from __future__ import annotations

import gc
import threading

GROWTH_BETWEEN = 1.25
GROWTH_ALWAYS = 2.0
# Lets the reply leave first: a collection stops the event loop too.
DELAY_SECONDS = 0.1
NEVER = 2**31 - 1


class FullCollections:
    """Counts running searches and decides when old objects are collected."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._searches = 0
        self._usual: tuple[int, int, int] | None = None  # thresholds to put back
        self._after_last = 0
        self._waiting = False

    def search_started(self) -> None:
        with self._lock:
            self._searches += 1
            if self._usual is None:
                self._usual = gc.get_threshold()
                gc.set_threshold(*self._usual[:2], NEVER)

    def search_finished(self) -> None:
        with self._lock:
            self._searches -= 1
            if self._waiting:
                return
            self._waiting = True
        timer = threading.Timer(DELAY_SECONDS, self.collect_if_due)
        timer.daemon = True
        timer.start()

    def collect_if_due(self) -> None:
        # Not under the lock: a collection may run other code's finalizers.
        if gc.isenabled() and self._due():
            gc.collect()
            self._after_last = len(gc.get_objects(2))
        with self._lock:
            self._waiting = False
            if not self._searches and self._usual is not None:
                gc.set_threshold(*self._usual)
                self._usual = None

    def _due(self) -> bool:
        limit = (GROWTH_ALWAYS if self._searches else GROWTH_BETWEEN) * self._after_last
        # Listing the old objects is slow too, so first the most that can have been added.
        young, middle, _ = gc.get_threshold()
        added = gc.get_count()[2] * (young + 1) * (middle + 1)
        return self._after_last + added > limit and len(gc.get_objects(2)) > limit


full_collections = FullCollections()
