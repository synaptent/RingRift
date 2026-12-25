"""Bounded transposition table with LRU eviction for memory-limited search."""

from __future__ import annotations

import itertools
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Hashable
from typing import Any
from weakref import WeakSet

logger = logging.getLogger(__name__)


class BoundedTranspositionTable:
    """LRU-evicting transposition table with configurable memory limit."""

    def __init__(
        self, max_entries: int = 100_000, entry_size_estimate: int = 4000
    ) -> None:
        """Initialize the transposition table.

        Args:
            max_entries: Maximum number of entries before eviction
            entry_size_estimate: Approximate bytes per entry for memory calc
                Note: entries include children_values dict which can contain
                50+ (move, value) pairs. Realistic sizes are 2-10KB per entry.
        """
        self._table: OrderedDict[Hashable, Any] = OrderedDict()
        self.max_entries = max_entries
        self.entry_size_estimate = entry_size_estimate
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @classmethod
    def from_memory_limit(
        cls, memory_limit_bytes: int, entry_size_estimate: int = 4000
    ) -> BoundedTranspositionTable:
        """Create table with entries capped by memory limit.

        Args:
            memory_limit_bytes: Maximum memory to use in bytes
            entry_size_estimate: Approximate bytes per entry (default: 4000)
                Note: entries include children_values dict which can contain
                50+ (move, value) pairs. Realistic sizes are 2-10KB per entry.

        Returns:
            BoundedTranspositionTable configured for the memory limit
        """
        if entry_size_estimate <= 0:
            raise ValueError("entry_size_estimate must be positive")
        max_entries = max(1000, memory_limit_bytes // entry_size_estimate)
        return cls(
            max_entries=max_entries, entry_size_estimate=entry_size_estimate
        )

    def get(self, key: Hashable) -> Any | None:
        """Get value, moving to end if found (LRU).

        Args:
            key: The key to look up

        Returns:
            The value if found, None otherwise
        """
        table = self._table
        if key in table:
            table.move_to_end(key)
            self.hits += 1
            return table[key]
        self.misses += 1
        return None

    def put(self, key: Hashable, value: Any) -> None:
        """Add entry, evicting oldest if at capacity.

        Args:
            key: The key to store
            value: The value to store
        """
        if self.max_entries <= 0:
            return
        table = self._table
        if key in table:
            table[key] = value
            table.move_to_end(key)
            return
        while len(table) >= self.max_entries:
            table.popitem(last=False)
            self.evictions += 1
        table[key] = value

    def discard(self, key: Hashable) -> None:
        """Remove an entry if it is there."""
        self._table.pop(key, None)

    def __contains__(self, key: Hashable) -> bool:
        """Check if key exists in table."""
        return key in self._table

    def __len__(self) -> int:
        """Return number of entries in table."""
        return len(self._table)

    def clear(self) -> None:
        """Clear all entries and reset stats."""
        self._table.clear()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def stats(self) -> dict:
        """Return usage statistics.

        Returns:
            Dictionary with entries, max_entries, hits, misses, evictions,
            hit_rate, and estimated_memory_mb.
        """
        total_lookups = self.hits + self.misses
        hit_rate = self.hits / total_lookups if total_lookups > 0 else 0.0
        estimated_memory_mb = (
            len(self._table) * self.entry_size_estimate / (1024**2)
        )
        return {
            "entries": len(self._table),
            "max_entries": self.max_entries,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": hit_rate,
            "estimated_memory_mb": estimated_memory_mb,
        }


# Python objects around one stored result: key, tuple, value, array header, list and dict slot.
ENTRY_OVERHEAD_BYTES = 600


def entry_bytes(value: Any) -> int:
    """What one stored ``(value, policy)`` takes; the policy array is nearly all of it."""
    parts = value if isinstance(value, tuple) else (value,)
    return ENTRY_OVERHEAD_BYTES + sum(int(getattr(part, "nbytes", 0)) for part in parts)


class ProcessTableLimit:
    """One byte limit for all the tables that share it in this process.

    The service keeps a player, with its table, for each seat of each recent
    game, so a limit per table does not bound the process. When the tables
    together pass the limit, the entry unused for longest goes first, whichever
    table it is in: in practice positions of earlier moves and finished games.
    """

    def __init__(self, limit_bytes: int) -> None:
        self.limit_bytes = limit_bytes
        self.lock = threading.RLock()  # searches of different games run in threads
        self.tables: WeakSet[SharedLimitTable] = WeakSet()  # a dropped player's table leaves by itself
        self.clock = itertools.count()

    def used_bytes(self) -> int:
        with self.lock:
            return sum(table.used_bytes for table in self.tables)

    def make_room(self, newest: SharedLimitTable) -> None:
        """Drop the oldest entries until the limit holds, but never the one just stored."""
        used = self.used_bytes()
        while used > self.limit_bytes:
            holders = [t for t in self.tables if len(t) > (t is newest)]
            if not holders:
                return
            used -= min(holders, key=SharedLimitTable.oldest_use).drop_oldest()

    def __deepcopy__(self, memo: dict) -> ProcessTableLimit:
        return self


class SharedLimitTable(BoundedTranspositionTable):
    """LRU table limited by the real size of its entries, alone and with others.

    A dropped entry is only a cached network result: if the search meets that
    position again it asks the network again.
    """

    def __init__(self, own_limit_bytes: int, shared: ProcessTableLimit) -> None:
        super().__init__(max_entries=max(1, own_limit_bytes // ENTRY_OVERHEAD_BYTES))
        self.own_limit_bytes = own_limit_bytes
        self.used_bytes = 0
        self._shared = shared
        with shared.lock:
            shared.tables.add(self)

    def __setstate__(self, state: dict) -> None:
        """A copy takes memory of its own, so it joins the limit too."""
        self.__dict__.update(state)
        with self._shared.lock:
            self._shared.tables.add(self)
            self._shared.make_room(self)

    def oldest_use(self) -> int:
        return next(iter(self._table.values()))[2]

    def drop_oldest(self) -> int:
        _, (_, size, _) = self._table.popitem(last=False)
        self.used_bytes -= size
        self.evictions += 1
        return size

    def get(self, key: Hashable) -> Any | None:
        with self._shared.lock:
            entry = self._table.get(key)
            if entry is None:
                self.misses += 1
                return None
            self.hits += 1
            entry[2] = next(self._shared.clock)
            self._table.move_to_end(key)
            return entry[0]

    def put(self, key: Hashable, value: Any) -> None:
        size = entry_bytes(value)
        with self._shared.lock:
            self.discard(key)
            self._table[key] = [value, size, next(self._shared.clock)]
            self.used_bytes += size
            while self.used_bytes > self.own_limit_bytes and len(self._table) > 1:
                self.drop_oldest()
            self._shared.make_room(self)

    def discard(self, key: Hashable) -> None:
        with self._shared.lock:
            entry = self._table.pop(key, None)
            if entry is not None:
                self.used_bytes -= entry[1]

    def clear(self) -> None:
        with self._shared.lock:
            super().clear()
            self.used_bytes = 0

    def stats(self) -> dict:
        return {**super().stats(), "estimated_memory_mb": self.used_bytes / (1024**2)}


def _mcts_table_limit_bytes() -> int:
    """``RINGRIFT_MCTS_TABLE_MB``: all MCTS tables of one process together."""
    raw = os.environ.get("RINGRIFT_MCTS_TABLE_MB", "")
    try:
        megabytes = int(raw) if raw else 1024
        if megabytes <= 0:
            raise ValueError
    except ValueError:
        logger.warning("RINGRIFT_MCTS_TABLE_MB=%r is not a positive whole number; using 1024", raw)
        megabytes = 1024
    return megabytes * 1024**2


MCTS_TABLES = ProcessTableLimit(_mcts_table_limit_bytes())
