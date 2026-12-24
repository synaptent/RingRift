"""Pauses self-play that keeps failing right after its start on this node.

A job that stops at once, for example because its network does not load, frees
its slot at once, and the next one like it was started without limit. After
three such failures in a row for one board, player count and engine mode, the
node pauses that combination: 5 minutes at first, twice as long each time it
fails again, at most an hour. One good job clears it.

POST /selfplay/start does not refuse paused work: its callers would then start
the same job over SSH, or count a failed connection to this node.
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger("p2p_orchestrator")

QUICK_FAILURE_SECONDS = 60.0  # A job that fails later than this did start
FAILURES_BEFORE_PAUSE = 3
FIRST_PAUSE_SECONDS = 300.0
MAX_PAUSE_SECONDS = 3600.0

# A node with a pause asks the leader for this instead of "selfplay". A leader too
# old to skip the paused work doesn't know the word and gives it no self-play at all.
UNPAUSED_SELFPLAY = "unpaused_selfplay"


def pause_key(board_type: str, num_players: int, engine_mode: str | None) -> str:
    """The name of a combination, also sent to the leader with a claim."""
    return f"{board_type}:{num_players}:{engine_mode or 'gumbel-mcts'}"


class SelfplayPauses:
    """Quick failures and pauses of this node. Kept in memory only."""

    now = staticmethod(time.monotonic)

    def __init__(self) -> None:
        self._failures: dict[str, int] = {}
        self._paused: dict[str, tuple[float, float]] = {}  # key -> (start, end) of the last pause

    def clear(self) -> None:
        self._failures.clear()
        self._paused.clear()

    def remaining(self, key: str) -> float:
        """Seconds until this combination may start again, 0 if it may now."""
        return max(0.0, self._paused.get(key, (0.0, 0.0))[1] - self.now())

    def active(self) -> list[str]:
        """The combinations that are paused now."""
        return sorted(key for key in list(self._paused) if self.remaining(key) > 0)

    def record(self, key: str, started_at: float, succeeded: bool) -> None:
        """Count a finished job. ``started_at`` is what now() gave at its start."""
        now = self.now()
        if succeeded or now - started_at >= QUICK_FAILURE_SECONDS:
            self._failures.pop(key, None)
            self._paused.pop(key, None)
            return
        if key in self._paused and started_at < self._paused[key][0]:
            return  # Started together with the jobs that led to this pause

        failures = self._failures[key] = self._failures.get(key, 0) + 1
        if failures < FAILURES_BEFORE_PAUSE:
            return
        doublings = min(failures - FAILURES_BEFORE_PAUSE, 10)
        pause = min(FIRST_PAUSE_SECONDS * 2**doublings, MAX_PAUSE_SECONDS)
        self._paused[key] = (now, now + pause)
        logger.error(
            f"Self-play {key} failed {failures} times in a row right after its start; "
            f"paused on this node for {pause / 60:.0f} minutes"
        )


selfplay_pauses = SelfplayPauses()
