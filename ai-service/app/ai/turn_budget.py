"""Soft selection deadlines and whole-turn clocks.

The service grants one think allowance per selection, separate from its hard
HTTP timeout. The local match runner shares one allowance across a whole turn,
including bookkeeping. Neither timer changes game clocks or ladder defaults.
"""

from __future__ import annotations

import ctypes
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models import AIConfig, GameState


class StopSignal(Event):
    """An Event, set once, that compiled code can read without the interpreter lock."""

    def __init__(self) -> None:
        super().__init__()
        self.flag = ctypes.c_int(0)

    def set(self) -> None:
        # The flag last: a search that ends because of it must find the event set.
        super().set()
        self.flag.value = 1


_cutoff: ContextVar[float | None] = ContextVar("decision_cutoff", default=None)
_cancelled: ContextVar[StopSignal | None] = ContextVar("cancelled_search", default=None)


@contextmanager
def cancellation_signal() -> Iterator[Event]:
    """Share a per-invocation stop signal with the worker's copied context."""
    signal = StopSignal()
    token = _cancelled.set(signal)
    try:
        yield signal
    finally:
        _cancelled.reset(token)


def active_deadline() -> float | None:
    return _cutoff.get()


@contextmanager
def selection_deadline(think_ms: int) -> Iterator[None]:
    """Limit new search work without extending a surrounding turn budget."""
    current = active_deadline()
    deadline = time.monotonic() + think_ms / 1000
    token = _cutoff.set(min(current, deadline) if current is not None else deadline)
    try:
        yield
    finally:
        _cutoff.reset(token)


def search_cancelled() -> bool:
    signal = _cancelled.get()
    return signal is not None and signal.is_set()


def cancel_flag() -> ctypes.c_int | None:
    """Not 0 once the search around this call is cancelled, for compiled code. None: it cannot be cancelled."""
    signal = _cancelled.get()
    return None if signal is None else signal.flag


def check_search_cancelled() -> None:
    """A cancelled transport no longer needs even a partial search result."""
    if search_cancelled():
        raise TimeoutError("search was cancelled")


def decision_expired() -> bool:
    if search_cancelled():
        return True
    deadline = active_deadline()
    return deadline is not None and time.monotonic() >= deadline


def out_of_time(think_ms: float | None) -> Callable[[], bool]:
    """A check that turns true ``think_ms`` from now (None or 0: no limit of its
    own) or when the caller's deadline passes, whichever is first."""
    end = time.monotonic() + think_ms / 1000 if think_ms else float("inf")
    return lambda: time.monotonic() >= end or decision_expired()


# All fractions are of the same turn's remaining time, for both opponents.
# Capture chains and line/territory payments may have several more choices.
DECISION_FRACTIONS = {
    "ring_placement": 0.45,
    "movement": 0.75,
    "capture": 0.40,
    "chain_capture": 0.40,
    "line_processing": 0.40,
    "territory_processing": 0.40,
    "forced_elimination": 0.75,
}


# Both 2-second pilots timed out during the fourth capture choice.
# Reserve roughly 27% of the turn after placement and movement, and
# retain 80% at each repeatable choice. The hard clock is unchanged.
EXPLICIT_FRACTIONS = {
    "ring_placement": 0.40,
    "movement": 0.55,
    "capture": 0.20,
    "chain_capture": 0.20,
    "line_processing": 0.20,
    "territory_processing": 0.20,
    "forced_elimination": 0.75,
}


def decision_allowance(
    phase: str, remaining_ms: int, *, legacy: bool = False, explicit: bool = False
) -> int:
    """Keep movement time after placement and time for later decisions."""
    if type(remaining_ms) is not int or remaining_ms <= 0:
        raise ValueError("Expected a positive remaining budget")
    fraction = (EXPLICIT_FRACTIONS if explicit else DECISION_FRACTIONS)[phase]
    if legacy and phase != "ring_placement":
        fraction = 0.75  # Only to audit pre-change format 2 files.
    return max(1, int(remaining_ms * fraction))


class TurnBudget:
    """Allocate fractions of remaining time, carrying unused time forward."""

    def __init__(
        self, state: GameState, milliseconds: int, *, now: Callable[[], float] = time.monotonic
    ):
        if type(milliseconds) is not int or milliseconds <= 0:
            raise ValueError("turn time must be positive milliseconds")
        self.owner = (state.id, state.current_player)
        self.explicit = (getattr(state, "rules_options", None) or {}).get("turnProtocol") == "explicit-v2"
        self.now = now
        self.start = now()
        self.deadline = self.start + milliseconds / 1000
        self.allowances: list[int] = []
        self.remaining_at_decision_ms = 0

    def remaining_ms(self) -> int:
        return max(0, int((self.deadline - self.now()) * 1000))

    def check(self) -> None:
        if self.now() >= self.deadline:
            raise TimeoutError("whole-turn search budget exhausted")

    @contextmanager
    def decision(self, state: GameState, config: AIConfig) -> Iterator[None]:
        if (state.id, state.current_player) != self.owner:
            raise ValueError("search clock belongs to a different game or player")
        self.check()
        # Reserve movement time after placement, then leave space for further
        # captures and optional choices. Identical policy for every arm.
        raw_phase = state.current_phase
        phase = raw_phase.value if hasattr(raw_phase, "value") else str(raw_phase)
        remaining = self.remaining_ms()
        if not remaining:
            raise TimeoutError("no time for another decision")
        self.remaining_at_decision_ms = remaining
        allowance = decision_allowance(phase, remaining, explicit=self.explicit)
        self.allowances.append(allowance)
        previous = config.think_time
        config.think_time = allowance
        candidate = min(self.deadline, self.now() + allowance / 1000)
        outer = active_deadline()
        if outer is not None:
            candidate = min(outer, candidate)
        token = _cutoff.set(candidate)
        try:
            yield
            self.check()
        finally:
            _cutoff.reset(token)
            config.think_time = previous
