"""One time limit for all the steps of a computer turn.

A turn reaches the service as several requests (place, move, maybe captures,
lines and territory), and each may use the level's full think time. With
``LadderTierConfig.turn_limit`` set, the steps share that many times the think
time instead: each gets a part of what the turn has left, as in turn_budget, and
time a step does not use stays for the later ones.

The limit is a target. The turn guard keeps the time it has at this level, and
every search gets at least ``LEAST`` of the think time, so that it can finish
looking at one move. ``_TURN_LIMIT_TIERS`` in ladder_config.py says which levels
have a limit.

The steps of one turn can reach different service processes. So each answer
returns what the turn has used, and the caller sends that with the next step.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager

from ..models import GamePhase, GameState, MoveType
from .turn_budget import decision_allowance

LEAST = 0.05
# Seats remembered. One that was forgotten gets a full turn again.
SEATS = 4096
# No step takes this long; the service stops one much earlier.
MOST_MS = 600_000

_FIRST_STEPS = {MoveType.PLACE_RING, MoveType.SKIP_PLACEMENT, MoveType.NO_PLACEMENT_ACTION}


def turn_start(state: GameState, player: int) -> int | None:
    """Index in the move history of this turn's first move; None when the history doesn't say."""
    history = state.move_history
    start = len(history)
    if state.current_phase == GamePhase.RING_PLACEMENT:
        return start
    while start and history[start - 1].player == player:
        start -= 1
        if history[start].type in _FIRST_STEPS:
            break
    return start if history else None


def readable_steps(sent: object) -> dict[int, int] | None:
    """A record as ``TurnClock.used`` returned it, after JSON. Anything else counts as none and never fails a move."""
    if not isinstance(sent, dict):
        return None
    try:
        steps = {int(ply): ms for ply, ms in sent.items()}
    except (TypeError, ValueError):
        return None
    return steps if all(type(ms) is int and 0 <= ms <= MOST_MS for ms in steps.values()) else None


class TurnClock:
    """What each seat's current turn has used so far."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # (game id, player) -> (index of the turn's first move, {number of moves before the step: ms})
        self._turns: OrderedDict[tuple[str, int], tuple[int, dict[int, int]]] = OrderedDict()

    def _steps_before(self, state: GameState, player: int, start: int, sent: dict[int, int] | None) -> dict[int, int]:
        """This turn's steps before this one: as the caller sent them, else as remembered here."""
        # Steps from here on were taken back, or this one is asked again.
        before = range(start, len(state.move_history))
        known, used = self._turns.get((state.id, player), (None, {}))
        return {p: ms for p, ms in (sent or {}).items() if p in before} or (
            {p: ms for p, ms in used.items() if p in before} if known == start else {}
        )

    def allowance(
        self, state: GameState, player: int, think_ms: int, limit: float, sent: dict[int, int] | None = None
    ) -> int:
        """Milliseconds for this step of a turn that may take ``limit`` times ``think_ms``.

        ``sent`` is what ``used`` returned after an earlier step, maybe in another process.
        """
        start = turn_start(state, player)
        if start is None or state.current_phase == GamePhase.GAME_OVER:
            return think_ms
        with self._lock:
            spent = sum(self._steps_before(state, player, start, sent).values())
        left = int(limit * think_ms) - spent
        part = decision_allowance(state.current_phase.value, left) if left > 0 else 0
        return min(think_ms, max(int(LEAST * think_ms), part))

    @contextmanager
    def step(self, state: GameState, player: int, sent: dict[int, int] | None = None) -> Iterator[None]:
        """Count the time of one step towards its turn."""
        started = time.monotonic()
        try:
            yield
        finally:
            self._add(state, player, round(1000 * (time.monotonic() - started)), sent)

    def used(self, state: GameState, player: int) -> dict[int, int] | None:
        """This turn's steps up to the last one counted here, for the caller to send with the next."""
        with self._lock:
            known, used = self._turns.get((state.id, player), (None, {}))
        return used if known is not None and known == turn_start(state, player) else None

    def _add(self, state: GameState, player: int, ms: int, sent: dict[int, int] | None) -> None:
        start, ply, seat = turn_start(state, player), len(state.move_history), (state.id, player)
        if start is None:
            return
        with self._lock:
            self._turns[seat] = (start, {**self._steps_before(state, player, start, sent), ply: ms})
            self._turns.move_to_end(seat)
            while len(self._turns) > SEATS:
                self._turns.popitem(last=False)
