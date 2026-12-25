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


class TurnClock:
    """What each seat's current turn has used so far."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # (game id, player) -> (index of the turn's first move, {number of moves before the step: seconds})
        self._turns: OrderedDict[tuple[str, int], tuple[int, dict[int, float]]] = OrderedDict()

    def allowance(self, state: GameState, player: int, think_ms: int, limit: float) -> int:
        """Milliseconds for this step of a turn that may take ``limit`` times ``think_ms``."""
        start = turn_start(state, player)
        if start is None or state.current_phase == GamePhase.GAME_OVER:
            return think_ms
        with self._lock:
            known, used = self._turns.get((state.id, player), (None, {}))
            # Steps from here on were taken back, or this one is asked again.
            spent = sum(s for ply, s in used.items() if ply < len(state.move_history)) if known == start else 0.0
        left = int(limit * think_ms - 1000 * spent)
        part = decision_allowance(state.current_phase.value, left) if left > 0 else 0
        return min(think_ms, max(int(LEAST * think_ms), part))

    @contextmanager
    def step(self, state: GameState, player: int) -> Iterator[None]:
        """Count the time of one step towards its turn."""
        started = time.monotonic()
        try:
            yield
        finally:
            self._add(state, player, time.monotonic() - started)

    def _add(self, state: GameState, player: int, seconds: float) -> None:
        start, ply, seat = turn_start(state, player), len(state.move_history), (state.id, player)
        if start is None:
            return
        with self._lock:
            known, used = self._turns.pop(seat, (None, {}))
            kept = {p: s for p, s in used.items() if p < ply} if known == start else {}
            self._turns[seat] = (start, {**kept, ply: seconds})
            while len(self._turns) > SEATS:
                self._turns.popitem(last=False)
