"""Last-player-standing rounds (RR-CANON-R172), counted from every seat.

A full round is any contiguous cycle in which each player still in rotation takes
one turn, whichever seat it starts at. So one count runs from each starting seat.
Mirrors ``updateLpsTracking`` in ``src/shared/engine/lpsTracking.ts``.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import NamedTuple


class LpsCount(NamedTuple):
    """The rounds that start at one seat."""

    # (player, had a real action) for each turn of the open round; empty once the seat is out.
    turns: tuple[tuple[int, bool], ...] = ()
    # Completed rounds in a row in which only ``player`` had a real action.
    rounds: int = 0
    player: int | None = None
    # The seat is out, and its completed rounds have had their one turn of ``player`` to win.
    spent: bool = False


def advance_counts(
    counts: dict[int, LpsCount], current: int, active: Collection[int], has_real_action: bool
) -> dict[int, LpsCount]:
    """Return the counts after ``current`` starts a turn. ``active`` players still have rings."""
    updated: dict[int, LpsCount] = {}
    for seat, count in counts.items():
        turns, rounds, player, spent = count
        if spent:
            continue
        if seat == current and turns:
            actors = {p for p, real in turns if real}
            sole = actors.pop() if len(actors) == 1 else None
            rounds = 0 if sole is None else rounds + 1 if sole == player else 1
            player, turns = sole, ()
        if seat not in active:
            # The next seat's count covers later turns. Rounds this seat has completed
            # still count at the start of ``player``'s next turn.
            if player not in active or any(p == player for p, _ in turns):
                continue
            updated[seat] = LpsCount((), rounds, player, player == current)
            continue
        if player is not None and player not in active:
            rounds, player = 0, None
        updated[seat] = LpsCount((*turns, (current, has_real_action)), rounds, player)
    if current not in updated:
        updated[current] = LpsCount(((current, has_real_action),))
    return updated


def reported_seat(counts: dict[int, LpsCount], current: int, previous: int | None) -> int:
    """The count to show: one for the player to move, else the longest, else the same as before."""
    return max(
        counts,
        key=lambda seat: (counts[seat].player == current, counts[seat].rounds, seat == previous),
    )
