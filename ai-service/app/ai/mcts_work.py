"""Opt-in measurements of the actual MCTS tree, excluding rollouts and old visits."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import pairwise

from ..models import GameStatus, Move


@dataclass
class MCTSWork:
    search_mode: str = ""
    depth_counts: Counter[int] = field(default_factory=Counter)
    opponent_turn_counts: Counter[int] = field(default_factory=Counter)
    nodes_expanded: int = 0
    total_simulations: int = 0
    candidates_visited: int = 0
    _start: int = 0
    _before: dict[int, int] = field(default_factory=dict)

    def begin(self, root, mode: str) -> None:
        self.search_mode = mode
        self._start = root.visits
        self._before = {id(child): child.visits for child in root.children}

    def path(self, moves: list[Move], player: int, returned: bool, status: GameStatus) -> None:
        # Several moves (placement, movement and rewards) can be one turn.
        # Count an opponent's turn only at a handover or the end of play.
        completed = sum(a.player != player and b.player == player for a, b in pairwise(moves))
        if moves and moves[-1].player != player and (returned or status == GameStatus.COMPLETED):
            completed += 1
        self.depth_counts[len(moves)] += 1
        self.opponent_turn_counts[completed] += 1

    def finish(self, root, nodes_expanded: int) -> None:
        self.nodes_expanded = nodes_expanded
        self.total_simulations = root.visits - self._start
        self.candidates_visited = sum(c.visits > self._before.get(id(c), 0) for c in root.children)


current_work: ContextVar[MCTSWork | None] = ContextVar("mcts_work", default=None)


@contextmanager
def observe_mcts() -> Iterator[MCTSWork]:
    """Scope counters to one select_move call, even when it returns early."""
    work = MCTSWork()
    token = current_work.set(work)
    try:
        yield work
    finally:
        current_work.reset(token)
