"""Use the canonical rules engine for each action in a search.

The mutable simulator ends a turn after a single action. Search must also
represent intermediate choices, payments and explicit phase transitions.
Retain one immutable state per ply for undo. Construct a mutable view only
for evaluation helpers that expect its fields.
"""

from __future__ import annotations

from typing import Any

from ..models import GameState, Move
from ..rules.mutable_state import MutableGameState


class RulesSearchState:
    """Drop-in for ``MutableGameState`` in search, with exact rules."""

    __slots__ = ("_states", "_engine", "_mutable")

    def __init__(self, state: GameState, engine: Any | None = None) -> None:
        if engine is None:
            from ..rules.factory import get_rules_engine

            engine = get_rules_engine()
        self._states: list[GameState] = [state]
        self._engine = engine
        self._mutable: MutableGameState | None = None

    @classmethod
    def from_immutable(cls, state: GameState, engine: Any | None = None) -> RulesSearchState:
        return cls(state, engine)

    # --- moves ------------------------------------------------------------

    def make_move(self, move: Move) -> int:
        """Apply ``move``; return the token ``unmake_move`` needs."""
        token = len(self._states)
        self._states.append(self._engine.apply_move(self._states[-1], move))
        self._mutable = None
        return token

    def unmake_move(self, undo: int) -> None:
        del self._states[undo:]
        self._mutable = None

    # --- position ---------------------------------------------------------

    def to_immutable(self) -> GameState:
        return self._states[-1]

    @property
    def current_player(self) -> int:
        return self._states[-1].current_player

    @property
    def winner(self) -> int | None:
        return self._states[-1].winner

    def get_winner(self) -> int | None:
        return self._states[-1].winner

    def is_game_over(self) -> bool:
        return self._states[-1].game_status == "completed"

    @property
    def zobrist_hash(self) -> int:
        return self._as_mutable().zobrist_hash

    def _as_mutable(self) -> MutableGameState:
        if self._mutable is None:
            self._mutable = MutableGameState.from_immutable(self._states[-1])
        return self._mutable

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes not defined above (board, players, ...).
        return getattr(self._as_mutable(), name)
