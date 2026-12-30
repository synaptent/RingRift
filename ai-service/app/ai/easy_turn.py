"""Easy players for the levels between random moves and the one-step heuristic.

A turn is planned as a whole, as TurnRaceAI does. "best_of_3" makes up three random
turns and plays the one that gains most by itself: points, and land at half a point.
"quarter", "half" and "mostly" let level 2 play that share of the turns and play the
others at random.
"""

from __future__ import annotations

from ..config.ladder_config import get_effective_ladder_config
from ..models import AIConfig, GameState, GameStatus, Move
from ..rules.multiplier_scoring import points_of
from . import fast_turn_search as fts
from .turn_budget import check_search_cancelled
from .turn_race import TurnRaceAI, _encode, position
from .turn_tactics import _moves_for

EASY = {"best_of_3": 3, "best_of_6": 6, "quarter": 0.25, "half": 0.5, "mostly": 0.6}  # turns to choose from, or level 2's share of the turns
_HALT = 0.7  # how often a made-up turn ends its jumps where it may

_Plan = list[tuple[tuple, tuple]]


class EasyTurnAI(TurnRaceAI):
    """``name`` is one of ``EASY``."""

    def __init__(self, player_number: int, config: AIConfig, name: str) -> None:
        super().__init__(player_number, config)
        self.kind = EASY[name]

    def _new_plan(self, state: GameState, encoded: fts.RtState) -> _Plan:
        if isinstance(self.kind, int):
            plan = max((self._random_turn(state, _HALT) for _ in range(self.kind)), key=lambda t: _gain(state, t[1]))[0]
        elif self.rng.random() < self.kind:
            plan = self._heuristic_turn(state)
        else:
            plan = self._random_turn(state, 0.0)[0]
        self.thoughts.append({"steps": len(plan)})
        return plan

    def _random_turn(self, state: GameState, halt: float) -> tuple[_Plan, GameState]:
        def choose(_: GameState, moves: list[Move]) -> Move:
            stop = next((m for m in moves if m.type.value == "skip_capture"), None)
            return stop if stop and self.rng.random() < halt else self.rng.choice(moves)

        return _played(state, choose)

    def _heuristic_turn(self, state: GameState) -> _Plan:
        from .heuristic_ai import HeuristicAI

        tier = get_effective_ladder_config(2, state.board.type, len(state.players))
        player = HeuristicAI(self.player_number, AIConfig(
            difficulty=2, randomness=tier.randomness, think_time=tier.think_time_ms, num_players=len(state.players),
            heuristic_profile_id=tier.heuristic_profile_id, rng_seed=self.rng.getrandbits(31),
        ))
        return _played(state, lambda now, moves: player.select_move(now) or moves[0])[0]


def _played(state: GameState, choose) -> tuple[_Plan, GameState]:
    """The rest of this turn: its steps, each with the position before it, and the state after them."""
    from app.game_engine import GameEngine

    me, plan = state.current_player, []
    while state.game_status == GameStatus.ACTIVE and state.current_player == me:
        check_search_cancelled()
        moves = _moves_for(state)
        if not moves:
            raise fts.Unsupported
        move = moves[0] if len(moves) == 1 else choose(state, moves)
        plan.append(((state.id, state.board.type, position(_encode(state))), fts.move_key(state.board.type, move)))
        state = GameEngine.apply_move(state, move)
    return plan, state


def _gain(before: GameState, after: GameState) -> float:
    me = before.current_player

    def worth(state: GameState) -> float:
        return points_of(state)[me - 1] + sum(p == me for p in state.board.collapsed_spaces.values()) / 2

    ended = 0.0 if after.game_status == GameStatus.ACTIVE else 99.0 if after.winner == me else -0.5
    return ended + worth(after) - worth(before)
