"""A player that searches whole turns (square8 and hex8, two players).

Every other method searches single decisions, of which a turn has several, and
so it sees the ring race late: how many rings each side can remove per turn.
This one lists the positions a whole turn can end in and searches over those,
in the compiled core (``native/turn_search.cpp``, ``Player``).

``style`` (a search option) chooses among five searches of that list: "best_first"
(as before), "monte_carlo", "descent", "alpha_beta" and "gumbel" (``Player::Style``).
``net`` is the file of a small network that judges the most promising turns
instead of the static value, on square8 in games with points; or a mapping from
board type to such a file.

``select_move`` thinks once per turn, for ``AIConfig.think_time`` ms, and plays
the turn it chose for as long as the game follows it. Before a turn is played
it is replayed through GameEngine; a difference switches the core off.

Not connected to AIFactory. The service lets it play the levels listed in
``_WHOLE_TURN_TIERS`` (config/ladder_config.py), each with its search and network. There are none now.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping

from ..models import AIConfig, BoardType, GameState, GameStatus, Move
from ..rules.multiplier_scoring import uses_multiplier_scoring
from . import fast_turn_search as fts
from .base import BaseAI
from .points_value import (
    WEIGHTS as POINTS_WEIGHTS,
    points_value,
)
from .turn_budget import active_deadline, cancel_flag, check_search_cancelled
from .turn_tactics import _moves_for

logger = logging.getLogger(__name__)

DEFAULT_THINK_MS = 1000

# Weights of the first terms of ``terms`` in turn_search.cpp, in log-odds of winning.
# For the ring race only: games with points use the weights of points_value.py.
# Fitted by logistic regression to who won about 560 games of this player
# against itself on each board (openings 1000 to 1149 of the match script).
# Territory, landings on markers and possible captures were tried as terms too:
# without them the player was not weaker (175 of 360 games between the two sets).
WEIGHTS = {
    BoardType.SQUARE8: (0.317, 0.078, 0.217, 0.111, -0.154, 0.105, 0.060, 0.386),
    BoardType.HEX8: (0.310, 0.143, 0.230, 0.143, 0.161, 0.066, -0.015, 0.926),
}


def _weights_for(state: GameState, weights: dict) -> tuple:
    """``weights`` of this board; with points, ``WEIGHTS`` gives way to the judgement of points_value.py."""
    board = state.board.type
    if weights is WEIGHTS and uses_multiplier_scoring(state):
        *terms, waiting = POINTS_WEIGHTS[board]
        return (-waiting, *(0.0,) * 7, *terms)
    return weights[board]


def static_value(state: GameState, player: int, weights: dict | None = None) -> float | None:
    """The terms' value for ``player`` in log-odds (+-1000: the game is over), or None if the core does not cover it."""
    if state.game_status != GameStatus.ACTIVE:
        return 0.0 if state.winner is None else 1000.0 if state.winner == player else -1000.0
    core = fts.get_core()
    if core is None:
        return None
    try:
        terms = core.terms(_encode(state))
    except fts.Unsupported:
        return None
    value = sum(w * t for w, t in zip(_weights_for(state, weights or WEIGHTS), terms, strict=False))
    return value if state.current_player == player else -value


def scored_value(ai: BaseAI, state: GameState) -> float | None:
    """The value for a player with ``AIConfig.race_scoring``: ``points_value`` in games with points, else ``static_value``.

    Logs once per player when neither applies.
    """
    value = points_value(state, ai.player_number)
    if value is None:
        value = static_value(state, ai.player_number)
    if value is None:
        _warn_once(ai, state, "race_scoring does not cover this game: hand evaluation, no network")
    return value


def _warn_once(ai: BaseAI, state: GameState, text: str) -> None:
    if not getattr(ai, "_race_warned", False):
        ai._race_warned = True
        logger.warning("Player %d in game %s: %s", ai.player_number, state.id, text)


def _encode(state: GameState) -> fts.RtState:
    """``fts.encode``; a state of an unexpected shape is not modelled either."""
    try:
        return fts.encode(state)
    except fts.Unsupported:
        raise
    except Exception as error:
        logger.debug("Compiled turn search could not read a state: %r", error)
        raise fts.Unsupported from error


class TurnRaceAI(BaseAI):
    """Whole-turn search. ``thoughts`` holds what each search found, latest last."""

    def __init__(self, player_number: int, config: AIConfig, **search_options) -> None:
        super().__init__(player_number, config)
        self.search_options = search_options
        self.weights = WEIGHTS
        self.plan: list[tuple[tuple, tuple]] = []  # (game and position before the step, step)
        self.thoughts: list[dict] = []

    def select_move(self, game_state: GameState) -> Move | None:
        move = self.covered_move(game_state)
        return self._without_core(game_state) if move is None else move

    def covered_move(self, game_state: GameState) -> Move | None:
        """This player's own move, or None where its search does not cover the position."""
        moves = _moves_for(game_state)
        if not moves:
            return None
        check_search_cancelled()
        try:
            encoded = _encode(game_state)
            if fts.get_core() is None:
                raise fts.Unsupported
            # Only now: where the search does not cover the game, a swap is another player's choice too.
            swap = self.maybe_select_swap_move(game_state, moves)
            return self._planned(game_state, moves, encoded) if swap is None else swap
        except fts.Unsupported:
            self.plan = []
            return None

    def evaluate_position(self, game_state: GameState) -> float:
        """The static value for this player, in log-odds."""
        value = static_value(game_state, self.player_number, self.weights)
        return 0.0 if value is None else value

    def _planned(self, state: GameState, moves: list[Move], encoded: fts.RtState) -> Move:
        here = (state.id, state.board.type, position(encoded))
        while self.plan:
            before, key = self.plan.pop(0)
            move = self._find(state, moves, key) if before == here else None
            if move is not None:
                return move
        if fts.get_core() is None:
            raise fts.Unsupported
        if len(moves) == 1 and not self._needs_whole_turn(state, encoded):
            return moves[0]
        self.plan = self._new_plan(state, encoded)
        move = self._find(state, moves, self.plan.pop(0)[1])
        if move is None:
            raise fts.Unsupported
        return move

    def _needs_whole_turn(self, state: GameState, encoded: fts.RtState) -> bool:
        """Whether even a forced step needs a plan. Not here: the search can start at any step."""
        return False

    def _new_plan(self, state: GameState, encoded: fts.RtState) -> list[tuple[tuple, tuple]]:
        """Think about this turn: its steps, each with the position before it."""
        core = fts.get_core()
        seconds = (self.config.think_time or DEFAULT_THINK_MS) / 1000
        deadline = active_deadline()  # of a budget around this decision, if any
        if deadline is not None:
            seconds = min(seconds, max(0.001, deadline - time.monotonic()))
        try:
            options = dict(self.search_options)
            nets = options.pop("net", None)
            if not isinstance(nets, Mapping):
                nets = {BoardType.SQUARE8: nets}
            if encoded.points_target:  # it knows no other games; `thoughts` shows it stayed out
                options["net"] = nets.get(state.board.type)
            line, found, after = core.think(encoded, seconds, _weights_for(state, self.weights),
                                            seed=self.rng.getrandbits(32), cancelled=cancel_flag(),
                                            **options)
        finally:
            check_search_cancelled()  # as in the other players: nobody waits for the answer
        self.thoughts.append({
            "value": round(found.value, 2), "exact": bool(found.exact), "expansions": found.expansions,
            "plan_turns": found.plan_turns, "deepest": found.deepest, "root_turns": found.root_turns,
            "all_listed": bool(found.root_complete), "nodes": found.nodes, "steps": len(line),
            "judged": found.judged, "safe": found.safe, "bytes": found.bytes, "rated": found.rated,
        })
        return self._confirm(state, line, after)

    @staticmethod
    def _find(state: GameState, moves: list[Move], key: tuple) -> Move | None:
        return next((m for m in moves if fts.move_key(state.board.type, m) == key), None)

    def _confirm(self, state: GameState, line: list[fts.RtMove], after: fts.RtState) -> list[tuple[tuple, tuple]]:
        """The plan, if GameEngine allows every step and reaches the same position."""
        try:
            return self._replayed(state, line, after)
        except fts.Unsupported:
            raise
        except Exception as error:
            fts._switch_off(f"GameEngine raised {error!r} in a planned turn in game {state.id}")
            raise fts.Unsupported from error

    def _replayed(self, state: GameState, line: list[fts.RtMove], after: fts.RtState) -> list[tuple[tuple, tuple]]:
        from app.game_engine import GameEngine

        me, plan, start = state.current_player, [], state
        for step in line:
            key = fts.core_key(step)
            move = None
            if state.game_status == GameStatus.ACTIVE and state.current_player == me:
                move = self._find(state, _moves_for(state), key)
            if move is None:
                fts._switch_off(f"GameEngine does not allow a step of a planned turn in game {start.id}")
                raise fts.Unsupported
            plan.append(((state.id, state.board.type, position(_encode(state))), key))
            state = GameEngine.apply_move(state, move)
        # The core's own fields after the game is over are not compared, only the result.
        same = (state.game_status != GameStatus.ACTIVE, state.winner or 0) == (bool(after.completed), after.winner)
        if same and state.game_status == GameStatus.ACTIVE:
            same = position(_encode(state)) == position(after)
        if not same:
            fts._switch_off(f"GameEngine reaches another position after a planned turn in game {start.id}")
            raise fts.Unsupported
        return plan

    def _without_core(self, state: GameState) -> Move | None:
        from .heuristic_ai import HeuristicAI

        moves = _moves_for(state)
        if not moves:
            return None
        self.thoughts.append({"fallback": True})
        _warn_once(self, state, "the whole-turn search does not cover this position or found no turn in time")
        return moves[0] if len(moves) == 1 else HeuristicAI(self.player_number, self.config).select_move(state)


def position(s: fts.RtState) -> tuple:
    """What the rest of a game depends on, whatever order pieces are stored in."""
    paying = s.last_type == fts.TYPES.index(fts.MoveType.CHOOSE_TERRITORY_OPTION) and s.last_player == s.player
    return (
        tuple(sorted((s.stack_cell[i], s.stack_height[i], s.stack_rings[i]) for i in range(s.n_stacks))),
        tuple(sorted((s.marker_cell[i], s.marker_owner[i]) for i in range(s.n_markers))),
        tuple(s.collapsed), tuple(s.hand), tuple(s.eliminated), tuple(s.territory),
        tuple(s.points), s.ring_start,
        s.phase, s.player, s.completed, s.winner, s.must_move, s.chain_at, s.pending_line, s.last_actor,
        s.last_to if s.phase == fts.PHASES.index(fts.GamePhase.CAPTURE) else -1,
        (s.streak_recovery, s.streak_change) if s.streak_player == s.player else (0, 0),
        s.left, s.pending_region if paying else 0, paying, s.lps_first, s.lps_player, s.lps_count,
        tuple((c.seat, c.player, c.spent, c.rounds, tuple(tuple(c.turns[k]) for k in range(c.n)))
              for c in s.lps[:s.n_lps]),
        tuple(tuple(row) for row in s.rows[:s.n_rows]),
    )
