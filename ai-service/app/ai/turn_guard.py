"""Whole-turn win and safety checks in front of any search method.

A turn is several decisions, and no method searches a whole turn of either
player reliably. ``select_move`` asks the compiled search (fast_turn_search)
first, then lets the method choose:

- "win": if the turn can still win, play that. Otherwise the method chooses.
- "full": the same, and the method may only choose moves after which its turn
  can still end without the opponent winning next turn, if there are any.

The switch is ``AIConfig.turn_guard``, set per level in config/ladder_config.py;
None leaves a method as it is, and RINGRIFT_TURN_GUARD=0 on the server switches
it off for every level without a new release (recreate the container). Two
players on square8 and hex8 only: elsewhere, or without the compiled library,
the method chooses alone.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING

from ..models import GameState, Move, MoveType
from . import fast_turn_search
from .inference_evidence import record_no_search
from .mcts_tree import _move_key
from .turn_clock import LEAST

if TYPE_CHECKING:
    from .base import BaseAI

logger = logging.getLogger(__name__)

# Most of either check's time goes unused: over 95% of positions need under 1 s.
WIN_SECONDS = 1.0
SAFE_SECONDS = 2.0
# Together they never take more than this share of the time for the move.
SHARE = 0.4


def enabled() -> bool:
    """False when RINGRIFT_TURN_GUARD=0 switches the checks off for every level."""
    return os.getenv("RINGRIFT_TURN_GUARD", "1").strip().lower() not in {"0", "false", "no", "off"}


def most_ms(step_ms: int, think_ms: int) -> int:
    """The longest a step of ``step_ms`` may take at a level with ``think_ms``: the checks and the least search."""
    return max(step_ms, int((SHARE + LEAST) * think_ms))


def select_move(ai: BaseAI, state: GameState, step_ms: int | None = None) -> Move | None:
    """``ai.select_move(state)`` behind the checks that ``ai.config.turn_guard`` asks for.

    ``step_ms`` is this step's part of a limit for the whole turn (turn_clock.py).
    The checks keep the time they have without it, and the method gets what they leave.
    """
    mode, me = ai.config.turn_guard, ai.player_number
    ai.last_guard = None
    if mode is None:
        return _unguarded(ai, state, step_ms)
    moves = ai.get_valid_moves(state)
    if len(moves) < 2 or any(m.type == MoveType.SWAP_SIDES for m in moves):
        return _unguarded(ai, state, step_ms)

    started = time.time()
    think = ai.config.think_time
    most = think / 1000 * SHARE if think else WIN_SECONDS + SAFE_SECONDS
    found = fast_turn_search.search(state, me, started + min(WIN_SECONDS, most), 2**62, True)
    if found is None:  # not covered
        return _unguarded(ai, state, step_ms)
    if found[0]:
        ai.last_guard = "win"
        record_no_search("win")
        return _same(moves, found[1][0])
    if mode != "full":
        return _timed(ai, state, started, step_ms)

    left = min(SAFE_SECONDS, most - (time.time() - started))
    judged = fast_turn_search.judge_first_steps(state, me, left) if left > 0 else None
    allowed = [_same(moves, m) for m, verdict in judged or () if verdict == fast_turn_search.SAFE]
    allowed = allowed or [_same(moves, m) for m, verdict in judged or () if verdict == fast_turn_search.OPEN]
    if not allowed or len(allowed) == len(moves):  # nothing to choose between
        ai.last_guard = "lost" if judged and not allowed else None
        return _timed(ai, state, started, step_ms)
    if len(allowed) == 1:
        ai.last_guard = "only safe move"
        record_no_search("only safe move")
        return allowed[0]

    ai.root_choice = (state, allowed)
    try:
        move = _timed(ai, state, started, step_ms)
    finally:
        ai.root_choice = None
    keys = {_move_key(m) for m in allowed}
    if move is not None and _move_key(move) in keys:
        ai.last_guard = "limited"
        return move
    # The method did not take its moves from get_valid_moves, for example from a kept tree.
    ai.last_guard = "replaced"
    logger.info("%s chose a move that loses next turn; replaced", type(ai).__name__)
    return _best_by_evaluation(ai, state, allowed)


def _same(moves: list[Move], move: Move) -> Move:
    key = _move_key(move)
    return next((m for m in moves if _move_key(m) == key), move)


def _unguarded(ai: BaseAI, state: GameState, step_ms: int | None) -> Move | None:
    return ai.select_move(state) if step_ms is None else _timed(ai, state, time.time(), step_ms)


def _timed(ai: BaseAI, state: GameState, started: float, step_ms: int | None) -> Move | None:
    """The method's own choice, with the time already used taken off its think time."""
    config = ai.config
    if not config.think_time:
        return ai.select_move(state)
    least = 1 if step_ms is None else min(step_ms, int(LEAST * config.think_time))
    left = max(least, int((step_ms or config.think_time) - 1000 * (time.time() - started)))
    ai.config = config.model_copy(update={"think_time": left})
    try:
        return ai.select_move(state)
    finally:
        ai.config = config


def _best_by_evaluation(ai: BaseAI, state: GameState, moves: list[Move]) -> Move:
    until, best, value = time.time() + 0.3, moves[0], float("-inf")
    for move in moves:
        score = ai.evaluate_position(ai.rules_engine.apply_move(state, move))
        if score > value:
            best, value = move, score
        if time.time() > until:
            break
    return best
