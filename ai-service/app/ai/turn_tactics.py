"""Whole-turn win search for search AIs that decide one step at a time.

A RingRift turn is several decisions (placement, movement, capture
segments, line and territory choices). Searches that spend their depth
one decision at a time (Descent, MCTS) often miss a win that needs the
whole turn: on square8 2-player the player to move had such a win at
17 of 30 turn starts in one logged game, and both sides kept missing it.
The commonest is the territory claim after the opponent's last stacks
are gone (empty regions always qualify, RR-CANON-R142).

``find_turn_win`` does an exhaustive depth-first search of the mover's
remaining turn and returns the first decision of a winning line.
``opponent_can_win_next_turn`` asks the same question for the opponent
once our turn has passed. Both stop at a deadline or node limit and then
report "unknown" (None), so callers keep their normal choice.

``turn_end_verdict`` (20 Dec 2026, used by the Descent safety check only)
asks it for a move that may leave our own turn unfinished: it tries our
ways of finishing the turn, and searches the opponent's reply with the
moves most likely to start a winning turn first (``attack_order``). On
square8 the early wins are a stack sealed into a corner, or a placed
stack capturing every opposing stack in one chain, then a claim of the
emptied board (see attack_order).
"""

from __future__ import annotations

import os
import time

from ..models import GameState, GameStatus, Move, MoveType
from . import fast_turn_search
from .turn_budget import check_search_cancelled

# Off by default: it finishes searches that the Python version leaves undecided,
# so it changes how the levels with turn_tactics play.
USE_FAST_SEARCH = os.getenv("RINGRIFT_FAST_TURN_TACTICS", "0") == "1"


class _Stop(Exception):
    pass


def _moves_for(state: GameState) -> list[Move]:
    from app.game_engine import GameEngine

    player = state.current_player
    legal = GameEngine.get_valid_moves(state, player)
    if legal:
        return legal
    req = GameEngine.get_phase_requirement(state, player)
    if req is None:
        return []
    return [GameEngine.synthesize_bookkeeping_move(req, state)]


_CAPTURES = frozenset(
    {MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT, MoveType.CHAIN_CAPTURE}
)
_STACK_MOVES = frozenset({MoveType.MOVE_STACK, MoveType.MOVE_RING})


def attack_order(state: GameState, player: int, moves: list[Move]) -> list[Move]:
    """``moves`` reordered, none dropped; ties keep the generator's order.

    Captures come first. On square boards placements and stack moves are
    then taken nearest a corner first, placements of fewer rings first: the
    early square8 wins are a stack sealed into a corner claiming the board,
    or a placed stack capturing every opposing stack from an edge. On a
    real-opening position where shipped level 7 had captured all of the
    opponent's stacks, this order found the opponent's corner claim within
    1-2 s where the generator's order and a capture-first order took over
    5 s; on 41 random-play positions it found as many wins (21 within 1 s).
    Other boards take placements of more rings first, then cells in line
    with an opposing stack.
    """
    if len(moves) <= 1:
        return moves
    board = state.board
    square = getattr(board.type, "value", str(board.type)).startswith("square")
    if square:
        size = int(getattr(board, "size", 0) or 0) or (8 if "8" in str(board.type) else 19)
        corners = [(cx, cy) for cx in (0, size - 1) for cy in (0, size - 1)]

        def near(p) -> int:
            if p is None:
                return size
            return min(max(abs(p.x - cx), abs(p.y - cy)) for cx, cy in corners)

        def key(item: tuple[int, Move]) -> tuple[int, int, int, int]:
            i, m = item
            if m.type in _CAPTURES:
                return (0, 0, 0, i)
            if m.type == MoveType.PLACE_RING:
                return (1, near(m.to), m.placement_count or 1, i)
            if m.type in _STACK_MOVES:
                return (1, near(m.to), 0, i)
            return (1, 0, 0, i)

        return [m for _, m in sorted(enumerate(moves), key=key)]

    targets = [st.position for st in board.stacks.values() if st.controlling_player != player]

    def aligned(p) -> int:
        if p is None:
            return 0
        return sum(1 for q in targets if p.x == q.x or p.y == q.y or getattr(p, "z", None) == getattr(q, "z", 0))

    def hkey(item: tuple[int, Move]) -> tuple[int, int, int, int]:
        i, m = item
        if m.type in _CAPTURES:
            return (0, 0, 0, i)
        if m.type == MoveType.PLACE_RING:
            return (1, -(m.placement_count or 1), -aligned(m.to), i)
        if m.type in _STACK_MOVES:
            return (1, 0, -aligned(m.to), i)
        return (1, 0, 0, i)

    return [m for _, m in sorted(enumerate(moves), key=hkey)]


def _search_turn(
    state: GameState,
    player: int,
    deadline: float,
    node_limit: int,
    ordered: bool = False,
) -> tuple[bool | None, list[Move]]:
    """Can ``player`` (to move) win before the turn passes?

    Returns (True, line) when a win is found, (False, []) when the whole
    turn was searched without one, (None, []) when the limits ran out.
    With USE_FAST_SEARCH the compiled search (fast_turn_search.py) answers for
    the states it covers; otherwise the Python search below does.
    """
    from app.game_engine import GameEngine

    nodes = 0

    def rec(s: GameState) -> list[Move] | None:
        nonlocal nodes
        check_search_cancelled()
        # The clock is read at every node: on the large boards one node
        # (move generation plus apply) can take tens of milliseconds, and
        # checking every 32 nodes overran a 0.75 s budget by up to 1.7 s.
        if time.time() > deadline:
            raise _Stop
        moves = _moves_for(s)
        if ordered:
            moves = attack_order(s, player, moves)
        for move in moves:
            check_search_cancelled()
            nodes += 1
            if nodes > node_limit or time.time() > deadline:
                raise _Stop
            nxt = GameEngine.apply_move(s, move)
            if nxt.game_status != GameStatus.ACTIVE:
                if nxt.winner == player:
                    return [move]
                continue
            if nxt.current_player == player:
                line = rec(nxt)
                if line is not None:
                    return [move, *line]
        return None

    if state.game_status != GameStatus.ACTIVE or state.current_player != player:
        return False, []
    fast = fast_turn_search.search(state, player, deadline, node_limit, ordered) if USE_FAST_SEARCH else None
    if fast is not None:
        return fast[0], fast[1]
    try:
        line = rec(state)
    except _Stop:
        return None, []
    except RecursionError:
        return None, []
    if line is None:
        return False, []
    return True, line


def find_turn_win(
    state: GameState,
    player: int,
    deadline: float,
    node_limit: int = 20000,
) -> Move | None:
    """First decision of a line that wins within ``player``'s current turn."""
    found, line = _search_turn(state, player, deadline, node_limit)
    return line[0] if found else None


def finish_forced_steps(state: GameState, player: int, limit: int = 20) -> GameState | None:
    """Play ``player``'s remaining single-option steps of the turn.

    Returns the state once the turn has passed or the game ended, or None
    when a real choice is still left in the turn.
    """
    from app.game_engine import GameEngine

    s = state
    for _ in range(limit):
        check_search_cancelled()
        if s.game_status != GameStatus.ACTIVE or s.current_player != player:
            return s
        moves = _moves_for(s)
        if len(moves) != 1:
            return None
        s = GameEngine.apply_move(s, moves[0])
    return None


def opponent_can_win_next_turn(
    state_after_move: GameState,
    player: int,
    deadline: float,
    node_limit: int = 20000,
) -> bool | None:
    """After our move, can the opponent win in its next turn?

    True / False when known; None when our own turn still has a real
    choice in it or the search ran out of time or nodes.
    """
    passed = finish_forced_steps(state_after_move, player)
    if passed is None:
        return None
    if passed.game_status != GameStatus.ACTIVE:
        return passed.winner is not None and passed.winner != player
    opponent = passed.current_player
    found, _ = _search_turn(passed, opponent, deadline, node_limit)
    return found


def turn_end_verdict(
    state_after_move: GameState,
    player: int,
    deadline: float,
    node_limit: int = 20000,
    completions: int = 24,
    judge: int | None = None,
) -> bool | None:
    """After our move, can the opponent win in its next turn?

    When our own turn is not over yet, our ways of finishing it are listed
    depth first (a way that wins for us makes the move safe at once) and
    the first ``completions`` of them are judged: False as soon as one is
    known safe, True when every way was judged and each hands the opponent
    a win, None otherwise. The opponent's turn is searched in
    ``attack_order``; the time left is shared evenly between the ways
    still to judge. With ``judge`` set, only the first ``judge`` ways are
    judged and True means "each of those loses" (a likely loss, not a
    proof): proving that every way of finishing a capture chain loses took
    11.5 s on a real square8 position, more than level 7 has.
    """
    from app.game_engine import GameEngine

    if state_after_move.game_status != GameStatus.ACTIVE:
        return state_after_move.winner is not None and state_after_move.winner != player

    ends: list[GameState] = []
    complete = True
    pending = [state_after_move]
    while pending:
        check_search_cancelled()
        if time.time() > deadline:
            return None
        s = pending.pop()
        if s.game_status != GameStatus.ACTIVE:
            if s.winner == player or s.winner is None:
                return False
            ends.append(s)
            continue
        if s.current_player != player:
            if len(ends) >= completions:
                complete = False
                break
            ends.append(s)
            continue
        for move in reversed(_moves_for(s)):
            pending.append(GameEngine.apply_move(s, move))

    unknown = not complete
    if judge is not None and len(ends) > judge:
        ends = ends[:judge]
        unknown = False
    for i, end in enumerate(ends):
        check_search_cancelled()
        if end.game_status != GameStatus.ACTIVE:
            continue  # this way loses at once
        now = time.time()
        if now > deadline:
            return None
        share = (deadline - now) / (len(ends) - i)
        found, _ = _search_turn(end, end.current_player, now + share, node_limit, ordered=True)
        if found is False:
            return False
        if found is None:
            unknown = True
    return None if unknown else True
