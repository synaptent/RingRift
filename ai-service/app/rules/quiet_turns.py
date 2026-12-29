"""RR-CANON-R174: a round without a real move ends the game, and last player standing
counts real moves that were played.

Mirrors ``src/shared/engine/quietTurns.ts``. Only games with ``rulesOptions.quietRound``
have ``quiet_turns``, and no new game has that option yet.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from app.models import GamePhase, GameState, GameStatus, Move, MoveType, QuietTurns, SoloTurns
from app.rules.core import count_rings_in_play_for_player, land_target_alone, territory_winner
from app.rules.multiplier_scoring import won_by_rings

if TYPE_CHECKING:
    from app.rules.mutable_state import MutableGameState

_LINES = (MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION)
_CAPTURES = (MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT)


def uses_quiet_round(state: GameState | MutableGameState) -> bool:
    return (state.rules_options or {}).get("quietRound") == "ends-game"


def has_real_move_available(state: GameState, player: int) -> bool:
    """Could ``player`` make a real move at the start of this turn?

    A single ring on an empty space counts only if it could then go somewhere else than
    onto a marker. Lines and claims that a move would bring are not looked at.
    """
    from app.game_engine import GameEngine

    start = state.model_copy(update={"must_move_from_stack_key": None})
    if GameEngine._has_valid_movements(start, player) or GameEngine._has_valid_captures(start, player):
        return True
    board = state.board
    placements = GameEngine._get_ring_placement_moves(start, player)
    if any((move.placement_count or 1) > 1 or move.to.to_key() in board.stacks for move in placements):
        return True
    for move in placements:
        placed = start.model_copy(update={
            "board": GameEngine._create_hypothetical_board_with_placement(board, move.to, player),
            "current_player": player,
            "current_phase": GamePhase.MOVEMENT,
            "must_move_from_stack_key": move.to.to_key(),
        })
        if any(step.to.to_key() not in board.markers for step in GameEngine._get_movement_moves(placed, player)):
            return True
        if GameEngine._has_valid_captures(placed, player):
            return True
    return False


def _before_placing(state: GameState, player: int, key: str) -> GameState:
    """The position before the mover placed the single ring that now stands on ``key``."""
    stacks = {at: stack for at, stack in state.board.stacks.items() if at != key}
    return state.model_copy(update={
        "board": state.board.model_copy(update={"stacks": stacks}),
        "current_phase": GamePhase.RING_PLACEMENT,
        "must_move_from_stack_key": None,
        "players": [
            p.model_copy(update={"rings_in_hand": p.rings_in_hand + 1}) if p.player_number == player else p
            for p in state.players
        ],
    })


def kind_of_turn(
    stacks: dict, markers: dict, move: Move, turn: str | None, before: Callable[[], GameState]
) -> str | None:
    """What the turn is after ``move``, when it was ``turn`` until then.

    ``stacks`` and ``markers`` are those on the board before the move, and ``before`` gives
    the whole state then; it is only needed for a lost single ring.
    """
    kind = move.type
    if kind == MoveType.PLACE_RING or kind in _CAPTURES:
        return "real"
    if kind == MoveType.MOVE_STACK:
        # A turn that is already a real one before its movement began with a placement,
        # and the placed stack is the one that has to move. A single ring that lands on
        # a marker is eliminated there (RR-CANON-R091).
        key = move.from_pos.to_key() if move.from_pos else None
        stack = stacks.get(key)
        if turn != "real" or stack is None or len(stack.rings) != 1 or move.to.to_key() not in markers:
            return "real"
        start = _before_placing(before(), move.player, key)
        return "declined" if has_real_move_available(start, move.player) else "lost"
    if kind == MoveType.RECOVERY_SLIDE:
        return "recovery"
    if kind == MoveType.FORCED_ELIMINATION:
        return turn if turn == "real" else "forced"
    if kind in _LINES:
        return "real" if turn in ("lost", "declined") else turn
    if kind == MoveType.CHOOSE_TERRITORY_OPTION:
        return turn if turn in ("recovery", "forced") else "real"
    return turn


def after_turn(count: QuietTurns, player: int, turn: str | None) -> QuietTurns:
    """The count when ``player`` has finished a turn of this kind."""
    solo = count.solo
    if turn == "real":
        turns = solo.turns + 1 if solo and solo.player == player else 1
        return QuietTurns(solo=SoloTurns(player=player, turns=turns))
    idle = () if turn in ("forced", "declined") else (*(p for p in count.idle if p != player), player)
    return QuietTurns(idle=idle, solo=None if solo and solo.player == player else solo)


def is_quiet_round(state: GameState) -> bool:
    """Every player still in turn rotation had a turn without a real move."""
    idle = state.quiet_turns.idle if state.quiet_turns else ()
    return uses_quiet_round(state) and bool(idle) and all(
        p.player_number in idle or count_rings_in_play_for_player(state, p.player_number) == 0
        for p in state.players
    )


def ended_by_quiet_round(state: GameState) -> bool:
    """A finished game keeps a full count only when that is what ended it."""
    return state.game_status != GameStatus.ACTIVE and is_quiet_round(state)


def quiet_turns_ending(state: GameState) -> str | None:
    """How R174 ended a finished game: ``structural``, ``last_player_standing``, or not at all."""
    if state.game_status == GameStatus.ACTIVE or not uses_quiet_round(state) or not state.quiet_turns:
        return None
    if is_quiet_round(state):
        return "structural"
    solo = state.quiet_turns.solo
    return "last_player_standing" if solo and solo.player == state.winner else None


def decided_ending(state: GameState) -> str | None:
    """How a finished game ended when only the rules of 29 December 2026 explain it.

    ``territory`` for the land target alone (RR-CANON-R064), else as ``quiet_turns_ending``.
    """
    if state.winner is None or won_by_rings(state, state.winner):
        return None
    if land_target_alone(state.rules_options) and territory_winner(state) == state.winner:
        return "territory"
    return quiet_turns_ending(state)


def count_quiet_turn(before: GameState, move: Move, after: GameState) -> None:
    """Update the count in ``after``, the finished result of ``move``, and end the game by R174.

    Call it last: victory by territory and points is already in ``after``.
    """
    if not uses_quiet_round(before):
        return
    if move.type == MoveType.SWAP_SIDES or after.game_status != GameStatus.ACTIVE:
        after.quiet_turns = QuietTurns()
        return
    known = before.quiet_turns or QuietTurns()
    turn = kind_of_turn(before.board.stacks, before.board.markers, move, known.turn, lambda: before)
    if after.current_player == move.player and after.current_phase != GamePhase.RING_PLACEMENT:
        after.quiet_turns = QuietTurns(turn=turn, idle=known.idle, solo=known.solo)
        return
    after.quiet_turns = after_turn(known, move.player, turn)
    winner = quiet_turns_winner(after)
    if winner is not None:
        after.game_status = GameStatus.COMPLETED
        after.winner = after.current_player = winner
        after.current_phase = GamePhase.GAME_OVER


def quiet_turns_winner(state: GameState) -> int | None:
    """Who wins by R174 when a turn has just ended, if anybody."""
    from app.game_engine import GameEngine

    if is_quiet_round(state):
        return GameEngine._stalemate_winner(state, hand_counts_as_eliminated=True)
    solo = state.quiet_turns.solo
    if (
        solo
        and solo.player == state.current_player
        and solo.turns >= state.lps_rounds_required
        and has_real_move_available(state, solo.player)
    ):
        return solo.player
    return None
