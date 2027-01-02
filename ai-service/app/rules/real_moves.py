"""Rounds counted by the real moves that players made (RR-CANON-R174, ``rulesOptions.realMoves``).

Mirrors ``src/shared/engine/realMoves.ts``, which explains the rule. A game without the option
never has ``real_moves`` and is not affected.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from app.board_manager import BoardManager
from app.models import GamePhase, GameState, GameStatus, Move, MoveType, Position, RealMoveCount
from app.rules.core import count_rings_in_play_for_player

if TYPE_CHECKING:
    from app.rules.mutable_state import MutableGameState

_CAPTURES = {MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT, MoveType.CHAIN_CAPTURE}
_LINES = {MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION, MoveType.CHOOSE_LINE_REWARD}
_CLAIMS = {MoveType.CHOOSE_TERRITORY_OPTION, MoveType.PROCESS_TERRITORY_REGION}
_LOST = ("lost", "lost-by-choice")


def counts_real_moves(state: GameState | MutableGameState) -> bool:
    return (getattr(state, "rules_options", None) or {}).get("realMoves") == "played"


def _keeps_ring(state: GameState, space: Position) -> bool:
    """Whether a single ring placed on this empty space could move there without being lost, or capture."""
    board = state.board
    for dx, dy, dz in BoardManager._get_all_directions(board.type):
        target = None
        x, y, z = space.x, space.y, space.z
        while True:
            x, y = x + dx, y + dy
            z = None if z is None else z + (dz or 0)
            cell = Position(x=x, y=y, z=z)
            key = cell.to_key()
            if not BoardManager.is_valid_position(cell, board.type, board.size) or key in board.collapsed_spaces:
                break
            stack = board.stacks.get(key)
            if target is not None:
                if stack is None:
                    return True
                break
            if stack is None:
                if key not in board.markers:
                    return True
            elif stack.cap_height == 1:
                target = stack
            else:
                break
    return False


def has_real_move(state: GameState, player: int) -> bool:
    """Whether some placement, movement or capture would be a real move, without looking at lines and claims."""
    from app.game_engine import GameEngine

    if GameEngine._has_valid_movements(state, player, ignore_must_move_key=True) or GameEngine._has_valid_captures(
        state, player
    ):
        return True
    return any(
        (move.placement_count or 1) > 1 or move.to.to_key() in state.board.stacks or _keeps_ring(state, move.to)
        for move in GameEngine._get_ring_placement_moves(state, player)
    )


def _before_placement(state: GameState, player: int, space: Position) -> GameState:
    """The board at the start of the turn in which ``player`` placed one ring on ``space``."""
    key = space.to_key()
    return state.model_copy(
        update={
            "board": state.board.model_copy(
                update={"stacks": {k: stack for k, stack in state.board.stacks.items() if k != key}}
            ),
            "players": [
                p.model_copy(update={"rings_in_hand": p.rings_in_hand + 1}) if p.player_number == player else p
                for p in state.players
            ],
            "current_phase": GamePhase.RING_PLACEMENT,
            "must_move_from_stack_key": None,
        }
    )


def turn_after(before: GameState | MutableGameState, move: Move) -> str | None:
    """What the open turn is after ``move``. ``before`` is the state the move was played in."""
    count = before.real_moves
    turn = count.turn if count else None
    if move.type == MoveType.MOVE_STACK:
        board = getattr(before, "board", before)
        key = move.from_pos.to_key()
        stack = board.stacks.get(key)
        if (
            before.must_move_from_stack_key != key
            or stack is None
            or stack.stack_height != 1
            or move.to.to_key() not in board.markers
        ):
            return "real"
        state = before if isinstance(before, GameState) else before.to_immutable()
        lost = not has_real_move(_before_placement(state, move.player, move.from_pos), move.player)
        return "lost" if lost else "lost-by-choice"
    if move.type in _CAPTURES:
        return "real"
    if move.type in _LINES:
        return "real" if turn in _LOST else turn
    if move.type in _CLAIMS:
        return turn if turn in ("recovery", "recovery-by-choice") else "real"
    if move.type == MoveType.RECOVERY_SLIDE:
        if not (before.rules_options or {}).get("recovery"):
            return "recovery"
        # Such a player may slide although a real move was there, as for a lost ring.
        state = before if isinstance(before, GameState) else before.to_immutable()
        return "recovery-by-choice" if has_real_move(state, move.player) else "recovery"
    if move.type == MoveType.FORCED_ELIMINATION:
        return "forced"
    return turn


def count_turn(
    before: GameState | MutableGameState, turn: str | None, player: int, turn_is_over: bool
) -> RealMoveCount:
    """The count after a move of ``player`` that made the open turn ``turn``."""
    count = before.real_moves or RealMoveCount()
    if not turn_is_over:
        return count if turn == count.turn else count.model_copy(update={"turn": turn})
    if turn == "real":
        turns = min(count.solo_turns + 1, before.lps_rounds_required) if count.solo == player else 1
        return RealMoveCount(solo=player, soloTurns=turns)
    starts_again = turn in ("forced", "lost-by-choice", "recovery-by-choice")
    alone = {} if count.solo == player else {"solo": count.solo, "soloTurns": count.solo_turns}
    return RealMoveCount(idle=() if starts_again else tuple(sorted({*count.idle, player})), **alone)


def round_without_real_move(state: GameState | MutableGameState) -> bool:
    """Whether every player who still has rings has had a turn without a real move, one after another."""
    count = getattr(state, "real_moves", None)
    if not count or not count.idle:
        return False
    if isinstance(state, GameState):
        in_play = [p.player_number for p in state.players if count_rings_in_play_for_player(state, p.player_number) > 0]
    else:
        in_play = state._get_active_player_numbers()
    return bool(in_play) and set(in_play) <= set(count.idle)


def ended_without_real_move(state: GameState) -> bool:
    """Whether a finished game was decided by the ladder after such a round, not by points or territory."""
    from app.rules.core import territory_winner
    from app.rules.multiplier_scoring import points_winner

    return round_without_real_move(state) and points_winner(state) is None and territory_winner(state) is None


def last_player_with_real_moves(state: GameState | MutableGameState) -> int | None:
    """The player to move, if only they made real moves for three rounds and can make another."""
    count = state.real_moves
    if not count or count.solo != state.current_player or count.solo_turns < state.lps_rounds_required:
        return None
    full = state if isinstance(state, GameState) else state.to_immutable()
    return count.solo if has_real_move(full, count.solo) else None


def count_real_moves(before: GameState, move: Move, after: GameState) -> None:
    """Update the count in ``after``, the finished result of ``move``, and end the game if it says so.

    Call it last: the points of the turn and every other ending are already in ``after``.
    """
    if not counts_real_moves(before) or move.type in (MoveType.RESIGN, MoveType.TIMEOUT):
        return
    active = after.game_status == GameStatus.ACTIVE
    turn_is_over = not active or (
        move.type != MoveType.SWAP_SIDES
        and (after.current_player != move.player or after.current_phase == GamePhase.RING_PLACEMENT)
    )
    after.real_moves = count_turn(before, turn_after(before, move), move.player, turn_is_over)
    if not active or not turn_is_over:
        return
    if round_without_real_move(after):
        from app.game_engine import GameEngine

        winner = GameEngine._stalemate_winner(after, hand_counts_as_eliminated=True)
    else:
        winner = last_player_with_real_moves(after)
    if winner is None:
        return
    after.game_status = GameStatus.COMPLETED
    after.winner = after.current_player = winner
    after.current_phase = GamePhase.GAME_OVER
