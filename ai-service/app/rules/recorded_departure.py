"""Opt-in R185 host events. Never enumerate a departure as a playable choice."""
from __future__ import annotations

from app.models import GamePhase, GameState, GameStatus, Move, MoveType

TYPES = (MoveType.RESIGN, MoveType.TIMEOUT)


def enabled(state: GameState) -> bool:
    return (state.rules_options or {}).get("departureProtocol") == "r185-v1"


def departed_seats(state: GameState) -> set[int]:
    return {m.player for m in state.move_history if m.type in TYPES} if enabled(state) else set()


def _remaining(state: GameState) -> list[int]:
    present = {p.player_number for p in state.players if p.rings_in_hand}
    for stack in state.board.stacks.values():
        present.update(stack.rings)
    return sorted(present)


def valid(state: GameState, move: Move) -> bool:
    if not enabled(state) or (state.rules_options or {}).get("turnProtocol") != "explicit-v2":
        return False
    if state.game_status != GameStatus.ACTIVE or move.type not in TYPES:
        return False
    if (move.move_number != len(state.move_history) + 1 or move.player in departed_seats(state)
            or move.player not in _remaining(state)
            or not any(p.player_number == move.player for p in state.players)):
        return False
    if len(state.players) == 2 or move.player == state.current_player:
        return True
    return (state.current_phase == GamePhase.RING_PLACEMENT and not state.pending_line_reward_elimination
            and not state.must_move_from_stack_key and not state.chain_capture_state
            and not (state.turn_evidence and state.turn_evidence[-1][4] == -1))


def apply_recorded_departure(state: GameState, move: Move) -> GameState:
    from app.rules.core import calculate_cap_height

    if not valid(state, move):
        raise ValueError("Invalid, repeated or premature seat departure")
    updated = state.model_copy(deep=True)
    who = move.player
    updated.move_history.append(move)
    updated.last_move_at = move.timestamp
    updated.zobrist_hash = None
    updated.turn_evidence = []
    updated.pending_line_reward_elimination = False
    updated.must_move_from_stack_key = None
    updated.chain_capture_state = None
    if len(state.players) == 2:
        remaining = [p.player_number for p in state.players if p.player_number != who]
    else:
        for p in updated.players:
            if p.player_number == who:
                p.rings_in_hand = 0
        for key, previous in state.board.stacks.items():
            rings = [seat for seat in previous.rings if seat != who]
            if not rings:
                del updated.board.stacks[key]
            elif len(rings) < len(previous.rings):
                stack = updated.board.stacks[key]
                stack.rings = rings
                stack.controlling_player = rings[-1]
                stack.stack_height = len(rings)
                stack.cap_height = calculate_cap_height(rings)
        remaining = _remaining(updated)
    if len(remaining) <= 1:
        updated.game_status = GameStatus.COMPLETED
        updated.winner = remaining[0] if remaining else None
        updated.current_player = updated.winner or state.current_player
        updated.current_phase = GamePhase.GAME_OVER
    elif who == state.current_player:
        updated.current_player = next((seat for seat in remaining if seat > who), remaining[0])
        updated.current_phase = GamePhase.RING_PLACEMENT
    return updated
