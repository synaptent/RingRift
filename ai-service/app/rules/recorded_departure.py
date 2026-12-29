"""Players who leave (RR-CANON-R185). A host event, never enumerated as a playable choice.

Mirrors ``src/shared/engine/departures.ts`` and ``recordedDeparture.ts``.
"""
from __future__ import annotations

from app.models import GamePhase, GameState, GameStatus, Move, MoveType, QuietTurns, TurnPoints

TYPES = (MoveType.RESIGN, MoveType.TIMEOUT)


def plays_on(state: GameState) -> bool:
    """The others play on when a player leaves this game of three or four."""
    return (state.rules_options or {}).get("departureProtocol") == "play-on-v1" and len(state.players) > 2


def enabled(state: GameState) -> bool:
    """Departures are applied as recorded moves: play-on, or the private r185-v1 study."""
    return (state.rules_options or {}).get("departureProtocol") == "r185-v1" or plays_on(state)


def departed_seats(state: GameState) -> set[int]:
    return {m.player for m in state.move_history if m.type in TYPES} if enabled(state) else set()


def _remaining(state: GameState) -> list[int]:
    present = {p.player_number for p in state.players if p.rings_in_hand}
    for stack in state.board.stacks.values():
        present.update(stack.rings)
    return sorted(present)


def valid(state: GameState, move: Move) -> bool:
    explicit = (state.rules_options or {}).get("turnProtocol") == "explicit-v2"
    if not enabled(state) or explicit == plays_on(state):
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
    play_on = plays_on(state)
    updated = state.model_copy(deep=True)
    who = move.player
    updated.move_history.append(move)
    updated.last_move_at = move.timestamp
    updated.zobrist_hash = None
    if not play_on:
        updated.turn_evidence = []
    updated.pending_line_reward_elimination = False
    updated.must_move_from_stack_key = None
    updated.chain_capture_state = None
    if state.quiet_turns:
        # Removing rings can free or block the others, so R174 counts afresh too.
        updated.quiet_turns = QuietTurns()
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
        updated.board.formed_lines = []
        updated.board.territories = {}
        remaining = _remaining(updated)
    # Play-on ends only when one player has not left. Someone without rings who
    # stayed still counts, and the last player with rings needs R172's rounds.
    contenders = remaining
    if play_on:
        contenders = sorted({p.player_number for p in state.players} - departed_seats(updated))
    if len(contenders) <= 1:
        updated.game_status = GameStatus.COMPLETED
        updated.winner = contenders[0] if contenders else None
        updated.current_player = updated.winner or state.current_player
        updated.current_phase = GamePhase.GAME_OVER
        return updated
    if who == state.current_player:
        # Without any rings left the stalemate tiebreaks decide (R173).
        order = remaining or contenders
        updated.current_player = next((seat for seat in order if seat > who), order[0])
        updated.current_phase = GamePhase.RING_PLACEMENT
        if updated.turn_points:
            # The next player's turn starts from their own rings, not from the leaver's.
            updated.turn_points = TurnPoints(
                points=updated.turn_points.points,
                ringsAtTurnStart=next(
                    p.eliminated_rings for p in updated.players if p.player_number == updated.current_player
                ),
            )
    if play_on:
        from app.game_engine import GameEngine

        GameEngine._check_victory(updated)
        if updated.game_status == GameStatus.ACTIVE:
            _restart_last_player_rounds(updated)
    return updated


def _restart_last_player_rounds(state: GameState) -> None:
    """Count R172's rounds afresh from the turn that starts now."""
    from app.game_engine import GameEngine

    state.lps_counts = {}
    state.lps_round_index = 0
    state.lps_current_round_actor_mask = {}
    state.lps_current_round_first_player = None
    state.lps_exclusive_player_for_completed_round = None
    state.lps_consecutive_exclusive_rounds = 0
    state.lps_consecutive_exclusive_player = None
    GameEngine._update_lps_round_tracking_for_current_player(state)
