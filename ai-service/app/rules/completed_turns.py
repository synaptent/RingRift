"""Mirror src/shared/engine/completedTurns.ts for opt-in explicit-v2 records."""
from __future__ import annotations

from typing import TYPE_CHECKING

from app.models import GamePhase, GameStatus, MoveType

if TYPE_CHECKING:
    from app.models import GameState, Move

# Actor, starting rotation and availability masks, real action taken,
# ending rotation and availability masks. Bit zero is player one.
TurnEvidence = tuple[int, int, int, int, int, int]
REAL = {MoveType.PLACE_RING, MoveType.MOVE_STACK, MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT}


def explicit_turns(state: GameState) -> bool:
    return (getattr(state, "rules_options", None) or {}).get("turnProtocol") == "explicit-v2"


def _bit(player: int) -> int:
    return 1 << (player - 1)


def _masks(state: GameState) -> tuple[int, int]:
    from app.game_engine import GameEngine

    rotation = available = 0
    for player in state.players:
        seat = player.player_number
        if GameEngine._player_has_any_rings(state, seat):
            rotation |= _bit(seat)
            if GameEngine._has_real_action_for_player(state, seat):
                available |= _bit(seat)
    return rotation, available


def completed_round_winner(turns: list[TurnEvidence], required: int) -> int | None:
    """Every possible contiguous cycle ending at the newest completed turn."""
    if type(required) is not int or required < 1:
        raise ValueError("Invalid LPS round count")
    for start in range(len(turns) - required + 1):
        winner = rounds = pending = blocked = 0
        acted_in_round = False
        for i in range(start, len(turns)):
            actor, rotation, available, acted, remaining, following = turns[i]
            if remaining < 0 or actor < 1:
                break
            seat = _bit(actor)
            pending = pending or rotation
            if not pending & seat or not rotation & seat or (i > start and turns[i - 1][4] != rotation):
                break
            if i > start:
                previous = turns[i - 1]
                higher = rotation & ~((_bit(previous[0]) << 1) - 1)
                candidates = higher or rotation
                if seat != candidates & -candidates or available != previous[5]:
                    break
            if available & seat:
                if not acted or (winner and winner != actor):
                    break
                winner = actor
                acted_in_round = True
            else:
                if acted or winner == actor:
                    break
                blocked |= seat
            if blocked & following or (winner and not remaining & _bit(winner)):
                break
            pending &= remaining & ~seat
            if not pending:
                if not acted_in_round:
                    break
                acted_in_round = False
                rounds += 1
                if rounds == required:
                    if i == len(turns) - 1 and not following & ~_bit(winner):
                        return winner
                    break
    return None


def record_explicit_action(before: GameState, move: Move, after: GameState) -> None:
    """Mutate only the new state, leaving saved prefixes and search siblings intact."""
    if (
        not before.turn_evidence
        and before.move_history
        and before.move_history[-1].type != MoveType.SWAP_SIDES
        and (
            (before.rules_options or {}).get("departureProtocol") != "r185-v1"
            or before.move_history[-1].type not in (MoveType.RESIGN, MoveType.TIMEOUT)
        )
    ):
        raise ValueError("Missing explicit-v2 turn evidence")
    if move.type == MoveType.SWAP_SIDES:
        after.turn_evidence = []
        return
    actor = before.current_player
    required = before.lps_rounds_required
    if required is None:
        required = (before.rules_options or {}).get("lpsRoundsRequired") or 3
    limit = len(before.players) * required
    rows = list((before.turn_evidence or [])[-limit-1:])
    if rows and rows[-1][4] == -1:
        previous, rotation, available, acted, _, _ = rows.pop()
        if previous != actor:
            raise ValueError("Unfinished turn before handover")
    else:
        if before.current_phase != GamePhase.RING_PLACEMENT:
            raise ValueError("Missing explicit turn start")
        rotation, available = _masks(before)
        acted = 0
    acted = acted or int(move.type in REAL)
    if after.current_player == actor and after.current_phase != GamePhase.RING_PLACEMENT:
        rows.append((actor, rotation, available, acted, -1, -1))
        after.turn_evidence = rows
        return
    remaining, following = _masks(after)
    rows.append((actor, rotation, available, acted, remaining, following))
    after.turn_evidence = rows[-limit:]
    winner = completed_round_winner(after.turn_evidence, required)
    if winner is not None:
        after.game_status = GameStatus.COMPLETED
        after.current_player = after.winner = winner
        after.current_phase = GamePhase.GAME_OVER
