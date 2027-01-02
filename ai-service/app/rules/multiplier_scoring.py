"""Optional scoring: points for a turn are eliminated rings times own stacks.

Mirrors ``src/shared/engine/multiplierScoring.ts`` and ``claimLimits.ts``. A game
without ``rulesOptions.scoring`` never has ``turn_points`` and is not affected.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from app.models import GamePhase, GameState, GameStatus, Move, MoveType, TurnPoints
from app.rules.core import count_rings_in_play_for_player, player_controls_any_stack, territory_winner

if TYPE_CHECKING:
    from app.models import BoardState, Player
    from app.rules.mutable_state import MutableGameState, MutablePlayerState

#: Points that win when ``rulesOptions.pointsTarget`` is not given.
DEFAULT_POINTS_TARGET = 36


def _rules(state: GameState | MutableGameState) -> dict:
    return getattr(state, "rules_options", None) or {}


def uses_multiplier_scoring(state: GameState | MutableGameState) -> bool:
    return _rules(state).get("scoring") == "multiplier"


def keeps_stack(state: GameState | MutableGameState) -> bool:
    """A claim paid with a stack must leave the player another one."""
    return _rules(state).get("territoryClaim") == "keep-a-stack"


def far_ahead_player(state: GameState | MutableGameState) -> int | None:
    """The player with more than half the target and more than twice every other player's points.

    Points are added when a turn ends, so this does not change during a turn.
    """
    seats = state.players if isinstance(state.players, dict) else [p.player_number for p in state.players]
    points = dict(zip(sorted(seats), points_of(state), strict=True))
    for seat, own in points.items():
        if 2 * own > points_target(state) and all(own > 2 * other for s, other in points.items() if s != seat):
            return seat
    return None


def needs_stack_at_turn_start(state: GameState | MutableGameState) -> bool:
    """Whether a claim or a recovery can depend on what the player controlled when the turn began."""
    rules = _rules(state)
    return rules.get("territoryClaim") in ("stack-at-start", "any-when-ahead") or rules.get("recovery") in (
        "empty-hand",
        "empty-hand-or-no-stack",
    )


def no_claim_this_turn(state: GameState) -> bool:
    """The current player controlled no stack when the turn began, and this game then allows no normal claim."""
    claim = _rules(state).get("territoryClaim")
    if claim != "stack-at-start" and (claim != "any-when-ahead" or far_ahead_player(state) is not None):
        return False
    began = state.turn_points.stack_at_turn_start if state.turn_points else None
    return not (player_controls_any_stack(state.board, state.current_player) if began is None else began)


def one_owner_claims(state: GameState | MutableGameState) -> bool:
    """A region with stacks of two or more players cannot be claimed (RR-CANON-R147).

    ``territoryRules`` is the older name for this rule and the land target together.
    """
    rules = _rules(state)
    return rules.get("claimStacks") == "one-player" or rules.get("territoryRules") == "land-target"


def has_several_owners(board: BoardState, region_keys: set[str]) -> bool:
    """Whether two or more players control stacks on these spaces. Buried rings do not count."""
    return len({s.controlling_player for s in board.stacks.values() if s.position.to_key() in region_keys}) > 1


def points_target(state: GameState | MutableGameState) -> int:
    target = _rules(state).get("pointsTarget")
    return DEFAULT_POINTS_TARGET if target is None else target


def winning_ring_count(state: GameState | MutableGameState) -> float:
    """Eliminated rings that win on their own. Never with multiplier scoring."""
    return math.inf if uses_multiplier_scoring(state) else state.victory_threshold


def points_of(state: GameState | MutableGameState) -> tuple[int, ...]:
    """Points per seat."""
    return state.turn_points.points if state.turn_points else (0,) * len(state.players)


def points_now(state: GameState | MutableGameState, player_number: int) -> int:
    """A player's points, with what an unfinished turn would score if it ended here.

    Also reads ``MutableGameState``, whose players are a dict.
    """
    turn = state.turn_points
    if not turn:
        return 0
    players = state.players
    if isinstance(players, dict):
        seats = sorted(players)
        players = [players[seat] for seat in seats]
    else:
        seats = [p.player_number for p in players]
    seat = seats.index(player_number)
    if (
        player_number != state.current_player
        or state.game_status != GameStatus.ACTIVE
        or state.current_phase in (GamePhase.RING_PLACEMENT, GamePhase.FORCED_ELIMINATION)
    ):
        return turn.points[seat]
    board = getattr(state, "board", state)
    stacks = sum(s.controlling_player == player_number for s in board.stacks.values())
    return turn.points[seat] + (players[seat].eliminated_rings - turn.rings_at_turn_start) * stacks


def ring_progress(state: GameState | MutableGameState, player: Player | MutablePlayerState) -> float:
    """How far ``player`` is in the race to ``state.victory_threshold``.

    Eliminated rings, or with multiplier scoring the points on the same scale: at the
    target it equals the threshold. Rings alone do not win such a game.
    """
    if not uses_multiplier_scoring(state):
        return player.eliminated_rings
    return points_now(state, player.player_number) * state.victory_threshold / points_target(state)


def won_by_rings(state: GameState | MutableGameState, winner: int, rings_out: int | None = None) -> bool:
    """Whether a finished game ended by eliminated rings or, with multiplier scoring, by points."""
    if uses_multiplier_scoring(state):
        return points_winner(state) == winner and territory_winner(state) is None
    return (_rings_out(state, winner) if rings_out is None else rings_out) >= state.victory_threshold


def points_winner(state: GameState | MutableGameState) -> int | None:
    if not uses_multiplier_scoring(state):
        return None
    target = points_target(state)
    for player, points in zip(state.players, points_of(state), strict=True):
        if points >= target:
            return player.player_number
    return None


def _rings_out(state: GameState, player: int) -> int:
    return next((p.eliminated_rings for p in state.players if p.player_number == player), 0)


def _next_to_move(move: Move, after: GameState) -> int:
    """The player TypeScript has as the current one when it stores ``ringsAtTurnStart``.

    It only differs from ``current_player`` when the board ended the game, where Python has
    already named the winner. The number means nothing then, but the state hash holds it.
    """
    if after.game_status == GameStatus.ACTIVE or (after.board.stacks and territory_winner(after) is None):
        return after.current_player
    if move.type != MoveType.FORCED_ELIMINATION:
        return move.player
    seats = [p.player_number for p in after.players]
    first = seats.index(move.player) + 1
    order = seats[first:] + seats[:first]
    return next((seat for seat in order if count_rings_in_play_for_player(after, seat)), order[0])


def score_move(before: GameState, move: Move, after: GameState) -> None:
    """Update the points in ``after``, the finished result of ``move``, and end the game at the target.

    Call it last: victory by territory and the start of the next turn are already in ``after``.
    """
    if not uses_multiplier_scoring(before):
        return
    known = before.turn_points or TurnPoints(
        points=(0,) * len(before.players), ringsAtTurnStart=_rings_out(before, move.player)
    )
    turn_is_over = after.game_status != GameStatus.ACTIVE or (
        move.type != MoveType.SWAP_SIDES
        and (after.current_player != move.player or after.current_phase == GamePhase.RING_PLACEMENT)
    )
    if not turn_is_over:
        # Every turn opens with one move in this phase, so the board before it is the one at its start.
        if before.current_phase == GamePhase.RING_PLACEMENT and needs_stack_at_turn_start(before):
            had_stack = player_controls_any_stack(before.board, move.player)
            known = known.model_copy(update={"stack_at_turn_start": had_stack})
        after.turn_points = known
        return
    # The turn of a forced elimination scores nothing.
    earned = 0
    if move.type != MoveType.FORCED_ELIMINATION:
        stacks = sum(s.controlling_player == move.player for s in after.board.stacks.values())
        earned = (_rings_out(after, move.player) - known.rings_at_turn_start) * stacks
    after.turn_points = TurnPoints(
        points=tuple(
            points + (earned if p.player_number == move.player else 0)
            for p, points in zip(after.players, known.points, strict=True)
        ),
        ringsAtTurnStart=_rings_out(after, _next_to_move(move, after)),
    )
    winner = points_winner(after)
    if winner is None or territory_winner(after) is not None:
        return
    after.game_status = GameStatus.COMPLETED
    after.winner = after.current_player = winner
    after.current_phase = GamePhase.GAME_OVER
