"""Final ranking of a finished game (RR-CANON-R175 to R179).

The only place that orders players at the end of a game. TypeScript twin:
``src/shared/engine/rankPlayers.ts`` and ``finalRanking.ts``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from app.models import GameState

#: R175: the player still had a ring somewhere when the game ended.
NEVER_ELIMINATED = math.inf


class RankingScore(NamedTuple):
    player_number: int
    territory_spaces: int
    #: Includes rings in hand that a global stalemate turned into eliminated rings (R173).
    eliminated_rings: int
    markers_on_board: int
    #: Turn of permanent elimination, NEVER_ELIMINATED, or None when it is not known.
    elimination_turn: float | None
    #: When the player left the game (higher is later), or None if they played to the end.
    left_at: int | None = None

    @property
    def cascade(self) -> tuple[int, int, int]:
        """The first three steps of R177. Higher is better."""
        return (self.territory_spaces, self.eliminated_rings, self.markers_on_board)


@dataclass(frozen=True)
class FinalRanking:
    #: Place of every seat, 1 = winner. Tied players share a place: 1, 2, 2, 4.
    ranks: dict[int, int]
    #: Seats that share a place only because the record does not show which of
    #: them lost their last ring first. Empty when every place is certain.
    elimination_order_unknown: tuple[int, ...] = ()
    #: Seats that resigned, ran out of time or were removed.
    left: tuple[int, ...] = ()


def _order_unknown(a: RankingScore, b: RankingScore) -> bool:
    """Tied so far, and an elimination turn needed to separate the two is missing."""
    if a.left_at is not None or b.left_at is not None:
        return False
    turns = (a.elimination_turn, b.elimination_turn)
    return a.cascade == b.cascade and None in turns and NEVER_ELIMINATED not in turns


def _ranks_above(a: RankingScore, b: RankingScore) -> bool:
    """R178 compareRankingScore: True when ``a`` ranks strictly above ``b``."""
    # Whoever left is below everyone who played to the end. The first to leave is last.
    if a.left_at != b.left_at:
        return a.left_at is None or (b.left_at is not None and a.left_at > b.left_at)
    if a.left_at is not None:
        return False
    if a.cascade != b.cascade:
        return a.cascade > b.cascade
    if _order_unknown(a, b):
        return False
    # An unknown turn is still an elimination, so it is below NEVER_ELIMINATED.
    return (a.elimination_turn or 0) > (b.elimination_turn or 0)


def rank_players(winner: int | None, scores: Iterable[RankingScore]) -> FinalRanking:
    """R178: the winner is first, alone. The others follow in cascade order with
    standard competition ranking. Seat number never breaks a tie."""
    scores = list(scores)
    others = [s for s in scores if s.player_number != winner]
    ranks: dict[int, int] = {}
    first = 1
    if winner is not None and len(others) < len(scores):
        ranks[winner] = 1
        first = 2
    for score in others:
        ranks[score.player_number] = first + sum(_ranks_above(o, score) for o in others)
    unknown = tuple(
        a.player_number for a in others if any(a is not b and _order_unknown(a, b) for b in others)
    )
    left = tuple(s.player_number for s in others if s.left_at is not None)
    return FinalRanking(ranks, unknown, left)


def _hand_rings_count_as_eliminated(state: GameState) -> bool:
    """True when a finished position is a global stalemate that turns rings in
    hand into eliminated rings (R173). The state itself keeps them in hand."""
    from app.game_engine import GameEngine
    from app.rules.core import get_state_territory_victory_minimum, land_target_alone
    from app.rules.multiplier_scoring import winning_ring_count
    from app.rules.quiet_turns import ended_by_quiet_round

    holders = [p.player_number for p in state.players if p.rings_in_hand > 0]
    if not holders:
        return False
    if ended_by_quiet_round(state):
        return True
    if state.board.stacks:
        return False
    if any(p.eliminated_rings >= winning_ring_count(state) for p in state.players):
        return False
    owners = [o for o in state.board.collapsed_spaces.values() if o > 0]
    minimum = get_state_territory_victory_minimum(state)
    alone = land_target_alone(state.rules_options)
    if any(owners.count(o) >= minimum and (alone or 2 * owners.count(o) > len(owners)) for o in set(owners)):
        return False
    return not any(GameEngine._has_any_legal_placement_on_bare_board(state, n) for n in holders)


def _fingerprint(state: GameState) -> tuple:
    """Everything the ranking reads, plus every ring on the board, for one position.

    Some hosts move rings in hand to the eliminated count at a global stalemate
    (R173) and others leave them, so on a board without stacks only the sum counts.
    """
    board = state.board
    return (
        {key: list(stack.rings) for key, stack in board.stacks.items()},
        {key: marker.player for key, marker in board.markers.items()},
        dict(board.collapsed_spaces),
        {
            p.player_number: (p.rings_in_hand, p.eliminated_rings)
            if board.stacks
            else p.rings_in_hand + p.eliminated_rings
            for p in state.players
        },
    )


def find_elimination_turns(final: GameState, seats: Sequence[int]) -> dict[int, float] | None:
    """R175: the turn on which each of ``seats`` lost its last ring.

    NEVER_ELIMINATED for a seat that kept one. Several moves in a row by one
    player are one turn. The game state does not store this, so the recorded
    moves are replayed. Returns None unless they lead to exactly the final
    position given: a state without its moves, or a game that began from a
    custom position, has no known turns.
    """
    from app.game_engine import GameEngine
    from app.rules.core import count_rings_in_play_for_player
    from app.rules.recorded_departure import departed_seats
    from app.training.initial_state import create_initial_state

    moves = final.move_history
    if not moves:
        return None
    rings = (final.rules_options or {}).get("ringsPerPlayer")
    if rings is None and not departed_seats(final):
        # Rings are in hand, on the board or eliminated. Only a player who leaves
        # takes rings away; without a setting that game had the board's usual number.
        total = sum(p.rings_in_hand + p.eliminated_rings for p in final.players) + sum(
            len(stack.rings) for stack in final.board.stacks.values()
        )
        rings = total // len(final.players)
    turns: dict[int, float] = {}
    turn = 0
    previous = None
    try:
        state = create_initial_state(
            board_type=final.board_type,
            num_players=len(final.players),
            rings_per_player_override=rings,
            lps_rounds_required=final.lps_rounds_required,
        ).model_copy(
            update={
                "rules_options": final.rules_options,
                "victory_threshold": final.victory_threshold,
                "territory_victory_threshold": final.territory_victory_threshold,
                "territory_victory_minimum": final.territory_victory_minimum,
            }
        )
        for move in moves:
            state = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
            if move.player != previous:
                turn += 1
                previous = move.player
            for seat in seats:
                if seat not in turns and count_rings_in_play_for_player(state, seat) == 0:
                    turns[seat] = turn
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError):
        return None
    if _fingerprint(state) != _fingerprint(final):
        return None
    return {seat: turns.get(seat, NEVER_ELIMINATED) for seat in seats}


def final_ranking(state: GameState) -> FinalRanking | None:
    """Places for a finished game with a winner, None without one.

    Departures are read from the recorded moves.
    """
    from app.models import MoveType
    from app.rules.core import count_rings_in_play_for_player

    winner = state.winner
    if winner not in {p.player_number for p in state.players}:
        return None
    left_at = {
        m.player: i
        for i, m in enumerate(state.move_history)
        if m.type in (MoveType.RESIGN, MoveType.TIMEOUT)
    }

    hand_counts = _hand_rings_count_as_eliminated(state)
    territory = list(state.board.collapsed_spaces.values())
    markers = [m.player for m in state.board.markers.values()]
    scores = [
        RankingScore(
            p.player_number,
            territory.count(p.player_number),
            p.eliminated_rings + (p.rings_in_hand if hand_counts else 0),
            markers.count(p.player_number),
            NEVER_ELIMINATED if count_rings_in_play_for_player(state, p.player_number) else None,
            left_at.get(p.player_number),
        )
        for p in state.players
    ]
    # Replaying a game takes time, and this step is almost never reached.
    gone = [
        s
        for s in scores
        if s.player_number != winner and s.elimination_turn is None and s.left_at is None
    ]
    tied = [
        a.player_number for a in gone if any(a is not b and a.cascade == b.cascade for b in gone)
    ]
    turns = (find_elimination_turns(state, tied) if tied else None) or {}
    return rank_players(
        winner,
        [
            s._replace(elimination_turn=turns.get(s.player_number, s.elimination_turn))
            for s in scores
        ],
    )
