"""RR-CANON-R173 final stalemate tie-break: the tied player who most recently
completed a turn action. There is no seat-number fallback.

The TS twin is tests/unit/VictoryAggregate.stalemateTiedSet.test.ts.
"""

from __future__ import annotations

import pytest

from app.game_engine import GameEngine
from app.rules.serialization import deserialize_game_state
from app.utils.victory_type import derive_stalemate_tiebreaker, derive_victory_type

TIMESTAMP = "2026-01-01T00:00:00.000Z"

# P1 and P3 lead on markers; P2 is behind.
P1_P3_MARKERS = [(0, 0, 1), (4, 4, 3)]


def bare_board(history, *, eliminated=(4, 4, 4), in_hand=(0, 0, 0), markers=(), collapsed=()):
    """A bare square8 position. ``history`` is (player, move type) pairs."""
    return deserialize_game_state(
        {
            "gameId": "stalemate",
            "board": {
                "type": "square8",
                "size": 8,
                "stacks": {},
                "markers": {
                    f"{x},{y}": {"position": {"x": x, "y": y}, "player": p, "type": "regular"}
                    for x, y, p in markers
                },
                "collapsedSpaces": {f"{x},{y}": p for x, y, p in collapsed},
                "eliminatedRings": {},
            },
            "players": [
                {"playerNumber": i + 1, "ringsInHand": h, "eliminatedRings": e, "territorySpaces": 0}
                for i, (h, e) in enumerate(zip(in_hand, eliminated, strict=True))
            ],
            "currentPlayer": 1,
            "currentPhase": "ring_placement",
            "moveHistory": [
                {
                    "id": f"m{i}",
                    "type": move_type,
                    "player": player,
                    "to": {"x": 0, "y": 0},
                    "timestamp": TIMESTAMP,
                    "thinkTime": 0,
                    "moveNumber": i,
                }
                for i, (player, move_type) in enumerate(history, start=1)
            ],
            "gameStatus": "active",
            "victoryThreshold": 24,
            "territoryVictoryThreshold": 33,
        }
    )


def decide(state) -> int:
    GameEngine._check_victory(state)
    assert state.game_status.value == "completed"
    return state.winner


@pytest.mark.parametrize(
    ("history", "markers", "winner"),
    [
        # V4: the tied player who acted most recently, not the lowest seat.
        ([(1, "place_ring"), (3, "move_stack"), (2, "move_stack")], P1_P3_MARKERS, 3),
        # A bookkeeping move is not acting.
        ([(1, "place_ring"), (2, "eliminate_rings_from_stack"), (1, "no_territory_action")], [], 2),
        # A recovery slide is.
        ([(1, "place_ring"), (2, "move_stack"), (3, "recovery_slide"), (2, "no_line_action")], [], 3),
    ],
)
def test_last_turn_actor_among_tied_players(history, markers, winner):
    assert decide(bare_board(history, markers=markers)) == winner


@pytest.mark.parametrize(
    "skip", ["skip_placement", "skip_capture", "skip_recovery", "skip_territory_processing"]
)
def test_skips_and_swap_do_not_count(skip):
    history = [(1, "move_stack"), (2, "move_stack"), (1, skip), (1, "swap_sides")]
    assert decide(bare_board(history)) == 2


def test_residual_tie_raises_and_leaves_the_game_unfinished():
    state = bare_board(
        [(2, "move_stack"), (1, "no_territory_action"), (3, "skip_placement")],
        markers=P1_P3_MARKERS,
    )
    with pytest.raises(ValueError) as error:
        GameEngine._check_victory(state)
    assert str(error.value) == (
        "Unresolved stalemate tie between players 1, 3: "
        "no turn action by any tied player (RR-CANON-R173)"
    )
    assert state.game_status.value == "active"
    assert state.winner is None


def test_earlier_steps_still_decide_first():
    history = [(2, "move_stack")]
    # Markers.
    assert decide(bare_board(history, markers=[(0, 0, 1), (2, 2, 1), (4, 4, 2)])) == 1
    # Eliminated rings, including rings still in hand: 31 cells each, and the
    # two empty cells are walled in, so P2 cannot place.
    cells = [(x, y) for y in range(8) for x in range(8)]
    col = [(x, y, 1 if i % 2 else 2) for i, (x, y) in enumerate(cells) if 0 < i < 63]
    state = bare_board(
        history, eliminated=(10, 8, 0), in_hand=(0, 3, 0), markers=[(7, 7, 1)], collapsed=col
    )
    assert decide(state) == 2
    # Territory.
    assert decide(bare_board(history, collapsed=[(0, 0, 3)])) == 3


def test_label_names_the_last_actor_step():
    state = bare_board(
        [(1, "place_ring"), (3, "move_stack"), (2, "move_stack")], markers=P1_P3_MARKERS
    )
    decide(state)
    assert derive_stalemate_tiebreaker(state) == "last_actor"


def test_label_compares_only_tied_players():
    # V9: P3 has the most eliminated rings but lost on territory.
    col = [(x, 0, 1) for x in range(5)] + [(x, 1, 2) for x in range(5)]
    state = bare_board([(3, "no_territory_action")], eliminated=(4, 3, 10), collapsed=col)
    assert decide(state) == 1
    assert derive_stalemate_tiebreaker(state) == "eliminated_rings"


@pytest.mark.parametrize(("in_hand", "label"), [((0, 0, 0), "stalemate"), ((2, 0, 0), "lps")])
def test_label_needs_a_move_for_a_last_player_win(in_hand, label):
    """Being alone for a round does not turn a bare-board stalemate into a last-player win."""
    state = bare_board([(1, "move_stack")], in_hand=in_hand, collapsed=[(0, 0, 1)])
    state.winner = state.lps_exclusive_player_for_completed_round = 1
    assert derive_victory_type(state)[0] == label
