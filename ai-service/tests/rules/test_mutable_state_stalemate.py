"""MutableGameState decides bare-board games as the rules engine does.

Covers RR-CANON-R173 (stalemate ladder over the still-tied players, last turn
actor, no seat-number fallback) and the state's own territory minimum.
"""

from __future__ import annotations

import random

import pytest

from app.game_engine import GameEngine
from app.models import GameStatus
from app.rules.mutable_state import MutableGameState
from app.rules.serialization import deserialize_game_state

TIMESTAMP = "2026-01-01T00:00:00.000Z"
CELLS = [(x, y) for x in range(8) for y in range(8)]
HISTORY_TYPES = [
    "place_ring", "move_stack", "overtaking_capture", "recovery_slide", "process_line",
    "eliminate_rings_from_stack", "forced_elimination", "skip_placement",
    "no_placement_action", "no_movement_action", "no_line_action", "no_territory_action",
]


def bare_board(history=(), *, eliminated=(4, 4, 4), in_hand=(0, 0, 0), markers=(), collapsed=(), **extra):
    """A square8 position with no stacks. ``history`` is (player, move type) pairs."""
    return deserialize_game_state({
        "gameId": "stalemate",
        "board": {
            "type": "square8",
            "size": 8,
            "stacks": {},
            "markers": {
                f"{x},{y}": {"position": {"x": x, "y": y}, "player": p, "type": "regular"} for x, y, p in markers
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
            {"id": f"m{i}", "type": t, "player": p, "to": {"x": 0, "y": 0}, "timestamp": TIMESTAMP,
             "thinkTime": 0, "moveNumber": i}
            for i, (p, t) in enumerate(history, start=1)
        ],
        "gameStatus": "active",
        "victoryThreshold": 24,
        "territoryVictoryThreshold": 33,
        **extra,
    })


def decide(state):
    """(game over, winner) from the search state."""
    mutable = MutableGameState.from_immutable(state)
    over = mutable._check_victory_conditions()
    assert over == (mutable.game_status == GameStatus.COMPLETED)
    return over, mutable.winner


def engine_decides(state):
    """(game over, winner) from the rules engine; an unresolvable tie has no winner."""
    state = state.model_copy(deep=True)
    try:
        GameEngine._check_victory(state)
    except ValueError as exc:
        assert "Unresolved stalemate tie" in str(exc)
        return True, None
    return state.game_status == GameStatus.COMPLETED, state.winner


def test_random_bare_boards_match_the_engine():
    rng = random.Random(1223)
    seen = {"over": 0, "unresolved": 0, "in_play": 0}
    for _ in range(1500):
        n = rng.randint(2, 4)
        cells = rng.sample(CELLS, 64)
        if rng.random() < 0.5:  # nowhere left to place
            split = rng.randint(0, 8)
            marks, gone = cells[:split], cells[split:]
        else:
            marks, gone = cells[:rng.randint(0, 4)], cells[4:4 + rng.randint(0, 6)]
        if rng.random() < 0.4:  # even shares, so that the last step decides
            marks, gone = cells[:n], cells[n:2 * n]
            shares = {c: i % n + 1 for i, c in enumerate(marks + gone)}
        else:
            shares = {c: rng.randint(1, n) for c in marks + gone}
        state = bare_board(
            [(rng.randint(1, n), rng.choice(HISTORY_TYPES)) for _ in range(rng.randint(0, 6))],
            eliminated=[rng.randint(4, 5) for _ in range(n)],
            in_hand=[rng.choice((0, 0, 1)) for _ in range(n)],
            markers=[(*c, shares[c]) for c in marks],
            collapsed=[(*c, shares[c]) for c in gone],
            **({"territoryVictoryMinimum": rng.randint(1, 40)} if rng.random() < 0.5 else {}),
        )
        expected = engine_decides(state)
        assert decide(state) == expected
        seen["over" if expected[0] else "in_play"] += 1
        seen["unresolved"] += expected == (True, None)
    assert seen["over"] > 300 and seen["in_play"] > 100 and seen["unresolved"] > 5


@pytest.mark.parametrize(
    ("history", "winner"),
    [
        # Bookkeeping moves and skips are not turn actions.
        ([(2, "move_stack"), (1, "no_territory_action")], 2),
        ([(1, "recovery_slide"), (2, "skip_placement")], 1),
        # P2 acted last but is not among the tied players.
        ([(1, "place_ring"), (3, "move_stack"), (2, "move_stack")], 3),
        # Nobody tied has acted: no lowest-seat fallback.
        ([(2, "move_stack"), (1, "no_line_action")], None),
    ],
)
def test_last_turn_actor_among_the_tied_players(history, winner):
    markers = [(0, 0, 1), (4, 4, 3)]
    if winner == 2:
        markers.append((7, 7, 2))
    assert decide(bare_board(history, markers=markers)) == (True, winner)


def test_later_steps_compare_only_the_tied_players():
    # P3 has the most eliminated rings but is behind on territory.
    state = bare_board(eliminated=(5, 4, 9), collapsed=[(0, 0, 1), (7, 7, 2)])
    assert decide(state) == (True, 1)


def test_stalemate_when_several_players_hold_rings_nobody_can_place():
    state = bare_board(
        [(1, "place_ring")], in_hand=(1, 2, 0), eliminated=(4, 4, 4),
        collapsed=[(x, y, (x + y) % 2 + 1) for x, y in CELLS], territoryVictoryMinimum=64,
    )
    assert decide(state) == (True, 2)


def test_state_territory_minimum_is_used():
    collapsed = [(x, 0, 1) for x in range(5)]
    assert decide(bare_board(in_hand=(1, 1, 1), collapsed=collapsed)) == (False, None)
    assert decide(bare_board(in_hand=(1, 1, 1), collapsed=collapsed, territoryVictoryMinimum=5)) == (True, 1)


def test_lone_player_with_a_legal_placement_keeps_playing():
    mutable = MutableGameState.from_immutable(bare_board(in_hand=(0, 3, 0)))
    assert not mutable.is_game_over()
    assert mutable.get_winner() is None

    mutable._end_turn_for_search()

    assert mutable.game_status == GameStatus.ACTIVE
    assert mutable.current_player == 2
