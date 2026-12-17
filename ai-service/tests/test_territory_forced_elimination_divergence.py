from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

# Ensure `app.*` imports resolve when running pytest from ai-service/
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from app.game_engine import GameEngine
from app.models import (
    BoardState,
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    MarkerInfo,
    Move,
    MoveType,
    Player,
    Position,
    RingStack,
    TimeControl,
)
from app.rules.default_engine import DefaultRulesEngine
from app.rules.mutators.territory import TerritoryMutator


def _make_player(player_number: int, rings_in_hand: int) -> Player:
    return Player(
        id=f"p{player_number}",
        username=f"P{player_number}",
        type="human",
        playerNumber=player_number,
        isReady=True,
        timeRemaining=600,
        aiDifficulty=None,
        ringsInHand=rings_in_hand,
        eliminatedRings=0,
        territorySpaces=0,
    )


def _make_time_control() -> TimeControl:
    return TimeControl(initialTime=600, increment=0, type="blitz")


def _claim_before_payment(state: GameState) -> tuple[GameState, Move]:
    # Enclose the empty top-right corner so only the subsequent payment
    # eliminates a ring. The other player's stack must not be touched.
    for x, y in ((6, 7), (7, 6)):
        pos = Position(x=x, y=y)
        state.board.markers[pos.to_key()] = MarkerInfo(position=pos, player=1, type="regular")
    claim = next(
        m for m in GameEngine.get_valid_moves(state, 1)
        if m.type == MoveType.CHOOSE_TERRITORY_OPTION and m.to.to_key() == "7,7"
    )
    pending = GameEngine.apply_move(state, claim)
    assert pending.total_rings_eliminated == 0
    payment = next(
        m for m in GameEngine.get_valid_moves(pending, 1)
        if m.type == MoveType.ELIMINATE_RINGS_FROM_STACK and m.to.to_key() == "5,5"
    )
    return pending, payment


def _make_forced_elimination_state() -> tuple[GameState, Move]:
    """State where P1 eliminates from their own stack and P2 is blocked.

    R205 requires a separate forced elimination action if P2 is blocked
    on the next turn. Resolving P1's payment must not remove P2's cap.
    """
    now = datetime.now(timezone.utc)

    board = BoardState(
        type=BoardType.SQUARE8,
        size=8,
        stacks={
            "5,5": RingStack(
                position=Position(x=5, y=5),
                rings=[1],
                stackHeight=1,
                capHeight=1,
                controllingPlayer=1,
            ),
            "0,0": RingStack(
                position=Position(x=0, y=0),
                rings=[2],
                stackHeight=1,
                capHeight=1,
                controllingPlayer=2,
            ),
        },
        markers={},
        collapsedSpaces={
            # Surround the P2 stack so it has no legal non-capture moves.
            "1,0": 2,
            "0,1": 2,
            "1,1": 2,
        },
        eliminatedRings={},
    )

    players = [
        _make_player(1, rings_in_hand=0),
        _make_player(2, rings_in_hand=0),
    ]

    state = GameState(  # type: ignore[call-arg]
        id="territory-forced-elim",
        boardType=BoardType.SQUARE8,
        board=board,
        players=players,
        currentPhase=GamePhase.TERRITORY_PROCESSING,
        currentPlayer=1,
        moveHistory=[],
        timeControl=_make_time_control(),
        gameStatus=GameStatus.ACTIVE,
        createdAt=now,
        lastMoveAt=now,
        isRated=False,
        maxPlayers=2,
        totalRingsInPlay=2,
        totalRingsEliminated=0,
        victoryThreshold=18,  # RR-CANON-R061: ringsPerPlayer
        territoryVictoryThreshold=33,
    )

    return _claim_before_payment(state)


def _make_non_forced_elimination_state() -> tuple[GameState, Move]:
    """State where P1 eliminates and the next player has material plus
    legal actions, so no host-level forced elimination occurs.
    """
    now = datetime.now(timezone.utc)

    board = BoardState(
        type=BoardType.SQUARE8,
        size=8,
        stacks={
            "5,5": RingStack(
                position=Position(x=5, y=5),
                rings=[1],
                stackHeight=1,
                capHeight=1,
                controllingPlayer=1,
            ),
        },
        markers={},
        collapsedSpaces={},
        eliminatedRings={},
    )

    players = [
        _make_player(1, rings_in_hand=0),
        # P2 has rings in hand but no stacks; _end_turn rotates to them in
        # RING_PLACEMENT without invoking forced elimination.
        _make_player(2, rings_in_hand=5),
    ]

    state = GameState(  # type: ignore[call-arg]
        id="territory-no-forced-elim",
        boardType=BoardType.SQUARE8,
        board=board,
        players=players,
        currentPhase=GamePhase.TERRITORY_PROCESSING,
        currentPlayer=1,
        moveHistory=[],
        timeControl=_make_time_control(),
        gameStatus=GameStatus.ACTIVE,
        createdAt=now,
        lastMoveAt=now,
        isRated=False,
        maxPlayers=2,
        totalRingsInPlay=6,
        totalRingsEliminated=0,
        victoryThreshold=18,  # RR-CANON-R061: ringsPerPlayer
        territoryVictoryThreshold=33,
    )

    return _claim_before_payment(state)


def test_territory_forced_elimination_divergence_pattern() -> None:
    """Verify that no host-level forced elimination occurs after an explicit
    ELIMINATE_RINGS_FROM_STACK decision in the orchestrator-aligned flow.
    """
    state, move = _make_forced_elimination_state()

    next_via_engine = GameEngine.apply_move(state, move)

    mut_state = state.model_copy(deep=True)
    TerritoryMutator().apply(mut_state, move)

    # Explicit elimination on the acting player's stack must match exactly.
    assert (
        mut_state.board.stacks.get("5,5")
        == next_via_engine.board.stacks.get("5,5")
    )

    # No additional host-level forced elimination should occur; both paths
    # eliminate exactly one ring in total, and the next player's stack
    # remains intact.
    assert next_via_engine.total_rings_eliminated == 1
    assert mut_state.total_rings_eliminated == 1
    assert mut_state.board.stacks.get("0,0") is not None
    assert next_via_engine.board.stacks.get("0,0") is not None


def test_default_engine_no_forced_elim_strict_contract() -> None:
    """When no host-level forced elimination occurs after an explicit
    ELIMINATE_RINGS_FROM_STACK decision, DefaultRulesEngine should continue
    to enforce the strict TerritoryMutator contract.
    """
    state, move = _make_non_forced_elimination_state()

    canonical = GameEngine.apply_move(state, move)

    engine = DefaultRulesEngine()
    next_state = engine.apply_move(state, move)

    # No escape hatch should fire; the strict per-move contract ensures that
    # the mutator path matches the canonical GameEngine result exactly.
    assert next_state == canonical


def test_default_engine_forced_elim_escape_hatch() -> None:
    """P1 pays once and P2 retains the blocked stack until their own turn."""
    state, move = _make_forced_elimination_state()

    canonical = GameEngine.apply_move(state, move)

    engine = DefaultRulesEngine()
    next_state = engine.apply_move(state, move)

    assert next_state == canonical
    assert next_state.board.stacks["0,0"].rings == [2]
