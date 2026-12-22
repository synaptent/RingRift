"""Unit tests for app.ai.move_ordering and app.ai.evaluators.material_evaluator."""

from __future__ import annotations

import pytest

from app.ai.evaluators.material_evaluator import MaterialEvaluator
from app.ai.move_ordering import (
    KillerMoveTable,
    moves_equal,
    order_moves_with_scores,
)
from app.models import (
    BoardState,
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    Move,
    MoveType,
    Player,
    Position,
    RingStack,
    TimeControl,
)


def _make_move(
    move_type: MoveType = MoveType.MOVE_STACK,
    *,
    to: Position | None = None,
    from_pos: Position | None = None,
    player: int = 1,
) -> Move:
    return Move(
        id="m",
        type=move_type,
        player=player,
        to=to,
        from_pos=from_pos,
        timestamp="2026-01-01T00:00:00Z",
        thinkTime=0,
        moveNumber=1,
    )


def test_moves_equal_distinguishes_hex_z_coordinates():
    """Hex moves with different z coordinates must not match as identical killer moves."""
    m1 = _make_move(to=Position(x=1, y=0, z=-1), from_pos=Position(x=0, y=0, z=0))
    m2 = _make_move(to=Position(x=1, y=0, z=2), from_pos=Position(x=0, y=0, z=0))
    assert moves_equal(m1, m2) is False


def test_moves_equal_checks_from_pos_when_to_is_none():
    """When both moves have to=None, differing from_pos must return False."""
    m1 = _make_move(MoveType.SKIP_PLACEMENT, to=None, from_pos=Position(x=0, y=0))
    m2 = _make_move(MoveType.SKIP_PLACEMENT, to=None, from_pos=Position(x=2, y=2))
    assert moves_equal(m1, m2) is False


def test_killer_table_ignores_negative_depth_and_zero_max_killers():
    """KillerMoveTable.store must ignore negative depths and max_killers <= 0."""
    table = KillerMoveTable(max_killers=2, max_depth=10)
    m = _make_move(to=Position(x=1, y=1))
    table.store(m, -1)
    assert table.get(-1) == []

    zero_table = KillerMoveTable(max_killers=0, max_depth=10)
    zero_table.store(m, 1)
    assert zero_table.get(1) == []


def test_order_moves_with_scores_rejects_mismatched_lengths():
    """order_moves_with_scores must raise ValueError instead of silently dropping moves."""
    m1 = _make_move(to=Position(x=0, y=0))
    m2 = _make_move(to=Position(x=1, y=1))
    with pytest.raises(ValueError, match="length"):
        order_moves_with_scores([m1, m2], [1.0])


def test_material_evaluator_get_height_advantage_aggregates_per_opponent():
    """get_height_advantage must sum all stacks per opponent before taking max over opponents."""
    board = BoardState(
        type=BoardType.SQUARE8,
        size=8,
        stacks={
            "0,0": RingStack(position=Position(x=0, y=0), rings=[1, 1, 1], stackHeight=3, capHeight=3, controllingPlayer=1),
            "1,0": RingStack(position=Position(x=1, y=0), rings=[2, 2], stackHeight=2, capHeight=2, controllingPlayer=2),
            "2,0": RingStack(position=Position(x=2, y=0), rings=[2, 2], stackHeight=2, capHeight=2, controllingPlayer=2),
            "3,0": RingStack(position=Position(x=3, y=0), rings=[2, 2], stackHeight=2, capHeight=2, controllingPlayer=2),
            "4,0": RingStack(position=Position(x=4, y=0), rings=[3, 3, 3], stackHeight=3, capHeight=3, controllingPlayer=3),
        },
    )
    state = GameState(
        id="mat-height",
        boardType=BoardType.SQUARE8,
        board=board,
        players=[
            Player(id=f"p{i}", username=f"P{i}", type="ai", playerNumber=i, isReady=True, timeRemaining=600, ringsInHand=10, eliminatedRings=0, territorySpaces=0)
            for i in (1, 2, 3)
        ],
        currentPhase=GamePhase.MOVEMENT,
        currentPlayer=1,
        timeControl=TimeControl(initialTime=600, increment=0, type="rapid"),
        gameStatus=GameStatus.ACTIVE,
        createdAt="2026-01-01T00:00:00Z",
        lastMoveAt="2026-01-01T00:00:00Z",
        isRated=False,
        maxPlayers=3,
        totalRingsInPlay=54,
        totalRingsEliminated=0,
        victoryThreshold=18,
        territoryVictoryThreshold=31,
        territoryVictoryMinimum=22,
    )
    ev = MaterialEvaluator()
    # P1 total effective height = 3.0; P2 total = 2+2+2 = 6.0; P3 total = 3.0 -> max_opp = 6.0 -> advantage = -3.0
    assert ev.get_height_advantage(state, player_idx=1) == pytest.approx(-3.0)
