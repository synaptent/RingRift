"""RED->GREEN parity & integrity tests for Wave 21 Python rules/replay modules.

Covers:
- app.rules.serialization
- app.rules.placement
- app.rules.global_actions
- app.rules.history_contract
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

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
    Territory,
    TimeControl,
)
from app.rules.global_actions import (
    apply_forced_elimination_for_player,
    has_phase_local_interactive_move,
)
from app.rules.history_contract import (
    derive_phase_from_move_type,
    phase_move_contract,
    validate_canonical_move,
)
from app.rules.placement import (
    PlacementContextPy,
    apply_place_ring_py,
    validate_placement_on_board_py,
)
from app.rules.serialization import (
    deserialize_board_state,
    deserialize_game_state,
    deserialize_move,
)


def _make_hex8_state(
    *,
    phase: GamePhase = GamePhase.RING_PLACEMENT,
    rings_in_hand: int = 5,
) -> GameState:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    board = BoardState(
        type=BoardType.HEX8,
        size=9,
        stacks={},
        markers={},
        collapsedSpaces={},
        eliminatedRings={"1": 0, "2": 0},
        formedLines=[],
        territories={},
    )
    players = [
        Player(
            id="1",
            username="P1",
            type="human",
            playerNumber=1,
            isReady=True,
            timeRemaining=600000,
            aiDifficulty=None,
            ringsInHand=rings_in_hand,
            eliminatedRings=0,
            territorySpaces=0,
        ),
        Player(
            id="2",
            username="P2",
            type="human",
            playerNumber=2,
            isReady=True,
            timeRemaining=600000,
            aiDifficulty=None,
            ringsInHand=5,
            eliminatedRings=0,
            territorySpaces=0,
        ),
    ]
    return GameState(
        id="test-w21",
        boardType=BoardType.HEX8,
        rngSeed=None,
        board=board,
        players=players,
        currentPhase=phase,
        currentPlayer=1,
        moveHistory=[],
        timeControl=TimeControl(initialTime=600000, increment=0, type="none"),
        spectators=[],
        gameStatus=GameStatus.ACTIVE,
        winner=None,
        createdAt=now,
        lastMoveAt=now,
        isRated=False,
        maxPlayers=2,
        totalRingsInPlay=rings_in_hand + 5,
        totalRingsEliminated=0,
        victoryThreshold=18,
        territoryVictoryThreshold=31,
        chainCaptureState=None,
        mustMoveFromStackKey=None,
        zobristHash=None,
    )


def test_deserialize_board_state_uses_canonical_size_defaults():
    """Omitting size must default to canonical board size (9/19/25), not 8."""
    assert deserialize_board_state({"type": "hex8"}).size == 9
    assert deserialize_board_state({"type": "square19"}).size == 19
    assert deserialize_board_state({"type": "hexagonal"}).size == 25
    assert deserialize_board_state({"type": "square8"}).size == 8


def test_deserialize_game_state_handles_empty_moves_null_fields_and_avoids_aliasing():
    """Empty move entries and explicit JSON nulls must not crash, and mutable fields are copied."""
    rules_opts = {"swapRuleEnabled": True}
    payload = {
        "board": {"type": "square8"},
        "moveHistory": [{}],
        "lpsCurrentRoundActorMask": None,
        "lpsRoundIndex": None,
        "lpsConsecutiveExclusiveRounds": None,
        "pendingLineRewardElimination": None,
        "rulesOptions": rules_opts,
    }
    state = deserialize_game_state(payload)
    assert state.move_history == []
    assert state.lps_current_round_actor_mask == {}
    assert state.lps_round_index == 0
    assert state.pending_line_reward_elimination is False

    # Mutating original payload must not mutate deserialized GameState
    rules_opts["swapRuleEnabled"] = False
    assert state.rules_options == {"swapRuleEnabled": True}


def test_deserialize_game_state_accepts_2d_3d_equivalent_hex_chain_capture_position():
    """2D chainCapturePosition (1,0) must match 3D chainCaptureState.currentPosition (1,0,-1) on hex8."""
    payload = {
        "board": {"type": "hex8"},
        "currentPhase": "chain_capture",
        "currentPlayer": 1,
        "chainCapturePosition": {"x": 1, "y": 0},
        "chainCaptureState": {
            "playerNumber": 1,
            "startPosition": {"x": 0, "y": 0, "z": 0},
            "currentPosition": {"x": 1, "y": 0, "z": -1},
            "segments": [],
            "availableMoves": [],
            "visitedPositions": [],
        },
    }
    state = deserialize_game_state(payload)
    assert state.chain_capture_state is not None
    assert state.chain_capture_state.current_position == Position(x=1, y=0, z=-1)


def test_deserialize_move_preserves_snake_case_fields_and_handles_null_type():
    """deserialize_move should preserve snake_case move fields and return None for type=None."""
    assert deserialize_move({"type": None, "to": {"x": 0, "y": 0}}) is None

    move = deserialize_move(
        {
            "type": "overtaking_capture",
            "player": 2,
            "from": {"x": 0, "y": 0},
            "capture_target": {"x": 1, "y": 0},
            "to": {"x": 2, "y": 0},
            "move_number": 7,
            "think_time": 42,
        }
    )
    assert move is not None
    assert move.capture_target == Position(x=1, y=0)
    assert move.move_number == 7
    assert move.think_time == 42


def test_placement_py_rejects_2d_keyed_hex_collapsed_marker_and_stack_cap():
    """validate_placement_on_board_py & apply_place_ring_py must check 2D/3D hex key aliases."""
    state = _make_hex8_state()
    state.board.collapsed_spaces["1,0"] = 1
    state.board.markers["0,1"] = MarkerInfo(
        position=Position(x=0, y=1), player=1, type="regular"
    )
    state.board.stacks["-1,1"] = RingStack(
        position=Position(x=-1, y=1),
        rings=[2],
        stackHeight=1,
        capHeight=1,
        controllingPlayer=2,
    )

    ctx = PlacementContextPy(
        board_type=BoardType.HEX8,
        player=1,
        rings_in_hand=5,
        rings_per_player_cap=18,
    )

    assert not validate_placement_on_board_py(state.board, Position(x=1, y=0, z=-1), 1, ctx).valid
    assert not validate_placement_on_board_py(state.board, Position(x=0, y=1, z=-1), 1, ctx).valid
    assert not validate_placement_on_board_py(state.board, Position(x=-1, y=1, z=0), 2, ctx).valid

    # Placing 1 ring at 3D (-1,1,0) onto 2D-keyed stack "-1,1" must report placed_on_stack=True
    move = Move(
        id="p1",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=-1, y=1, z=0),
        placementCount=1,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=1,
    )
    outcome = apply_place_ring_py(state, move)
    assert outcome.placed_on_stack is True


def test_global_actions_territory_self_elim_excludes_2d_3d_hex_interior_stack():
    """A 2D-keyed hex stack inside a 3D processed region must NOT count as an outside elim target."""
    state = _make_hex8_state(phase=GamePhase.TERRITORY_PROCESSING, rings_in_hand=0)
    state.board.stacks["1,0"] = RingStack(
        position=Position(x=1, y=0),
        rings=[1, 1],
        stackHeight=2,
        capHeight=2,
        controllingPlayer=1,
    )
    region = Territory(
        spaces=[Position(x=1, y=0, z=-1)],
        controllingPlayer=1,
        isDisconnected=True,
    )
    state.move_history.append(
        Move(
            id="t1",
            type=MoveType.CHOOSE_TERRITORY_OPTION,
            player=1,
            to=Position(x=1, y=0, z=-1),
            disconnectedRegions=[region],
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            thinkTime=0,
            moveNumber=1,
        )
    )

    assert has_phase_local_interactive_move(state, 1) is False


def test_global_actions_ring_placement_matches_2d_3d_hex_must_move_key_and_avoids_double_fe_call():
    """2D must_move_from_stack_key must match 3D hex stack position; apply_forced_elimination calls generator once."""
    state = _make_hex8_state(phase=GamePhase.RING_PLACEMENT, rings_in_hand=0)
    state.must_move_from_stack_key = "1,0"
    state.board.stacks["1,0,-1"] = RingStack(
        position=Position(x=1, y=0, z=-1),
        rings=[1],
        stackHeight=1,
        capHeight=1,
        controllingPlayer=1,
    )

    assert has_phase_local_interactive_move(state, 1) is True

    # Verify apply_forced_elimination_for_player does not call _get_forced_elimination_moves twice
    with patch.object(
        GameEngine, "_get_forced_elimination_moves", wraps=GameEngine._get_forced_elimination_moves
    ) as spy:
        state.current_phase = GamePhase.FORCED_ELIMINATION
        apply_forced_elimination_for_player(state, 1)
        assert spy.call_count == 1


def test_history_contract_handles_none_move_type_and_returns_isolated_contract_copy():
    """validate_canonical_move/derive_phase_from_move_type handle None cleanly and protect cache."""
    res = validate_canonical_move("ring_placement", None)  # type: ignore[arg-type]
    assert res.ok is False
    assert derive_phase_from_move_type(None) == ""  # type: ignore[arg-type]

    c1 = phase_move_contract()
    c1["ring_placement"] = ()
    c2 = phase_move_contract()
    assert "place_ring" in c2["ring_placement"]
