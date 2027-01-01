"""RED->GREEN parity & integrity tests for Wave 21 Python rules/replay modules.

Covers:
- app.rules.serialization
- app.rules.placement
- app.rules.global_actions
- app.rules.history_contract
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import patch

import pytest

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
    serialize_game_state,
)


def _make_hex8_state(
    *,
    phase: GamePhase = GamePhase.RING_PLACEMENT,
    rings_in_hand: int = 5,
) -> GameState:
    now = datetime(2026, 1, 1, tzinfo=UTC)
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


def _second_player_opening():
    valid_p1_move = {"type": "place_ring", "player": 1, "to": {"x": 0, "y": 0}}
    return {
        "board": {"type": "square8"},
        "currentPlayer": 2,
        "currentPhase": "ring_placement",
        "gameStatus": "active",
        "moveHistory": [valid_p1_move],
    }


def test_editing_a_saved_branch_does_not_change_the_original_swap_choice():
    state = deserialize_game_state({**_second_player_opening(), "rulesOptions": {"swapRuleEnabled": True}})

    def offers_swap(position: GameState) -> bool:
        return any(move.type == MoveType.SWAP_SIDES for move in GameEngine.get_valid_moves(position, 2))

    assert offers_swap(state)
    first = serialize_game_state(state)
    second = serialize_game_state(state)
    options = first["rulesOptions"]
    assert isinstance(options, dict)
    options["swapRuleEnabled"] = False
    assert not offers_swap(deserialize_game_state(first))
    assert offers_swap(state)
    assert offers_swap(deserialize_game_state(second))


def test_saved_rules_are_independent_of_later_changes_to_the_game():
    state = deserialize_game_state({
        "board": {"type": "square8"},
        "rulesOptions": {"leaveRing": "either", "scoring": "multiplier", "pointsTarget": 72},
    })
    saved = serialize_game_state(state)
    assert state.rules_options is not None
    state.rules_options.pop("leaveRing")
    assert saved["rulesOptions"] == {"leaveRing": "either", "scoring": "multiplier", "pointsTarget": 72}


def test_nested_options_survive_without_sharing_mutable_values():
    # Preserve unknown JSON fields in older or extended records.
    labels = ["original"]
    state = deserialize_game_state({"rulesOptions": {"extension": {"labels": labels}}})
    saved = serialize_game_state(state)
    labels.append("source")
    assert state.rules_options == {"extension": {"labels": ["original"]}}
    assert state.rules_options is not None
    extension = state.rules_options["extension"]
    assert isinstance(extension, dict)
    extension["labels"].append("game")
    assert saved["rulesOptions"] == {"extension": {"labels": ["original"]}}


def test_deserialize_game_state_rejects_damaged_fields_and_avoids_aliasing():
    """Valid optional nulls work & mutable fields are copied; damaged fields must raise ValueError."""
    rules_opts = {"swapRuleEnabled": True}
    payload = {
        "board": {"type": "square8"},
        "moveHistory": [],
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

    # Damaged moveHistory, rulesOptions, turnEvidence, null board/phase/status, and "false" bool MUST raise
    for bad_payload in (
        {"board": {"type": "square8"}, "moveHistory": [{}]},
        {"board": {"type": "square8"}, "moveHistory": [{"type": None}]},
        {"board": {"type": "square8"}, "moveHistory": [{"to": {"x": 0, "y": 0}}]},
        {"board": {"type": "square8"}, "moveHistory": [{"type": "", "to": {"x": 0, "y": 0}}]},
        {"board": {"type": "square8"}, "moveHistory": ["corrupt"]},
        {"board": {"type": "square8"}, "rulesOptions": "corrupt"},
        {"board": {"type": "square8"}, "rulesOptions": {"swapRuleEnabled": "false"}},
        {"board": {"type": "square8"}, "rulesOptions": {"swapRuleEnabled": "true"}},
        {"board": {"type": "square8"}, "rulesOptions": {"swapRuleEnabled": 0}},
        {"board": {"type": "square8"}, "rulesOptions": {"swapRuleEnabled": None}},
        {"board": {"type": "square8"}, "turnEvidence": "corrupt"},
        {"board": {"type": "square8"}, "turnEvidence": ["not-a-row"]},
        {"board": None},
        {"board": {"type": "square8"}, "currentPhase": None},
        {"board": {"type": "square8"}, "gameStatus": None},
        {"board": {"type": "square8"}, "pendingLineRewardElimination": "false"},
    ):
        with pytest.raises(ValueError):
            deserialize_game_state(bad_payload)


def test_deserialize_game_state_swap_rule_and_move_history_behavioral_controls():
    """Saved-state load enforces boolean swapRuleEnabled and moveHistory type while keeping legacy vectors."""
    base = _second_player_opening()

    # Positive controls: valid boolean True/False and absent swapRuleEnabled behave accurately in GameEngine
    s_true = deserialize_game_state({**base, "rulesOptions": {"swapRuleEnabled": True}})
    s_false = deserialize_game_state({**base, "rulesOptions": {"swapRuleEnabled": False}})
    s_absent = deserialize_game_state({**base, "rulesOptions": {}})
    s_none_opts = deserialize_game_state(base)
    assert GameEngine._should_offer_swap_sides(s_true) is True
    assert GameEngine._should_offer_swap_sides(s_false) is False
    assert GameEngine._should_offer_swap_sides(s_absent) is False
    assert GameEngine._should_offer_swap_sides(s_none_opts) is False

    # Refusal controls: string "false" swapRuleEnabled and missing-type moveHistory entry MUST raise ValueError
    with pytest.raises(ValueError, match="swapRuleEnabled"):
        deserialize_game_state({**base, "rulesOptions": {"swapRuleEnabled": "false"}})
    with pytest.raises(ValueError, match="move type"):
        deserialize_game_state(
            {**base, "rulesOptions": {"swapRuleEnabled": True}, "moveHistory": [{"to": {"x": 0, "y": 0}}]}
        )

    # Standalone legacy vector compatibility: deserialize_move still accepts standalone legacy payloads
    legacy_move = deserialize_move({"to": {"x": 0, "y": 0}})
    assert legacy_move is not None
    assert legacy_move.type == MoveType.PLACE_RING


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


def test_deserialize_move_preserves_snake_case_fields_and_rejects_null_type():
    """deserialize_move should preserve snake_case move fields and raise ValueError on explicit type=None."""
    with pytest.raises(ValueError, match="Move type cannot be null"):
        deserialize_move({"type": None, "to": {"x": 0, "y": 0}})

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
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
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
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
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
