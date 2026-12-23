"""RED->GREEN parity & replay integrity tests for Wave 22 Python rules/legacy modules.

Covers:
- app.rules.completed_turns
- app.rules.history_validation
- app.rules.move_validation
- app.rules.legacy.replay_phase_injection
- app.rules.legacy.state_normalization
- app.rules.legacy.phase_auto_advance
"""

from __future__ import annotations

import warnings
from datetime import datetime, timezone
from unittest.mock import MagicMock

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
from app.rules.completed_turns import completed_round_winner, record_explicit_action
from app.rules.history_validation import (
    validate_canonical_config_for_game,
    validate_canonical_history_for_game,
)
from app.rules.legacy.phase_auto_advance import auto_advance_phase
from app.rules.legacy.replay_phase_injection import auto_inject_before_move
from app.rules.legacy.state_normalization import (
    infer_phase_from_moves,
    normalize_legacy_state,
    normalize_legacy_status,
)
from app.rules.move_validation import validate_move_json, validate_move_positions


def _make_state(
    *,
    phase: GamePhase = GamePhase.LINE_PROCESSING,
    pending_line_elim: bool = False,
) -> GameState:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    board = BoardState(
        type=BoardType.SQUARE8,
        size=8,
        stacks={
            "0,0": RingStack(
                position=Position(x=0, y=0),
                rings=[1, 1],
                stackHeight=2,
                capHeight=2,
                controllingPlayer=1,
            ),
            "7,7": RingStack(
                position=Position(x=7, y=7),
                rings=[2],
                stackHeight=1,
                capHeight=1,
                controllingPlayer=2,
            ),
        },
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
            ringsInHand=5,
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
        id="test-w22",
        boardType=BoardType.SQUARE8,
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
        totalRingsInPlay=13,
        totalRingsEliminated=0,
        victoryThreshold=18,
        territoryVictoryThreshold=33,
        chainCaptureState=None,
        mustMoveFromStackKey=None,
        pendingLineRewardElimination=pending_line_elim,
        zobristHash=None,
    )


def test_phase_auto_advance_handles_pending_line_reward_elimination_without_stalling():
    """auto_advance_phase must execute pending line ELIMINATE_RINGS_FROM_STACK instead of NO_LINE_ACTION."""
    state = _make_state(phase=GamePhase.LINE_PROCESSING, pending_line_elim=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        advanced = auto_advance_phase(state, max_iterations=10)

    # Must have executed the line elimination and advanced to a playable phase
    assert advanced.pending_line_reward_elimination is False
    assert advanced.total_rings_eliminated == 1
    assert advanced.current_phase in (
        GamePhase.RING_PLACEMENT,
        GamePhase.MOVEMENT,
        GamePhase.CAPTURE,
        GamePhase.CHAIN_CAPTURE,
    )


def test_replay_phase_injection_preserves_line_processing_for_line_elimination_and_no_input_mutation():
    """auto_inject_before_move must NOT coerce line_processing->territory_processing on line elimination."""
    state = _make_state(phase=GamePhase.LINE_PROCESSING, pending_line_elim=True)
    line_elim = Move(
        id="elim-line-1",
        type=MoveType.ELIMINATE_RINGS_FROM_STACK,
        player=1,
        to=Position(x=0, y=0),
        eliminationContext="line",
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=1,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        out = auto_inject_before_move(state, line_elim)

    assert out.current_phase == GamePhase.LINE_PROCESSING
    assert out.pending_line_reward_elimination is True

    # skip_recovery is NOT a bookkeeping move: a recovery-eligible player (0 rings in hand)
    # in RING_PLACEMENT must get NO_PLACEMENT_ACTION injected to advance to MOVEMENT
    rp_state = _make_state(phase=GamePhase.RING_PLACEMENT)
    rp_state.players[0].rings_in_hand = 0
    skip_rec = Move(
        id="sr-1",
        type=MoveType.SKIP_RECOVERY,
        player=1,
        to=Position(x=0, y=0),
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        after_sr = auto_inject_before_move(rp_state, skip_rec)
    assert after_sr.current_phase == GamePhase.MOVEMENT

    # Also verify forced_elimination coercion does NOT mutate caller's input state in place
    mv_state = _make_state(phase=GamePhase.MOVEMENT)
    fe_move = Move(
        id="fe-1",
        type=MoveType.FORCED_ELIMINATION,
        player=1,
        to=Position(x=0, y=0),
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=2,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        coerced = auto_inject_before_move(mv_state, fe_move)
    assert coerced.current_phase == GamePhase.FORCED_ELIMINATION
    assert mv_state.current_phase == GamePhase.MOVEMENT


def test_move_validation_requires_recovery_slide_positions_and_accepts_snake_case_json():
    """RECOVERY_SLIDE requires from_pos/to; validate_move_json supports snake_case position keys."""
    bad_recovery = Move(
        id="rec-1",
        type=MoveType.RECOVERY_SLIDE,
        player=1,
        to=None,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=1,
    )
    ok, err = validate_move_positions(bad_recovery)
    assert ok is False
    assert err is not None

    ok_json, err_json = validate_move_json("recovery_slide", {"to": {"x": 1, "y": 0}})
    assert ok_json is False
    assert err_json is not None

    # Snake-case JSON keys for overtaking_capture must be accepted
    ok_snake, err_snake = validate_move_json(
        "overtaking_capture",
        {
            "from_pos": {"x": 0, "y": 0},
            "capture_target": {"x": 1, "y": 0},
            "to": {"x": 2, "y": 0},
        },
    )
    assert ok_snake is True
    assert err_snake is None


def test_state_normalization_strips_status_handles_camel_move_history_and_none_values():
    """normalize_legacy_status strips whitespace; normalize_legacy_state preserves None and handles moveHistory."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert normalize_legacy_status(" finished ") == "completed"

        d = {
            "game_status": None,
            "current_phase": "LINE_FORMATION",
            "moveHistory": [{"moveType": "move_ring"}],
        }
        out = normalize_legacy_state(d)
        assert out["game_status"] is None
        assert out["current_phase"] == "line_processing"
        assert out["moveHistory"][0]["moveType"] == "move_stack"


def test_infer_phase_from_moves_handles_camel_move_type_and_bookkeeping_moves():
    """infer_phase_from_moves should read camelCase moveType and infer placement/movement bookkeeping."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert infer_phase_from_moves([{"moveType": "place_ring"}]) == "ring_placement"
        assert infer_phase_from_moves([{"type": "skip_placement"}]) == "ring_placement"
        assert infer_phase_from_moves([{"type": "no_placement_action"}]) == "ring_placement"
        assert infer_phase_from_moves([{"type": "no_movement_action"}]) == "movement"


def test_history_validation_supports_snake_case_move_records():
    """validate_canonical_history_for_game should accept snake_case move_type/move_number records."""
    mock_db = MagicMock()
    mock_db.get_move_records.return_value = [
        {"move_number": 1, "phase": "ring_placement", "move_type": "place_ring"},
        {"move_number": 2, "phase": "movement", "move_type": "move_stack"},
    ]
    report = validate_canonical_history_for_game(mock_db, "g-snake")
    assert report.is_canonical is True
    assert report.issues == []

    # Unknown board_type in initial state returns a structured issue instead of KeyError
    bad_state = MagicMock()
    bad_state.board_type = "unknown_board"
    bad_state.players = []
    mock_db.get_initial_state.return_value = bad_state
    cfg_report = validate_canonical_config_for_game(mock_db, "g-bad-board")
    assert cfg_report.is_canonical is False
    assert len(cfg_report.issues) == 1
    assert cfg_report.issues[0].reason == "unknown_board_type"


def test_completed_turns_handles_invalid_actor_seat_and_none_lps_rounds_required():
    """completed_round_winner must not crash with negative shift on actor<=0; record_explicit_action defaults None rounds."""
    # Actor 0 is malformed and must return None rather than raising ValueError: negative shift count
    assert completed_round_winner([(0, 3, 1, 1, 3, 1)], 1) is None

    # record_explicit_action with lps_rounds_required=None falls back cleanly to rules_options or 3
    before = _make_state(phase=GamePhase.RING_PLACEMENT)
    before.rules_options = {"turnProtocol": "explicit-v2"}
    before.lps_rounds_required = None  # type: ignore[assignment]
    after = before.model_copy(deep=True)
    after.current_phase = GamePhase.MOVEMENT
    move = Move(
        id="p1",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=3, y=3),
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=1,
    )
    record_explicit_action(before, move, after)
    assert after.turn_evidence is not None
    assert len(after.turn_evidence) == 1
