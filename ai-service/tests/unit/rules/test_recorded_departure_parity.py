"""Regression tests for Python recorded_departure TS-parity (RR-CANON-R185)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.models import (
    BoardType,
    GamePhase,
    GameStatus,
    LineInfo,
    Move,
    MoveType,
    Position,
    RingStack,
    Territory,
)
from app.rules.recorded_departure import apply_recorded_departure
from app.training.initial_state import create_initial_state


def _departure_move(player: int, move_number: int = 1, kind: MoveType = MoveType.RESIGN) -> Move:
    return Move(
        id=f"dep-{move_number}",
        type=kind,
        player=player,
        to=Position(x=0, y=0),
        timestamp=datetime(2026, 12, 24, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=move_number,
    )


@pytest.mark.parametrize(
    ("rules_options", "phase"),
    [
        ({"departureProtocol": "play-on-v1"}, GamePhase.LINE_PROCESSING),
        ({"departureProtocol": "play-on-v1"}, GamePhase.TERRITORY_PROCESSING),
        ({"departureProtocol": "r185-v1", "turnProtocol": "explicit-v2"}, GamePhase.LINE_PROCESSING),
    ],
)
def test_mid_turn_3p_departure_clears_formed_lines_and_territories(rules_options, phase):
    """TS recordedDeparture.ts:78-83 resets formedLines=[] and territories={} on 3P/4P departure."""
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=3)
    state.rules_options = dict(rules_options)
    state.current_player = 1
    state.current_phase = phase
    state.board.formed_lines = [
        LineInfo(
            positions=[Position(x=0, y=0), Position(x=1, y=0), Position(x=2, y=0)],
            player=1,
            length=3,
            direction=Position(x=1, y=0),
        )
    ]
    state.board.territories = {
        "region-1": Territory(
            spaces=[Position(x=0, y=1), Position(x=1, y=1)],
            controllingPlayer=1,
            isDisconnected=True,
        )
    }

    updated = apply_recorded_departure(state, _departure_move(player=1, move_number=1))

    assert updated.game_status == GameStatus.ACTIVE
    assert updated.current_player == 2
    assert updated.current_phase == GamePhase.RING_PLACEMENT
    assert updated.board.formed_lines == []
    assert updated.board.territories == {}


def test_play_on_departure_stalemate_preserves_terminal_lps_fields():
    """When removing the leaver's rings triggers bare-board stalemate, terminal LPS state is not wiped."""
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=3)
    state.rules_options = {"departureProtocol": "play-on-v1"}
    state.current_player = 1
    state.current_phase = GamePhase.RING_PLACEMENT
    # Only seat 1 has a ring left; seats 2 and 3 have 0 rings and seat 2 leads on territory.
    for player in state.players:
        player.rings_in_hand = 0
    state.board.stacks = {
        "0,0": RingStack(
            position=Position(x=0, y=0),
            rings=[1],
            stackHeight=1,
            capHeight=1,
            controllingPlayer=1,
        )
    }
    state.board.collapsed_spaces = {"1,0": 2, "2,0": 2, "3,0": 3}
    state.lps_round_index = 4
    state.lps_consecutive_exclusive_rounds = 2
    state.lps_consecutive_exclusive_player = 1

    updated = apply_recorded_departure(state, _departure_move(player=1, move_number=1))

    assert updated.game_status == GameStatus.COMPLETED
    assert updated.current_phase == GamePhase.GAME_OVER
    assert updated.winner == 2
    assert updated.lps_round_index == 4
    assert updated.lps_consecutive_exclusive_rounds == 2
    assert updated.lps_consecutive_exclusive_player == 1


def test_play_on_active_departure_still_restarts_lps_rounds():
    """When play continues after a 3P departure, LPS round tracking still restarts cleanly."""
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=3)
    state.rules_options = {"departureProtocol": "play-on-v1"}
    state.current_player = 1
    state.current_phase = GamePhase.RING_PLACEMENT
    state.lps_round_index = 4
    state.lps_consecutive_exclusive_rounds = 2
    state.lps_consecutive_exclusive_player = 2

    updated = apply_recorded_departure(state, _departure_move(player=1, move_number=1))

    assert updated.game_status == GameStatus.ACTIVE
    assert updated.current_player == 2
    assert updated.lps_consecutive_exclusive_rounds == 0
    assert updated.lps_consecutive_exclusive_player is None
