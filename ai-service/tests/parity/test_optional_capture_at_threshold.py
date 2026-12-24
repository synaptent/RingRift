"""RR-CANON-R170: reaching the ring threshold mid-turn does not end the game.

Python half of tests/unit/turnOrchestrator.optionalCaptureAtThreshold.test.ts.
Move 123 takes player 1 to the threshold with an optional capture still open;
the win is declared at move 126, after the line and territory steps.
"""

import json
from pathlib import Path

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, Move
from app.training.initial_state import create_initial_state

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests/fixtures/py-differential/square8-2p-108053472-r170.json"
)


@pytest.mark.parametrize("trace_mode", [False, True])
def test_threshold_waits_for_end_of_turn(trace_mode: bool) -> None:
    [game] = json.loads(FIXTURE.read_text())
    state = create_initial_state(
        board_type=BoardType(game["board"]), num_players=game["players"]
    )
    for index, (row, expected) in enumerate(zip(game["moves"], game["states"], strict=True), 1):
        move = Move.model_validate(
            {**row, "id": str(index), "timestamp": "2026-01-01T00:00:00Z", "thinkTime": 0}
        )
        state = GameEngine.apply_move(state, move, trace_mode=trace_mode)
        assert [
            state.current_player,
            state.current_phase.value,
            state.game_status.value,
            state.winner,
        ] == expected[:4], index
        if index == 123:
            assert state.players[0].eliminated_rings == state.victory_threshold
            assert state.current_phase.value == "capture"
