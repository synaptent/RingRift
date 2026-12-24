"""Check replay of a synthetic hosted game, with no injected final result."""
import json
from pathlib import Path

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, Move
from app.training.initial_state import create_initial_state
from scripts.generate_py_differential_fixture import digest


def test_hosted_square8_lps_replay() -> None:
    source = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "hosted-recovery-712.json"
    record = json.loads(source.read_text())
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    state = state.model_copy(update={"rules_options": record["rulesOptions"]})
    # Recorded when rounds were counted from one seat only. R172 lets them start
    # at any seat, so the three rounds are now complete at action 147.
    for i, action in enumerate(record["moves"][:147], 1):
        assert state.game_status == GameStatus.ACTIVE, i
        assert state.current_player == action["player"], i
        assert i == action["moveNumber"]
        move = Move.model_validate({
            **action, "id": str(i), "timestamp": record["startedAt"], "thinkTime": 0,
        })
        if i in (139, 147):
            assert action["type"] == "skip_territory_processing"
            assert any(m.disconnected_regions for m in GameEngine.get_valid_moves(state, 2))
            archived = json.loads(source.with_name("hosted-lps-712.json").read_text())
            old = Move.model_validate({
                **archived["moves"][i - 1], "id": str(i), "timestamp": record["startedAt"], "thinkTime": 0,
            })
            with pytest.raises(ValueError, match="territory"):
                GameEngine.apply_move(state, old, trace_mode=True)
        state = GameEngine.apply_move(state, move, trace_mode=True)

    assert len(record["moves"]) == 164
    assert state.game_status == GameStatus.COMPLETED
    assert state.winner == record["winner"] == 1
    with pytest.raises(ValueError, match="after the game ended"):
        GameEngine.apply_move(state, Move.model_validate({
            **record["moves"][147], "id": "148", "timestamp": record["startedAt"], "thinkTime": 0,
        }), trace_mode=True)

    # Readers of older recordings go on to the recorded ending.
    for i, action in enumerate(record["moves"][147:], 148):
        move = Move.model_validate({**action, "id": str(i), "timestamp": record["startedAt"], "thinkTime": 0})
        state = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
    assert (state.game_status, state.winner) == (GameStatus.COMPLETED, 1)
    assert digest(state) == "7c26c9c2e24528a6"


def test_other_endings_stay_final_for_readers() -> None:
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2).model_copy(update={
        "game_status": GameStatus.COMPLETED, "winner": 1,
        "lps_consecutive_exclusive_player": 1, "lps_consecutive_exclusive_rounds": 3,
    })
    over = state.model_copy(deep=True)
    over.players[0].eliminated_rings = over.victory_threshold
    assert GameEngine.before_last_player_win(over) is over
    assert GameEngine.before_last_player_win(state.model_copy(update={"winner": 2})).winner == 2
    assert GameEngine.before_last_player_win(state).winner is None
