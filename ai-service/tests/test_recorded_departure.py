"""Private R185 input, occupancy, structural eligibility and snapshot tests."""
import json
from datetime import datetime

import pytest

from app.game_engine import GameEngine
from app.models import GamePhase, GameStatus, Move, MoveType, Position
from app.rules.default_engine import DefaultRulesEngine
from app.rules.serialization import serialize_game_state, deserialize_game_state
from app.training.initial_state import create_initial_state


def fresh():
    s = create_initial_state(num_players=3)
    s.rules_options = dict(turnProtocol="explicit-v2", departureProtocol="r185-v1")
    return s


def leave(seat, index=1, kind=MoveType.RESIGN):
    return Move(id=str(index), player=seat, type=kind, moveNumber=index, timestamp=datetime(2026,12,16),
                to=Position(x=0,y=0), thinkTime=0)


def test_rejection_and_recording():
    original = fresh()
    state = GameEngine.apply_move(original,leave(2))
    assert original.players[1].rings_in_hand == 18
    assert state.players[1].rings_in_hand == 0 and state.current_player == 1
    assert state.victory_threshold == 24
    restored = deserialize_game_state(json.loads(json.dumps(serialize_game_state(state))))
    assert restored.players == state.players and len(restored.move_history) == 1
    for move in (leave(2,2),leave(4,2),leave(1,4)):
        assert not DefaultRulesEngine().validate_move(restored,move)
        with pytest.raises(ValueError,match="departure"):
            GameEngine.apply_move(restored,move)
    last = GameEngine.apply_move(restored,leave(1,2,MoveType.TIMEOUT))
    assert last.current_phase == GamePhase.GAME_OVER and last.current_player == last.winner == 3
    assert last.game_status == GameStatus.COMPLETED
    with pytest.raises(ValueError,match="departure"):
        GameEngine.apply_move(last,leave(3,3))


def test_turn_boundary_and_subsequent_victory():
    s = fresh()
    step = GameEngine.get_valid_moves(s,1)[0]
    pending = GameEngine.apply_move(s,step)
    assert not DefaultRulesEngine().validate_move(pending,leave(2,2))
    with pytest.raises(ValueError,match="premature"):
        GameEngine.apply_move(pending,leave(2,2))
    after = GameEngine.apply_move(pending,leave(1,2))
    assert after.current_player == 2 and after.current_phase == GamePhase.RING_PLACEMENT
    assert after.must_move_from_stack_key is None and not after.pending_line_reward_elimination
    after.players[0].eliminated_rings = 24
    after.board.collapsed_spaces = {f"{i%8},{i//8}": (1 if i<22 else 3) for i in range(44)}
    GameEngine._check_victory(after)
    assert after.game_status == GameStatus.ACTIVE
    after.board.collapsed_spaces["4,5"] = 3
    GameEngine._check_victory(after)
    assert after.winner == 3
