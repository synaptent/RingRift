"""Verify all states of the old TS sandbox recording, including its unrelated marker label."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pytest

from app import board_manager
from app.game_engine import GameEngine
from app.models import Move, MoveType, Position
from app.rules.core import legacy_game_fingerprint as hash_game_state
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state


@pytest.mark.parametrize("fast",[False,True])
def test_old_ts_label_preserves_full_trajectory(monkeypatch,fast):
    monkeypatch.setattr(board_manager, "USE_FAST_TERRITORY", fast)
    GameEngine.clear_cache()
    filename = Path(__file__).resolve().parents[3] / "tests/fixtures/territory-label-148.json"
    archived = json.loads(filename.read_text())
    state = create_initial_state()
    digest = hashlib.sha256()
    validate = DefaultRulesEngine().validate_move
    for entry in archived["history"]:
        move = Move.model_validate(dict(entry,id=str(entry["moveNumber"]),
                                        timestamp=datetime(2026,12,16),thinkTime=0))
        if move.move_number == 148:
            choices = GameEngine.get_valid_moves(state,2)
            (option,) = [m for m in choices if m.type==move.type]
            assert option.disconnected_regions[0].controlling_player == 2
            (region,) = move.disconnected_regions
            assert region.controlling_player == 1
            newer = state.model_copy(update={"rules_options":{"turnProtocol":"explicit-v2"}})
            assert not validate(newer,move)
            no_remote = state.model_copy(deep=True)
            no_remote.board.markers = {k:v for k,v in state.board.markers.items() if v.player!=1}
            assert not validate(no_remote,move)
            inside = state.model_copy(deep=True)
            inside.board.markers["7,2"].player = 1
            assert not validate(inside,move)
            for change in ({"controlling_player":3}, {"spaces":[*region.spaces,Position(x=7,y=1)]}):
                altered = move.model_copy(update={"disconnected_regions":(region.model_copy(update=change),)})
                assert not validate(state,altered)
            assert validate(state,move)
        state = GameEngine.apply_move(state,move,trace_mode=True)
        if move.move_number == 148:
            assert state.board.collapsed_spaces["7,2"] == 2
            assert [m.type for m in GameEngine.get_valid_moves(state,2)] == [MoveType.ELIMINATE_RINGS_FROM_STACK]*2
        digest.update((hash_game_state(state)+"\n").encode())
    assert state.winner==1
    assert digest.hexdigest()==archived["trajectory"]
