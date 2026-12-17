"""Descent (difficulty 6) must play its searched move when timestamps differ.

The root's stored best move was checked with ``best_move in valid_moves``,
which compares timestamps too, so a stored move from an earlier search
(made at another time) failed and a random legal move was played.
"""
from datetime import timedelta

import pytest

from app.ai.descent_ai import DescentAI, NodeStatus
from app.ai.tt_key import tt_key
from app.models import AIConfig, BoardType
from app.rules.mutable_state import MutableGameState
from app.training.env import RingRiftEnv


def _ai_and_state():
    env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2, default_seed=5)
    state = env.reset(seed=5)
    ai = DescentAI(
        state.current_player,
        AIConfig(difficulty=6, think_time=5, randomness=0.0, rngSeed=1, use_neural_net=False),
    )
    return ai, state


def _later(move):
    return move.model_copy(update={"timestamp": move.timestamp + timedelta(seconds=7)})


@pytest.mark.parametrize("incremental", [False, True])
def test_stored_best_move_with_other_timestamp_is_played(monkeypatch, incremental):
    ai, state = _ai_and_state()
    valid = ai.rules_engine.get_valid_moves(state, state.current_player)
    assert len(valid) > 2
    best = valid[-1]
    stored = _later(best)
    assert stored != best  # pydantic equality includes the timestamp

    if incremental:
        mutable = MutableGameState.from_immutable(state)
        key = tt_key(mutable, mutable.zobrist_hash)
    else:
        key = ai._get_state_key(state)
    children = {
        str(valid[0]): (_later(valid[0]), 0.1, 0.5, 3),
        str(best): (stored, 0.9, 0.5, 3),
    }

    def fake_iteration(*args, **kwargs):
        ai.transposition_table.put(key, (0.9, children, NodeStatus.HEURISTIC, [], 6))
        return 0.9

    monkeypatch.setattr(ai, "_descent_iteration", fake_iteration)
    monkeypatch.setattr(ai, "_descent_iteration_mutable", fake_iteration)
    monkeypatch.setattr(ai, "get_random_element", lambda seq: seq[0])

    if incremental:
        chosen = ai._select_move_incremental(state, valid)
    else:
        chosen = ai._select_move_legacy(state, valid)

    assert chosen is best  # the legal move object, not the stored copy


def test_stored_move_that_is_not_legal_still_falls_back(monkeypatch):
    ai, state = _ai_and_state()
    valid = ai.rules_engine.get_valid_moves(state, state.current_player)
    illegal = valid[-1]
    legal = valid[:-1]
    key = ai._get_state_key(state)
    children = {str(illegal): (illegal, 0.9, 0.5, 3)}

    def fake_iteration(*args, **kwargs):
        ai.transposition_table.put(key, (0.9, children, NodeStatus.HEURISTIC, [], 3))
        return 0.9

    monkeypatch.setattr(ai, "_descent_iteration", fake_iteration)
    monkeypatch.setattr(ai, "get_random_element", lambda seq: seq[0])

    assert ai._select_move_legacy(state, legal) is legal[0]
