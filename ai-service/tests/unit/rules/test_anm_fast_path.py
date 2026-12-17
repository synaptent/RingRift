"""Speed fixes in the rules hot path (search calls these per node).

- ``is_anm_state`` built the full legal-actions summary (three checks,
  incl. full move generation) even when the cheap placement check already
  showed an action. It now stops at the first action; results are unchanged.
- ``_debug(f"...")`` calls in the legacy engine formatted their messages
  eagerly even with engine debugging off.
"""
import random

import pytest

import app._game_engine_legacy as legacy
from app.models import BoardType, GameStatus
from app.rules import global_actions as ga
from app.rules.factory import get_rules_engine
from app.training.initial_state import create_initial_state


def _reference_anm(state) -> bool:
    """The previous definition: no action in the full summary."""
    if state.game_status != GameStatus.ACTIVE:
        return False
    player = state.current_player
    if not ga.has_turn_material(state, player):
        return False
    summary = ga.global_legal_actions_summary(state, player)
    return (
        not summary.has_global_placement_action
        and not summary.has_phase_local_interactive_move
        and not summary.has_forced_elimination_action
    )


def _random_states(board_type, seed, plies=300):
    engine = get_rules_engine()
    rng = random.Random(seed)
    state = create_initial_state(board_type, 2)
    for _ in range(plies):
        if state.game_status != "active":
            return
        yield state
        moves = engine.get_valid_moves(state, state.current_player)
        if not moves:
            return
        state = engine.apply_move(state, rng.choice(moves))


@pytest.mark.parametrize("board_type,seed", [(BoardType.SQUARE8, 1), (BoardType.HEX8, 2)])
def test_is_anm_state_matches_the_full_summary(board_type, seed):
    seen = anm = 0
    for state in _random_states(board_type, seed):
        assert ga.is_anm_state(state) == _reference_anm(state)
        seen += 1
        anm += _reference_anm(state)
    assert seen > 50
    assert anm > 0  # both outcomes are exercised


def test_is_anm_state_stops_at_a_placement_action(monkeypatch):
    state = create_initial_state(BoardType.SQUARE8, 2)
    assert ga.has_global_placement_action(state, state.current_player)

    def not_needed(*_args, **_kwargs):
        raise AssertionError("checked after a placement action was found")

    monkeypatch.setattr(ga, "has_phase_local_interactive_move", not_needed)
    monkeypatch.setattr(ga, "has_forced_elimination_action", not_needed)

    assert ga.is_anm_state(state) is False


def test_movement_generation_formats_no_debug_text_when_debug_is_off(monkeypatch):
    assert not legacy.DEBUG_ENGINE
    calls = []
    monkeypatch.setattr(legacy, "_debug", lambda msg: calls.append(msg))
    found = 0
    for state in _random_states(BoardType.SQUARE8, 3, plies=60):
        found += len(
            legacy.GameEngine._get_movement_moves(state, state.current_player)
        )
    assert found > 0
    assert calls == []
