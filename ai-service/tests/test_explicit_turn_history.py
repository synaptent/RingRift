"""Explicit turn protocol. Preserve the legacy result and verify new play separately."""
import json
from pathlib import Path

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameStatus, Move, MoveType
from app.training.initial_state import create_initial_state

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


def advance(state, move, i):
    raw = {**move, "moveNumber": i, "id": str(i), "timestamp": "2026-12-16T00:00:00Z", "thinkTime": 0}
    return GameEngine.apply_move(state, Move.model_validate(raw), trace_mode=True)


def initial(rule_options=None):
    return create_initial_state(BoardType.SQUARE8, 2).model_copy(
        update={"rules_options": {**(rule_options or {}), "turnProtocol": "explicit-v2"}}
    )


def test_r172_after_147():
    game = json.loads((FIXTURES / "hosted-recovery-712.json").read_text())
    state = initial(game["rulesOptions"])
    for i, move in enumerate(game["moves"][:147], 1):
        assert state.game_status == GameStatus.ACTIVE
        state = advance(state, move, i)
    assert state.game_status == GameStatus.COMPLETED and state.winner == 1
    assert state.current_phase == GamePhase.GAME_OVER


def test_r075_no_elimination_before_territory_record():
    games = json.loads((FIXTURES / "py-differential/games.json").read_text())
    game = next(g for g in games if g["board"] == "square8" and g["seed"] == 2000)
    state = initial()
    for i, move in enumerate(game["moves"][:106], 1):
        state = advance(state, move, i)
    assert state.current_phase == GamePhase.TERRITORY_PROCESSING
    payment = game["moves"][106]
    assert payment["type"] == "forced_elimination"
    with pytest.raises(RuntimeError, match="cannot apply move type forced_elimination in phase territory_processing"):
        advance(state, payment, 107)
    requirement = GameEngine.get_phase_requirement(state, state.current_player)
    skip = GameEngine.synthesize_bookkeeping_move(requirement, state)
    assert skip.type == MoveType.NO_TERRITORY_ACTION and skip.move_number == 107
    pending = GameEngine.apply_move(state, skip, trace_mode=True)
    assert pending.current_phase == GamePhase.FORCED_ELIMINATION
    assert pending.board == state.board and pending.current_player == state.current_player
    assert pending.total_rings_eliminated == state.total_rings_eliminated
    after = advance(pending, payment, 108)
    assert after.total_rings_eliminated > pending.total_rings_eliminated


def test_save_and_continue_explicit_turn():
    from app.rules.core import hash_game_state
    from app.rules.serialization import deserialize_game_state, serialize_game_state

    game = json.loads((FIXTURES / "hosted-recovery-712.json").read_text())
    state = initial(game["rulesOptions"])
    for i, move in enumerate(game["moves"][:146], 1):
        state = advance(state, move, i)
    saved = serialize_game_state(state)
    restored = deserialize_game_state(json.loads(json.dumps(saved)))
    assert restored.turn_evidence == state.turn_evidence
    assert hash_game_state(restored) == hash_game_state(state)
    assert advance(restored, game["moves"][146], 147).winner == 1


def test_bad_evidence_and_unsupported_incremental_search_are_rejected():
    from app.rules.mutable_state import MutableGameState
    from app.rules.serialization import deserialize_game_state, serialize_game_state

    state = initial()
    state = GameEngine.apply_move(state, GameEngine.get_valid_moves(state, 1)[0])
    saved = serialize_game_state(state)
    for fields in (
        {"turnEvidence": []},
        {"turnEvidence": [[1, 3, 7, 1, -1, -1]]},
        {"turnEvidence": [[3, 3, 3, 1, -1, -1]]},
        {"turnEvidence": [[1, 3, 3, 2, -1, -1]]},
        {"turnEvidence": [[1, 3, 3, 1, -1, 0]]},
        {"turnEvidence": [[1, 3, 3, 1, -1, -1]] * 8},
        {"turnEvidence": [[1, 3, 3, 1, -1, -1]], "rulesOptions": {}},
        {"lpsRoundsRequired": 0},
    ):
        with pytest.raises(ValueError, match="turn evidence|LPS round"):
            deserialize_game_state({**saved, **fields})
    with pytest.raises(ValueError, match="explicit-v2"):
        MutableGameState.from_immutable(state)
