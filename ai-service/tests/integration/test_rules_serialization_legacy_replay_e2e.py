"""End-to-end integration test for Python rules serialization, replay DB validation & legacy replay.

Consolidates end-to-end verification of Capability 10 (`#212` + `#214`):
1. Real multi-ply Hex8 (2p, 4p) and Square8 (2p) games played via canonical `GameEngine`.
2. Full JSON wire round-trip via `serialize_game_state` / `deserialize_game_state` and
   `serialize_move` / `deserialize_move` (including hex 2D/3D coordinate normalization,
   `eliminatedRings` string keys, and zero mutable aliasing).
3. Real SQLite `GameReplayDB` persistence & reload verified with
   `validate_canonical_history_for_game`, `validate_move_json`, and `history_contract`.
4. Live `global_actions`, `placement` (2D/3D hex key parity), `completed_turns`, and
   legacy replay helpers (`auto_advance_phase`, `auto_inject_before_move`,
   `normalize_legacy_state`) exercised end-to-end without `ImportError` or caller mutation.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameState, Move, MoveType, Position
from app.rules.completed_turns import record_explicit_action
from app.rules.global_actions import has_phase_local_interactive_move
from app.rules.history_contract import phase_move_contract
from app.rules.history_validation import validate_canonical_history_for_game
from app.rules.legacy.phase_auto_advance import auto_advance_phase
from app.rules.legacy.replay_compatibility import replay_with_legacy_fallback
from app.rules.legacy.replay_phase_injection import auto_inject_before_move
from app.rules.legacy.state_normalization import normalize_legacy_state
from app.rules.move_validation import validate_move_json
from app.rules.placement import PlacementContextPy, validate_placement_on_board_py
from app.rules.serialization import (
    deserialize_game_state,
    deserialize_move,
    serialize_game_state,
    serialize_move,
)
from app.training.initial_state import create_initial_state


def _play_canonical_game(
    board_type: BoardType, num_players: int, max_plies: int
) -> tuple[GameState, list[Move], list[GameState]]:
    initial = create_initial_state(board_type=board_type, num_players=num_players)
    states: list[GameState] = [initial]
    moves: list[Move] = []
    current = initial

    for ply in range(max_plies):
        if current.game_status != "active":
            break
        legal = GameEngine.get_valid_moves(current, current.current_player)
        if legal:
            chosen = legal[(ply * 7 + 3) % len(legal)]
        else:
            bookkeeping = GameEngine.get_phase_requirement(current, current.current_player)
            if bookkeeping is None:
                break
            chosen = GameEngine.synthesize_bookkeeping_move(bookkeeping, current)
        next_state = GameEngine.apply_move(current, chosen)
        moves.append(chosen)
        states.append(next_state)
        current = next_state

    return initial, moves, states


@pytest.mark.parametrize(
    ("board_type", "num_players", "max_plies"),
    [
        (BoardType.HEX8, 2, 16),
        (BoardType.HEX8, 4, 16),
        (BoardType.SQUARE8, 2, 14),
    ],
)
def test_canonical_game_serialization_sqlite_replay_and_validation_e2e(
    tmp_path: Path,
    board_type: BoardType,
    num_players: int,
    max_plies: int,
) -> None:
    """Real GameEngine play -> JSON round-trip -> SQLite GameReplayDB reload -> history validation."""
    initial, moves, states = _play_canonical_game(board_type, num_players, max_plies)
    assert len(moves) >= 6

    # 1. JSON wire round-trip every state & move without corruption or mutable aliasing
    for idx, state in enumerate(states):
        wire = json.loads(json.dumps(serialize_game_state(state)))
        restored = deserialize_game_state(wire)
        assert restored.board_type == state.board_type
        assert restored.current_player == state.current_player
        assert restored.current_phase == state.current_phase
        assert restored.game_status == state.game_status
        assert len(restored.board.stacks) == len(state.board.stacks)
        assert len(restored.board.markers) == len(state.board.markers)
        assert len(restored.board.collapsed_spaces) == len(state.board.collapsed_spaces)
        # Mutating wire dict after deserialization must not mutate restored rules_options
        if isinstance(wire.get("rulesOptions"), dict):
            wire["rulesOptions"]["mutated_flag"] = True
            assert "mutated_flag" not in (restored.rules_options or {})

        if idx < len(moves):
            move_wire = json.loads(json.dumps(serialize_move(moves[idx])))
            restored_move = deserialize_move(move_wire)
            assert restored_move is not None
            assert restored_move.type == moves[idx].type
            assert restored_move.player == moves[idx].player
            ok_json, err_json = validate_move_json(str(moves[idx].type.value), move_wire)
            assert ok_json is True, f"Move {idx} ({moves[idx].type}) failed validate_move_json: {err_json}"

    # 2. Persist real played game to SQLite GameReplayDB, reopen, and validate canonical history
    db_path = tmp_path / f"e2e_{board_type.value}_{num_players}p.db"
    game_id = f"e2e-{board_type.value}-{num_players}p"
    db = GameReplayDB(str(db_path))
    try:
        db.store_game(
            game_id=game_id,
            initial_state=initial,
            final_state=states[-1],
            moves=moves,
            metadata={"source": "capability10_e2e"},
        )
    finally:
        db.close()

    reopened = GameReplayDB(str(db_path))
    try:
        report = validate_canonical_history_for_game(reopened, game_id)
        assert report.is_canonical, f"Expected canonical history, got issues: {report.issues}"
        assert report.game_id == game_id
        assert report.issues == []

        # The batch reader returns a moveType column and a nested move payload.
        # Losing those payloads used to report success with the starting board.
        rows = reopened.get_move_records(game_id)
        result = replay_with_legacy_fallback({"initial_state": initial, "moves": rows}, strict=True)
        assert not result.used_legacy
        assert result.warnings is None
        assert result.final_state is not None
        assert result.final_state.board == states[-1].board
        assert result.final_state.current_phase == states[-1].current_phase
        assert result.final_state.current_player == states[-1].current_player
        assert [m.move_number for m in result.final_state.move_history] == [m.move_number for m in moves]
    finally:
        reopened.close()

    # 3. Cached phase_move_contract returns fresh dict copies (mutation-safe)
    contract_a = phase_move_contract()
    contract_a["synthetic_key"] = ()
    contract_b = phase_move_contract()
    assert "synthetic_key" not in contract_b


def test_database_numbers_restart_even_when_the_opening_carries_history(tmp_path: Path) -> None:
    _, moves, states = _play_canonical_game(BoardType.SQUARE8, 2, 10)
    opening = states[1]
    assert len(opening.move_history) == 1
    actions = [move.model_copy(update={"move_number": i + 1}) for i, move in enumerate(moves[1:])]
    db = GameReplayDB(str(tmp_path / "fork.db"))
    try:
        db.store_game(game_id="fork", initial_state=opening, final_state=states[-1], moves=actions)
        expected = db.get_state_at_move("fork", len(actions) - 1)
        assert expected is not None
        rows = db.get_move_records("fork")
        record = {"initial_state": db.get_initial_state("fork"), "moves": rows}
        result = replay_with_legacy_fallback(record, strict=True)
        assert result.final_state == expected
        assert not result.used_legacy
        rows[-1]["move"]["moveNumber"] += 1
        assert not replay_with_legacy_fallback(record).success
    finally:
        db.close()


def test_hex_2d_3d_placement_global_actions_and_legacy_replay_e2e() -> None:
    """Verify hex 2D/3D placement/global_actions parity, completed_turns, and legacy helpers together."""
    state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
    assert has_phase_local_interactive_move(state, 1) is True

    # 2D-keyed collapsed space must block a 3D-keyed hex placement at the same cell
    state.board.collapsed_spaces["0,0"] = 1
    ctx = PlacementContextPy(
        board_type=BoardType.HEX8,
        player=1,
        rings_in_hand=state.players[0].rings_in_hand,
        rings_per_player_cap=18,
    )
    res = validate_placement_on_board_py(state.board, Position(x=0, y=0, z=0), 1, ctx)
    assert res.valid is False

    # Legacy auto_advance_phase must import GameEngine cleanly and preserve active state
    advanced = auto_advance_phase(state)
    assert advanced.board_type == BoardType.HEX8

    # auto_inject_before_move must not mutate caller state in place
    legal_moves = GameEngine.get_valid_moves(state, 1)
    assert legal_moves
    before_phase = state.current_phase
    injected = auto_inject_before_move(state, legal_moves[0])
    assert state.current_phase == before_phase
    assert injected.board_type == BoardType.HEX8

    # normalize_legacy_state handles None status/phase cleanly without stringifying to "none"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        norm = normalize_legacy_state({"gameStatus": None, "currentPhase": None, "moves": []})
    assert norm["gameStatus"] is None
    assert norm["currentPhase"] is None

    # completed_turns guards malformed actor < 1 cleanly without negative-shift ValueError
    after = GameEngine.apply_move(state, legal_moves[0])
    bad_move = Move(
        id="bad-actor",
        type=MoveType.PLACE_RING,
        player=0,
        to=Position(x=1, y=0, z=-1),
        move_number=1,
    )
    record_explicit_action(state, bad_move, after)
    assert after.current_phase in set(GamePhase)
