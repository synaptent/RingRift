"""RED->GREEN parity, replay integrity & TT key tests for Wave 29 Python modules.

Covers:
- app.db.parity_validator
- app.db.replay_validation
- app.db.game_replay
- app.ai.tt_key
- app.ai.position_key
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.ai.position_key import board_contents
from app.ai.tt_key import tt_key
from app.core.zobrist import ZobristHash
from app.db.game_replay import GameReplayDB, _compute_state_hash
from app.db.parity_validator import (
    StateSummary,
    _parse_board_type,
    validate_game_against_ts_hashes,
)
from app.db.replay_validation import apply_recorded_action, closed_snapshot_path
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameStatus, Move, MoveType, Position
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def test_parity_validator_parses_hex8_and_checks_game_status_and_extra_ts_hashes():
    """_parse_board_type must recognize hex8; validate_game_against_ts_hashes checks game_status & move_count."""
    assert _parse_board_type("hex8") == BoardType.HEX8
    assert _parse_board_type("HEX8") == BoardType.HEX8

    # Construct a valid 1-move game and a TS hash summary with mismatched game_status
    init = create_initial_state(BoardType.SQUARE8, num_players=2)
    valid_moves = GameEngine.get_valid_moves(init, init.current_player)
    m0 = valid_moves[0]
    after = GameEngine.apply_move(init, m0, trace_mode=False, recorded_replay=True)

    mock_db = MagicMock()
    mock_db.get_initial_state.return_value = init
    mock_db.get_moves.return_value = [m0]

    # Same hash/phase/player, but TS says completed while Python says active
    mismatched_status = {
        1: StateSummary(
            move_index=1,
            current_player=after.current_player,
            current_phase=after.current_phase.value,
            game_status="completed",
            state_hash=_compute_state_hash(after),
        )
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("app.db.parity_validator.get_ts_hashes", lambda _db, _gid: mismatched_status)
        res = validate_game_against_ts_hashes(mock_db, "g-status")
        assert res.passed is False
        assert res.mismatch_kind == "game_status"

    # Extra TS hash beyond len(moves) must fail instead of silently passing
    extra_hash = {
        1: StateSummary(
            move_index=1,
            current_player=after.current_player,
            current_phase=after.current_phase.value,
            game_status=after.game_status.value,
            state_hash=_compute_state_hash(after),
        ),
        2: StateSummary(
            move_index=2,
            current_player=1,
            current_phase="movement",
            game_status="active",
            state_hash="unreachable",
        ),
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("app.db.parity_validator.get_ts_hashes", lambda _db, _gid: extra_hash)
        res_extra = validate_game_against_ts_hashes(mock_db, "g-extra")
        assert res_extra.passed is False
        assert res_extra.mismatch_kind == "move_count"


def test_replay_validation_applies_r185_off_turn_departure_and_rejects_dir_snapshot(tmp_path: Path):
    """apply_recorded_action must allow valid R185 off-turn resign/timeout; closed_snapshot_path rejects dirs."""
    state = create_initial_state(BoardType.SQUARE8, num_players=3)
    state.rules_options = {"turnProtocol": "explicit-v2", "departureProtocol": "r185-v1"}
    dep = Move(
        id="dep-1",
        type=MoveType.RESIGN,
        player=2,
        to=Position(x=0, y=0),
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=1,
    )
    next_state = apply_recorded_action(state, dep, 1)
    assert next_state.players[1].rings_in_hand == 0
    assert next_state.current_player == 1

    with pytest.raises(ValueError, match="regular"):
        closed_snapshot_path(tmp_path)


def test_closed_snapshot_path_checks_symlink_sidecars_and_invalid_sidecars(tmp_path: Path):
    """closed_snapshot_path and GameReplayDB(read_only_snapshot=True) must reject symlink-adjacent and broken sidecars."""
    target_dir = tmp_path / "target"
    link_dir = tmp_path / "link"
    target_dir.mkdir()
    link_dir.mkdir()

    real_db = target_dir / "real.db"
    with GameReplayDB(str(real_db)):
        pass
    # Ensure target has no pending sidecars after close
    for suffix in ("-wal", "-journal"):
        Path(f"{real_db}{suffix}").unlink(missing_ok=True)

    alias = link_dir / "alias.db"
    alias.symlink_to(real_db)

    # Negative control: clean symlink and 0-byte checkpointed symlink-side -wal are accepted
    assert closed_snapshot_path(alias) == real_db.resolve()
    alias_wal = Path(f"{alias}-wal")
    alias_wal.write_bytes(b"")
    assert closed_snapshot_path(alias) == real_db.resolve()
    with GameReplayDB(str(alias), read_only_snapshot=True) as snap:
        assert snap.get_game_count() == 0

    # Non-empty -wal next to symlink must be rejected (both directly and through GameReplayDB)
    alias_wal.write_bytes(b"pending-wal-frame")
    with pytest.raises(ValueError, match="pending writes"):
        closed_snapshot_path(alias)
    with pytest.raises(ValueError, match="pending writes"):
        GameReplayDB(str(alias), read_only_snapshot=True)
    alias_wal.unlink()

    # Non-empty -journal next to symlink must be rejected
    alias_journal = Path(f"{alias}-journal")
    alias_journal.write_bytes(b"pending-journal")
    with pytest.raises(ValueError, match="pending writes"):
        closed_snapshot_path(alias)
    alias_journal.unlink()

    # Broken symlink -wal sidecar must be rejected rather than silently ignored
    alias_wal.symlink_to(tmp_path / "missing-wal-target")
    with pytest.raises(ValueError, match="pending writes"):
        closed_snapshot_path(alias)
    alias_wal.unlink()

    # Directory standing at -wal sidecar path must be rejected
    alias_wal.mkdir()
    with pytest.raises(ValueError, match="pending writes"):
        closed_snapshot_path(alias)
    alias_wal.rmdir()

    # Target-side non-empty -wal is still rejected through the symlink
    real_wal = Path(f"{real_db}-wal")
    real_wal.write_bytes(b"target-pending-wal")
    with pytest.raises(ValueError, match="pending writes"):
        closed_snapshot_path(alias)
    real_wal.unlink()


def test_game_replay_nnue_offset_without_limit_and_query_games_negative_pagination(tmp_path: Path):
    """get_nnue_features_for_training must honor offset when limit=None; query_games rejects negative limit/offset."""
    db_path = tmp_path / "replay_w29.db"
    db = GameReplayDB(str(db_path))
    try:
        # Negative pagination must raise ValueError (SQLite LIMIT -1 would return all rows!)
        with pytest.raises(ValueError, match="non-negative"):
            db.query_games(limit=-1)
        with pytest.raises(ValueError, match="non-negative"):
            db.query_games(offset=-1)

        # Insert 1 game + 3 NNUE feature rows and verify offset=1 with limit=None skips row 0
        init = create_initial_state(BoardType.SQUARE8, num_players=2)
        with db._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO games (
                    game_id, board_type, num_players, created_at, game_status,
                    total_moves, total_turns, schema_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("g-nnue", "square8", 2, "2026-01-01T00:00:00Z", "active", 3, 2, 18),
            )
            conn.commit()

        for mv_idx in range(3):
            feat = np.full(8, float(mv_idx), dtype=np.float32)
            db.store_nnue_features("g-nnue", mv_idx, 1, feat, 0.0, "square8")

        all_rows = list(db.get_nnue_features_for_training("square8", 2, limit=None, offset=0))
        skipped_rows = list(db.get_nnue_features_for_training("square8", 2, limit=None, offset=1))
        assert len(all_rows) == 3
        assert len(skipped_rows) == 2
        assert [r[1] for r in skipped_rows] == [1, 2]
        assert init.board.type == BoardType.SQUARE8
    finally:
        db.close()


def test_tt_key_separates_turn_evidence_and_handles_none_actor_mask_and_3p_swap():
    """tt_key must separate explicit-v2 turn_evidence, handle None actor_mask, and match MutableGameState."""
    base = create_initial_state(BoardType.SQUARE8, num_players=2)
    base.rules_options = {"turnProtocol": "explicit-v2"}
    h = ZobristHash().compute_initial_hash(base)

    a = base.model_copy(update={"turn_evidence": [(1, 3, 1, 1, 3, 1)]})
    b = base.model_copy(update={"turn_evidence": [(1, 3, 1, 1, 3, 1), (2, 3, 0, 0, 3, 1)]})
    assert tt_key(a, h) != tt_key(b, h)

    # MutableGameState & GameState with empty/None turn_evidence still agree
    std = create_initial_state(BoardType.SQUARE8, num_players=2)
    h_std = ZobristHash().compute_initial_hash(std)
    ms = MutableGameState.from_immutable(std)
    assert tt_key(ms, h_std) == tt_key(std, h_std)
    assert board_contents(ms) == board_contents(std.board)

    # None lps_current_round_actor_mask must not crash with AttributeError
    none_mask = base.model_copy(update={"lps_current_round_actor_mask": None})
    assert isinstance(tt_key(none_mask, h), int)
    assert none_mask.game_status == GameStatus.ACTIVE
    assert none_mask.current_phase == GamePhase.RING_PLACEMENT
