"""RED->GREEN regression tests for replay serialization, batch queries, validation, and GameWriter."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from app.db.game_replay import GameReplayDB
from app.db.game_replay_writer import GameWriter
from app.db.replay_serialization import (
    _compute_state_hash,
    _deserialize_state,
    _move_from_columns,
    _serialize_state,
)
from app.db.validation import export_fixture, validate_all_games, validate_game
from app.models import BoardType, GameStatus, Move, MoveType, Position
from app.training.initial_state import create_initial_state


class TestReplaySerializationParity:
    def test_deserialize_state_non_dict_json_raises_validation_error(self):
        with pytest.raises(ValidationError):
            _deserialize_state("[1, 2, 3]")
        with pytest.raises(ValidationError):
            _deserialize_state("null")

    def test_deserialize_state_normalizes_snake_case_finished_status(self):
        state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        payload = state.model_dump(mode="json")
        payload["game_status"] = "finished"

        restored = _deserialize_state(json.dumps(payload))
        assert restored.game_status == GameStatus.COMPLETED

    def test_move_from_columns_requires_position_for_recovery_slide(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT 1 AS move_number, 1 AS player, NULL AS position_q, "
            "NULL AS position_r, 'recovery_slide' AS move_type"
        ).fetchone()
        conn.close()

        assert _move_from_columns(row) is None


class TestReplayBatchQueriesParity:
    def test_batch_queries_chunk_over_sqlite_variable_limit_and_deduplicate(self, tmp_path: Path):
        db_path = tmp_path / "batch_limit.db"
        db = GameReplayDB(str(db_path))
        try:
            initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
            move = Move(
                id="m0",
                type=MoveType.PLACE_RING,
                player=1,
                to=Position(x=3, y=3),
            )
            with GameWriter(db, "g-real", initial) as writer:
                writer.add_move(
                    move,
                    state_after=initial,
                    move_probs={"place_ring:3,3": 1.0},
                )
                # Leave active so we don't trigger MIN_MOVES_REQUIRED on finalize
                writer._finalized = True

            # Enforce standard SQLite 999-variable limit deterministically on each connection
            orig_get_conn = db._get_conn

            @contextmanager
            def _limited_conn():
                with orig_get_conn() as conn:
                    conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
                    yield conn

            db._get_conn = _limited_conn

            many_ids = ["g-real"] + [f"missing-{i}" for i in range(1199)] + ["g-real"]
            states = db.get_initial_states_batch(many_ids)
            moves = db.get_moves_batch(many_ids)
            probs = db.get_move_probs_batch(many_ids)

            assert states["g-real"] is not None
            assert states["missing-0"] is None
            assert len(moves["g-real"]) == 1
            assert probs["g-real"][0] == {"place_ring:3,3": 1.0}
        finally:
            db.close()

    def test_get_initial_states_batch_respects_read_only_snapshot(self, tmp_path: Path):
        db_path = tmp_path / "ro_snapshot.db"
        db = GameReplayDB(str(db_path))
        try:
            with db._get_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO games (
                        game_id, board_type, num_players, created_at,
                        game_status, total_moves, total_turns, schema_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("g-no-init", "square8", 2, "2026-01-01T00:00:00Z", "active", 0, 0, 14),
                )
                conn.commit()
        finally:
            db.close()

        ro_db = GameReplayDB(str(db_path), read_only_snapshot=True)
        try:
            assert ro_db.get_initial_state("g-no-init") is None
            batch = ro_db.get_initial_states_batch(["g-no-init"])
            assert batch["g-no-init"] is None
        finally:
            ro_db.close()

    def test_get_move_records_handles_empty_move_json(self, tmp_path: Path):
        db_path = tmp_path / "empty_move_json.db"
        db = GameReplayDB(str(db_path))
        try:
            with db._get_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO games (
                        game_id, board_type, num_players, created_at,
                        game_status, total_moves, total_turns, schema_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("g-empty-move", "square8", 2, "2026-01-01T00:00:00Z", "active", 1, 1, 14),
                )
                conn.execute(
                    """
                    INSERT INTO game_moves (
                        game_id, move_number, turn_number, player, phase, move_type, move_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("g-empty-move", 0, 0, 1, "ring_placement", "place_ring", ""),
                )
                conn.commit()

            records = db.get_move_records("g-empty-move")
            assert len(records) == 1
            assert records[0]["move"] is None
        finally:
            db.close()


class TestValidationParity:
    def test_validate_all_games_closes_db_connection(self):
        with patch("app.db.validation.GameReplayDB") as mock_db_cls:
            mock_db = MagicMock()
            mock_db.query_games.return_value = []
            mock_db_cls.return_value = mock_db

            validate_all_games("/tmp/fake.db")
            mock_db.close.assert_called_once()

        with patch("app.db.validation.GameReplayDB") as mock_db_cls:
            mock_db = MagicMock()
            mock_db.query_games.side_effect = RuntimeError("boom")
            mock_db_cls.return_value = mock_db

            with pytest.raises(RuntimeError, match="boom"):
                validate_all_games("/tmp/fake.db")
            mock_db.close.assert_called_once()

    def test_validate_game_skips_hashing_moves_without_snapshots_and_hashes_once_on_snapshot(self):
        initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        saved_json = _serialize_state(initial)
        expected_hash = _compute_state_hash(initial)

        mock_db = MagicMock()
        mock_db.get_initial_state.return_value = initial
        mock_db.get_moves.return_value = [MagicMock(), MagicMock(), MagicMock()]

        mock_conn = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        # Only move 2 has a snapshot
        mock_conn.execute.return_value.fetchall.return_value = [
            {
                "move_number": 2,
                "state_hash": expected_hash,
                "compressed": False,
                "state_json": saved_json,
            }
        ]
        mock_db._get_conn.return_value = mock_conn

        with (
            patch("app.game_engine.GameEngine") as mock_engine,
            patch(
                "app.db.validation._compute_state_hash",
                wraps=_compute_state_hash,
            ) as hash_spy,
        ):
            mock_engine.apply_move.return_value = initial
            result = validate_game(mock_db, "game-sparse")

        assert result.valid is True
        assert result.validated_moves == 1
        assert hash_spy.call_count == 1

    def test_export_fixture_sanitizes_path_traversal_game_id(self, tmp_path: Path):
        out_dir = tmp_path / "fixtures"
        result = MagicMock(
            valid=False,
            game_id="../../outside/evil",
            divergence_move=3,
            total_moves=5,
            expected_hash="aaa",
            computed_hash="bbb",
            error=None,
            initial_state=None,
            move_at_divergence=None,
            moves_up_to_divergence=[],
            expected_state=None,
            computed_state=None,
        )

        exported = export_fixture(result, output_dir=str(out_dir))
        assert exported is not None
        exported_path = Path(exported).resolve()
        assert exported_path.parent == out_dir.resolve()
        assert exported_path.exists()


class TestGameWriterParity:
    def test_snapshot_interval_zero_does_not_raise_zero_division(self):
        initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        mock_db = MagicMock()
        writer = GameWriter(mock_db, "g-zero", initial, snapshot_interval=0)
        move = Move(id="m0", type=MoveType.PLACE_RING, player=1, to=Position(x=3, y=3))

        writer.add_move(move, state_after=initial)
        writer.add_move(move, state_after=initial)
        mock_db._store_snapshot_conn.assert_not_called()

    def test_all_snapshots_and_history_entries_hash_state_after_once(self):
        initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        mock_db = MagicMock()
        move = Move(id="m0", type=MoveType.PLACE_RING, player=1, to=Position(x=3, y=3))

        with patch(
            "app.db.game_replay_writer._compute_state_hash",
            wraps=_compute_state_hash,
        ) as hash_spy:
            writer = GameWriter(
                mock_db,
                "g-once",
                initial,
                all_snapshots=True,
                store_history_entries=True,
            )
            hash_spy.reset_mock()
            writer.add_move(move, state_after=initial)

        assert hash_spy.call_count == 1

    def test_explicit_state_before_uses_matching_state_hash_before(self):
        state0 = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        state1 = state0.model_copy(update={"current_player": 2})
        state2 = state1.model_copy(update={"current_player": 1})
        mock_db = MagicMock()
        writer = GameWriter(
            mock_db,
            "g-explicit-before",
            state0,
            store_history_entries=True,
        )
        move = Move(id="m1", type=MoveType.PLACE_RING, player=2, to=Position(x=3, y=3))

        writer.add_move(move, state_before=state1, state_after=state2)

        kwargs = mock_db._store_history_entry_conn.call_args.kwargs
        assert kwargs["state_hash_before"] == _compute_state_hash(state1)
        assert kwargs["state_hash_before"] != _compute_state_hash(state0)

    def test_failed_store_move_does_not_mutate_turn_or_player(self):
        initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        mock_db = MagicMock()
        mock_db._store_move_conn.side_effect = RuntimeError("db write failed")
        writer = GameWriter(mock_db, "g-fail", initial)
        move = Move(id="m0", type=MoveType.PLACE_RING, player=2, to=Position(x=3, y=3))

        with pytest.raises(RuntimeError, match="db write failed"):
            writer.add_move(move, state_after=initial)

        assert writer._turn_count == 0
        assert writer._current_player == 1
        assert writer._move_count == 0
