"""Regression tests for empty-DB WAL guards, store closure, and default openings in DB maintenance scripts."""

from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import aggregate_cluster_dbs, cleanup_corrupt_games, merge_game_dbs


def _make_valid_replay_db(path: Path, game_id: str = "g1") -> Path:
    initial = state = create_initial_state(BoardType.HEX8, num_players=2)
    moves = []
    for _ in range(8):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        move = (
            legal[0]
            if legal
            else GameEngine.synthesize_bookkeeping_move(
                GameEngine.get_phase_requirement(state, state.current_player), state
            )
        )
        moves.append(move)
        state = GameEngine.apply_move(state, move)

    with GameReplayDB(str(path)) as db:
        db.store_game(
            game_id=game_id,
            initial_state=initial,
            final_state=state,
            moves=moves,
            metadata={"source": "test_readonly_scripts"},
        )
    with closing(sqlite3.connect(str(path))) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("UPDATE games SET game_status = 'completed' WHERE game_id = ?", (game_id,))
        conn.commit()
    return path


def test_cleanup_analyze_and_dry_run_preserve_wal_beside_empty_db(tmp_path: Path) -> None:
    empty_db = tmp_path / "empty.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "empty.db-wal"
    wal.write_bytes(b"pending-wal-data")

    with pytest.raises(sqlite3.OperationalError):
        cleanup_corrupt_games.analyze_move_corruption(str(empty_db))
    assert wal.exists() and wal.read_bytes() == b"pending-wal-data"

    with pytest.raises(sqlite3.OperationalError):
        cleanup_corrupt_games.delete_corrupt_games(str(empty_db), dry_run=True)
    assert wal.exists() and wal.read_bytes() == b"pending-wal-data"


def test_cleanup_export_preserves_source_and_output_wal_beside_empty_db(tmp_path: Path) -> None:
    empty_src = tmp_path / "empty_src.db"
    empty_src.write_bytes(b"")
    src_wal = tmp_path / "empty_src.db-wal"
    src_wal.write_bytes(b"src-wal")

    with pytest.raises(sqlite3.OperationalError):
        cleanup_corrupt_games.export_valid_games(str(empty_src), str(tmp_path / "out.db"))
    assert src_wal.exists() and src_wal.read_bytes() == b"src-wal"

    valid_src = _make_valid_replay_db(tmp_path / "valid_src.db")
    empty_out = tmp_path / "empty_out.db"
    empty_out.write_bytes(b"")
    out_wal = tmp_path / "empty_out.db-wal"
    out_wal.write_bytes(b"out-wal")

    with pytest.raises(sqlite3.OperationalError):
        cleanup_corrupt_games.export_valid_games(str(valid_src), str(empty_out))
    assert out_wal.exists() and out_wal.read_bytes() == b"out-wal"


def test_cleanup_and_merge_close_replay_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _make_valid_replay_db(tmp_path / "valid.db")
    opened: list[tuple[str, bool, GameReplayDB]] = []
    orig_init = GameReplayDB.__init__

    def tracked_init(self, path, *args, **kwargs):
        orig_init(self, path, *args, **kwargs)
        opened.append((str(path), bool(kwargs.get("read_only", False)), self))

    monkeypatch.setattr(GameReplayDB, "__init__", tracked_init)

    stats = cleanup_corrupt_games.analyze_move_corruption(str(db_path))
    assert stats["valid_games"] == 1
    assert opened[-1][1] is False
    assert opened[-1][2]._closed is True

    deleted = cleanup_corrupt_games.delete_corrupt_games(str(db_path), dry_run=True)
    assert deleted == 0
    assert opened[-1][1] is False
    assert opened[-1][2]._closed is True

    out_path = tmp_path / "exported.db"
    assert cleanup_corrupt_games.export_valid_games(str(db_path), str(out_path)) == 1
    src_entries = [entry for entry in opened if entry[0] == str(db_path)]
    assert src_entries[-1][1] is False
    assert src_entries[-1][2]._closed is True

    with GameReplayDB(str(tmp_path / "merged.db")) as dest_db:
        merge_stats = merge_game_dbs._merge_single_db(
            dest_db,
            str(db_path),
            store_history_entries=False,
            compress_states=True,
        )
    assert merge_stats["merged"] == 1
    src_entries = [entry for entry in opened if entry[0] == str(db_path)]
    assert src_entries[-1][1] is False
    assert src_entries[-1][2]._closed is True


def test_merge_single_db_preserves_wal_beside_empty_source_db(tmp_path: Path) -> None:
    empty_src = tmp_path / "empty_merge.db"
    empty_src.write_bytes(b"")
    src_wal = tmp_path / "empty_merge.db-wal"
    src_wal.write_bytes(b"merge-wal")

    with (
        GameReplayDB(str(tmp_path / "dest.db")) as dest_db,
        pytest.raises(sqlite3.OperationalError),
    ):
        merge_game_dbs._merge_single_db(
            dest_db,
            str(empty_src),
            store_history_entries=False,
            compress_states=True,
        )
    assert src_wal.exists() and src_wal.read_bytes() == b"merge-wal"


def test_game_without_initial_state_row_is_still_merged_and_exported(tmp_path: Path) -> None:
    src_path = _make_valid_replay_db(tmp_path / "no_initial_state.db", "legacy-g1")
    with closing(sqlite3.connect(str(src_path))) as conn:
        conn.execute("DELETE FROM game_initial_state WHERE game_id = 'legacy-g1'")
        conn.commit()

    merged_path = tmp_path / "merged.db"
    with GameReplayDB(str(merged_path)) as dest_db:
        stats = merge_game_dbs._merge_single_db(
            dest_db,
            str(src_path),
            store_history_entries=False,
            compress_states=True,
        )
    assert stats["merged"] == 1
    with closing(sqlite3.connect(str(merged_path))) as conn:
        assert conn.execute("SELECT game_id FROM games").fetchall() == [("legacy-g1",)]

    exported_path = tmp_path / "exported.db"
    assert cleanup_corrupt_games.export_valid_games(str(src_path), str(exported_path)) == 1
    with closing(sqlite3.connect(str(exported_path))) as conn:
        assert conn.execute("SELECT game_id FROM games").fetchall() == [("legacy-g1",)]


def test_aggregate_database_missing_input_does_not_create_file_and_reads_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "does_not_exist.db"
    out_path = tmp_path / "agg_out.db"
    with closing(sqlite3.connect(str(out_path))) as out_conn:
        aggregate_cluster_dbs.create_output_schema(out_conn)
        stats = {"failed_dbs": 0, "empty_dbs": 0, "total_games": 0, "duplicate_games": 0}
        aggregate_cluster_dbs.aggregate_database(missing, out_conn, set(), stats)
    assert not missing.exists()
    assert stats["failed_dbs"] == 1

    src_dir = tmp_path / "inputs"
    src_dir.mkdir()
    _make_valid_replay_db(src_dir / "node1.db", "agg-g1")
    ro_calls: list[Path] = []
    orig_open = aggregate_cluster_dbs.open_readonly_sqlite

    def tracked_open(path, *args, **kwargs):
        ro_calls.append(Path(path))
        return orig_open(path, *args, **kwargs)

    monkeypatch.setattr(aggregate_cluster_dbs, "open_readonly_sqlite", tracked_open)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aggregate_cluster_dbs.py",
            "--input-dir",
            str(src_dir),
            "--output",
            str(tmp_path / "dry.db"),
            "--dry-run",
        ],
    )
    aggregate_cluster_dbs.main()
    assert src_dir / "node1.db" in ro_calls
