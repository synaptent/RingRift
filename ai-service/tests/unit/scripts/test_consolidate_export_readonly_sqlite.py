"""Regression tests for read-only SQLite opens and WAL preservation in consolidate and cluster-export scripts."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from scripts import (
    consolidate_jsonl_databases,
    export_training_from_cluster,
)


def _make_empty_db_with_wal(path: Path) -> tuple[Path, Path, bytes]:
    path.write_bytes(b"")
    wal = Path(f"{path}-wal")
    payload = b"UNCOMMITTED-WAL-DATA-PRESERVE" * 8
    wal.write_bytes(payload)
    return path, wal, payload


def test_consolidate_jsonl_databases_preserves_wal_and_validates_valid_db(tmp_path: Path) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "empty_source.db")

    val_res = consolidate_jsonl_databases.validate_source_database(empty_db, "hex8", 2)
    assert val_res.is_valid is False
    assert val_res.error
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    assert consolidate_jsonl_databases.get_existing_game_ids(empty_db) == set()
    assert consolidate_jsonl_databases.count_games_for_config(empty_db, "hex8", 2) == 0
    merge_res = consolidate_jsonl_databases.merge_games(
        empty_db, tmp_path / "dest.db", "hex8", 2, set(), dry_run=True
    )
    assert merge_res.errors
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: valid source DB counts, validates, and dry-run merges exact game count
    valid_db = tmp_path / "valid_source.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                game_status TEXT,
                total_moves INTEGER
            )
            """
        )
        conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_json TEXT)")
        conn.execute("INSERT INTO games VALUES ('g-1', 'hex8', 2, 'completed', 12)")
        conn.execute("INSERT INTO game_moves VALUES ('g-1', 0, '{}')")
        conn.commit()

    valid_res = consolidate_jsonl_databases.validate_source_database(valid_db, "hex8", 2)
    assert valid_res.is_valid is True
    assert valid_res.game_count == 1
    assert valid_res.games_with_moves == 1
    assert consolidate_jsonl_databases.get_existing_game_ids(valid_db) == {"g-1"}
    assert consolidate_jsonl_databases.count_games_for_config(valid_db, "hex8", 2) == 1
    dry_stats = consolidate_jsonl_databases.merge_games(
        valid_db, tmp_path / "dest.db", "hex8", 2, set(), dry_run=True
    )
    assert dry_stats.games_valid == 1
    assert dry_stats.games_merged == 1


def test_export_training_from_cluster_handles_hash_path_and_preserves_wal(tmp_path: Path) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "empty_cluster.db")
    err_stats = export_training_from_cluster.get_db_stats(empty_db)
    assert "error" in err_stats
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: path containing '#' (breaks naive f"file:{db_path}?mode=ro" URI)
    tricky_dir = tmp_path / "dir#1"
    tricky_dir.mkdir()
    valid_db = tricky_dir / "hex8_2p.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER)")
        conn.execute("INSERT INTO games VALUES ('g-1')")
        conn.execute("INSERT INTO games VALUES ('g-2')")
        conn.execute("INSERT INTO game_moves VALUES ('g-1', 0)")
        conn.commit()

    stats = export_training_from_cluster.get_db_stats(valid_db)
    assert "error" not in stats
    assert stats["games"] == 2
    assert stats["moves"] == 1
