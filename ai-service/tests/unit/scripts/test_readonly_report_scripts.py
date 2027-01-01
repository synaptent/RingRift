"""Regression tests for read-only SQLite handling in report/inspection scripts."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from scripts import export_replay_dataset, run_canonical_selfplay_parity_gate, validate_databases


def _create_empty_with_wal(tmp_path: Path, name: str = "active.db") -> tuple[Path, Path, bytes]:
    db_path = tmp_path / name
    wal_path = tmp_path / f"{name}-wal"
    wal_bytes = b"pending-wal-frames"
    db_path.write_bytes(b"")
    wal_path.write_bytes(wal_bytes)
    return db_path, wal_path, wal_bytes


def test_provenance_report_missing_db_does_not_create_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"

    report = export_replay_dataset.build_provenance_report([str(missing)])

    assert not missing.exists()
    assert report["total_games_found"] == 0
    assert report["databases"][0]["error"] is not None


def test_provenance_report_preserves_wal_beside_empty_db(tmp_path: Path) -> None:
    db_path, wal_path, wal_bytes = _create_empty_with_wal(tmp_path, "prov.db")

    report = export_replay_dataset.build_provenance_report([str(db_path)])

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes
    assert report["databases"][0]["error"] is not None


def test_validate_db_basic_missing_db_does_not_create_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing_basic.db"

    count, status = validate_databases.validate_db_basic(str(missing))

    assert not missing.exists()
    assert count is None
    assert status.startswith("Error:")


def test_validate_db_structure_missing_db_does_not_create_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing_struct.db"

    count, moves, errors = validate_databases.validate_db_structure(str(missing))

    assert not missing.exists()
    assert count is None
    assert moves is None
    assert errors


def test_validate_db_preserves_wal_beside_empty_db(tmp_path: Path) -> None:
    db_path, wal_path, wal_bytes = _create_empty_with_wal(tmp_path, "val.db")

    count_basic, status_basic = validate_databases.validate_db_basic(str(db_path))
    count_struct, moves_struct, errors_struct = validate_databases.validate_db_structure(str(db_path))

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes
    assert count_basic is None
    assert status_basic.startswith("Error:")
    assert count_struct is None
    assert moves_struct is None
    assert errors_struct


def test_provenance_report_reads_valid_db(tmp_path: Path) -> None:
    db_path = tmp_path / "valid.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "source TEXT, parity_status TEXT, created_at TEXT, metadata_json TEXT)"
        )
        conn.execute(
            "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("g1", "square8", 2, "canonical_selfplay", "passed", "2026-12-30T00:00:00Z", "{}"),
        )
        conn.commit()
    finally:
        conn.close()

    report = export_replay_dataset.build_provenance_report([str(db_path)], board_type="square8", num_players=2)

    assert report["total_games_found"] == 1
    assert report["databases"][0]["error"] is None


def test_parity_gate_heartbeat_preserves_wal_and_handles_special_chars(tmp_path: Path) -> None:
    empty_db, wal_path, wal_bytes = _create_empty_with_wal(tmp_path, "gate.db")
    assert run_canonical_selfplay_parity_gate._try_read_db_counts(empty_db) == {}
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    special_dir = tmp_path / "run#1?test"
    special_dir.mkdir()
    db_path = special_dir / "games.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE games (game_id TEXT)")
        conn.execute("CREATE TABLE game_moves (game_id TEXT)")
        conn.execute("INSERT INTO games VALUES ('g1')")
        conn.execute("INSERT INTO game_moves VALUES ('g1')")
        conn.commit()
    finally:
        conn.close()

    assert run_canonical_selfplay_parity_gate._try_read_db_counts(db_path) == {
        "db_games_count": 1,
        "db_game_moves_count": 1,
    }
