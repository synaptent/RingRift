"""Unit tests for scripts/validate_databases.py (Batch 9 Item 3)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import validate_databases


def _create_db_without_move_json(db_path: Path, game_ids: list[str]) -> bytes:
    """Create a DB holding games whose game_moves table lacks move_json."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner INTEGER)")
        conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_type TEXT)")
        for idx, gid in enumerate(game_ids):
            conn.execute("INSERT INTO games (game_id, winner) VALUES (?, ?)", (gid, idx % 2))
            conn.execute(
                "INSERT INTO game_moves (game_id, move_number, move_type) VALUES (?, 0, 'place_ring')",
                (gid,),
            )
        conn.commit()
    finally:
        conn.close()
    return db_path.read_bytes()


def _create_valid_db(db_path: Path, game_ids: list[str]) -> bytes:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner INTEGER)")
        conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_json TEXT)")
        for idx, gid in enumerate(game_ids):
            conn.execute("INSERT INTO games (game_id, winner) VALUES (?, ?)", (gid, idx % 2))
            conn.execute(
                "INSERT INTO game_moves (game_id, move_number, move_json) VALUES (?, 0, ?)",
                (gid, json.dumps({"type": "place_ring", "player": 1})),
            )
        conn.commit()
    finally:
        conn.close()
    return db_path.read_bytes()


def _read_game_ids(db_path: Path) -> set[str]:
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        return {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
    finally:
        conn.close()


def test_delete_force_refuses_before_scanning_and_keeps_databases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--delete --force must refuse with a clear message before scanning or deleting."""
    no_json_db = tmp_path / "lost_move_json.db"
    no_json_bytes = _create_db_without_move_json(no_json_db, ["g1", "g2"])

    corrupt_db = tmp_path / "unreadable.db"
    corrupt_bytes = b"not a valid sqlite file"
    corrupt_db.write_bytes(corrupt_bytes)

    monkeypatch.setattr(
        sys,
        "argv",
        ["validate_databases.py", str(tmp_path), "--check-structure", "--delete", "--force"],
    )

    with (
        patch.object(validate_databases, "validate_db_structure") as mock_struct,
        patch.object(validate_databases, "validate_db_basic") as mock_basic,
        pytest.raises(SystemExit) as exc_info,
    ):
        validate_databases.main()

    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    combined = (captured.out + captured.err).lower()
    assert "refus" in combined or "disabled" in combined
    mock_struct.assert_not_called()
    mock_basic.assert_not_called()

    # Files and DB rows must remain completely untouched
    assert no_json_db.exists()
    assert no_json_db.read_bytes() == no_json_bytes
    assert _read_game_ids(no_json_db) == {"g1", "g2"}
    assert corrupt_db.exists()
    assert corrupt_db.read_bytes() == corrupt_bytes


def test_delete_without_force_also_refuses_before_scanning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--delete alone must also refuse before scanning."""
    db_path = tmp_path / "lost_move_json.db"
    original_bytes = _create_db_without_move_json(db_path, ["g1"])

    monkeypatch.setattr(
        sys, "argv", ["validate_databases.py", str(tmp_path), "--delete"]
    )
    with (
        patch.object(validate_databases, "validate_db_basic") as mock_basic,
        pytest.raises(SystemExit) as exc_info,
    ):
        validate_databases.main()

    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert "refus" in (captured.out + captured.err).lower() or "disabled" in (captured.out + captured.err).lower()
    mock_basic.assert_not_called()
    assert db_path.read_bytes() == original_bytes
    assert _read_game_ids(db_path) == {"g1"}


def test_scan_directory_delete_failing_refuses_before_scanning(tmp_path: Path) -> None:
    """Direct calls to scan_directory(..., delete_failing=True) must refuse before scanning."""
    db_path = tmp_path / "lost_move_json.db"
    original_bytes = _create_db_without_move_json(db_path, ["g1", "g2"])

    with (
        patch.object(validate_databases, "validate_db_structure") as mock_struct,
        pytest.raises(ValueError, match=r"(?i)refus|disabled"),
    ):
        validate_databases.scan_directory(
            str(tmp_path),
            check_structure=True,
            delete_failing=True,
            dry_run=False,
        )

    mock_struct.assert_not_called()
    assert db_path.exists()
    assert db_path.read_bytes() == original_bytes
    assert _read_game_ids(db_path) == {"g1", "g2"}


def test_report_mode_works_and_leaves_databases_intact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Read-only reporting remains intact and leaves all databases unchanged."""
    valid_db = tmp_path / "valid.db"
    valid_bytes = _create_valid_db(valid_db, ["v1", "v2"])

    failing_db = tmp_path / "missing_move_json.db"
    failing_bytes = _create_db_without_move_json(failing_db, ["f1", "f2", "f3"])

    results, failing = validate_databases.scan_directory(
        str(tmp_path),
        check_structure=True,
        delete_failing=False,
        verbose=True,
    )

    assert len(results) == 2
    assert failing == [str(failing_db)]
    output = capsys.readouterr().out
    assert "Validation Summary" in output
    assert "FAILING DATABASES" in output
    assert valid_db.read_bytes() == valid_bytes
    assert failing_db.read_bytes() == failing_bytes
    assert _read_game_ids(valid_db) == {"v1", "v2"}
    assert _read_game_ids(failing_db) == {"f1", "f2", "f3"}


def test_help_text_marks_deletion_disabled(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI help and examples should document that database deletion is refused."""
    monkeypatch.setattr(sys, "argv", ["validate_databases.py", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        validate_databases.main()
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--delete --force" not in help_text
    assert "disabled" in help_text.lower() or "refused" in help_text.lower()


def test_an_unreadable_database_is_not_counted_as_valid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    damaged = tmp_path / "damaged.db"
    damaged.write_bytes(b"not a database" * 100)

    _results, failing = validate_databases.scan_directory(str(tmp_path))

    assert failing == [str(damaged)]
    assert "Valid databases: 0" in capsys.readouterr().out


def test_missing_path_fails_instead_of_exiting_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        validate_databases.scan_directory(str(missing))

    monkeypatch.setattr(sys, "argv", ["validate_databases.py", str(missing)])
    with pytest.raises(SystemExit) as exc_info:
        validate_databases.main()
    assert exc_info.value.code == 2
    assert "not found" in capsys.readouterr().err.lower()


def test_rglob_skips_directories_named_dot_db(tmp_path: Path) -> None:
    (tmp_path / "subdir.db").mkdir()
    valid_db = tmp_path / "valid.db"
    _create_valid_db(valid_db, ["v1"])

    results, failing = validate_databases.scan_directory(str(tmp_path))

    assert [path for path, _, _ in results] == [str(valid_db)]
    assert failing == []


@pytest.mark.parametrize("bad_size", [-1, True, False, 1.5])
def test_validate_db_structure_rejects_invalid_sample_size(tmp_path: Path, bad_size) -> None:
    valid_db = tmp_path / "valid.db"
    _create_valid_db(valid_db, ["v1"])
    with pytest.raises(ValueError, match="sample_size"):
        validate_databases.validate_db_structure(str(valid_db), sample_size=bad_size)
