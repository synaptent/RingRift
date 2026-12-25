"""Unit tests for scripts/scan_canonical_phase_dbs.py (Batch 9 Item 3)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import scan_canonical_phase_dbs


def _create_db_with_games(db_path: Path, game_ids: list[str]) -> bytes:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner INTEGER)")
        for idx, gid in enumerate(game_ids):
            conn.execute("INSERT INTO games (game_id, winner) VALUES (?, ?)", (gid, idx % 2))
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


def test_delete_bad_dbs_refuses_before_scanning_and_keeps_db_and_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--delete-bad-dbs must refuse before scanning or deleting anything."""
    bad_db = tmp_path / "canonical_missing_moves.db"
    bad_bytes = _create_db_with_games(bad_db, ["g1", "g2"])

    model_path = tmp_path / "model.pth"
    model_bytes = b"fake model weights"
    model_path.write_bytes(model_bytes)

    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "m1",
                        "path": str(model_path),
                        "training_sources": [str(bad_db)],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with patch.object(scan_canonical_phase_dbs, "check_db", return_value=1) as mock_check:
        rc = scan_canonical_phase_dbs.main(
            [
                "--root",
                str(tmp_path),
                "--model-registry",
                str(registry),
                "--delete-bad-dbs",
                "--delete-bad-models",
            ]
        )

    assert rc != 0
    captured = capsys.readouterr()
    combined = (captured.out + captured.err).lower()
    assert "refus" in combined or "disabled" in combined
    mock_check.assert_not_called()

    # Neither the DB nor the model was touched because --delete-bad-dbs aborted up front
    assert bad_db.exists()
    assert bad_db.read_bytes() == bad_bytes
    assert _read_game_ids(bad_db) == {"g1", "g2"}
    assert model_path.exists()
    assert model_path.read_bytes() == model_bytes


def test_scan_databases_delete_bad_dbs_true_refuses_before_scanning(tmp_path: Path) -> None:
    """Direct calls to scan_databases(..., delete_bad_dbs=True) must refuse before scanning."""
    bad_db = tmp_path / "bad.db"
    bad_bytes = _create_db_with_games(bad_db, ["b1", "b2"])

    with (
        patch.object(scan_canonical_phase_dbs, "check_db", return_value=1) as mock_check,
        pytest.raises(ValueError, match=r"(?i)refus|disabled"),
    ):
        scan_canonical_phase_dbs.scan_databases(tmp_path, "*.db", delete_bad_dbs=True)

    mock_check.assert_not_called()
    assert bad_db.exists()
    assert bad_db.read_bytes() == bad_bytes
    assert _read_game_ids(bad_db) == {"b1", "b2"}


def test_report_mode_remains_intact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Scanning without --delete-bad-dbs keeps JSON report output and leaves DBs untouched."""
    ok_db = tmp_path / "ok.db"
    bad_db = tmp_path / "bad.db"
    ok_bytes = _create_db_with_games(ok_db, ["o1"])
    bad_bytes = _create_db_with_games(bad_db, ["b1", "b2"])

    def fake_check(path: str) -> int:
        return 0 if path.endswith("ok.db") else 1

    with patch.object(scan_canonical_phase_dbs, "check_db", side_effect=fake_check):
        rc = scan_canonical_phase_dbs.main(["--root", str(tmp_path)])

    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["databases"]["ok_databases"] == [str(ok_db)]
    assert report["databases"]["bad_databases"] == [str(bad_db)]
    assert ok_db.read_bytes() == ok_bytes
    assert bad_db.read_bytes() == bad_bytes
    assert _read_game_ids(bad_db) == {"b1", "b2"}


def test_delete_bad_models_still_works_when_delete_bad_dbs_is_not_passed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--delete-bad-models alone continues to work while leaving bad DBs untouched."""
    bad_db = tmp_path / "bad.db"
    bad_bytes = _create_db_with_games(bad_db, ["b1"])

    model_path = tmp_path / "bad_model.pth"
    model_path.write_bytes(b"weights")

    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "bad_m1",
                        "path": str(model_path),
                        "training_sources": [str(bad_db)],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with patch.object(scan_canonical_phase_dbs, "check_db", return_value=1):
        rc = scan_canonical_phase_dbs.main(
            [
                "--root",
                str(tmp_path),
                "--model-registry",
                str(registry),
                "--delete-bad-models",
            ]
        )

    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["models"]["bad_model_count"] == 1
    assert report["models"]["bad_models"][0]["deleted"] is True
    assert not model_path.exists()
    assert bad_db.exists()
    assert bad_db.read_bytes() == bad_bytes
    assert _read_game_ids(bad_db) == {"b1"}


def test_help_text_marks_delete_bad_dbs_disabled(capsys: pytest.CaptureFixture[str]) -> None:
    """Help text should mark --delete-bad-dbs as disabled/refused."""
    with pytest.raises(SystemExit) as exc_info:
        scan_canonical_phase_dbs.main(["--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "disabled" in help_text.lower() or "refused" in help_text.lower()
