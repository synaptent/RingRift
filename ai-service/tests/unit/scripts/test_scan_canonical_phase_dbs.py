"""Unit tests for scripts/scan_canonical_phase_dbs.py (Batch 9 Item 3)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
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


def test_mixed_scan_leaves_unrelated_inputs_untouched(tmp_path: Path) -> None:
    from app.db import GameReplayDB
    from app.game_engine import GameEngine
    from app.models import BoardType, MoveType
    from app.training.initial_state import create_initial_state

    empty = tmp_path / "empty.db"
    empty.touch()
    notes = tmp_path / "notes #1.db"
    with closing(sqlite3.connect(notes)) as conn, conn:
        conn.execute("CREATE TABLE notes (message TEXT)")
        conn.execute("INSERT INTO notes VALUES ('keep this')")
    before = notes.read_bytes()

    good = tmp_path / "experimental_good.db"
    bad = tmp_path / "experimental_violation.db"
    initial = state = create_initial_state(BoardType.SQUARE8, num_players=2)
    moves = []
    for _ in range(5):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            requirement = GameEngine.get_phase_requirement(state, state.current_player)
            move = GameEngine.synthesize_bookkeeping_move(requirement, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move)
    for path in (good, bad):
        with GameReplayDB(str(path)) as db:
            db.store_game(game_id="game", initial_state=initial, final_state=state, moves=moves)
    # A territory action cannot start a game.
    wrong = moves[0].model_copy(update={"type": MoveType.NO_TERRITORY_ACTION})
    with closing(sqlite3.connect(bad)) as conn, conn:
        conn.execute(
            "UPDATE game_moves SET move_json = ? WHERE move_number = 0",
            (wrong.model_dump_json(by_alias=True),),
        )

    registry = tmp_path / "registry.json"
    model = tmp_path / "synthetic.pth"
    model.write_bytes(b"keep")
    sources = [{"path": str(model), "training_sources": [str(p)]} for p in (good, bad, empty, notes)]
    registry.write_text(json.dumps(sources), encoding="utf-8")
    # Capture everything the real CLI emits, independently of setup imports and logs.
    result = subprocess.run(
        [
            sys.executable, "-m", "scripts.scan_canonical_phase_dbs",
            "--root", str(tmp_path), "--model-registry", str(registry), "--delete-bad-models",
        ],
        cwd=Path(scan_canonical_phase_dbs.__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 2, result.stderr
    output = json.loads(result.stdout)
    report = output["databases"]
    assert [m["training_sources"] for m in output["models"]["bad_models"]] == [[str(bad)]]
    assert "Skipped model deletion" in result.stderr
    assert model.read_bytes() == b"keep"
    assert (empty.stat().st_size, notes.read_bytes() == before) == (0, True)
    assert report["ok_databases"] == [str(good)]
    assert report["bad_databases"] == [str(bad)]
    assert report["input_errors"] == [str(empty), str(notes)]


def test_unreadable_matches_do_not_pass_as_empty_replays(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = tmp_path / "folder.db"
    directory.mkdir()
    text = tmp_path / "text.db"
    text.write_bytes(b"not a database")
    assert scan_canonical_phase_dbs.main(["--root", str(tmp_path)]) == 2
    report = json.loads(capsys.readouterr().out)["databases"]
    assert report["input_errors"] == [str(directory), str(text)]
    assert report["bad_database_count"] == report["ok_database_count"] == 0
    assert all(item["status"] == "error" and item["error"] for item in report["databases"])
    assert text.read_bytes() == b"not a database"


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
