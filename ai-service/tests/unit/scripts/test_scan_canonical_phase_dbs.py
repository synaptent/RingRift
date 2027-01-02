"""Unit tests for scripts/scan_canonical_phase_dbs.py (Batch 9 Item 3)."""

from __future__ import annotations

import json
import os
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


def test_standalone_cli_help_works_without_pythonpath() -> None:
    script = Path(scan_canonical_phase_dbs.__file__).resolve()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=script.parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--root" in proc.stdout


def test_cyclic_symlink_and_runtime_sqlite_error_recorded_as_input_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.db import GameReplayDB
    from app.models import BoardType
    from app.training.initial_state import create_initial_state

    good = tmp_path / "good.db"
    with GameReplayDB(str(good)):
        pass

    broken = tmp_path / "broken_schema.db"
    with GameReplayDB(str(broken)) as db:
        state = create_initial_state(BoardType.SQUARE8, num_players=2)
        state.id = "g1"
        db._create_placeholder_game("g1", state)
        db._store_initial_state("g1", state)
    with closing(sqlite3.connect(broken)) as conn, conn:
        conn.execute(
            "ALTER TABLE game_initial_state RENAME COLUMN initial_state_json TO unexpected_col"
        )

    loop = tmp_path / "loop.db"
    loop.symlink_to(loop)

    rc = scan_canonical_phase_dbs.main(["--root", str(tmp_path)])
    assert rc == 2
    report = json.loads(capsys.readouterr().out)["databases"]
    assert report["ok_databases"] == [str(good)]
    assert report["input_errors"] == [str(broken), str(loop)]


@pytest.mark.parametrize("kind", ["missing", "file", "cyclic_symlink"])
def test_invalid_root_returns_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    if kind == "missing":
        root = tmp_path / "does_not_exist"
    elif kind == "file":
        root = tmp_path / "single.db"
        root.write_bytes(b"")
    else:
        root = tmp_path / "loop_dir"
        root.symlink_to(root)

    with pytest.raises(ValueError, match=r"root directory|not a directory|Cannot access"):
        scan_canonical_phase_dbs.scan_databases(root, "*.db", delete_bad_dbs=False)

    rc = scan_canonical_phase_dbs.main(["--root", str(root)])
    assert rc == 2
    assert str(root) in capsys.readouterr().err


@pytest.mark.parametrize(
    "kind",
    ["invalid_json", "missing_models_key", "models_not_list", "non_dict_entry", "broken_symlink", "directory"],
)
def test_malformed_or_unreadable_model_registry_returns_exit_2_without_deleting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    bad_db = tmp_path / "bad.db"
    _create_db_with_games(bad_db, ["b1"])
    model_path = tmp_path / "keep.pth"
    model_path.write_bytes(b"weights")

    registry = tmp_path / "registry.json"
    if kind == "invalid_json":
        registry.write_text("{not json", encoding="utf-8")
    elif kind == "missing_models_key":
        registry.write_text(json.dumps({"version": 1}), encoding="utf-8")
    elif kind == "models_not_list":
        registry.write_text(json.dumps({"models": "oops"}), encoding="utf-8")
    elif kind == "non_dict_entry":
        registry.write_text(
            json.dumps(
                {
                    "models": [
                        {"id": "m1", "path": str(model_path), "training_sources": [str(bad_db)]},
                        "corrupt-entry",
                    ]
                }
            ),
            encoding="utf-8",
        )
    elif kind == "broken_symlink":
        registry.symlink_to(tmp_path / "missing_target.json")
    else:
        registry.mkdir()

    with pytest.raises(ValueError):
        scan_canonical_phase_dbs.load_model_registry(registry)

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
    assert rc == 2
    assert model_path.read_bytes() == b"weights"
    assert str(registry) in capsys.readouterr().err


def test_absent_optional_model_registry_remains_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_registry = tmp_path / "models" / "registry.json"
    assert scan_canonical_phase_dbs.load_model_registry(missing_registry) == {"models": []}
    rc = scan_canonical_phase_dbs.main(["--root", str(tmp_path), "--model-registry", str(missing_registry)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["models"]["bad_model_count"] == 0


def test_scan_models_normalizes_paths_and_handles_string_training_sources(
    tmp_path: Path,
) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    bad_db = tmp_path / "bad.db"
    _create_db_with_games(bad_db, ["b1"])

    relative_with_dotdot = str(sub / ".." / "bad.db")
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "m_rel",
                        "path": str(tmp_path / "m_rel.pth"),
                        "training_sources": [relative_with_dotdot],
                    },
                    {
                        "id": "m_str",
                        "path": str(tmp_path / "m_str.pth"),
                        "training_sources": str(bad_db),
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    result = scan_canonical_phase_dbs.scan_models(
        registry, {str(bad_db)}, delete_bad_models=False
    )
    assert result["bad_model_count"] == 2
    assert {entry["id"] for entry in result["bad_models"]} == {"m_rel", "m_str"}


def test_delete_bad_models_keeps_non_exact_dotdot_and_string_matches(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    bad_db = tmp_path / "bad.db"
    _create_db_with_games(bad_db, ["b1"])

    dotdot_model = tmp_path / "m_dotdot.pth"
    dotdot_model.write_bytes(b"keep-dotdot")
    str_model = tmp_path / "m_str.pth"
    str_model.write_bytes(b"keep-str")
    exact_model = tmp_path / "m_exact.pth"
    exact_model.write_bytes(b"delete-exact")

    relative_with_dotdot = str(sub / ".." / "bad.db")
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "m_dotdot",
                        "path": str(dotdot_model),
                        "training_sources": [relative_with_dotdot],
                    },
                    {
                        "id": "m_str",
                        "path": str(str_model),
                        "training_sources": str(bad_db),
                    },
                    {
                        "id": "m_exact",
                        "path": str(exact_model),
                        "training_sources": [str(bad_db)],
                    },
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
    report = json.loads(capsys.readouterr().out)["models"]
    by_id = {entry["id"]: entry for entry in report["bad_models"]}
    assert set(by_id) == {"m_dotdot", "m_str", "m_exact"}

    assert by_id["m_dotdot"]["deleted"] is False
    assert "exact" in by_id["m_dotdot"]["delete_skipped_reason"].lower()
    assert dotdot_model.read_bytes() == b"keep-dotdot"

    assert by_id["m_str"]["deleted"] is False
    assert "string" in by_id["m_str"]["delete_skipped_reason"].lower()
    assert str_model.read_bytes() == b"keep-str"

    assert by_id["m_exact"]["deleted"] is True
    assert not exact_model.exists()


def test_path_keys_ignores_python310_runtime_error_on_symlink_loop(tmp_path: Path) -> None:
    sample = str(tmp_path / "loop.db")
    with patch.object(Path, "resolve", side_effect=RuntimeError("Symlink loop from loop.db")):
        keys = scan_canonical_phase_dbs._path_keys(sample)
    assert sample in keys
    assert os.path.normpath(os.path.abspath(sample)) in keys
