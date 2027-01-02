"""Exercise the training prefix check with synthetic replays only."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import validate_training_db as checker


def seed(path):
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
    with GameReplayDB(str(path)) as db:
        for game in ("first", "damaged", "ignored", "last"):
            db.store_game(game_id=game, initial_state=initial, final_state=state, moves=moves)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE games SET parity_status = 'quarantined' WHERE game_id = 'ignored'")
    return path


def damage(path, field, value):
    with closing(sqlite3.connect(path)) as conn, conn:
        if field == "move":
            conn.execute(
                "UPDATE game_moves SET move_json = ? WHERE game_id IN ('damaged', 'ignored') AND move_number = 2",
                (value,),
            )
        else:
            conn.execute(
                "UPDATE game_initial_state SET initial_state_json = ?, compressed = 0 "
                "WHERE game_id IN ('damaged', 'ignored')",
                (value,),
            )


@pytest.mark.parametrize("field", ["move", "initial_state"])
@pytest.mark.parametrize(
    "value",
    [
        '{"private_sentinel":',
        b"\xff",
        "[]",
        "null",
        "",
        "42",
        pytest.param("[" * (sys.getrecursionlimit() + 1), id="deep"),
    ],
)
def test_one_unreadable_game_does_not_end_the_scan(tmp_path, field, value):
    path = seed(tmp_path / "experimental_report #1%20.db")
    damage(path, field, value)
    report = checker.validate_training_db(str(path))
    assert not report["ok"]
    assert report["total_games"] == 4
    assert report["pass_count"] == 2
    assert report["quarantine_count"] == report["fail_count"] == 1
    (failure,) = report["failures_sample"]
    assert failure["game_id"] == "damaged"
    assert field in failure["reason"]
    assert "private_sentinel" not in json.dumps(report)


def test_unused_legacy_column_cannot_abort_normalized_checks(tmp_path):
    path = seed(tmp_path / "experimental_column.db")
    damage(path, "move", "{")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("ALTER TABLE games ADD COLUMN moves TEXT")
        conn.execute("UPDATE games SET moves=CAST(x'FF' AS TEXT) WHERE game_id='damaged'")
    report = checker.validate_training_db(str(path))
    assert report["pass_count"] == 2
    assert report["fail_count"] == report["quarantine_count"] == 1
    assert report["failure_reasons"] == {"unreadable_moves": 1}


@pytest.mark.parametrize("kind", ["gzip", "bad_text", "noncanonical", "overflow"])
def test_fix_only_marks_an_eligible_game_and_preserves_prior_parity(tmp_path, kind):
    path = seed(tmp_path / "experimental_mixed.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE games SET parity_status = 'passed' WHERE game_id = 'first'")
        if kind == "gzip":
            conn.execute(
                "UPDATE game_initial_state SET compressed=1, initial_state_json=x'1F8B' WHERE game_id='damaged'"
            )
        elif kind == "bad_text":
            conn.execute("UPDATE game_moves SET move_json=CAST(x'FF' AS TEXT) WHERE game_id='damaged'")
        elif kind == "overflow":
            conn.execute("UPDATE game_moves SET move_number=1e999 WHERE game_id='damaged' AND move_number=2")
        else:
            conn.execute("UPDATE game_moves SET phase='territory_processing' WHERE game_id='damaged' AND move_number=0")

    report = checker.validate_training_db(str(path), fix=True)
    assert not report["ok"]
    assert (report["pass_count"], report["fail_count"], report["quarantine_count"]) == (2, 1, 1)
    assert report["fixed_count"] == 1
    (failure,) = report["failures_sample"]
    assert failure["game_id"] == "damaged"
    if kind == "noncanonical":
        assert failure["reason"].startswith("noncanonical_history")
    else:
        assert failure["reason"].startswith("unreadable_")
    with closing(sqlite3.connect(path)) as conn:
        assert dict(conn.execute("SELECT game_id, parity_status FROM games")) == {
            "first": "passed",
            "damaged": "pending",
            "ignored": "quarantined",
            "last": "canonical_history_ok",
        }


@pytest.mark.parametrize(
    "value",
    [
        '{"excluded_from_training": true, "private_sentinel":',
        b"\xff",
        "[]",
        "null",
        "",
        pytest.param("[" * (sys.getrecursionlimit() + 1), id="deep"),
        pytest.param(None, id="invalid-text"),
    ],
)
def test_fix_skips_unreadable_exclusion_metadata_and_continues(tmp_path, value):
    path = seed(tmp_path / "experimental_metadata.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "UPDATE games SET metadata_json=COALESCE(?, CAST(x'FF' AS TEXT)) WHERE game_id IN ('damaged', 'ignored')",
            (value,),
        )
        conn.execute("UPDATE games SET metadata_json=NULL WHERE game_id='first'")

    report = checker.validate_training_db(str(path), fix=True)

    assert not report["ok"]
    assert report["failure_reasons"] == {"unreadable_metadata": 1}
    assert report["failures_sample"][0]["game_id"] == "damaged"
    assert report["quarantine_count"] == 1
    assert report["pass_count"] == report["fixed_count"] == 2
    assert "private_sentinel" not in json.dumps(report)
    with closing(sqlite3.connect(path)) as conn:
        assert dict(conn.execute("SELECT game_id, parity_status FROM games")) == {
            "first": "canonical_history_ok",
            "damaged": "pending",
            "ignored": "quarantined",
            "last": "canonical_history_ok",
        }


@pytest.mark.parametrize(
    "metadata",
    [
        '{"excluded_from_training": true}',
        b'{"excluded_from_training": "yes"}',
        '{"parity_status": "quarantined"}',
        '{"source": "legacy_quarantine"}',
    ],
)
def test_fix_respects_valid_exclusion_metadata(tmp_path, metadata):
    path = seed(tmp_path / "experimental_excluded.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE games SET metadata_json=? WHERE game_id='damaged'", (metadata,))
    report = checker.validate_training_db(str(path), fix=True)
    assert report["ok"]
    assert report["quarantine_count"] == 2
    assert report["pass_count"] == report["fixed_count"] == 2
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT parity_status FROM games WHERE game_id='damaged'").fetchone() == ("pending",)


def test_cli_json_reports_all_failures_even_when_the_sample_is_limited(tmp_path):
    path = seed(tmp_path / "experimental_limits.db")
    damage(path, "move", "{")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE game_initial_state SET initial_state_json='[]', compressed=0 WHERE game_id='last'")
    result = subprocess.run(
        [sys.executable, "-m", "scripts.validate_training_db", str(path), "--json", "--max-failures", "1"],
        cwd=Path(checker.__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert (report["pass_count"], report["fail_count"], report["quarantine_count"]) == (1, 2, 1)
    assert report["failure_reasons"] == {"unreadable_moves": 1, "unreadable_initial_state": 1}
    assert len(report["failures_sample"]) == 1
    assert not report["fix_applied"]


@pytest.mark.parametrize("kind", ["missing", "empty", "other", "text", "directory"])
def test_bad_file_reports_an_input_error_without_creating_or_replacing_it(tmp_path, capsys, kind):
    path = tmp_path / "experimental_not_replay.db"
    if kind == "other":
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE games(game_id TEXT, created_at TEXT)")
    elif kind == "empty":
        path.touch()
    elif kind == "text":
        path.write_bytes(b"not a database" * 100)
    elif kind == "directory":
        path.mkdir()
    before = path.read_bytes() if path.is_file() else None
    assert checker.main([str(path), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"]
    assert report["failure_reasons"] == {"open_or_schema_error": 1}
    assert not report["fix_applied"]
    if kind == "missing":
        assert not path.exists()
    elif kind == "directory":
        assert path.is_dir()
    else:
        assert path.read_bytes() == before


def test_standalone_cli_help_works_without_pythonpath() -> None:
    script = Path(checker.__file__).resolve()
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
    assert "--replay-moves" in proc.stdout


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--replay-moves", "0"],
        ["--replay-moves", "-3"],
        ["--max-failures", "-1"],
        ["--fix", "--fix-status", ""],
        ["--fix", "--fix-status", "   "],
    ],
)
def test_cli_rejects_invalid_args_with_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra_args: list[str]
) -> None:
    db = tmp_path / "unused.db"
    with pytest.raises(SystemExit) as exc:
        checker.main([str(db), *extra_args])
    assert exc.value.code == 2
    assert capsys.readouterr().err


@pytest.mark.parametrize(
    "kwargs",
    [
        {"replay_moves": 0},
        {"replay_moves": -2},
        {"replay_moves": True},
        {"max_failures": -1},
        {"max_failures": True},
        {"fix": True, "fix_status": ""},
        {"fix": True, "fix_status": "   "},
    ],
)
def test_validate_training_db_rejects_invalid_parameters(
    tmp_path: Path, kwargs: dict
) -> None:
    with pytest.raises(ValueError):
        checker.validate_training_db(str(tmp_path / "unused.db"), **kwargs)


def test_fix_reports_sqlite_write_error_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = seed(tmp_path / "experimental_fix_error.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            """
            CREATE TRIGGER block_parity_update
            BEFORE UPDATE OF parity_status ON games
            BEGIN
                SELECT RAISE(ABORT, 'simulated write failure');
            END
            """
        )

    rc = checker.main([str(path), "--fix", "--json"])
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["fix_applied"] is False
    assert report["fixed_count"] == 0
    assert report["failure_reasons"].get("fix_write_error") == 1


def test_fix_updates_parity_status_even_without_parity_checked_at_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = seed(tmp_path / "experimental_legacy_columns.db")
    real_fetch = checker._fetch_game_rows

    def _fetch_without_checked_at(db_path: str):
        rows, cols = real_fetch(db_path)
        return rows, cols - {"parity_checked_at"}

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            """
            CREATE TRIGGER forbid_checked_at_update
            BEFORE UPDATE OF parity_checked_at ON games
            BEGIN
                SELECT RAISE(ABORT, 'parity_checked_at should not be touched');
            END
            """
        )

    monkeypatch.setattr(checker, "_fetch_game_rows", _fetch_without_checked_at)
    report = checker.validate_training_db(str(path), fix=True)
    assert report["ok"] is True
    assert report["fix_applied"] is True
    assert report["fixed_count"] == 3
