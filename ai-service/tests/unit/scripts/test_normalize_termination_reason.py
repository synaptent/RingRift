"""Exercise the offline replay DB normalizer with legacy and current endings."""

import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from scripts import normalize_termination_reason as normalize


@pytest.mark.parametrize(
    "outcome", ["lps", "stalemate", "ring_elimination", "territory", "draw", "timeout", "resignation"]
)
def test_completed_outcomes_keep_their_distinct_meaning(outcome):
    assert normalize.normalize_value(f"status:completed:{outcome}") == outcome
    assert normalize.normalize_value(outcome) == outcome


@pytest.mark.parametrize("raw", ["status:completed:elimination", "elimination"])
def test_old_elimination_alias(raw):
    assert normalize.normalize_value(raw) == "ring_elimination"


@pytest.mark.parametrize(
    "raw",
    [
        "last_player_standing",
        "territory_control",
        "abandonment",
        "status:interrupted:timeout",
        "status:completed:unknown",
        "status:completed:custom:lps",
        "status:completed:stalemate:extra",
        "",
        None,
    ],
)
def test_leave_explicit_database_outcomes_and_unrecognized_values_alone(raw):
    assert normalize.normalize_value(raw) == raw


def _rows(path):
    with closing(sqlite3.connect(path)) as conn:
        return [row[0] for row in conn.execute("SELECT termination_reason FROM games ORDER BY rowid")]


def _seed(path, rows):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE games (termination_reason TEXT COLLATE NOCASE)")
        conn.executemany("INSERT INTO games VALUES (?)", [(v,) for v in rows])


def test_preview_apply_and_repeat_do_not_rewrite_similar_unknown_values(tmp_path):
    path = tmp_path / "synthetic.db"
    unchanged = ["status:completed:LPS", "draw", "territory_control", "last_player_standing", "abandonment", None]
    old = [
        "status:completed:lps",
        "status:completed:stalemate",
        "status:completed:stalemate",
        "status:completed:ring_elimination",
    ]
    _seed(path, old + unchanged)
    preview = normalize.normalize_db(str(path), dry_run=True)
    assert _rows(path) == old + unchanged
    assert preview["updated"] == 4
    assert preview["updates"]["status:completed:stalemate"]["count"] == 2
    assert preview["already_canonical"] == 4
    assert preview["unknown"] == 2
    result = normalize.normalize_db(str(path))
    assert result["updates"] == preview["updates"]
    assert result["after"]["stalemate"] == 2
    assert _rows(path) == ["lps", "stalemate", "stalemate", "ring_elimination", *unchanged]
    again = normalize.normalize_db(str(path))
    assert (again["updated"], again["already_canonical"], again["unknown"]) == (0, 8, 2)


def test_cli_does_not_report_unknown_rows_as_all_canonical(tmp_path):
    path = tmp_path / "synthetic.db"
    _seed(path, ["status:completed:unknown", "lps"])
    result = subprocess.run(
        [sys.executable, "-I", normalize.__file__, "--dry-run", str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert "all 1 already canonical" not in result.stdout
    assert "Unknown values: 1" in result.stdout


@pytest.mark.parametrize("options", [[], ["--dry-run"]])
def test_empty_file_cannot_discard_a_sibling_wal_or_hide_other_databases(tmp_path, options):
    empty = tmp_path / "empty.db"
    empty.touch()
    wal = tmp_path / "empty.db-wal"
    source = tmp_path / "source.db"
    _seed(source, ["lps"])
    with closing(sqlite3.connect(source)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("INSERT INTO games VALUES ('only in WAL')")
        conn.commit()
        original = (tmp_path / "source.db-wal").read_bytes()
        assert original
        wal.write_bytes(original)

    good = tmp_path / "valid ?# file.db"
    _seed(good, ["status:completed:stalemate"])
    result = subprocess.run(
        [sys.executable, "-I", normalize.__file__, *options, str(empty), str(good)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert wal.read_bytes() == original
    assert empty.stat().st_size == 0
    assert result.returncode == 1
    assert str(empty) in result.stdout + result.stderr
    assert "Updated: 1" in result.stdout
    assert _rows(good) == (["status:completed:stalemate"] if options else ["stalemate"])


def test_failed_update_rolls_back_the_whole_database(tmp_path):
    path = tmp_path / "synthetic.db"
    original = ["status:completed:elimination", "status:completed:stalemate"]
    _seed(path, original)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TRIGGER refuse BEFORE UPDATE ON games WHEN new.termination_reason='stalemate' "
            "BEGIN SELECT RAISE(ABORT,'cannot update'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="cannot update"):
        normalize.normalize_db(str(path))
    assert _rows(path) == original


def test_preview_sees_committed_wal_and_checkpointed_copy(tmp_path):
    source = tmp_path / "source.db"
    copy = tmp_path / "offline.db"
    _seed(source, ["status:completed:draw"])
    with closing(sqlite3.connect(source)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("INSERT INTO games VALUES ('status:completed:ring_elimination')")
        conn.commit()
        assert normalize.normalize_db(str(source), dry_run=True)["updated"] == 2
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    shutil.copyfile(source, copy)
    assert normalize.normalize_db(str(copy), dry_run=True)["updated"] == 2
    assert _rows(copy) == ["status:completed:draw", "status:completed:ring_elimination"]
