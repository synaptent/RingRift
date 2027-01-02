"""Exercise the replay inspector against temporary SQLite files only."""

import json
import sqlite3
import sys
from contextlib import closing

import pytest

from app.db.game_replay import SCHEMA_VERSION, GameReplayDB
from scripts import inspect_replay_db as inspector


@pytest.fixture
def replay(tmp_path):
    path = tmp_path / "experimental ?# replay.db"
    with GameReplayDB(str(path), journal_mode="DELETE") as db, db._get_conn() as conn:
        conn.executemany(
            """INSERT INTO games (game_id, board_type, num_players, created_at,
                game_status, total_moves, total_turns, schema_version)
                VALUES (?, ?, 2, ?, 'active', 0, 0, ?)""",
            [("hex", "hex8", "2", SCHEMA_VERSION), ("square", "square8", "1", SCHEMA_VERSION)],
        )
    return path


@pytest.fixture
def inspect(monkeypatch, capsys):
    def run(path, *args):
        monkeypatch.setattr(sys, "argv", ["inspect", "--db", str(path), *args])
        inspector.main()
        return capsys.readouterr().out

    return run


def test_list_does_not_change_journal_mode_or_migrate(replay, inspect):
    before = replay.read_bytes()
    assert "Total listed: 2" in inspect(replay)
    assert replay.read_bytes() == before


def test_stats_and_json_are_one_document(replay, inspect):
    report = json.loads(inspect(replay, "--json", "--stats", "--limit", "1"))
    assert report["stats"]["total_games"] == 2
    assert report["stats"]["games_by_board_type"] == {"hex8": 1, "square8": 1}
    assert report["total_listed"] == len(report["games"]) == 1
    text = inspect(replay, "--stats")
    assert "Total games:   2" in text
    assert "Total listed: 2" in text


def test_hex8_filter_and_uninvented_initial_state(replay, inspect):
    report = json.loads(inspect(replay, "--json", "--board-type", "hex8", "--classify-structure"))
    assert report["filters"]["board_type"] == "hex8"
    assert [row["game_id"] for row in report["games"]] == ["hex"]
    assert "stats" not in report
    assert report["structure"] == {"hex": "invalid"}


def test_no_initial_state_is_not_a_good_record(replay, inspect):
    report = json.loads(inspect(replay, "--json", "--classify-structure"))
    assert report["structure"] == {"hex": "invalid", "square": "invalid"}


def test_committed_wal_visible_and_stats_match_listing(replay, inspect, monkeypatch):
    with closing(sqlite3.connect(replay)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute("DELETE FROM games WHERE game_id = 'square'")
        writer.commit()
        original = GameReplayDB.get_stats

        def concurrent_commit(db):
            stats = original(db)
            writer.execute("DELETE FROM games WHERE game_id = 'hex'")
            writer.commit()
            return stats

        monkeypatch.setattr(GameReplayDB, "get_stats", concurrent_commit)
        output = inspect(replay, "--stats")
        assert "Total games:   1" in output
        assert "Total listed: 1" in output
        assert "hex8" in output
        assert json.loads(inspect(replay, "--json"))["total_listed"] == 0


def test_old_database_lists_without_adding_schema(tmp_path, inspect):
    path = tmp_path / "legacy_replay.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE games (game_id TEXT, created_at TEXT, board_type TEXT,
                game_status TEXT, termination_reason TEXT);
            CREATE TABLE game_moves (game_id TEXT);
            INSERT INTO games VALUES ('old', '1', 'hexagonal', 'active', NULL);
        """)
    before = path.read_bytes()
    result = json.loads(inspect(path, "--json", "--stats", "--board-type", "hexagonal"))
    assert result["stats"]["schema_version"] == 1
    assert result["games"][0]["game_id"] == "old"
    assert path.read_bytes() == before


def test_future_schema_still_refused(replay, inspect):
    with closing(sqlite3.connect(replay)) as conn, conn:
        conn.execute("UPDATE schema_metadata SET value = ? WHERE key='schema_version'", (SCHEMA_VERSION + 1,))
    before = replay.read_bytes()
    with pytest.raises(SystemExit, match="newer than"):
        inspect(replay)
    assert replay.read_bytes() == before


def test_inspection_closes_the_reader_even_on_failure(replay):
    with (
        pytest.raises(sqlite3.OperationalError, match="readonly"),
        GameReplayDB(str(replay), read_only=True) as db,
        db._get_conn() as conn,
    ):
        conn.execute("DELETE FROM games")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")
    db.close()


def test_empty_input_is_refused_without_initializing(tmp_path, inspect):
    path = tmp_path / "experimental_empty.db"
    path.touch()
    with pytest.raises(SystemExit, match="empty database"):
        inspect(path)
    assert path.read_bytes() == b""


@pytest.mark.parametrize("output", [(), ("--json",)])
def test_unsupported_stats_keys_fail_before_output(tmp_path, inspect, capsys, output):
    path = tmp_path / "legacy_missing_board.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE games (game_id TEXT, created_at TEXT, board_type TEXT,
                game_status TEXT, termination_reason TEXT);
            CREATE TABLE game_moves (game_id TEXT);
            INSERT INTO games VALUES ('old', '1', 'square8', 'active', NULL);
            INSERT INTO games VALUES ('missing', '2', NULL, 'active', NULL);
        """)
    with pytest.raises(SystemExit, match="games_by_board_type"):
        inspect(path, "--stats", *output)
    assert capsys.readouterr().out == ""
    assert json.loads(inspect(path, "--json"))["total_listed"] == 2


def test_direct_cli_invocation_without_pythonpath():
    """Running python scripts/inspect_replay_db.py directly without PYTHONPATH must succeed."""
    import os
    import subprocess
    from pathlib import Path

    ai_service_root = Path(inspector.__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "scripts/inspect_replay_db.py", "--help"],
        cwd=ai_service_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "bad_args",
    [
        ("--limit", "-1"),
        ("--offset", "-1"),
        ("--min-moves", "-1"),
        ("--max-moves", "-1"),
        ("--min-moves", "10", "--max-moves", "5"),
        ("--winner", "0"),
        ("--winner", "-1"),
    ],
)
def test_invalid_cli_ranges_exit_code_2(replay, inspect, bad_args):
    with pytest.raises(SystemExit) as exc_info:
        inspect(replay, *bad_args)
    assert exc_info.value.code == 2


def test_directory_db_path_rejected_cleanly(tmp_path, inspect, capsys):
    db_dir = tmp_path / "not_a_db"
    db_dir.mkdir()
    with pytest.raises(SystemExit) as exc_info:
        inspect(db_dir)
    assert exc_info.value.code == 2
    assert "directory" in capsys.readouterr().err.lower()
