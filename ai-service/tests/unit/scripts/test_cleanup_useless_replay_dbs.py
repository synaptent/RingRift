"""The report must prove a negative over the entire file, and never change it."""

import json
import sqlite3
import sys
from contextlib import closing
from unittest.mock import Mock

import pytest

from app.db.game_replay import SCHEMA_VERSION, GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import cleanup_useless_replay_dbs as cleanup


@pytest.fixture
def run(tmp_path, monkeypatch):
    summary = tmp_path / "summary.json"

    def invoke(paths, *options):
        assert all(path.parent == tmp_path for path in paths)
        monkeypatch.setattr(cleanup, "find_dbs", lambda: paths)
        monkeypatch.setattr(sys, "argv", ["cleanup", "--summary-json", str(summary), *options])
        before = {path: path.read_bytes() for path in paths if path.exists()}
        cleanup.main()
        assert {path: path.read_bytes() for path in paths if path.exists()} == before
        result = json.loads(summary.read_text())
        assert result["total_databases"] == len(result["databases"]) == len(paths)
        return result["databases"]

    return invoke


def replay(tmp_path, games=1, *, excluded=0, parity="pending"):
    path = tmp_path / "experimental ?# replay.db"
    with GameReplayDB(str(path), journal_mode="DELETE") as db, db._get_conn() as conn:
        conn.execute("ALTER TABLE games ADD COLUMN excluded_from_training INTEGER DEFAULT 0")
        conn.executemany(
            """INSERT INTO games (game_id, board_type, num_players, created_at, game_status,
                total_moves, total_turns, schema_version, excluded_from_training, parity_status)
                VALUES (?, 'square8', 2, ?, 'active', 0, 0, ?, ?, ?)""",
            [(str(i), str(i), SCHEMA_VERSION, excluded, parity) for i in range(games)],
        )
    return path


@pytest.mark.parametrize("excluded, parity", [(1, "pending"), (0, "non_canonical_history")])
def test_training_filters_do_not_hide_usable_replays(run, tmp_path, monkeypatch, excluded, parity):
    path = replay(tmp_path, excluded=excluded, parity=parity)
    classify = Mock(return_value=("good", ""))
    monkeypatch.setattr(cleanup, "classify_game_structure", classify)
    rows = run([path])
    assert rows[0]["total_games"] == rows[0]["games_inspected"] == 1
    assert rows[0]["marked_useless"] is False
    assert classify.call_args.args[1] == "0"


@pytest.mark.parametrize("reason", ["sample", "exception", "short query"])
def test_inconclusive_scan_preserves_every_game(run, tmp_path, monkeypatch, reason, capsys):
    path = replay(tmp_path, 2)
    classify = Mock(return_value=("mid_snapshot", ""))
    if reason == "exception":
        classify.side_effect = ValueError("cannot decode")
    if reason == "short query":
        query = GameReplayDB.query_games
        monkeypatch.setattr(GameReplayDB, "query_games", lambda db, **kw: query(db, **kw)[:1])
    monkeypatch.setattr(cleanup, "classify_game_structure", classify)
    limit = ["--limit-games-per-db", "1"] if reason == "sample" else []
    rows = run([path], *limit)
    assert rows[0]["total_games"] == 2
    assert rows[0]["games_inspected"] == classify.call_count
    assert rows[0]["marked_useless"] is False
    assert rows[0]["retained_reason"] in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["foreign", "mixed", "zero bytes"])
def test_does_not_initialize_unrelated_databases(run, tmp_path, monkeypatch, kind):
    path = replay(tmp_path, 0) if kind == "mixed" else tmp_path / "experimental_foreign.db"
    if kind == "zero bytes":
        path.touch()
    else:
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript("CREATE TABLE notes (body TEXT); INSERT INTO notes VALUES ('keep');")
    original = path.read_bytes()
    constructor = Mock(wraps=GameReplayDB)
    monkeypatch.setattr(cleanup, "GameReplayDB", constructor)
    rows = run([path])
    constructor.assert_not_called()
    assert path.read_bytes() == original
    assert rows[0]["marked_useless"] is False
    assert rows[0]["retained_reason"]


def test_unreadable_file_is_reported_and_does_not_hide_next_file(run, tmp_path):
    broken = tmp_path / "experimental_broken.db"
    broken.write_bytes(b"unreadable")
    empty = replay(tmp_path, 0)
    rows = run([broken, empty])
    assert rows[0]["marked_useless"] is False
    assert rows[0]["retained_reason"]
    assert rows[1]["marked_useless"] is True


@pytest.mark.parametrize("games", [0, 2])
def test_complete_negative_is_reported_and_kept(run, tmp_path, monkeypatch, games):
    path = replay(tmp_path, games)
    monkeypatch.setattr(cleanup, "classify_game_structure", lambda *_: ("mid_snapshot", ""))
    rows = run([path])
    assert rows[0]["marked_useless"] is True
    assert "retained_reason" not in rows[0]
    assert rows[0]["total_games"] == rows[0]["games_inspected"] == games


def test_good_first_game_settles_retention_without_claiming_full_inspection(run, tmp_path, monkeypatch):
    path = replay(tmp_path, 3)
    monkeypatch.setattr(cleanup, "classify_game_structure", lambda *_: ("good", ""))
    rows = run([path])
    assert rows[0]["total_games"] == 3
    assert rows[0]["games_inspected"] == 1
    assert "retained_reason" not in rows[0]


def test_missing_start_does_not_trigger_migration(run, tmp_path):
    path = replay(tmp_path)
    original = path.read_bytes()
    rows = run([path])
    assert rows[0]["structure_counts"] == {"invalid": 1}
    assert rows[0]["retained_reason"]
    assert path.read_bytes() == original


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_uncheckpointed_sidecar_disqualifies_an_empty_archive(run, tmp_path, suffix):
    path = replay(tmp_path, 0)
    sidecar = path.with_name(path.name + suffix)
    sidecar.write_bytes(b"pending")
    rows = run([path])
    assert "pending writes" in rows[0]["retained_reason"]
    assert sidecar.read_bytes() == b"pending"


def test_invalid_limit_rejected_before_discovery(run, tmp_path):
    with pytest.raises(SystemExit) as error:
        run([tmp_path / "unused.db"], "--limit-games-per-db", "-1")
    assert error.value.code == 2


def test_query_failure_aborts(run, tmp_path, monkeypatch):
    path = replay(tmp_path)
    monkeypatch.setattr(GameReplayDB, "query_games", Mock(side_effect=sqlite3.OperationalError("read error")))
    with pytest.raises(sqlite3.OperationalError, match="read error"):
        run([path])
    assert not (tmp_path / "summary.json").exists()


def test_archive_over_memory_bound_never_becomes_a_prefix_decision(run, tmp_path, monkeypatch):
    path = replay(tmp_path)
    monkeypatch.setattr(cleanup, "_replay_inventory", lambda _: (1_000_001, None))
    query = Mock(side_effect=AssertionError("do not load a truncated population"))
    monkeypatch.setattr(GameReplayDB, "query_games", query)
    rows = run([path])
    assert rows[0]["total_games"] == 1_000_001
    assert rows[0]["games_inspected"] == 0
    assert rows[0]["retained_reason"]
    query.assert_not_called()


def test_full_scan_reports_unfiltered_metadata(run, tmp_path, monkeypatch):
    path = replay(tmp_path, 2, excluded=1)
    monkeypatch.setattr(cleanup, "classify_game_structure", lambda *_: ("mid_snapshot", ""))
    rows = run([path], "--limit-games-per-db", "2")
    assert rows[0]["marked_useless"] is True
    assert rows[0]["board_type_counts"] == {"square8": 2}
    assert rows[0]["num_players_counts"] == {"2": 2}
    assert rows[0]["structure_counts"] == {"mid_snapshot": 2}


def test_discovery_stays_below_unlinked_search_roots(tmp_path, monkeypatch, capsys):
    root = tmp_path / "checkout"
    games = root / "data" / "games"
    games.mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    (outside / "data" / "games").mkdir(parents=True)
    (outside / "data" / "games" / "not_a_target.db").touch()
    foreign = outside / "other.db"
    foreign.touch()
    own = games / "mine.db"
    own.touch()
    (games / "backup").symlink_to(outside, target_is_directory=True)
    (games / "alias.db").symlink_to(foreign)
    (root / "ai-service").symlink_to(outside, target_is_directory=True)
    linked_checkout = tmp_path / "current"
    linked_checkout.symlink_to(root, target_is_directory=True)
    monkeypatch.setattr(cleanup, "REPO_ROOT", linked_checkout)
    assert cleanup.find_dbs() == [own.resolve()]
    assert "ai-service" in capsys.readouterr().out


def test_aliased_file_is_not_judged(run, tmp_path):
    path = replay(tmp_path, 0)
    (tmp_path / "also_used_here").hardlink_to(path)
    rows = run([path])
    assert not rows[0]["marked_useless"]
    assert rows[0]["retained_reason"]


@pytest.mark.parametrize(
    "remaining, recorded",
    [
        ("INSERT INTO game_moves VALUES ('0', 1)", True),
        ("INSERT INTO game_history_entries VALUES ('0', 0)", True),
        ("INSERT INTO game_state_snapshots VALUES ('0', 4)", True),
        ("INSERT INTO game_choices VALUES ('0', 2)", True),
        ("INSERT INTO game_moves VALUES ('another game', 1)", False),
        (None, False),
    ],
)
def test_a_game_that_lost_only_its_first_move_is_not_useless(run, tmp_path, monkeypatch, remaining, recorded):
    path = replay(tmp_path)
    with closing(sqlite3.connect(path)) as conn, conn:
        for table in ("game_moves", "game_history_entries", "game_state_snapshots", "game_choices"):
            conn.execute(f"DROP TABLE {table}")
            conn.execute(f"CREATE TABLE {table} (game_id TEXT, move_number INTEGER)")
        if remaining:
            conn.execute(remaining)
    monkeypatch.setattr(cleanup, "classify_game_structure", lambda *_: ("internal_inconsistent", ""))
    rows = run([path])
    assert rows[0]["marked_useless"] is not recorded
    assert rows[0].get("retained_reason") == ("part of 0 is still recorded" if recorded else None)


def test_delete_option_is_gone(run, tmp_path):
    with pytest.raises(SystemExit) as error:
        run([replay(tmp_path, 0)], "--delete")
    assert error.value.code == 2


@pytest.mark.parametrize("mode", ["DELETE", "WAL"])
def test_a_program_can_save_its_first_game_after_the_report(run, tmp_path, mode):
    path = tmp_path / "new.db"
    db = GameReplayDB(str(path), journal_mode=mode)  # Holds no connection between calls.
    run([path])
    start = state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    moves = []
    for _ in range(8):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        moves.append(
            legal[0]
            if legal
            else GameEngine.synthesize_bookkeeping_move(
                GameEngine.get_phase_requirement(state, state.current_player), state
            )
        )
        state = GameEngine.apply_move(state, moves[-1])
    db.store_game("first", start, state, moves)
    db.close()
    with GameReplayDB(str(path)) as reopened:
        assert len(reopened.get_moves("first")) == 8


def test_empty_discovery_still_writes_summary_json(run, capsys):
    rows = run([])
    assert rows == []
    assert "No GameReplayDB databases found." in capsys.readouterr().out


def test_directory_summary_json_rejected_before_discovery(tmp_path, monkeypatch, capsys):
    summary_dir = tmp_path / "existing_dir"
    summary_dir.mkdir()
    find_dbs = Mock(side_effect=AssertionError("find_dbs must not run when --summary-json is a directory"))
    monkeypatch.setattr(cleanup, "find_dbs", find_dbs)
    monkeypatch.setattr(sys, "argv", ["cleanup", "--summary-json", str(summary_dir)])
    with pytest.raises(SystemExit) as error:
        cleanup.main()
    assert error.value.code == 2
    assert "directory" in capsys.readouterr().err.lower()
    find_dbs.assert_not_called()
