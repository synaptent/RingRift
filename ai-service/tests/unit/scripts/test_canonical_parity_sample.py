"""Synthetic checks for the canonical sample and its filtered parity subprocess."""

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import (
    check_ts_python_replay_parity as parity,
    run_canonical_guards as guards,
)


@pytest.fixture
def games(tmp_path):
    path = tmp_path / "experimental_sample.db"
    initial = state = create_initial_state(BoardType.SQUARE8, num_players=2)
    moves = []
    for _ in range(5):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        move = (
            legal[0]
            if legal
            else GameEngine.synthesize_bookkeeping_move(
                GameEngine.get_phase_requirement(state, state.current_player), state
            )
        )
        moves.append(move)
        state = GameEngine.apply_move(state, move)
    with GameReplayDB(str(path)) as db:
        for name in ("game-1", "#two\nlines"):
            db.store_game(name, initial, state, moves)
    return path


@pytest.fixture
def compare(monkeypatch):
    checked = []

    def clean(path, game_id, **kwargs):
        checked.append(game_id)
        return parity.GameParityResult(str(path), game_id, "good", None, 5, 5, None, None, None)

    monkeypatch.setattr(parity, "check_game_parity", clean)
    monkeypatch.setitem(sys.modules, "app.distributed.event_helpers", None)
    monkeypatch.setitem(sys.modules, "app.coordination.event_router", None)
    return checked


@pytest.fixture
def large_sample(tmp_path):
    # Only exercise selection. All replays stop at the comparison double.
    path = tmp_path / "experimental_large.db"
    with GameReplayDB(str(path)) as db, db._get_conn() as conn:
        conn.execute("""
            WITH RECURSIVE seq(i) AS (VALUES(0) UNION ALL SELECT i+1 FROM seq WHERE i<100000)
            INSERT INTO games (game_id, board_type, num_players, created_at, game_status,
                               total_moves, total_turns, schema_version)
            SELECT printf('id-%06d', i), 'square8', 2, printf('%06d', i/3),
                   'active', 0, 0, 18 FROM seq
        """)
        conn.commit()
    return path


def test_unlimited_reaches_every_eligible_game(monkeypatch, large_sample, compare):
    code, summary = invoke(monkeypatch, large_sample)
    assert code == 0
    assert summary["total_games_checked"] == len(compare) == len(set(compare)) == 100001


def test_older_selected_games_are_not_hidden_by_newer_games(monkeypatch, large_sample, compare):
    args = [arg for i in range(3) for arg in ("--include-game-id", f"id-{i:06d}")]
    code, summary = invoke(monkeypatch, large_sample, *args)
    assert set(compare) == {"id-000000", "id-000001", "id-000002"}
    assert code == 0 and summary["passed_canonical_parity_gate"]


def test_limit_follows_exclusions_and_selection(tmp_path):
    path = tmp_path / "experimental_filtered.db"
    with GameReplayDB(str(path)) as db, db._get_conn() as conn:
        assert db.query_replay_ids() == []
        conn.execute("ALTER TABLE games ADD COLUMN excluded_from_training INTEGER")
        conn.executemany(
            """INSERT INTO games (game_id, board_type, num_players, created_at, game_status,
                                 total_moves, total_turns, schema_version, excluded_from_training, parity_status)
               VALUES (?, 'square8', 2, ?, 'active', 0, 0, 18, ?, ?)""",
            [
                ("excluded", "5", 1, None),
                ("legacy", "4", 0, "non_canonical_history"),
                ("unselected", "3", None, "passed"),
                ("newer", "2", 0, None),
                ("older", "1", None, None),
            ],
        )
    with GameReplayDB(str(path)) as db:
        assert db.query_replay_ids() == ["unselected", "newer", "older"]
        assert db.query_replay_ids(limit=1) == ["unselected"]
        selected = {"older", "excluded", "newer", "legacy"}
        assert db.query_replay_ids(selected=selected, limit=1) == ["newer"]
        assert db.query_replay_ids(selected=selected, limit=5) == ["newer", "older"]
        assert db.query_replay_ids(selected=set()) == []
        assert [row["game_id"] for row in db.query_games()] == db.query_replay_ids()
        assert len(db.query_games(exclude_non_canonical=False, exclude_training_excluded=False)) == 5


def invoke(monkeypatch, db, *extra):
    report = db.with_suffix(".json")
    argv = ["checker", "--db", str(db), "--compact", "--summary-json", str(report), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        parity.main()
    except SystemExit as exc:
        code = exc.code
    else:
        code = 0
    return code, json.loads(report.read_text()) if report.exists() else None


@pytest.fixture
def discovery(monkeypatch, tmp_path):
    # Never let the CLI discover files in the checkout.
    monkeypatch.setattr(parity, "REPO_ROOT", tmp_path)
    first = tmp_path / "data/games"
    first.mkdir(parents=True)
    other = first / "jobs #1?100%.db"
    with closing(sqlite3.connect(other)) as db:
        db.execute("CREATE TABLE jobs(id INTEGER)")

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["checker", "--compact", *map(str, args)])
        try:
            parity.main()
        except SystemExit as end:
            return end.code
        return 0

    return other, run


@pytest.mark.parametrize("trace", [False, True])
def test_discovery_skips_unrelated_databases_before_migration(discovery, games, compare, monkeypatch, trace):
    other, run = discovery
    original = other.read_bytes()
    path = games.parent / "ai-service/logs/cmaes/nested/experimental_game.db"
    path.parent.mkdir(parents=True)
    path.symlink_to(games)
    report = games.parent / "report.json"
    traced = []

    def run_trace(db, game, **kwargs):
        traced.append((db.resolve(), game))
        return True

    monkeypatch.setattr(parity, "trace_game", run_trace)
    if trace:
        assert run("--trace-game", "game-1") == 0
        assert traced == [(games, "game-1")] and not compare
    else:
        assert run("--summary-json", report) == 0
        summary = json.loads(report.read_text())
        assert summary["total_databases"] == 1
        assert summary["total_games_checked"] == len(compare) == 2
    assert other.read_bytes() == original
    assert list(other.parent.iterdir()) == [other]


def test_discovery_with_no_replays_does_not_create_one(discovery, compare):
    other, run = discovery
    original = other.read_bytes()
    assert run("--mode", "legacy") == 1
    assert other.read_bytes() == original and not compare


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
def test_discovery_protects_skipped_files_before_filtering(discovery, compare, capsys, suffix):
    other, run = discovery
    assert run("--summary-json", str(other) + suffix) == 2
    assert "must be separate" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["partial", "orphan", "view", "empty", "corrupt"])
def test_discovery_does_not_hide_an_unreadable_candidate(discovery, games, compare, capsys, kind):
    other, run = discovery
    other.with_name("experimental_valid.db").symlink_to(games)
    path = other.with_name("experimental_damaged.db")
    if kind in {"partial", "orphan", "view"}:
        with closing(sqlite3.connect(path)) as db:
            db.execute(
                {
                    "partial": "CREATE TABLE games(game_id TEXT, board_type TEXT, num_players INTEGER)",
                    "orphan": "CREATE TABLE game_moves(game_id TEXT)",
                    "view": "CREATE VIEW games AS SELECT 1 AS game_id",
                }[kind]
            )
    else:
        path.write_bytes(b"" if kind == "empty" else b"not a database")
    original = path.read_bytes()
    assert run() == 2
    assert str(path) in capsys.readouterr().err
    assert path.read_bytes() == original


@pytest.mark.parametrize("option", ["--db", "--json", "--trace-game"])
def test_empty_selector_never_expands_to_a_sweep(monkeypatch, games, compare, capsys, option):
    discovered = []

    def discover(path):
        discovered.append(path)
        return [games]

    monkeypatch.setattr(parity, "find_dbs", discover)
    monkeypatch.setattr(sys, "argv", ["checker", option, ""])
    with pytest.raises(SystemExit) as end:
        parity.main()
    assert end.value.code == 2 and option in capsys.readouterr().err
    assert discovered == compare == []


@pytest.mark.parametrize("option", ["--db", "--json"])
def test_directory_is_not_a_replay_input(monkeypatch, tmp_path, capsys, option):
    monkeypatch.setattr(sys, "argv", ["checker", option, str(tmp_path)])
    with pytest.raises(SystemExit) as end:
        parity.main()
    assert end.value.code == 2 and f"{option}: expected an existing file" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [[], ["--mode", "legacy"], ["--trace-game", "lost"]])
def test_missing_database_never_creates_a_replay(monkeypatch, tmp_path, compare, extra):
    missing = tmp_path / "missing" / "experimental_typo.db"
    code, report = invoke(monkeypatch, missing, *extra)
    assert not missing.parent.exists()
    assert code == 2 and report is None and not compare


def test_unrelated_database_is_not_migrated(monkeypatch, tmp_path, compare):
    path = tmp_path / "jobs.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE jobs(id INTEGER)")
    original = path.read_bytes()
    code, report = invoke(monkeypatch, path)
    assert path.read_bytes() == original
    assert code == 2 and report is None and not compare


def test_checkpointed_wal_copy_without_sidecars_can_be_checked(monkeypatch, games, compare):
    # A closed database can be copied without the empty WAL and shared memory.
    with closing(sqlite3.connect(games)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
    copy = games.with_name("experimental_copy.db")
    copy.write_bytes(games.read_bytes())
    code, report = invoke(monkeypatch, copy)
    assert code == 0 and report["passed_canonical_parity_gate"] and len(compare) == 2


def test_literal_relative_replay_path_still_works(monkeypatch, games, compare):
    monkeypatch.chdir(games.parent)
    alias = Path("experimental #1?100%.db")
    alias.symlink_to(games)
    code, report = invoke(monkeypatch, alias)
    assert code == 0 and report["passed_canonical_parity_gate"] and len(compare) == 2


def test_missing_trace_is_an_error_but_a_later_database_can_match(monkeypatch, tmp_path, games, compare, capsys):
    first = tmp_path / "experimental_empty.db"
    with GameReplayDB(str(first)):
        pass
    traced = []
    monkeypatch.setattr(parity, "find_dbs", lambda path: [first, games])

    def record_trace(path, game, **kwargs):
        traced.append((path, game))
        return True

    monkeypatch.setattr(parity, "trace_game", record_trace)
    monkeypatch.setattr(sys, "argv", ["checker", "--trace-game", "game-1"])
    parity.main()
    assert traced == [(games, "game-1")] and not compare
    monkeypatch.setattr(sys, "argv", ["checker", "--trace-game", "lost"])
    with pytest.raises(SystemExit) as end:
        parity.main()
    message = capsys.readouterr().err
    assert end.value.code == 1 and "lost" in message and "2 databases" in message
    assert len(traced) == 1 and not compare


@pytest.mark.parametrize("mode", ["canonical", "legacy"])
def test_partial_match_is_never_a_canonical_pass(monkeypatch, games, compare, mode):
    code, summary = invoke(
        monkeypatch, games, "--mode", mode, "--include-game-id", "game-1", "--include-game-id", "game-10"
    )
    assert compare == ["game-1"]
    assert summary["filtered_game_ids_missing_sample"] == ["game-10"]
    assert not summary["passed_canonical_parity_gate"]
    assert code == (1 if mode == "canonical" else 0)


def test_limit_cannot_hide_an_unchecked_requested_game(monkeypatch, games, compare):
    code, summary = invoke(
        monkeypatch,
        games,
        "--include-game-id",
        "game-1",
        "--include-game-id",
        "#two\nlines",
        "--limit-games-per-db",
        "1",
    )
    assert len(compare) == summary["filtered_game_ids_missing_count"] == 1
    assert not summary["passed_canonical_parity_gate"]
    assert code == 1


@pytest.mark.parametrize("file", ["[]", '{"game_ids":[]}', "# comments only\n", None])
def test_empty_selection_does_not_expand_to_the_entire_database(monkeypatch, games, compare, file):
    if file is None:
        args = ["--include-game-id", " "]
    else:
        path = games.with_name("ids.txt" if file.startswith("#") else "ids.json")
        path.write_text(file)
        args = ["--include-game-ids-file", str(path)]
    assert invoke(monkeypatch, games, *args) == (2, None)
    assert not compare


@pytest.mark.parametrize("invalid", [" game-1 ", "", " ", None, 7, False, [], {}])
def test_invalid_json_id_cannot_hide_behind_a_valid_selection(monkeypatch, games, compare, invalid):
    path = games.with_name("ids.json")
    path.write_text(json.dumps({"game_ids": ["game-1", invalid]}))
    assert invoke(monkeypatch, games, "--include-game-ids-file", str(path)) == (2, None)
    assert not compare


@pytest.mark.parametrize("invalid", [" game-1", "game-1 ", ""])
def test_repeated_ids_must_be_exact(monkeypatch, games, compare, invalid):
    args = ["--include-game-id", "game-1", "--include-game-id", invalid]
    assert invoke(monkeypatch, games, *args) == (2, None)
    assert not compare


def test_text_filter_keeps_line_based_conventions(monkeypatch, games, compare):
    path = games.with_name("ids.txt")
    path.write_text(" # comment\n\n  game-1 \ngame-1\n")
    code, summary = invoke(monkeypatch, games, "--include-game-ids-file", str(path))
    assert code == 0 and summary["passed_canonical_parity_gate"]
    assert compare == ["game-1"]


@pytest.mark.parametrize("filtered", [True, False])
def test_unfiltered_and_duplicate_id_requests_still_pass(monkeypatch, games, compare, filtered):
    args = ["--include-game-id", "game-1"] * 2 if filtered else []
    code, summary = invoke(monkeypatch, games, *args)
    assert code == 0 and summary["passed_canonical_parity_gate"]
    assert len(compare) == summary["total_games_checked"] == (1 if filtered else 2)


@pytest.fixture
def guard(monkeypatch, games):
    monkeypatch.setattr(guards, "_canonical_db_paths", lambda: [games])
    monkeypatch.setattr(guards, "run_history_validator", lambda: True)
    monkeypatch.setattr(guards, "run_invariant_soak", lambda **kwargs: True)

    def check(code, report):
        def run(cmd, **kwargs):
            if report is not None:
                target = Path(cmd[cmd.index("--summary-json") + 1])
                target.write_text(report if isinstance(report, str) else json.dumps(report))
            return SimpleNamespace(returncode=code, stdout="", stderr="")

        monkeypatch.setattr(guards.subprocess, "run", run)
        return guards.main([])

    return check


CLEAN = {
    "total_databases": 1,
    "total_games_checked": 2,
    "filtered_game_ids_count": 2,
    "filtered_game_ids_found_count": 2,
    "filtered_game_ids_missing_count": 0,
    "games_with_semantic_divergence": 0,
    "games_with_structural_issues": 0,
    "games_with_non_canonical_history": 0,
    "games_with_end_of_game_only_divergence": 0,
    "games_with_anm_warning_only": 0,
    "passed_canonical_parity_gate": True,
}


@pytest.mark.parametrize(
    ("status", "report"),
    [
        (9, None),
        (9, CLEAN),
        (0, None),
        (0, "{"),
        (0, []),
        (0, {}),
        (0, {**CLEAN, "passed_canonical_parity_gate": False}),
        (0, {**CLEAN, "passed_canonical_parity_gate": "false"}),
        (0, {**CLEAN, "total_games_checked": 1}),
        (0, {**CLEAN, "filtered_game_ids_missing_count": 1}),
        (0, {**CLEAN, "games_with_structural_issues": 1}),
        (0, {**CLEAN, "games_with_semantic_divergence": False}),
        (0, {**CLEAN, "games_with_end_of_game_only_divergence": 1}),
        (0, {**CLEAN, "games_with_anm_warning_only": 1}),
    ],
)
def test_guard_rejects_failed_or_incomplete_child(guard, status, report, capsys):
    assert guard(status, report) == 1
    assert "OK (checked" not in capsys.readouterr().out


def test_success_requires_a_fresh_report(guard):
    assert guard(0, CLEAN) == 0
    assert guard(0, None) == 1


def test_failed_launch_is_not_a_success(guard, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("child unavailable")

    monkeypatch.setattr(guards.subprocess, "run", unavailable)
    assert guards.main([]) == 1


def test_no_database_still_skips_the_sample(monkeypatch):
    monkeypatch.setattr(guards, "_canonical_db_paths", lambda: [])
    assert guards.run_parity_sample(5)


@pytest.fixture
def guarded_checker(monkeypatch, compare, guard):
    def run(cmd, **kwargs):
        with monkeypatch.context() as local:
            local.setattr(sys, "argv", cmd[1:])
            parity.main()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(guards.subprocess, "run", run)
    return compare


def test_real_guard_and_checker_agree_on_exact_sample(guarded_checker):
    assert guards.main([]) == 0
    assert sorted(guarded_checker) == ["#two\nlines", "game-1"]


@pytest.mark.parametrize("reason", ["excluded_from_training", "non_canonical_history"])
def test_guard_samples_five_eligible_games_out_of_nine(monkeypatch, games, guarded_checker, reason):
    with GameReplayDB(str(games)) as db, db._get_conn() as conn:
        conn.execute("ALTER TABLE games ADD COLUMN excluded_from_training INTEGER")
        conn.executemany(
            """INSERT INTO games (game_id, board_type, num_players, created_at, game_status,
                                 total_moves, total_turns, schema_version)
               VALUES (?, 'square8', 2, '0', 'active', 0, 0, 18)""",
            [(f"game-{i}",) for i in range(2, 10)],
        )
        if reason == "excluded_from_training":
            conn.execute("UPDATE games SET excluded_from_training=1 WHERE game_id='game-1'")
        else:
            conn.execute("UPDATE games SET parity_status='non_canonical_history' WHERE game_id='game-1'")

    # Force the ineligible game into the first five if filtering happens too late.
    monkeypatch.setattr(guards.random, "shuffle", lambda ids: ids.sort(key=lambda gid: gid != "game-1"))
    assert guards.main([]) == 0
    assert len(set(guarded_checker)) == 5
    assert "game-1" not in guarded_checker


def test_guard_distinguishes_empty_from_all_excluded(monkeypatch, games):
    monkeypatch.setattr(guards, "_canonical_db_paths", lambda: [games])
    monkeypatch.setattr(guards, "_run_parity_sample", lambda **kwargs: pytest.fail("no games eligible"))
    with GameReplayDB(str(games)) as db, db._get_conn() as conn:
        conn.execute("UPDATE games SET parity_status='non_canonical_history'")
    assert not guards.run_parity_sample(5)
    empty = games.with_name("experimental_empty.db")
    monkeypatch.setattr(guards, "_canonical_db_paths", lambda: [empty])
    assert guards.run_parity_sample(5)
