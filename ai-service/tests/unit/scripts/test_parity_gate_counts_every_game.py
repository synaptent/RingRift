"""A game that wasn't compared with the TypeScript engine is no success, and fails the parity gate."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.coordination.parity_validation_daemon import ParityValidationDaemon
from app.db import parity_validator
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.canonical_sources import check_database_parity_status
from app.training.initial_state import create_initial_state
from scripts import (
    check_database_integrity,
    check_ts_python_replay_parity,
    run_automated_parity_gate as gate,
    run_parity_validation,
    run_python_parity_gate,
    tag_games_parity_status,
)
from scripts.p2p.handlers import pipeline


@pytest.fixture(scope="module")
def played():
    """The states of a short real game, and its moves."""
    states, moves = [create_initial_state(board_type=BoardType.SQUARE8, num_players=2)], []
    for _ in range(6):
        state = states[-1]
        legal = GameEngine.get_valid_moves(state, state.current_player)
        move = legal[0] if legal else GameEngine.synthesize_bookkeeping_move(
            GameEngine.get_phase_requirement(state, state.current_player), state)
        moves.append(move)
        states.append(GameEngine.apply_move(state, move, trace_mode=True))
    return states, moves


@pytest.fixture
def make_db(tmp_path, played):
    def make(name, *game_ids):
        states, moves = played
        path = tmp_path / name
        with GameReplayDB(str(path), enforce_canonical_history=False) as db:
            for game_id in game_ids:
                db.store_game(game_id, states[0], states[-1], moves)
        return str(path)

    return make


@pytest.fixture
def typescript(monkeypatch, played, tmp_path):
    """Stands in for the TypeScript replay: the same states, but not for the games named here."""
    states, moves = played
    fails, differs = {}, set()

    def replay(db_path, game_id):
        if game_id in fails:
            raise fails[game_id]
        summaries = {
            k: parity_validator.StateSummary(
                k - 1, state.current_player, state.current_phase.value, state.game_status.value,
                "another" if game_id in differs and k == 2 else parity_validator._compute_state_hash(state))
            for k, state in enumerate(states)}
        return len(moves), summaries

    monkeypatch.setattr(parity_validator, "_run_ts_replay", replay)
    monkeypatch.setenv("RINGRIFT_PARITY_DUMP_DIR", str(tmp_path / "dumps"))
    replay.fails, replay.differs = fails, differs
    return replay


def _run_gate(tmp_path, *databases):
    report = tmp_path / "report.json"
    code = gate.main([
        "--skip-contract-vectors", "--skip-plateau-snapshots", "--output-json", str(report), "--databases", *databases])
    summary = json.loads(report.read_text())
    assert summary["overall_passed"] == (code == 0)
    return code, summary, summary["suites"]["database_parity"]


def _run_validation(monkeypatch, tmp_path, *databases):
    report = tmp_path / "validation.json"
    monkeypatch.setattr(sys, "argv", ["validate", "--output-json", str(report), "--databases", *databases])
    with pytest.raises(SystemExit) as end:
        run_parity_validation.main()
    summary = json.loads(report.read_text())
    assert summary["passed"] == (end.value.code == 0)
    return end.value.code, summary


def test_games_that_are_the_same_pass(monkeypatch, tmp_path, capsys, make_db, typescript):
    database = make_db("games.db", "one", "two")

    code, _, suite = _run_gate(tmp_path, database)
    assert (code, suite["total_cases"], suite["mismatches"], suite["not_compared"]) == (0, 2, 0, 0)

    code, summary = _run_validation(monkeypatch, tmp_path, database)
    assert (code, summary["games_passed"]) == (0, 2)
    assert "failed" not in capsys.readouterr().err


def test_one_game_in_fifty_that_was_not_compared_fails(monkeypatch, tmp_path, capsys, make_db, typescript):
    # Below the 5% that divergences may reach
    database = make_db("games.db", *(f"game {number:02}" for number in range(50)))
    typescript.fails["game 07"] = RuntimeError("npx executable not found")

    code, summary, suite = _run_gate(tmp_path, database)
    assert (code, suite["total_cases"], suite["mismatches"], suite["not_compared"]) == (1, 50, 0, 1)
    assert summary["total_not_compared"] == 1
    assert suite["details"]["per_database"][0]["not_compared"] == [
        {"game_id": "game 07", "reason": "RuntimeError: npx executable not found"}]
    out = capsys.readouterr().out
    assert "(49/50 passed)" in out
    assert "game 07 not compared: RuntimeError: npx executable not found" in out

    code, summary = _run_validation(monkeypatch, tmp_path, database)
    assert (code, summary["games_passed"], summary["games_with_replay_errors"]) == (1, 49, 1)
    printed = capsys.readouterr()
    assert "game 07: RuntimeError: npx executable not found" in printed.out
    assert "0 of 50 games differ, 1 weren't compared. games.db, game 07: RuntimeError: npx" in printed.err


def test_a_replay_that_prints_nothing_readable_is_no_comparison(monkeypatch, tmp_path, make_db, typescript):
    compare = parity_validator._run_ts_replay
    monkeypatch.setattr(
        parity_validator, "_run_ts_replay",
        lambda path, game_id: (0, {}) if game_id == "two" else compare(path, game_id))

    code, _, suite = _run_gate(tmp_path, make_db("games.db", "one", "two"))

    assert (code, suite["mismatches"], suite["not_compared"]) == (1, 0, 1)
    [game] = suite["details"]["per_database"][0]["not_compared"]
    assert game == {"game_id": "two", "reason": "ValueError: the TypeScript replay reported no moves"}


def test_the_pipeline_shows_the_reason_after_many_warnings(monkeypatch, tmp_path):
    reason = "Parity validation failed: 0 of 50 games differ, 1 weren't compared. games.db, game 07: no npx"

    class Ended:
        returncode = 1

        async def communicate(self):
            return b"", ("TS replay failed for a game\n" * 200 + reason + "\n").encode()

    async def start(*_command, **_options):
        return Ended()

    monkeypatch.setattr(pipeline.asyncio, "create_subprocess_exec", start)
    node = pipeline.PipelineHandlersMixin()
    node._pipeline_status = {}
    node._get_ai_service_path = lambda: str(tmp_path)

    asyncio.run(node._run_parity_validation("job", "square8", 2, ["games.db"]))

    assert node._pipeline_status["status"] == "failed"
    assert node._pipeline_status["error"].endswith(reason + "\n")


def test_a_difference_is_a_mismatch(tmp_path, make_db, typescript):
    typescript.differs.add("two")

    code, _, suite = _run_gate(tmp_path, make_db("games.db", "one", "two"))

    assert (code, suite["mismatches"], suite["mismatch_rate"], suite["not_compared"]) == (1, 1, 0.5, 0)


def test_without_npx_nothing_passes(monkeypatch, tmp_path, make_db):
    monkeypatch.setattr(parity_validator, "_find_npx", lambda: None)

    code, _, suite = _run_gate(tmp_path, make_db("games.db", "one"))

    assert (code, suite["not_compared"]) == (1, 1)
    assert "npx" in suite["details"]["per_database"][0]["not_compared"][0]["reason"]


@pytest.mark.parametrize(("change", "reason"), [
    ("DELETE FROM game_moves WHERE game_id = 'two'", "none are stored"),
    ("UPDATE game_moves SET move_json = 'x' WHERE game_id = 'two' AND move_number = 3", ""),
])
def test_a_game_that_lost_its_moves_is_not_compared(tmp_path, make_db, typescript, change, reason):
    database = make_db("games.db", "one", "two")
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute(change)

    code, _, suite = _run_gate(tmp_path, database)

    assert (code, suite["mismatches"], suite["not_compared"]) == (1, 0, 1)
    [game] = suite["details"]["per_database"][0]["not_compared"]
    assert game["game_id"] == "two"
    assert reason in game["reason"]


@pytest.mark.parametrize("kind", ["missing", "damaged"])
def test_a_database_that_cannot_be_read_fails(monkeypatch, tmp_path, make_db, typescript, kind):
    bad = tmp_path / "bad.db"
    if kind == "damaged":
        bad.write_text("not a database " * 100)
    databases = [make_db("games.db", "one"), str(bad)]

    code, _, suite = _run_gate(tmp_path, *databases)
    assert (code, suite["total_cases"]) == (1, 1)
    good, wrong = suite["details"]["per_database"]
    assert good["error"] is None
    assert wrong["error"]
    assert bad.exists() == (kind == "damaged")

    code, summary = _run_validation(monkeypatch, tmp_path, *databases)
    assert (code, summary["games_passed"]) == (1, 1)


def test_comparing_no_game_at_all_fails(monkeypatch, tmp_path, make_db, typescript):
    empty = make_db("games.db")

    assert _run_gate(tmp_path, empty)[0] == 1
    assert _run_validation(monkeypatch, tmp_path, empty)[0] == 1

    monkeypatch.setattr(gate, "PROJECT_ROOT", str(tmp_path))
    result = gate.run_database_parity_check()
    assert not result.passed
    assert result.details["error"] == "No databases found"


def test_databases_without_games_beside_a_full_one_do_no_harm(monkeypatch, tmp_path, make_db, typescript):
    folder = tmp_path / "data" / "games"
    folder.mkdir(parents=True)
    make_db("data/games/empty.db")
    make_db("data/games/games.db", "one")
    with closing(sqlite3.connect(folder / "jobs.db")) as conn:
        conn.execute("CREATE TABLE jobs (id INTEGER)")
    databases = [str(path) for path in sorted(folder.glob("*.db"))]
    assert len(databases) == 3

    assert _run_gate(tmp_path, *databases)[0] == 0
    assert _run_validation(monkeypatch, tmp_path, *databases)[0] == 0
    monkeypatch.setattr(gate, "PROJECT_ROOT", str(tmp_path))
    assert gate.run_database_parity_check().passed

    assert _run_gate(tmp_path, str(folder / "jobs.db"))[0] == 1  # Nothing was compared


# ---- The tools that write a verdict into the database ----


def _verdicts(database):
    with closing(sqlite3.connect(database)) as conn:
        games = dict(conn.execute("SELECT game_id, parity_status FROM games"))
        gate_status = conn.execute("SELECT value FROM schema_metadata WHERE key = 'parity_gate_status'").fetchone()
    return games, gate_status and gate_status[0]


def _run_script(monkeypatch, script, *arguments):
    monkeypatch.setattr(sys, "argv", ["script", *arguments])
    return script.main()


def test_tagging_says_passed_only_of_games_that_were_compared(monkeypatch, make_db, typescript):
    database = make_db("games.db", "one", "two", "three")
    typescript.differs.add("two")
    typescript.fails["three"] = RuntimeError("npx executable not found")

    assert _run_script(monkeypatch, tag_games_parity_status, database) == 1

    assert _verdicts(database)[0] == {"one": "passed", "two": "failed", "three": "error"}
    with closing(sqlite3.connect(database)) as conn:
        assert conn.execute("SELECT parity_divergence_move FROM games WHERE game_id = 'two'").fetchone() == (2,)


def test_tagging_fails_if_no_game_could_be_compared(monkeypatch, make_db):
    monkeypatch.setattr(parity_validator, "_find_npx", lambda: None)
    database = make_db("games.db", "one")

    assert _run_script(monkeypatch, tag_games_parity_status, database) == 1
    assert _verdicts(database)[0] == {"one": "error"}


def test_tagging_still_succeeds(monkeypatch, make_db, typescript):
    database = make_db("games.db", "one", "two")

    assert _run_script(monkeypatch, tag_games_parity_status, database) == 0
    assert _verdicts(database)[0] == {"one": "passed", "two": "passed"}


@pytest.mark.parametrize("mark", ["non_canonical_history", "failed"])
@pytest.mark.parametrize("tool", ["tag", "hashes", "one game"])
def test_only_the_mark_of_a_non_canonical_history_stays(monkeypatch, capsys, make_db, typescript, tool, mark):
    monkeypatch.setattr(parity_validator, "_is_ts_replay_available", lambda: True)
    database = make_db("games.db", "one", "two")
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("UPDATE games SET parity_status = ? WHERE game_id = 'two'", (mark,))

    if tool == "tag":
        assert _run_script(monkeypatch, tag_games_parity_status, database) == 0
        assert f"Skipped: {int(mark != 'failed')}" in capsys.readouterr().out
    elif tool == "hashes":
        assert _run_script(monkeypatch, run_python_parity_gate, "--db", database, "--populate-ts-hashes") == 0
    else:
        with GameReplayDB(database) as db:
            for game_id in ("one", "two"):
                assert parity_validator.populate_ts_hashes_for_game(db, Path(database), game_id)[1] is None

    expected = "passed" if mark == "failed" else mark
    assert _verdicts(database)[0] == {"one": "passed", "two": expected}


def test_a_dry_run_of_tagging_works_without_the_column(monkeypatch, capsys, make_db, typescript):
    database = make_db("games.db", "one")
    with closing(sqlite3.connect(database)) as conn, conn:
        for (index,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND sql LIKE '%parity_status%'").fetchall():
            conn.execute(f"DROP INDEX {index}")
        conn.execute("ALTER TABLE games DROP COLUMN parity_status")

    assert _run_script(monkeypatch, tag_games_parity_status, database, "--dry-run") == 0
    assert "TOTAL: 1/1 passed" in capsys.readouterr().out


def test_storing_hashes_compares_the_engines(monkeypatch, make_db, typescript):
    database = make_db("games.db", "one", "two", "three")
    typescript.differs.add("two")
    typescript.fails["three"] = RuntimeError("npx executable not found")
    monkeypatch.setattr(parity_validator, "_is_ts_replay_available", lambda: True)

    assert _run_script(monkeypatch, run_python_parity_gate, "--db", database, "--populate-ts-hashes") == 1
    assert _verdicts(database) == ({"one": "passed", "two": "failed", "three": "error"}, "partial")


def test_the_two_steps_of_the_gate_pass_with_equal_games(monkeypatch, capsys, make_db, typescript):
    database = make_db("games.db", "one", "two")
    monkeypatch.setattr(parity_validator, "_is_ts_replay_available", lambda: True)

    assert _run_script(monkeypatch, run_python_parity_gate, "--db", database, "--populate-ts-hashes") == 0
    assert _verdicts(database) == ({"one": "passed", "two": "passed"}, "passed")
    assert _run_script(monkeypatch, run_python_parity_gate, "--db", database, "--use-ts-hashes") == 0
    assert "Parity gate PASSED" in capsys.readouterr().out


def test_a_game_without_hashes_keeps_the_gate_from_passing(monkeypatch, capsys, make_db, typescript):
    database = make_db("games.db", "one", "two")
    with GameReplayDB(database) as db:
        parity_validator.populate_ts_hashes_for_game(db, database, "one")

    assert _run_script(monkeypatch, run_python_parity_gate, "--db", database, "--use-ts-hashes") == 1

    out = capsys.readouterr().out
    assert "NOT CHECKED: games.db: 1 games have no TypeScript hashes" in out
    assert "Parity gate PASSED" not in out
    assert _verdicts(database)[1] == "partial"


@pytest.mark.parametrize("mode", [(), ("--use-ts-hashes",), ("--populate-ts-hashes",)])
@pytest.mark.parametrize("exists", [True, False])
def test_the_gate_fails_without_games(monkeypatch, tmp_path, make_db, mode, exists):
    monkeypatch.setattr(parity_validator, "_is_ts_replay_available", lambda: True)
    database = make_db("games.db") if exists else str(tmp_path / "missing.db")

    assert _run_script(monkeypatch, run_python_parity_gate, "--db", database, *mode) == 1
    if exists:
        assert _verdicts(database)[1] is None


def test_a_replay_in_python_alone_is_no_verdict(monkeypatch, capsys, make_db):
    marks = {
        "new": "pending", "waiting": "pending_gate", "unknown": None, "compared": "passed", "differs": "failed",
        "old": "non_canonical_history",
    }
    database = make_db("games.db", *marks)
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.executemany("UPDATE games SET parity_status = ? WHERE game_id = ?", [(m, g) for g, m in marks.items()])

    assert _run_script(monkeypatch, run_python_parity_gate, "--db", database) == 0

    assert "REPLAYED, NOT COMPARED WITH TYPESCRIPT - 5/5 games" in capsys.readouterr().out
    waiting = dict.fromkeys(("new", "waiting", "unknown"), "pending_gate")
    assert _verdicts(database) == ({**marks, **waiting}, None)
    with closing(sqlite3.connect(database)) as conn:
        assert conn.execute("SELECT COUNT(parity_checked_at) FROM games").fetchone() == (0,)
    assert check_database_parity_status(Path(database))[0] is False


def test_a_game_that_only_python_replayed_is_compared_later(monkeypatch, make_db, typescript):
    database = make_db("games.db", "one")

    assert _run_script(monkeypatch, run_python_parity_gate, "--db", database) == 0
    assert _run_script(monkeypatch, tag_games_parity_status, database, "--pending-only") == 0

    assert _verdicts(database)[0] == {"one": "passed"}


@pytest.mark.parametrize("stored", ["passed", None])
def test_a_game_that_python_cannot_replay_fails(monkeypatch, make_db, stored):
    database = make_db("games.db", "one", "two")
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("UPDATE games SET parity_status = ?", (stored,))
    replay = parity_validator.validate_game_python_only

    def fail_one(db, game_id, **kwargs):
        result = replay(db, game_id, **kwargs)
        if game_id == "two":
            result.passed, result.error_message = False, "made-up fault"
        return result

    monkeypatch.setattr(parity_validator, "validate_game_python_only", fail_one)

    assert _run_script(monkeypatch, run_python_parity_gate, "--db", database) == 1
    assert _verdicts(database) == ({"one": stored or "pending_gate", "two": "failed"}, "failed")


def test_storing_hashes_has_no_dry_run(monkeypatch, make_db):
    with pytest.raises(SystemExit) as end:
        _run_script(
            monkeypatch, run_python_parity_gate, "--db", make_db("games.db"), "--populate-ts-hashes", "--dry-run")
    assert end.value.code == 2


def test_the_daemon_compares_the_games(monkeypatch, tmp_path, make_db, typescript):
    database = make_db("canonical_square8_2p.db", "one", "two", "three")
    typescript.differs.add("two")
    typescript.fails["three"] = RuntimeError("npx executable not found")
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("UPDATE games SET game_status = 'completed'")
    monkeypatch.chdir(tmp_path)

    result = asyncio.run(ParityValidationDaemon()._validate_database(Path(database)))

    assert (result.games_passed, result.games_failed, result.games_skipped) == (1, 1, 1)
    games = _verdicts(database)[0]
    assert (games["one"], games["two"]) == ("passed", "failed")
    assert games["three"] != "passed"
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith("<")] == []


def test_the_replay_check_fails_if_it_finds_no_database(monkeypatch, tmp_path):
    monkeypatch.setattr(check_ts_python_replay_parity, "find_dbs", lambda _path=None: [])
    with pytest.raises(SystemExit) as end:
        _run_script(monkeypatch, check_ts_python_replay_parity)
    assert end.value.code == 1


@pytest.mark.parametrize(("change", "found"), [
    (None, set()),
    ("UPDATE game_moves SET move_json = 'x' WHERE game_id = 'two' AND move_number = 1", {"invalid_json"}),
    ("UPDATE game_moves SET move_json = json_set(move_json, '$.to', NULL) WHERE move_type = 'place_ring'",
     {"null_to_field"}),
    ("UPDATE game_moves SET move_number = -1 WHERE game_id = 'two' AND move_number = 1", {"negative_move_number"}),
    ("DELETE FROM games WHERE game_id = 'two'", {"orphan_move"}),
    ("DROP TABLE game_moves", {"check_failed"}),
])
def test_the_integrity_check_finds_damage(monkeypatch, make_db, change, found):
    database = make_db("games.db", "one", "two")
    if change:
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute(change)

    report = check_database_integrity.check_database_integrity(database)

    assert {issue.issue_type for issue in report.issues} == found
    assert report.is_clean == (change is None)
    if change is None:
        assert (report.total_games, report.total_moves) == (2, 12)
        assert _run_script(monkeypatch, check_database_integrity, database) is None
    else:
        with pytest.raises(SystemExit) as end:
            _run_script(monkeypatch, check_database_integrity, database)
        assert end.value.code == 1


def test_the_integrity_check_reports_a_file_that_is_no_database(tmp_path):
    bad = tmp_path / "bad.db"
    bad.write_text("not a database " * 100)
    assert not check_database_integrity.check_database_integrity(str(bad)).is_clean
