"""Lifetime of synthetic JSON replays imported by the parity checker."""

import json
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing

import pytest

from scripts import check_ts_python_replay_parity as parity


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(parity, "REPO_ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "app.distributed.event_helpers", None)
    monkeypatch.setitem(sys.modules, "app.coordination.event_router", None)
    source = tmp_path / "parity_json_previous" / "fixture.json"
    source.parent.mkdir()
    source.write_text(json.dumps({"id": "test", "boardType": "square8", "moves": []}))
    for suffix in ("", "-wal", "-shm", "-journal"):
        (source.parent / ("imported.db" + suffix)).write_bytes(b"keep")
    return source


def run(monkeypatch, source, *args):
    monkeypatch.setattr(sys, "argv", ["checker", "--json", str(source), *map(str, args)])
    try:
        parity.main()
    except SystemExit as exc:
        return exc.code
    return 0


def assert_clean(source):
    assert list(source.parents[1].glob("parity_json_*")) == [source.parent]
    assert json.loads(source.read_text())["id"] == "test"
    for suffix in ("", "-wal", "-shm", "-journal"):
        assert (source.parent / ("imported.db" + suffix)).read_bytes() == b"keep"


def write_opening(source):
    from app.training.initial_state import create_initial_state

    initial = create_initial_state()
    initial.current_player = 2
    source.write_text(
        json.dumps(
            {
                "id": "test",
                "boardType": "square8",
                "state": initial.model_dump(mode="json", by_alias=True),
            }
        )
    )
    return parity.StateSummary(0, 2, "ring_placement", "active", parity._compute_state_hash(initial), is_anm=False)


@pytest.mark.parametrize("reply", ["match", "wrong", "missing", "extra"])
def test_strict_opening_trace_uses_saved_board(scenario, monkeypatch, capsys, reply):
    opening = write_opening(scenario)
    if reply == "wrong":
        opening.state_hash = "different"
    states = {1: opening} if reply == "missing" else {0: opening}
    if reply == "extra":
        states[1] = opening
    monkeypatch.setattr(parity, "run_ts_replay", lambda *a, **k: (len(states) - 1, states, {}))
    # A diagnostic trace prints disagreements. Only a missing or impossible
    # sequence prevents the trace itself from running.
    completed = reply in {"match", "wrong"}
    assert run(monkeypatch, scenario, "--trace-game", "test") == (0 if completed else 1)
    output = capsys.readouterr()
    if completed:
        assert "k=0 " in output.out and "py_player=2 " in output.out and "k=1 " not in output.out
        assert ("dims=state_hash" in output.out) == (reply == "wrong")
    else:
        assert "[trace]" in output.err
    assert_clean(scenario)


@pytest.mark.parametrize("damage", ["missing", "invalid", "missing move", "extra move"])
def test_trace_rejects_bad_opening_or_move_count_before_ts(scenario, monkeypatch, capsys, damage):
    if damage != "missing":
        write_opening(scenario)
    original = parity._write_json_game

    def damaged(conn, data, path):
        game = original(conn, data, path)
        if damage == "invalid":
            conn.execute("UPDATE game_initial_state SET initial_state_json = '{}'")
        elif damage == "missing move":
            conn.execute("UPDATE games SET total_moves = 1")
        elif damage == "extra move":
            conn.execute(
                "INSERT INTO game_moves (game_id, move_number, turn_number, player, phase, move_type, move_json) "
                "VALUES ('test', 0, 1, 1, 'ring_placement', 'place_ring', '{}')"
            )
        conn.commit()
        return game

    monkeypatch.setattr(parity, "_write_json_game", damaged)
    monkeypatch.setattr(parity, "run_ts_replay", lambda *a, **k: pytest.fail("unverified opening"))
    assert run(monkeypatch, scenario, "--trace-game", "test") == 1
    assert "[trace]" in capsys.readouterr().err
    assert_clean(scenario)


def test_legacy_trace_can_still_generate_a_missing_opening(scenario, monkeypatch, capsys):
    initial = parity.StateSummary(0, 1, "ring_placement", "active", "legacy")
    monkeypatch.setattr(parity, "run_ts_replay", lambda *a, **k: (0, {0: initial}, {}))
    assert run(monkeypatch, scenario, "--mode", "legacy", "--trace-game", "test") == 0
    output = capsys.readouterr().out
    assert "k=0 " in output and "structure=opening_only" not in output
    assert_clean(scenario)


def test_trace_does_not_qualify_an_opening_for_the_strict_gate(scenario, monkeypatch):
    write_opening(scenario)
    summary = scenario.with_name("report.json")
    monkeypatch.setattr(parity, "run_ts_replay", lambda *a, **k: pytest.fail("no actions to check"))
    assert run(monkeypatch, scenario, "--compact", "--summary-json", summary) == 1
    report = json.loads(summary.read_text())
    assert not report["passed_canonical_parity_gate"]
    assert report["games_with_structural_issues"] == 1
    assert_clean(scenario)


@pytest.mark.parametrize("outcome", ["success", "failed", "missing", "exception"])
def test_trace_cleans_only_its_import(scenario, monkeypatch, outcome):
    paths = []

    def trace(path, *args, **kwargs):
        assert path.is_file()
        paths.append(path)
        if outcome == "exception":
            raise RuntimeError("interrupted")
        return outcome == "success"

    monkeypatch.setattr(parity, "trace_game", trace)
    args = ("--trace-game", "absent" if outcome == "missing" else "test")
    if outcome == "exception":
        with pytest.raises(RuntimeError, match="interrupted"):
            run(monkeypatch, scenario, *args)
    else:
        assert run(monkeypatch, scenario, *args) == (0 if outcome == "success" else 1)
    assert len(paths) == (0 if outcome == "missing" else 1)
    assert_clean(scenario)


@pytest.mark.parametrize("direct", [False, True])
def test_duplicate_player_cleans_partial_import(scenario, monkeypatch, direct):
    data = json.loads(scenario.read_text())
    data["players"] = [{"playerNumber": 1}, {"playerNumber": 1}]
    scenario.write_text(json.dumps(data))
    if direct:
        with pytest.raises(sqlite3.IntegrityError):
            parity.import_json_to_temp_db(str(scenario))
    else:
        assert run(monkeypatch, scenario) == 1
    assert_clean(scenario)


def test_direct_import_survives_until_owner_removes_it(scenario, monkeypatch):
    path, game = parity.import_json_to_temp_db(str(scenario))
    assert path.is_file() and game == "test"
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT game_id FROM games").fetchall() == [("test",)]
    assert path.parent.parent == scenario.parents[1] and path.parent != scenario.parent
    monkeypatch.setattr(parity, "trace_game", lambda *args, **kwargs: True)
    monkeypatch.setattr(sys, "argv", ["checker", "--db", str(path), "--trace-game", game])
    parity.main()
    assert path.is_file()
    shutil.rmtree(path.parent)
    assert_clean(scenario)


def test_sweep_keeps_requested_report(scenario, monkeypatch):
    result = parity.GameParityResult("sample", "test", "good", None, 1, 1, None, None, None)
    monkeypatch.setattr(parity, "check_game_parity", lambda *args, **kwargs: result)
    report = scenario.parent / "report.json"
    assert run(monkeypatch, scenario, "--summary-json", report, "--compact") == 0
    assert json.loads(report.read_text())["total_games_checked"] == 1
    assert_clean(scenario)


@pytest.mark.parametrize("trace", [False, True])
def test_json_reader_closes_before_its_database_is_removed(scenario, monkeypatch, trace):
    readers = []
    database = parity.GameReplayDB

    def open_db(*args, **kwargs):
        reader = database(*args, **kwargs)
        readers.append(reader)
        return reader

    # An exception traceback can retain a reader beyond main(). Its WAL
    # checkpoint must finish while the temporary database is still present.
    monkeypatch.setattr(parity, "GameReplayDB", open_db)
    if trace:
        assert run(monkeypatch, scenario, "--trace-game", "absent") == 1
    else:
        result = parity.GameParityResult("sample", "test", "good", None, 1, 1, None, None, None)
        monkeypatch.setattr(parity, "check_game_parity", lambda *args, **kwargs: result)
        assert run(monkeypatch, scenario) == 0
    assert len(readers) == 1 and readers[0]._closed
    assert_clean(scenario)


@pytest.mark.parametrize("success", [True, False])
def test_cleanup_error_warns_without_changing_trace_result(scenario, monkeypatch, capsys, success):
    def refuse(path):
        raise PermissionError("locked directory")

    monkeypatch.setattr(shutil, "rmtree", refuse)
    monkeypatch.setattr(parity, "trace_game", lambda *args, **kwargs: success)
    assert run(monkeypatch, scenario, "--trace-game", "test") == (0 if success else 1)
    assert "locked directory" in capsys.readouterr().err
