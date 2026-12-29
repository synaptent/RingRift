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
