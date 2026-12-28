"""Synthetic parity gate reports. No self-play, remote hosts or training."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from scripts import run_canonical_selfplay_parity_gate as gate


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "experimental_gate.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE sentinel (value TEXT)")
        conn.execute("INSERT INTO sentinel VALUES ('untouched')")
    return path


@pytest.fixture(autouse=True)
def no_launch(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected self-play, heartbeat or child launch")

    for name in ("run_selfplay_soak", "_run_cmd", "_start_heartbeat"):
        monkeypatch.setattr(gate, name, unexpected)


def run_gate(monkeypatch, database, summary, *options):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate",
            "--board-type",
            "square8",
            "--num-games",
            "1",
            "--db",
            str(database),
            "--summary",
            str(summary),
            "--heartbeat-seconds",
            "0",
            *options,
        ],
    )
    gate.main()


@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink", "-wal", "-shm", "-journal", "remote"])
def test_rejects_input_alias_before_any_write(database, monkeypatch, capsys, alias):
    summary = database
    if alias in {"symlink", "hardlink"}:
        summary = database.with_suffix(".json")
        if alias == "symlink":
            summary.symlink_to(database)
        else:
            summary.hardlink_to(database)
    elif alias.startswith("-"):
        summary = Path(str(database) + alias)
    options = ["--hosts", "synthetic"] if alias == "remote" else []
    original = database.read_bytes()
    try:
        with pytest.raises(SystemExit) as error:
            run_gate(monkeypatch, database, summary, *options)
        assert error.value.code == 2
        assert "--summary must be separate" in capsys.readouterr().err
    finally:
        assert database.read_bytes() == original
        if alias.startswith("-"):
            assert not summary.exists()


def test_guard_before_creating_database_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "HAS_SELFPLAY_CONFIG", False)
    db = tmp_path / "missing" / "experimental_new.db"
    with pytest.raises(SystemExit) as error:
        run_gate(monkeypatch, db, db)
    assert error.value.code == 2
    assert not db.parent.exists()


CLEAN = {
    "passed_canonical_parity_gate": True,
    "total_databases": 1,
    "total_games_checked": 1,
    "games_with_semantic_divergence": 0,
    "games_with_structural_issues": 0,
    "games_with_non_canonical_history": 0,
    "games_with_end_of_game_only_divergence": 0,
    "games_with_anm_warning_only": 0,
}


def checker(monkeypatch, report, status=0):
    def child(cmd, **kwargs):
        if report is not None:
            output = Path(cmd[cmd.index("--summary-json") + 1])
            output.write_text(json.dumps(report), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, status)

    monkeypatch.setattr(gate, "_run_cmd", child)


@pytest.mark.parametrize("status,report", [(0, None), (124, None), (0, []), (1, CLEAN)])
def test_no_success_from_a_stale_or_invalid_report(database, monkeypatch, status, report):
    previous = database.with_suffix(".db.parity_summary.json")
    previous.write_text(json.dumps({**CLEAN, "stale": True}), encoding="utf-8")
    checker(monkeypatch, report, status)
    result = gate.run_parity_check(database)
    assert not result.get("stale")
    assert result["returncode"] == status
    assert result["passed_canonical_parity_gate"] is False
    if report is None:
        assert json.loads(previous.read_text())["stale"] is True


@pytest.mark.parametrize(
    "override",
    [
        {},
        {"passed_canonical_parity_gate": "false"},
        {"passed_canonical_parity_gate": False},
        {"games_with_non_canonical_history": 1},
        {"games_with_end_of_game_only_divergence": 1},
        {"games_with_anm_warning_only": 1},
        {"games_with_semantic_divergence": 1},
        {"games_with_structural_issues": 1},
        {"total_games_checked": 0},
        {"total_games_checked": True},
    ],
)
def test_local_and_distributed_require_the_same_verdict(database, monkeypatch, override):
    monkeypatch.setattr(gate, "run_selfplay_soak", lambda *args, **kwargs: {"returncode": 0})
    checker(monkeypatch, {**CLEAN, **override})
    summary = database.with_suffix(".json")
    run_gate(monkeypatch, database, summary)
    final = json.loads(summary.read_text())
    assert final["stage"] == "complete"
    assert final["passed_canonical_parity_gate"] is (not override)
    assert gate.run_parity_checks([database])["all_pass"] is (not override)


def test_empty_batch_is_not_a_parity_pass():
    assert not gate.run_parity_checks([])["all_pass"]


def test_report_cannot_double_as_the_progress_file(database, monkeypatch):
    output = database.with_suffix(".db.parity_summary.json")
    output.write_text("previous", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        run_gate(monkeypatch, database, output)
    assert error.value.code == 2
    assert output.read_text() == "previous"


def test_existing_report_link_does_not_redirect_the_child(database, monkeypatch):
    output = database.with_suffix(".db.parity_summary.json")
    output.symlink_to(database)
    original = database.read_bytes()
    checker(monkeypatch, CLEAN)
    assert gate.run_parity_check(database)["passed_canonical_parity_gate"]
    assert database.read_bytes() == original
    assert json.loads(output.read_text()) == CLEAN


def test_a_failed_database_cannot_hide_between_successes(database, monkeypatch):
    reports = iter([CLEAN, {**CLEAN, "passed_canonical_parity_gate": False}, CLEAN])

    def check(db_path, **kwargs):
        return {**next(reports), "returncode": 0}

    monkeypatch.setattr(gate, "run_parity_check", check)
    result = gate.run_parity_checks([database.with_name(f"experimental_{i}.db") for i in range(3)])
    assert not result["all_pass"]
    assert len(result["per_db"]) == 3
