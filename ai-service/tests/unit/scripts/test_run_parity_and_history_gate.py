import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import run_parity_and_history_gate as gate


def test_documented_command_loads_both_children_on_an_empty_replay(tmp_path):
    from app.db import GameReplayDB

    root = Path(gate.__file__).resolve().parents[1]
    db = tmp_path / "experimental_empty.db"
    with GameReplayDB(str(db)):
        pass
    summary = tmp_path / "report.json"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_parity_and_history_gate.py",
            "--db",
            os.path.relpath(db, root),
            "--summary-json",
            str(summary),
        ],
        cwd=root,
        env={**os.environ, "PYTHONPATH": ".", "npm_config_offline": "true"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 1, proc.stderr
    report = json.loads(summary.read_text(encoding="utf-8"))
    assert report["canonical_history"]["returncode"] == 0
    assert report["parity_summary"]["total_games_checked"] == 0
    assert report["canonical_ok"] is False


@pytest.mark.parametrize("suffix", ["#copy", "?part", "%20copy"])
def test_board_inference_reads_the_literal_database_path(tmp_path, suffix):
    db = tmp_path / f"experimental{suffix}.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE games(board_type TEXT)")
        conn.execute("INSERT INTO games VALUES ('square19')")
    assert gate.infer_board_type(db) == "square19"
    assert list(tmp_path.iterdir()) == [db]


@pytest.mark.parametrize("alias", ["same", "relative", "symlink", "hardlink", "-wal", "-shm", "-journal"])
def test_combined_summary_cannot_replace_the_input(monkeypatch, tmp_path, alias):
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "experimental.db"
    db.write_bytes(b"keep this input")
    report = db
    if alias == "relative":
        report = Path(db.name)
    elif alias == "symlink":
        report = tmp_path / "summary.json"
        report.symlink_to(db)
    elif alias == "hardlink":
        report = tmp_path / "summary.json"
        report.hardlink_to(db)
    elif alias.startswith("-"):
        report = Path(str(db) + alias)
    child = Mock(return_value=subprocess.CompletedProcess([], 1, "", ""))
    monkeypatch.setattr(gate, "run_cmd", child)
    with pytest.raises(SystemExit) as exc:
        gate.main(["--db", str(db), "--summary-json", str(report)])
    assert exc.value.code == 2
    child.assert_not_called()
    assert db.read_bytes() == b"keep this input"
    if alias.startswith("-"):
        assert not report.exists()


@pytest.mark.parametrize("flag", ["--db", "--d", "--json", "--j", "--include-game-ids-file", "--include-game-ids"])
def test_forwarded_options_cannot_switch_the_input_behind_the_report(monkeypatch, tmp_path, flag):
    db = tmp_path / "experimental_second.db"
    db.write_bytes(b"keep this input")
    child = Mock(return_value=subprocess.CompletedProcess([], 1, "", ""))
    monkeypatch.setattr(gate, "run_cmd", child)
    with pytest.raises(SystemExit) as exc:
        gate.main(["--db", str(tmp_path / "first.db"), "--summary-json", str(db), "--", f"{flag}={db}"])
    assert exc.value.code == 2
    child.assert_not_called()
    assert db.read_bytes() == b"keep this input"


@pytest.mark.parametrize("source", ["explicit", "discovered", "json", "both", "filter"])
def test_standalone_summary_cannot_replace_an_input(monkeypatch, tmp_path, capsys, source):
    from scripts import check_ts_python_replay_parity as parity

    db = tmp_path / "experimental.db"
    db.write_bytes(b"replay")
    report = tmp_path / "out.json"
    report.hardlink_to(db)
    argv = ["parity", "--summary-json", str(report)]
    if source == "discovered":
        monkeypatch.setattr(parity, "find_dbs", lambda _: [tmp_path / "first.db", db])
    elif source == "both":
        (tmp_path / "fixture.json").write_text("{}")
        argv += ["--db", str(db), "--json", str(tmp_path / "fixture.json")]
    elif source == "filter":
        (tmp_path / "first.db").touch()
        argv += ["--db", str(tmp_path / "first.db"), "--include-game-ids-file", str(db)]
    else:
        argv += ["--json" if source == "json" else "--db", str(db)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(parity, "GameReplayDB", lambda *a, **kw: pytest.fail("opened a database"))
    monkeypatch.setattr(parity, "import_json_to_temp_db", lambda *_: pytest.fail("imported JSON"))
    with pytest.raises(SystemExit) as exc:
        parity.main()
    assert exc.value.code == 2
    assert "--summary-json must be separate" in capsys.readouterr().err
    assert db.read_bytes() == b"replay"


@pytest.mark.parametrize(
    ("mode", "payload", "parity_rc", "history_rc", "expected_rc", "expected_ok"),
    [
        ("canonical", "true", 0, 0, 0, True),
        ("canonical", "false", 0, 0, 1, False),
        ("canonical", "true", 7, 0, 7, False),
        ("canonical", "true", 0, 4, 4, False),
        ("canonical", '"false"', 0, 0, 1, False),
        ("canonical", "missing", 0, 0, 1, False),
        ("canonical", "empty", 0, 0, 1, False),
        ("canonical", "unreadable", 0, 0, 1, False),
        ("canonical", "stale", 0, 0, 1, False),
        ("canonical", "malformed", 0, 0, 1, False),
        ("canonical", "non-object", 0, 0, 1, False),
        ("legacy", "false", 0, 0, 0, False),
        ("legacy", "false", 3, 0, 3, False),
    ],
)
def test_combined_gate_reads_the_parity_report(
    monkeypatch, tmp_path, mode, payload, parity_rc, history_rc, expected_rc, expected_ok
):
    report = tmp_path / "result.json"
    child_reports = []
    if payload == "stale":
        report.write_text('{"passed_canonical_parity_gate": true}', encoding="utf-8")

    def run(cmd, **kwargs):
        if Path(cmd[1]).name == "check_canonical_phase_history.py":
            return subprocess.CompletedProcess(cmd, history_rc, "", "")
        assert Path(cmd[1]).name == "check_ts_python_replay_parity.py"
        summary = '{"passed_canonical_parity_gate": ' + payload + ', "total_games_checked": 1}'
        if "--summary-json" in cmd:
            child = Path(cmd[cmd.index("--summary-json") + 1])
            assert child != report
            child_reports.append(child)
            assert not child.exists()
            if payload == "unreadable":
                child.mkdir()
            elif payload not in {"missing", "stale"}:
                data = {"empty": "", "non-object": "[]"}.get(payload, summary)
                child.write_text(data, encoding="utf-8")
        # The actual producer prints an extra line after JSON on canonical success.
        stdout = summary + "\n\n[PASS] canonical parity gate passed: 1 game(s) checked\n"
        return subprocess.CompletedProcess(cmd, parity_rc, stdout, "")

    monkeypatch.setattr(gate, "run_cmd", run)
    monkeypatch.setattr(gate, "infer_board_type", lambda _: None)
    rc = gate.main(["--db", "synthetic.db", "--parity-mode", mode, "--summary-json", str(report)])
    assert rc == expected_rc
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["canonical_ok"] is expected_ok
    assert result["parity_summary"]["returncode"] == parity_rc
    if expected_ok:
        assert result["parity_summary"]["total_games_checked"] == 1
        assert len(child_reports) == 1
        assert not child_reports[0].exists()


def test_relative_paths_follow_the_caller_when_children_run_from_repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    commands = []

    def run(cmd, **kwargs):
        commands.append(cmd)
        if "--summary-json" in cmd:
            path = Path(cmd[cmd.index("--summary-json") + 1])
            path.write_text('{"passed_canonical_parity_gate": true}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, '{"passed_canonical_parity_gate": true}', "")

    monkeypatch.setattr(gate, "run_cmd", run)
    monkeypatch.setattr(gate, "infer_board_type", lambda _: None)
    args = ["--db", "synthetic.db", "--emit-state-bundles-dir", "bundles", "--summary-json", "gate.json"]
    args += ["--", "--game-id", "one"]
    assert gate.main(args) == 0
    parity, history = commands
    for cmd in (parity, history):
        assert cmd[cmd.index("--db") + 1] == str(tmp_path / "synthetic.db")
        assert cmd[cmd.index("--game-id") + 1] == "one"
    assert parity[parity.index("--emit-state-bundles-dir") + 1] == str(tmp_path / "bundles")
    assert json.loads(Path("gate.json").read_text(encoding="utf-8"))["db_path"] == "synthetic.db"


def test_infer_board_type_reads_closed_wal_database(tmp_path):
    """Closed WAL databases must still infer board_type instead of returning None on SQLITE_CANTOPEN."""
    db = tmp_path / "closed_wal.db"
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
        conn.execute("CREATE TABLE games(board_type TEXT)")
        conn.execute("INSERT INTO games VALUES ('square19')")
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db}{suffix}")
        if sidecar.exists():
            sidecar.unlink()
    before = db.read_bytes()

    assert gate.infer_board_type(db) == "square19"
    assert db.read_bytes() == before


def test_infer_board_type_preserves_pending_wal_beside_empty_db(tmp_path):
    """A 0-byte DB beside a non-empty -wal must return None without deleting the -wal."""
    db = tmp_path / "empty.db"
    db.write_bytes(b"")
    wal = Path(f"{db}-wal")
    wal.write_bytes(b"PENDING-WAL-BYTES")

    assert gate.infer_board_type(db) is None
    assert wal.exists()
    assert wal.read_bytes() == b"PENDING-WAL-BYTES"


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_infer_board_type_returns_none_for_null_or_blank_board_type(tmp_path, raw):
    """SQL NULL or blank board_type must return None instead of 'none' or ''."""
    db = tmp_path / "null_board.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE games(board_type TEXT)")
        conn.execute("INSERT INTO games VALUES (?)", (raw,))

    assert gate.infer_board_type(db) is None
