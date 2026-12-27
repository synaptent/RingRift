import json
import subprocess
from pathlib import Path

import pytest

from scripts import run_parity_and_history_gate as gate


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
    assert gate.main(args) == 0
    parity, history = commands
    for cmd in (parity, history):
        assert cmd[cmd.index("--db") + 1] == str(tmp_path / "synthetic.db")
    assert parity[parity.index("--emit-state-bundles-dir") + 1] == str(tmp_path / "bundles")
    assert json.loads(Path("gate.json").read_text(encoding="utf-8"))["db_path"] == "synthetic.db"
