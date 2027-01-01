"""Regression tests for atomic JSON report writes in audit and parity CLI scripts.

Verifies that mid-write errors preserve pre-existing JSON reports untouched and
leave zero temporary files across:
1. scripts.audit_parity_compliance.main(--output)
2. scripts.audit_cluster_data.export_report()
3. scripts.audit_stale_elo.main(--output-json)
4. scripts.check_cluster_ladder_artifacts.main(--output)
5. scripts.run_parity_healthcheck.main(--summary-json)
6. scripts.run_parity_promotion_gate.main(--output-json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import (
    audit_cluster_data,
    audit_parity_compliance,
    audit_stale_elo,
    check_cluster_ladder_artifacts,
    run_parity_healthcheck,
    run_parity_promotion_gate,
)

_REAL_JSON_DUMP = json.dump


def _failing_json_dump(*_args: Any, **_kwargs: Any) -> None:
    fp = _args[1] if len(_args) > 1 else _kwargs.get("fp")
    if fp is not None:
        fp.write('{"partial": ')
    raise OSError("simulated disk full mid-write")


def test_audit_parity_compliance_output_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_file = tmp_path / "parity_compliance.json"
    original = '{"summary": {"compliant_count": 9}, "results": []}'
    out_file.write_text(original, encoding="utf-8")

    monkeypatch.setattr(audit_parity_compliance, "scan_directory", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit_parity_compliance.py", "--path", str(tmp_path), "--output", str(out_file)],
    )
    monkeypatch.setattr(audit_parity_compliance.json, "dump", _failing_json_dump)
    with pytest.raises(OSError, match="simulated disk full"):
        audit_parity_compliance.main()
    assert out_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [out_file]

    monkeypatch.setattr(audit_parity_compliance.json, "dump", _REAL_JSON_DUMP)
    audit_parity_compliance.main()
    assert json.loads(out_file.read_text(encoding="utf-8"))["summary"]["compliant_count"] == 0
    assert list(tmp_path.iterdir()) == [out_file]


def test_audit_cluster_data_export_report_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_file = tmp_path / "cluster_audit.json"
    original = '{"timestamp": "old", "nodes_audited": 1}'
    out_file.write_text(original, encoding="utf-8")

    report = audit_cluster_data.ClusterAuditReport(
        timestamp="2027-01-01T00:00:00Z",
        nodes_audited=2,
        nodes_reachable=2,
        nodes_unreachable=0,
    )
    monkeypatch.setattr(audit_cluster_data.json, "dump", _failing_json_dump)
    with pytest.raises(OSError, match="simulated disk full"):
        audit_cluster_data.export_report(report, out_file)
    assert out_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [out_file]

    monkeypatch.setattr(audit_cluster_data.json, "dump", _REAL_JSON_DUMP)
    audit_cluster_data.export_report(report, out_file)
    assert json.loads(out_file.read_text(encoding="utf-8"))["nodes_audited"] == 2
    assert list(tmp_path.iterdir()) == [out_file]


def test_audit_stale_elo_output_json_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_file = tmp_path / "stale_elo.json"
    original = '{"total_entries": 99}'
    out_file.write_text(original, encoding="utf-8")

    fake_report = audit_stale_elo.AuditReport(
        timestamp="2027-01-01T00:00:00Z",
        database_path=str(tmp_path / "elo.db"),
    )
    monkeypatch.setattr(audit_stale_elo, "audit_elo_database", lambda *_a, **_kw: fake_report)
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit_stale_elo.py", "--db", str(tmp_path / "elo.db"), "--output-json", str(out_file)],
    )
    monkeypatch.setattr(audit_stale_elo.json, "dump", _failing_json_dump)
    with pytest.raises(OSError, match="simulated disk full"):
        audit_stale_elo.main()
    assert out_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [out_file]

    monkeypatch.setattr(audit_stale_elo.json, "dump", _REAL_JSON_DUMP)
    audit_stale_elo.main()
    assert json.loads(out_file.read_text(encoding="utf-8"))["total_entries"] == 0
    assert list(tmp_path.iterdir()) == [out_file]


def test_check_cluster_ladder_artifacts_output_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_file = tmp_path / "ladder_artifacts.json"
    original = '{"hosts": [{"host": "previous"}]}'
    out_file.write_text(original, encoding="utf-8")

    monkeypatch.setattr(
        check_cluster_ladder_artifacts,
        "load_remote_hosts",
        lambda *_a, **_kw: {"host-1": SimpleNamespace(properties={"status": "ready"})},
    )
    monkeypatch.setattr(
        check_cluster_ladder_artifacts,
        "_run_check_on_host",
        lambda **_kw: check_cluster_ladder_artifacts.HostCheckResult(
            host="host-1",
            ok=True,
            exit_code=0,
            error=None,
            payload={"summary": {"missing_neural_checkpoints": 0}},
        ),
    )

    def _fail_write_text(self: Path, *_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("direct Path.write_text is not atomic")

    monkeypatch.setattr(Path, "write_text", _fail_write_text)
    monkeypatch.setattr(check_cluster_ladder_artifacts.json, "dump", _failing_json_dump)
    with pytest.raises(OSError, match="simulated disk full"):
        check_cluster_ladder_artifacts.main(["--output", str(out_file)])
    assert out_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [out_file]

    monkeypatch.setattr(check_cluster_ladder_artifacts.json, "dump", _REAL_JSON_DUMP)
    rc = check_cluster_ladder_artifacts.main(["--output", str(out_file)])
    assert rc == 0
    assert json.loads(out_file.read_text(encoding="utf-8"))["hosts"][0]["host"] == "host-1"
    assert list(tmp_path.iterdir()) == [out_file]


def test_run_parity_healthcheck_summary_json_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_file = tmp_path / "parity_health.json"
    original = '{"profile": "previous", "total_mismatches": 1}'
    out_file.write_text(original, encoding="utf-8")

    fake_summary = {"profile": "test", "total_mismatches": 0, "suites": {}}
    monkeypatch.setattr(
        run_parity_healthcheck,
        "run_parity_healthcheck",
        lambda _args: ([], fake_summary),
    )
    monkeypatch.setattr(run_parity_healthcheck.json, "dump", _failing_json_dump)
    with pytest.raises(OSError, match="simulated disk full"):
        run_parity_healthcheck.main(["--summary-json", str(out_file)])
    assert out_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [out_file]

    monkeypatch.setattr(run_parity_healthcheck.json, "dump", _REAL_JSON_DUMP)
    run_parity_healthcheck.main(["--summary-json", str(out_file)])
    assert json.loads(out_file.read_text(encoding="utf-8")) == fake_summary
    assert list(tmp_path.iterdir()) == [out_file]


def test_run_parity_promotion_gate_output_json_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_file = tmp_path / "promotion_gate.json"
    original = '{"gate": {"passed": false}}'
    out_file.write_text(original, encoding="utf-8")

    monkeypatch.setattr(run_parity_promotion_gate, "_default_matrix", lambda **_kw: [])
    monkeypatch.setattr(run_parity_promotion_gate, "_run_matrix", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        run_parity_promotion_gate,
        "_evaluate_promotion",
        lambda *_a, **_kw: {"passed": True, "matrices": {}},
    )
    argv = ["--player1", "random", "--player2", "random", "--output-json", str(out_file)]
    monkeypatch.setattr(run_parity_promotion_gate.json, "dump", _failing_json_dump)
    with pytest.raises(OSError, match="simulated disk full"):
        run_parity_promotion_gate.main(argv)
    assert out_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [out_file]

    monkeypatch.setattr(run_parity_promotion_gate.json, "dump", _REAL_JSON_DUMP)
    run_parity_promotion_gate.main(argv)
    assert json.loads(out_file.read_text(encoding="utf-8"))["gate"]["passed"] is True
    assert list(tmp_path.iterdir()) == [out_file]
