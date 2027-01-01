"""Tests for atomic JSON writes in golden-candidate, canonical-scan, and parity CLI scripts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import (
    find_golden_candidates,
    run_automated_parity_gate,
    run_parity_and_history_gate,
    run_parity_validation,
    scan_canonical_games,
)


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def test_find_golden_candidates_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_golden_candidates.main must not corrupt an existing output JSON on write failure."""
    out_path = tmp_path / "candidates.json"
    sentinel = '[{"previous": true}]\n'
    out_path.write_text(sentinel, encoding="utf-8")
    fake_db = tmp_path / "empty.db"
    fake_db.write_bytes(b"")

    monkeypatch.setattr(find_golden_candidates, "_collect_db_paths", lambda *_a, **_kw: [fake_db])
    monkeypatch.setattr(find_golden_candidates, "find_candidates_in_db", lambda *_a, **_kw: [])
    monkeypatch.setattr(find_golden_candidates.json, "dump", _failing_json_dump)
    monkeypatch.setattr(
        sys,
        "argv",
        ["find_golden_candidates.py", "--db", str(fake_db), "--output", str(out_path)],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        find_golden_candidates.main()

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == ["candidates.json", "empty.db"]


def test_scan_canonical_games_save_state_preserves_existing_file_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scan_canonical_games.save_state must preserve an existing checkpoint file on write failure."""
    state_path = tmp_path / "scan_state.json"
    sentinel = '{"previous_checkpoint": 1}\n'
    state_path.write_text(sentinel, encoding="utf-8")

    state = scan_canonical_games.ScanState()
    monkeypatch.setattr(scan_canonical_games.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        scan_canonical_games.save_state(state, state_path)

    assert state_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["scan_state.json"]


def test_run_parity_and_history_gate_preserves_existing_summary_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_parity_and_history_gate.main must preserve an existing summary JSON on write failure."""
    db_path = tmp_path / "sample.db"
    db_path.write_bytes(b"")
    summary_path = tmp_path / "gate_summary.json"
    sentinel = '{"canonical_ok": true}\n'
    summary_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(run_parity_and_history_gate, "infer_board_type", lambda _p: "square8")

    def _fake_run_cmd(cmd, *_a, **_kw):
        if "--summary-json" in cmd:
            idx = cmd.index("--summary-json") + 1
            Path(cmd[idx]).write_text(
                json.dumps({"passed_canonical_parity_gate": True}), encoding="utf-8"
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(run_parity_and_history_gate, "run_cmd", _fake_run_cmd)
    monkeypatch.setattr(run_parity_and_history_gate.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        run_parity_and_history_gate.main(
            ["--db", str(db_path), "--summary-json", str(summary_path)]
        )

    assert summary_path.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == ["gate_summary.json", "sample.db"]


def test_run_automated_parity_gate_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_automated_parity_gate.main must preserve an existing output JSON on write failure."""
    out_path = tmp_path / "gate_out.json"
    sentinel = '{"passed": true}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        run_automated_parity_gate,
        "run_contract_vectors_check",
        lambda *_a, **_kw: run_automated_parity_gate.ParityGateResult(
            suite="contract_vectors_v2",
            passed=True,
            total_cases=1,
            mismatches=0,
            mismatch_rate=0.0,
            details={},
            not_compared=0,
        ),
    )
    monkeypatch.setattr(run_automated_parity_gate.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        run_automated_parity_gate.main(
            [
                "--skip-database-parity",
                "--skip-plateau-snapshots",
                "--output-json",
                str(out_path),
            ]
        )

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["gate_out.json"]


def test_run_parity_validation_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_parity_validation.main must preserve an existing output JSON on write failure."""
    db_path = tmp_path / "sample.db"
    db_path.write_bytes(b"")
    out_path = tmp_path / "validation.json"
    sentinel = '{"passed": true}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        run_parity_validation,
        "validate_database",
        lambda *_a, **_kw: {
            "database": str(db_path),
            "total_games_checked": 1,
            "games_passed": 1,
            "games_with_semantic_divergence": 0,
            "games_with_replay_errors": 0,
            "divergence_details": [],
            "games_not_compared": [],
            "error": None,
        },
    )
    monkeypatch.setattr(run_parity_validation.json, "dump", _failing_json_dump)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_parity_validation.py",
            "--databases",
            str(db_path),
            "--output-json",
            str(out_path),
            "--quiet",
        ],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        run_parity_validation.main()

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sample.db", "validation.json"]


def test_run_parity_and_history_gate_direct_cli_without_pythonpath() -> None:
    """Direct python scripts/run_parity_and_history_gate.py --help must work without PYTHONPATH."""
    ai_service_root = Path(__file__).resolve().parents[3]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "scripts/run_parity_and_history_gate.py", "--help"],
        cwd=str(ai_service_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
