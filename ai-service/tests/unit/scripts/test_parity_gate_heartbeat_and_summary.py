"""Regressions for parity gate heartbeat race and stale soak summary reuse."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

from scripts import run_canonical_selfplay_parity_gate as gate


def test_run_selfplay_soak_does_not_reuse_stale_summary_when_child_fails(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """A failed or timed-out soak must not return a previous run's soak summary JSON."""
    monkeypatch.setattr(gate, "AI_SERVICE_ROOT", tmp_path)
    db_path = tmp_path / "data" / "canonical_square8_2p.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    logs_dir = tmp_path / "logs" / "selfplay"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stale_path = logs_dir / "soak.canonical_square8_2p.square8.2p.canonical.summary.json"
    stale_payload = {"games_completed": 42, "stale": True}
    stale_path.write_text(json.dumps(stale_payload), encoding="utf-8")

    monkeypatch.setattr(
        gate,
        "_run_cmd",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, returncode=124),
    )

    result = gate.run_selfplay_soak(
        board_type="square8",
        num_games=5,
        db_path=db_path,
        seed=1,
        max_moves=200,
        num_players=2,
        difficulty_band="canonical",
    )

    assert result["returncode"] == 124
    assert result["summary"] is None
    assert json.loads(stale_path.read_text(encoding="utf-8")) == stale_payload


def test_run_selfplay_soak_publishes_fresh_summary_when_child_writes_valid_json(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Positive control: a fresh valid summary written by the child is parsed and published."""
    monkeypatch.setattr(gate, "AI_SERVICE_ROOT", tmp_path)
    db_path = tmp_path / "data" / "canonical_square8_2p.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    fresh_payload = {"games_completed": 5, "anomalies": 0}

    def fake_run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
        out_path = Path(cmd[cmd.index("--summary-json") + 1])
        out_path.write_text(json.dumps(fresh_payload), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr(gate, "_run_cmd", fake_run)

    result = gate.run_selfplay_soak(
        board_type="square8",
        num_games=5,
        db_path=db_path,
        seed=1,
        max_moves=200,
        num_players=2,
        difficulty_band="canonical",
    )

    assert result["returncode"] == 0
    assert result["summary"] == fresh_payload
    published = Path(result["summary_path"])
    assert json.loads(published.read_text(encoding="utf-8")) == fresh_payload


def test_heartbeat_cannot_overwrite_final_summary_after_stop(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """An in-flight heartbeat tick must not overwrite the final gate summary after stop."""
    summary_path = tmp_path / "parity_gate.json"
    db_path = tmp_path / "canonical.db"
    db_path.write_bytes(b"placeholder")

    in_db_read = threading.Event()
    allow_finish = threading.Event()
    db_read_finished = threading.Event()

    def slow_db_counts(_path: Path) -> dict[str, int]:
        in_db_read.set()
        allow_finish.wait(timeout=2.0)
        db_read_finished.set()
        return {"db_games_count": 3}

    monkeypatch.setattr(gate, "_try_read_db_counts", slow_db_counts)

    stop = gate._start_heartbeat(
        summary_path,
        {"stage": "parity_running"},
        heartbeat_seconds=0.01,
        db_path=db_path,
        stage_label="parity",
    )
    assert in_db_read.wait(timeout=2.0)

    # Release the slow DB read shortly after stop is requested so both joining and
    # non-joining implementations finish promptly without deadlocking.
    releaser = threading.Timer(0.05, allow_finish.set)
    releaser.start()
    try:
        stop.set()
        final_payload = {"stage": "complete", "passed_canonical_parity_gate": True}
        gate._write_json(summary_path, final_payload)
        assert db_read_finished.wait(timeout=2.0)
        # Allow any unjoined daemon thread to complete its write if it raced past stop.
        threading.Event().wait(0.05)
    finally:
        releaser.cancel()
        allow_finish.set()

    assert json.loads(summary_path.read_text(encoding="utf-8")) == final_payload
