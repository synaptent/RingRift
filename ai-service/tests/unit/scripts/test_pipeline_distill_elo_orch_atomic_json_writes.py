"""Regression tests for atomic JSON writes in pipeline, distillation, Elo alert, and orchestrator scripts."""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import (
    crossboard_tier_orchestrator,
    data_pipeline_coordinator,
    distillation_daemon,
    elo_alerts,
)

_REAL_OPEN = builtins.open
_REAL_PATH_OPEN = Path.open


class _PartialFailStream:
    """Wrap a writable stream so the first write writes partial bytes then fails."""

    def __init__(self, inner: Any, message: str = "simulated disk full") -> None:
        self._inner = inner
        self._message = message

    def write(self, data: str) -> int:
        if data:
            self._inner.write(data[: min(len(data), 8)])
            self._inner.flush()
        raise OSError(self._message)

    def __enter__(self) -> _PartialFailStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return self._inner.__exit__(exc_type, exc, tb)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _patch_mid_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    target_dir: Path,
) -> None:
    """Fail the first text write open inside target_dir (direct or .atomic-* staged)."""
    resolved_dir = target_dir.resolve()
    armed = {"active": True}

    def _is_target_write(path_obj: Path, mode: str) -> bool:
        if "w" not in mode or "b" in mode:
            return False
        resolved = path_obj.resolve()
        if resolved.parent == resolved_dir:
            return True
        return (
            resolved.parent.parent == resolved_dir
            and resolved.parent.name.startswith(".atomic-")
        )

    def _maybe_wrap(handle: Any, path_obj: Path, mode: str) -> Any:
        if isinstance(handle, _PartialFailStream) or not armed["active"]:
            return handle
        if _is_target_write(path_obj, mode):
            armed["active"] = False
            return _PartialFailStream(handle)
        return handle

    def _patched_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = _REAL_OPEN(file, mode, *args, **kwargs)
        if isinstance(file, (str, os.PathLike)):
            return _maybe_wrap(handle, Path(file), mode)
        return handle

    def _patched_path_open(
        self: Path, mode: str = "r", *args: Any, **kwargs: Any
    ) -> Any:
        handle = _REAL_PATH_OPEN(self, mode, *args, **kwargs)
        return _maybe_wrap(handle, self, mode)

    monkeypatch.setattr(builtins, "open", _patched_open)
    monkeypatch.setattr(Path, "open", _patched_path_open)


def _leftover_staging_entries(directory: Path) -> list[str]:
    return [p.name for p in directory.iterdir() if p.name.startswith(".atomic-")]


def test_data_pipeline_coordinator_state_save_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "pipeline"
    state_dir.mkdir()
    state_path = state_dir / "pipeline_state.json"
    original = {"total_games_collected": 42, "current_model_version": "v1"}
    state_path.write_text(json.dumps(original), encoding="utf-8")

    state = data_pipeline_coordinator.PipelineState(
        total_games_collected=100, current_model_version="v2"
    )

    _patch_mid_write_failure(monkeypatch, state_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        state.save(state_path)
    assert json.loads(state_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(state_dir) == []

    monkeypatch.undo()
    state.save(state_path)
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["total_games_collected"] == 100
    assert saved["current_model_version"] == "v2"
    assert _leftover_staging_entries(state_dir) == []


def test_data_pipeline_coordinator_cli_help_without_pythonpath() -> None:
    ai_service_root = Path(__file__).resolve().parents[3]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "scripts/data_pipeline_coordinator.py", "--help"],
        cwd=str(ai_service_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_elo_alerts_save_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    state_path = data_dir / ".elo_alert_state.json"
    original = {"last_check": "prev", "production_models": ["m0"]}
    state_path.write_text(json.dumps(original), encoding="utf-8")

    monkeypatch.setattr(elo_alerts, "STATE_FILE", state_path)
    _patch_mid_write_failure(monkeypatch, data_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        elo_alerts.save_state({"last_check": "now", "production_models": ["m1"]})
    assert json.loads(state_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(data_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(elo_alerts, "STATE_FILE", state_path)
    elo_alerts.save_state({"last_check": "now", "production_models": ["m1"]})
    assert json.loads(state_path.read_text(encoding="utf-8")) == {
        "last_check": "now",
        "production_models": ["m1"],
    }
    assert _leftover_staging_entries(data_dir) == []


def test_distillation_daemon_meta_and_state_writes_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ai_root = tmp_path / "ai_root"
    nnue_dir = ai_root / "models" / "nnue"
    data_dir = ai_root / "data"
    nnue_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    # 1. run_distillation metadata JSON
    out_pt = nnue_dir / "nnue_square8_2p.pt"
    out_pt.write_bytes(b"distilled-weights")
    meta_path = out_pt.with_suffix(".meta.json")
    orig_meta = {"source_model": "prev.pth", "board_type": "square8"}
    meta_path.write_text(json.dumps(orig_meta), encoding="utf-8")

    src_model = tmp_path / "source.pth"
    src_model.write_bytes(b"src")
    db_path = tmp_path / "games.db"
    db_path.write_bytes(b"db")

    def _install_distill_fakes() -> None:
        monkeypatch.setattr(distillation_daemon, "AI_SERVICE_ROOT", ai_root)
        monkeypatch.setattr(
            distillation_daemon, "find_best_database", lambda _b: db_path
        )
        monkeypatch.setattr(
            distillation_daemon.subprocess,
            "run",
            lambda *_a, **_k: SimpleNamespace(
                returncode=0,
                stdout="Final correlation: 0.9\nFinal sign agreement: 0.95\n",
                stderr="",
            ),
        )

    _install_distill_fakes()
    _patch_mid_write_failure(monkeypatch, nnue_dir)
    job_fail = distillation_daemon.run_distillation(
        src_model, "square8", 2, distillation_daemon.DistillationConfig()
    )
    assert "simulated disk full" in (job_fail.error or "")
    assert json.loads(meta_path.read_text(encoding="utf-8")) == orig_meta
    assert _leftover_staging_entries(nnue_dir) == []

    monkeypatch.undo()
    _install_distill_fakes()
    job_ok = distillation_daemon.run_distillation(
        src_model, "square8", 2, distillation_daemon.DistillationConfig()
    )
    assert job_ok.success is True
    assert json.loads(meta_path.read_text(encoding="utf-8"))["source_model"] == str(
        src_model
    )
    assert _leftover_staging_entries(nnue_dir) == []

    # 2. DistillationDaemon._save_state
    state_path = data_dir / "distillation_daemon_state.json"
    orig_state = {"known_models": {"old.pth": "h0"}}
    state_path.write_text(json.dumps(orig_state), encoding="utf-8")

    monkeypatch.setattr(distillation_daemon, "AI_SERVICE_ROOT", ai_root)
    daemon = distillation_daemon.DistillationDaemon(
        distillation_daemon.DistillationConfig()
    )
    daemon.known_models["new.pth"] = "h1"

    _patch_mid_write_failure(monkeypatch, data_dir)
    daemon._save_state()
    assert json.loads(state_path.read_text(encoding="utf-8")) == orig_state
    assert _leftover_staging_entries(data_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(distillation_daemon, "AI_SERVICE_ROOT", ai_root)
    daemon._save_state()
    saved_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved_state["known_models"]["new.pth"] == "h1"
    assert _leftover_staging_entries(data_dir) == []


def test_crossboard_tier_orchestrator_reports_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    report_path = run_dir / crossboard_tier_orchestrator.ORCHESTRATOR_REPORT_FILENAME
    orig_report = {"candidate_id": "prev", "blocked": False}
    report_path.write_text(json.dumps(orig_report), encoding="utf-8")

    # 1. Parity-blocked report path
    monkeypatch.setattr(
        crossboard_tier_orchestrator,
        "run_parity_gate",
        lambda **_k: {"overall_passed": False},
    )
    _patch_mid_write_failure(monkeypatch, run_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        crossboard_tier_orchestrator.main(
            [
                "--candidate-id",
                "cand-1",
                "--run-dir",
                str(run_dir),
                "--configs",
                "square8_2p",
            ]
        )
    assert json.loads(report_path.read_text(encoding="utf-8")) == orig_report
    assert _leftover_staging_entries(run_dir) == []

    # 2. Full orchestrator report path
    monkeypatch.undo()
    monkeypatch.setattr(
        crossboard_tier_orchestrator,
        "run_all_evaluations",
        lambda **_k: [{"config_key": "square8_2p", "elo_estimate": 2050.0}],
    )
    _patch_mid_write_failure(monkeypatch, run_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        crossboard_tier_orchestrator.main(
            [
                "--candidate-id",
                "cand-1",
                "--run-dir",
                str(run_dir),
                "--configs",
                "square8_2p",
                "--skip-parity-gate",
            ]
        )
    assert json.loads(report_path.read_text(encoding="utf-8")) == orig_report
    assert _leftover_staging_entries(run_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(
        crossboard_tier_orchestrator,
        "run_all_evaluations",
        lambda **_k: [{"config_key": "square8_2p", "elo_estimate": 2050.0}],
    )
    rc = crossboard_tier_orchestrator.main(
        [
            "--candidate-id",
            "cand-1",
            "--run-dir",
            str(run_dir),
            "--configs",
            "square8_2p",
            "--skip-parity-gate",
            "--target-elo",
            "2000",
        ]
    )
    assert rc == 0
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["candidate_id"] == "cand-1"
    assert saved["promotion_check"]["eligible"] is True
    assert _leftover_staging_entries(run_dir) == []
