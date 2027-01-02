"""Regression tests for atomic JSON writes in promotion daemon, keepalive, idle GPU alert, and tier training pipeline."""

from __future__ import annotations

import builtins
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import (
    idle_gpu_alert,
    run_tier_training_pipeline,
    unified_promotion_daemon,
    universal_keepalive,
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


def test_unified_promotion_daemon_state_and_elo_gate_output_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "promo_state"
    state_dir.mkdir()
    state_path = state_dir / "promotion_daemon_state.json"
    orig_state = {"known_models": {"old": "h0"}, "promotion_history": []}
    state_path.write_text(json.dumps(orig_state), encoding="utf-8")

    monkeypatch.setattr(unified_promotion_daemon, "STATE_FILE", state_path)
    daemon = unified_promotion_daemon.UnifiedPromotionDaemon.__new__(
        unified_promotion_daemon.UnifiedPromotionDaemon
    )
    daemon.state = unified_promotion_daemon.DaemonState(known_models={"new": "h1"})

    _patch_mid_write_failure(monkeypatch, state_dir)
    # _save_state catches write exceptions; existing state must remain valid.
    daemon._save_state()
    assert json.loads(state_path.read_text(encoding="utf-8")) == orig_state
    assert _leftover_staging_entries(state_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(unified_promotion_daemon, "STATE_FILE", state_path)
    daemon._save_state()
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["known_models"] == {"new": "h1"}
    assert _leftover_staging_entries(state_dir) == []

    # No command reaches play_elo_gate today, and the module that played its games is gone.
    result = {
        "promote": True, "win_rate": 0.7, "wins": 70, "decisive_games": 100, "ci_lower": 0.6, "ci_upper": 0.78,
        "threshold": 0.55, "margin": 0.05, "estimated_elo_diff": 147.2, "total_games": 100,
        "stop_reason": "promote_confident",
    }
    gate = SimpleNamespace(run_promotion_tournament=lambda **_kwargs: result)
    monkeypatch.setitem(sys.modules, "scripts.elo_promotion_gate", gate)
    output_dir = tmp_path / "elo_gate"
    output_dir.mkdir()
    output = output_dir / "result.json"
    output.write_text('{"old": true}', encoding="utf-8")
    args = SimpleNamespace(
        candidate="new", baseline="old", threshold=0.55, confidence=0.95, min_games=30, max_games=200,
        board="square8", players=2, output=str(output),
    )

    with monkeypatch.context() as patch:
        _patch_mid_write_failure(patch, output_dir)
        with pytest.raises(OSError, match="simulated disk full"):
            unified_promotion_daemon.play_elo_gate(args)
    assert json.loads(output.read_text(encoding="utf-8")) == {"old": True}
    assert _leftover_staging_entries(output_dir) == []

    assert unified_promotion_daemon.play_elo_gate(args) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert _leftover_staging_entries(output_dir) == []


def test_universal_keepalive_escalation_save_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "keepalive"
    state_dir.mkdir()
    state_path = state_dir / "escalation_state.json"
    orig_state = {
        "p2p_down": {
            "issue_type": "p2p_down",
            "current_tier": 1,
            "attempts_in_tier": 1,
            "last_action_time": 1.0,
            "first_failure_time": 1.0,
            "total_recoveries": 0,
            "consecutive_failures": 1,
        }
    }
    state_path.write_text(json.dumps(orig_state), encoding="utf-8")

    mgr = universal_keepalive.EscalationManager("host-1", state_file=state_path)
    mgr.get_state("p2p_down").first_failure_time = 999.0

    _patch_mid_write_failure(monkeypatch, state_dir)
    # _save_state catches OSError; existing escalation state must remain valid.
    mgr._save_state()
    assert json.loads(state_path.read_text(encoding="utf-8")) == orig_state
    assert _leftover_staging_entries(state_dir) == []

    monkeypatch.undo()
    mgr._save_state()
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["p2p_down"]["first_failure_time"] == 999.0
    assert _leftover_staging_entries(state_dir) == []


def test_universal_keepalive_cli_help_without_pythonpath() -> None:
    ai_service_root = Path(__file__).resolve().parents[3]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "scripts/universal_keepalive.py", "--help"],
        cwd=str(ai_service_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_universal_keepalive_standalone_fallback_atomic_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = builtins.__import__

    def block_app_import(name: str, *args, **kwargs):
        if name == "app" or name.startswith("app."):
            raise ImportError("simulated standalone environment without app package")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_app_import)
    spec = importlib.util.spec_from_file_location(
        "universal_keepalive_standalone_atomic",
        Path(universal_keepalive.__file__),
    )
    assert spec is not None and spec.loader is not None
    standalone_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = standalone_mod
    try:
        spec.loader.exec_module(standalone_mod)
    finally:
        sys.modules.pop(spec.name, None)

    monkeypatch.undo()
    state_dir = tmp_path / "standalone_state"
    state_dir.mkdir()
    state_path = state_dir / "escalation.json"
    orig_state = {"p2p_down": {"attempts": 1}}
    state_path.write_text(json.dumps(orig_state), encoding="utf-8")

    # Mid-write failure using fallback atomic_write preserves existing JSON and removes temp file
    with (
        pytest.raises(OSError, match="simulated disk full"),
        standalone_mod.atomic_write(state_path, encoding="utf-8") as handle,
    ):
        handle.write('{"partial": ')
        handle.flush()
        raise OSError("simulated disk full")
    assert json.loads(state_path.read_text(encoding="utf-8")) == orig_state
    assert list(state_dir.glob("*.tmp")) == []

    # Positive fallback write updates file via os.replace and leaves no temp file
    mgr = standalone_mod.EscalationManager("host-1", state_file=state_path)
    mgr.states["p2p_down"] = standalone_mod.EscalationState(
        issue_type="p2p_down",
        first_failure_time=123.0,
    )
    mgr._save_state()
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["p2p_down"]["first_failure_time"] == 123.0
    assert list(state_dir.glob("*.tmp")) == []


def test_idle_gpu_alert_save_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "idle_gpu"
    state_dir.mkdir()
    state_path = state_dir / "idle_gpu_state.json"
    orig_state = {"host-1": {"first_idle_at": 10.0, "last_check_at": 20.0}}
    state_path.write_text(json.dumps(orig_state), encoding="utf-8")

    new_state = {
        "host-1": idle_gpu_alert.IdleGPUState(
            node_id="host-1",
            first_idle_at=100.0,
            last_check_at=200.0,
            gpu_name="GPU-Test",
            gpu_percent=2.0,
            cpu_percent=5.0,
            external_work=False,
        )
    }

    monkeypatch.setattr(idle_gpu_alert, "STATE_FILE", state_path)
    _patch_mid_write_failure(monkeypatch, state_dir)
    # save_state catches Exception; existing idle state must remain intact.
    idle_gpu_alert.save_state(new_state)
    assert json.loads(state_path.read_text(encoding="utf-8")) == orig_state
    assert _leftover_staging_entries(state_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(idle_gpu_alert, "STATE_FILE", state_path)
    idle_gpu_alert.save_state(new_state)
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["host-1"]["first_idle_at"] == 100.0
    assert _leftover_staging_entries(state_dir) == []


def test_run_tier_training_pipeline_json_writes_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "tier_run"
    run_dir.mkdir()

    # 1. _update_status_json
    status_path = run_dir / "status.json"
    orig_status = {"tier": "D2", "candidate_id": "prev"}
    status_path.write_text(json.dumps(orig_status), encoding="utf-8")

    _patch_mid_write_failure(monkeypatch, run_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        run_tier_training_pipeline._update_status_json(
            run_dir=run_dir,
            tier="D4",
            board="square8",
            num_players=2,
            candidate_id="cand-1",
        )
    assert json.loads(status_path.read_text(encoding="utf-8")) == orig_status
    assert _leftover_staging_entries(run_dir) == []

    monkeypatch.undo()
    run_tier_training_pipeline._update_status_json(
        run_dir=run_dir,
        tier="D4",
        board="square8",
        num_players=2,
        candidate_id="cand-1",
    )
    assert json.loads(status_path.read_text(encoding="utf-8"))["candidate_id"] == "cand-1"
    assert _leftover_staging_entries(run_dir) == []

    # 2. _run_d4_training -> search_persona.json
    persona_path = run_dir / "search_persona.json"
    orig_persona = {"candidate_id": "prev-persona"}
    persona_path.write_text(json.dumps(orig_persona), encoding="utf-8")

    fake_args = SimpleNamespace(
        tier="D4",
        board="square8",
        num_players=2,
        demo=True,
        seed=1,
    )
    tier_cfg = {"training": {"mode": "search_persona", "search_type": "mcts"}}

    _patch_mid_write_failure(monkeypatch, run_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        run_tier_training_pipeline._run_d4_training(
            fake_args, tier_cfg, "cand-d4", run_dir
        )
    assert json.loads(persona_path.read_text(encoding="utf-8")) == orig_persona
    assert _leftover_staging_entries(run_dir) == []

    monkeypatch.undo()
    run_tier_training_pipeline._run_d4_training(fake_args, tier_cfg, "cand-d4", run_dir)
    assert json.loads(persona_path.read_text(encoding="utf-8"))["candidate_id"] == "cand-d4"
    assert _leftover_staging_entries(run_dir) == []

    # 3. main() -> training_report.json
    report_path = run_dir / "training_report.json"
    orig_report = {"candidate_id": "prev-report"}
    report_path.write_text(json.dumps(orig_report), encoding="utf-8")

    def _install_main_fakes() -> None:
        monkeypatch.setattr(
            run_tier_training_pipeline, "_run_training_preflight", lambda _a: None
        )
        monkeypatch.setattr(
            run_tier_training_pipeline,
            "load_tier_config",
            lambda _c, _t: ({"training": {"mode": "neural"}}, {}),
        )
        monkeypatch.setattr(
            run_tier_training_pipeline, "_get_ladder_config", lambda _a: None
        )
        monkeypatch.setattr(
            run_tier_training_pipeline,
            "_run_neural_tier_training",
            lambda *_a, **_k: {"run_dir": str(run_dir), "success": True},
        )

    _install_main_fakes()
    _patch_mid_write_failure(monkeypatch, run_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        run_tier_training_pipeline.main(
            [
                "--tier",
                "D6",
                "--board",
                "square8",
                "--num-players",
                "2",
                "--candidate-id",
                "cand-d6",
                "--run-dir",
                str(run_dir),
                "--demo",
                "--skip-preflight",
            ]
        )
    assert json.loads(report_path.read_text(encoding="utf-8")) == orig_report
    assert _leftover_staging_entries(run_dir) == []

    monkeypatch.undo()
    _install_main_fakes()
    rc = run_tier_training_pipeline.main(
        [
            "--tier",
            "D6",
            "--board",
            "square8",
            "--num-players",
            "2",
            "--candidate-id",
            "cand-d6",
            "--run-dir",
            str(run_dir),
            "--demo",
            "--skip-preflight",
        ]
    )
    assert rc == 0
    assert json.loads(report_path.read_text(encoding="utf-8"))["candidate_id"] == "cand-d6"
    assert _leftover_staging_entries(run_dir) == []
