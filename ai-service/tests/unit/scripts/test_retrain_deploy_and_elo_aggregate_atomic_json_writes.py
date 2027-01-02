"""Regression tests for atomic JSON writes in retrain, deploy, and report-aggregation scripts."""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts import (
    aggregate_elo_results,
    auto_deploy_models,
    auto_retrain,
    collect_last24h_selfplay_reports,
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


def test_auto_retrain_save_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    state_file = state_dir / "retrain_state.json"
    original = {"square8_2p": {"board": "square8", "players": 2, "last_trained_games": 10}}
    state_file.write_text(json.dumps(original), encoding="utf-8")

    cfg = auto_retrain.RetrainConfig(state_file=state_file)
    states = {
        "square8_2p": auto_retrain.TrainingState(
            board="square8", players=2, last_trained_games=25
        )
    }

    _patch_mid_write_failure(monkeypatch, state_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        auto_retrain.save_state(cfg, states)

    assert json.loads(state_file.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(state_dir) == []

    monkeypatch.undo()
    auto_retrain.save_state(cfg, states)
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved["square8_2p"]["last_trained_games"] == 25
    assert _leftover_staging_entries(state_dir) == []


def test_aggregate_elo_results_writes_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results_dir = tmp_path / "cluster_elo_results"
    results_dir.mkdir()
    host_file = results_dir / "192_0_2_10.json"
    orig_host = {"results": [{"model_name": "prev"}]}
    host_file.write_text(json.dumps(orig_host), encoding="utf-8")

    agg_dir = tmp_path / "agg"
    agg_dir.mkdir()
    agg_file = agg_dir / "aggregated_gauntlet_results.json"
    orig_agg = {"num_models": 0, "results": []}
    agg_file.write_text(json.dumps(orig_agg), encoding="utf-8")

    def _install_collect_fakes() -> None:
        monkeypatch.setattr(aggregate_elo_results, "RESULTS_DIR", results_dir)
        monkeypatch.setattr(
            aggregate_elo_results, "ALL_NODES", [("192.0.2.10", "ubuntu")]
        )
        monkeypatch.setattr(
            aggregate_elo_results,
            "collect_from_node",
            lambda _host, _user: {
                "_source": "192.0.2.10",
                "board_type": "square8",
                "num_players": 2,
                "results": [{"model_name": "m1", "score": 0.75}],
            },
        )

    _install_collect_fakes()
    _patch_mid_write_failure(monkeypatch, results_dir)
    aggregate_elo_results.collect_all_results()
    assert json.loads(host_file.read_text(encoding="utf-8")) == orig_host
    assert _leftover_staging_entries(results_dir) == []

    monkeypatch.undo()
    _install_collect_fakes()
    collected = aggregate_elo_results.collect_all_results()
    assert len(collected) == 1
    assert json.loads(host_file.read_text(encoding="utf-8"))["results"][0]["model_name"] == "m1"
    assert _leftover_staging_entries(results_dir) == []

    models = aggregate_elo_results.aggregate_results(collected)
    monkeypatch.setattr(aggregate_elo_results, "AGGREGATED_FILE", agg_file)
    _patch_mid_write_failure(monkeypatch, agg_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        aggregate_elo_results.save_aggregated(models)
    assert json.loads(agg_file.read_text(encoding="utf-8")) == orig_agg
    assert _leftover_staging_entries(agg_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(aggregate_elo_results, "AGGREGATED_FILE", agg_file)
    aggregate_elo_results.save_aggregated(models)
    saved_agg = json.loads(agg_file.read_text(encoding="utf-8"))
    assert saved_agg["num_models"] == 1
    assert _leftover_staging_entries(agg_dir) == []


def test_auto_deploy_models_writes_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. save_deployment_log
    log_dir = tmp_path / "deploy_logs"
    log_dir.mkdir()
    log_path = log_dir / "deployment_log.json"
    orig_log = [{"model_path": "prev.pt"}]
    log_path.write_text(json.dumps(orig_log), encoding="utf-8")

    record = auto_deploy_models.DeploymentRecord(
        model_path="models/new.pt",
        model_hash="abc123",
        board_type="square8",
        num_players=2,
        deployment_time="2026-01-01T00:00:00",
        evaluation_result={"win_rate": 0.6},
        deployed_to=["sandbox"],
        promoted=True,
    )

    monkeypatch.setattr(auto_deploy_models, "DEPLOYMENT_LOG", log_path)
    _patch_mid_write_failure(monkeypatch, log_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        auto_deploy_models.save_deployment_log([record])
    assert json.loads(log_path.read_text(encoding="utf-8")) == orig_log
    assert _leftover_staging_entries(log_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(auto_deploy_models, "DEPLOYMENT_LOG", log_path)
    auto_deploy_models.save_deployment_log([record])
    assert json.loads(log_path.read_text(encoding="utf-8"))[0]["model_hash"] == "abc123"
    assert _leftover_staging_entries(log_dir) == []

    # 2. deploy_to_sandbox manifest JSON
    sandbox_dir = tmp_path / "sandbox"
    sandbox_dir.mkdir()
    src_model = tmp_path / "src_model.pt"
    src_model.write_bytes(b"weights-data")
    manifest_path = sandbox_dir / "nnue_square8_2p.pt.json"
    orig_manifest = {"model": "nnue_square8_2p.pt", "hash": "prevhash"}
    manifest_path.write_text(json.dumps(orig_manifest), encoding="utf-8")

    monkeypatch.setattr(auto_deploy_models, "SANDBOX_MODEL_DIR", sandbox_dir)
    _patch_mid_write_failure(monkeypatch, sandbox_dir)
    ok = auto_deploy_models.deploy_to_sandbox(src_model, "square8", 2)
    assert ok is False
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == orig_manifest
    assert _leftover_staging_entries(sandbox_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(auto_deploy_models, "SANDBOX_MODEL_DIR", sandbox_dir)
    ok = auto_deploy_models.deploy_to_sandbox(src_model, "square8", 2)
    assert ok is True
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["model"] == "nnue_square8_2p.pt"
    assert _leftover_staging_entries(sandbox_dir) == []

    # 3. trigger_retraining queue JSON
    ai_root = tmp_path / "ai_root"
    queue_dir = ai_root / "logs" / "deployment"
    queue_dir.mkdir(parents=True)
    queue_path = queue_dir / "retrain_queue.json"
    orig_queue = [{"board_type": "hex8", "num_players": 2, "reason": "prev"}]
    queue_path.write_text(json.dumps(orig_queue), encoding="utf-8")

    monkeypatch.setattr(auto_deploy_models, "AI_SERVICE_ROOT", ai_root)
    _patch_mid_write_failure(monkeypatch, queue_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        auto_deploy_models.trigger_retraining("square8", 2, "regression", 500)
    assert json.loads(queue_path.read_text(encoding="utf-8")) == orig_queue
    assert _leftover_staging_entries(queue_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(auto_deploy_models, "AI_SERVICE_ROOT", ai_root)
    auto_deploy_models.trigger_retraining("square8", 2, "regression", 500)
    saved_queue = json.loads(queue_path.read_text(encoding="utf-8"))
    assert len(saved_queue) == 2
    assert saved_queue[1]["reason"] == "regression"
    assert _leftover_staging_entries(queue_dir) == []


def test_collect_last24h_selfplay_reports_summary_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ai_root = tmp_path / "ai_root"
    ts = "20260102T030405Z"
    out_dir = ai_root / "logs" / "selfplay" / "collected_last24h" / ts
    out_dir.mkdir(parents=True)
    summary_path = out_dir / "collection_summary.json"
    orig_summary = {"timestamp": ts, "ok": ["prev"], "failed": []}
    summary_path.write_text(json.dumps(orig_summary), encoding="utf-8")

    fake_host = collect_last24h_selfplay_reports.HostConfig(
        name="host-1", ssh_host="192.0.2.10", ssh_user="ubuntu"
    )
    fake_res = collect_last24h_selfplay_reports.HostCollectionResult(
        host="host-1", ok=True
    )

    def _install_fakes() -> None:
        monkeypatch.setattr(collect_last24h_selfplay_reports, "AI_SERVICE_ROOT", ai_root)
        monkeypatch.setattr(
            collect_last24h_selfplay_reports, "load_all_hosts", lambda: [fake_host]
        )
        monkeypatch.setattr(
            collect_last24h_selfplay_reports,
            "collect_local",
            lambda **_kwargs: collect_last24h_selfplay_reports.HostCollectionResult(
                host="local", ok=True
            ),
        )
        monkeypatch.setattr(
            collect_last24h_selfplay_reports,
            "collect_from_host",
            lambda *_a, **_k: fake_res,
        )
        monkeypatch.setattr(
            collect_last24h_selfplay_reports, "merge_reports", lambda _out: None
        )

    _install_fakes()
    _patch_mid_write_failure(monkeypatch, out_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        collect_last24h_selfplay_reports.main(["--timestamp", ts, "--no-deploy"])
    assert json.loads(summary_path.read_text(encoding="utf-8")) == orig_summary
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    _install_fakes()
    rc = collect_last24h_selfplay_reports.main(["--timestamp", ts, "--no-deploy"])
    assert rc == 0
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert sorted(saved["ok"]) == ["host-1", "local"]
    assert _leftover_staging_entries(out_dir) == []


@pytest.mark.parametrize(
    "script_rel",
    [
        "scripts/aggregate_elo_results.py",
        "scripts/collect_last24h_selfplay_reports.py",
    ],
)
def test_scripts_run_cli_help_without_pythonpath(script_rel: str) -> None:
    ai_service_root = Path(__file__).resolve().parents[3]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, script_rel, "--help"],
        cwd=str(ai_service_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
