"""Regression tests for atomic JSON writes in selfplay, data pipeline, guard, and monitor scripts."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import pytest

from app.models import BoardType
from scripts import (
    monitor_48h,
    run_data_pipeline,
    run_distributed_selfplay,
    vastai_termination_guard,
)


class _PartialFailStream:
    """Wrap a text file handle so writing truncates/writes partial JSON then raises OSError."""

    def __init__(self, inner):
        self._inner = inner
        self._failed = False

    def write(self, data: str) -> int:
        if not self._failed and data:
            self._failed = True
            self._inner.write(data[:10])
            self._inner.flush()
            raise OSError("simulated disk full during JSON write")
        return self._inner.write(data)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._inner.__exit__(exc_type, exc, tb)


def _patch_write_failure(monkeypatch: pytest.MonkeyPatch, target_dir: Path, fail_on_write: int = 1):
    """Fail the Nth text write open inside target_dir (direct or atomic staging)."""
    real_open = builtins.open
    real_path_open = Path.open
    resolved_dir = target_dir.resolve()
    write_calls = {"count": 0}

    def _should_fail(path: Path, mode: str) -> bool:
        if "w" not in mode or "b" in mode:
            return False
        resolved = path.resolve()
        in_direct_dir = resolved.parent == resolved_dir
        in_staging_dir = (
            resolved.parent.parent == resolved_dir
            and resolved.parent.name.startswith(".atomic-")
        )
        if not (in_direct_dir or in_staging_dir):
            return False
        write_calls["count"] += 1
        return write_calls["count"] == fail_on_write

    def failing_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if isinstance(file, (str, Path)) and _should_fail(Path(file), mode):
            return _PartialFailStream(handle)
        return handle

    def failing_path_open(self: Path, mode="r", *args, **kwargs):
        handle = real_path_open(self, mode, *args, **kwargs)
        if _should_fail(self, mode):
            return _PartialFailStream(handle)
        return handle

    monkeypatch.setattr(builtins, "open", failing_open)
    monkeypatch.setattr(Path, "open", failing_path_open)
    return write_calls


def _assert_no_atomic_leftovers(directory: Path) -> None:
    assert list(directory.glob(".atomic-*")) == []


def test_run_distributed_selfplay_telemetry_and_checkpoint_preserve_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    telemetry_file = tmp_path / "telemetry.json"
    prior_telemetry = {"worker_id": "w1", "games_completed": 5}
    telemetry_file.write_text(json.dumps(prior_telemetry), encoding="utf-8")

    telemetry = run_distributed_selfplay.Telemetry(
        worker_id="w1",
        output_path=str(telemetry_file),
        log_interval=1,
    )
    telemetry.games_completed = 10
    telemetry.samples_generated = 250
    telemetry.wins_by_player = {1: 6, 2: 4}

    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=1)
    telemetry._write_metrics()
    assert json.loads(telemetry_file.read_text(encoding="utf-8")) == prior_telemetry
    _assert_no_atomic_leftovers(tmp_path)

    monkeypatch.undo()
    telemetry._write_metrics()
    assert json.loads(telemetry_file.read_text(encoding="utf-8"))["games_completed"] == 10
    _assert_no_atomic_leftovers(tmp_path)

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    ckpt_file = ckpt_dir / "worker_checkpoint.json"
    prior_ckpt = {"worker_id": "w1", "games_completed": 5}
    ckpt_file.write_text(json.dumps(prior_ckpt), encoding="utf-8")

    config = run_distributed_selfplay.WorkerConfig(
        worker_id="w1",
        num_games=10,
        board_type=BoardType.SQUARE8,
        num_players=2,
        max_moves=200,
        seed=42,
        engine_mode="heuristic",
        difficulty_band="medium",
        output_uri=f"file://{tmp_path / 'out.jsonl'}",
        checkpoint_interval=5,
        checkpoint_path=str(ckpt_file),
        sample_every_n_moves=1,
        gc_interval=10,
    )

    _patch_write_failure(monkeypatch, ckpt_dir, fail_on_write=1)
    run_distributed_selfplay.save_checkpoint(config, 10, 250, {1: 6, 2: 4})
    assert json.loads(ckpt_file.read_text(encoding="utf-8")) == prior_ckpt
    _assert_no_atomic_leftovers(ckpt_dir)

    monkeypatch.undo()
    run_distributed_selfplay.save_checkpoint(config, 10, 250, {1: 6, 2: 4})
    assert json.loads(ckpt_file.read_text(encoding="utf-8"))["games_completed"] == 10
    _assert_no_atomic_leftovers(ckpt_dir)


def test_run_data_pipeline_stats_write_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stats_dir = tmp_path / "logs" / "pipeline"
    stats_dir.mkdir(parents=True)
    stats_file = stats_dir / "data_pipeline_stats.json"
    prior_stats = {"games_imported": 12, "errors": []}
    stats_file.write_text(json.dumps(prior_stats), encoding="utf-8")

    class _FakePipeline:
        def __init__(self, **_kwargs):
            pass

        def run_pipeline(self, **_kwargs):
            return run_data_pipeline.PipelineStats(
                sync_started="2027-01-01T00:00:00",
                sync_completed="2027-01-01T00:01:00",
                games_imported=42,
            )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_data_pipeline, "DataPipeline", _FakePipeline)
    monkeypatch.setattr(sys, "argv", ["run_data_pipeline.py", "--convert-only"])

    _patch_write_failure(monkeypatch, stats_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        run_data_pipeline.main()
    assert json.loads(stats_file.read_text(encoding="utf-8")) == prior_stats
    _assert_no_atomic_leftovers(stats_dir)

    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_data_pipeline, "DataPipeline", _FakePipeline)
    monkeypatch.setattr(sys, "argv", ["run_data_pipeline.py", "--convert-only"])
    rc = run_data_pipeline.main()
    assert rc == 0
    assert json.loads(stats_file.read_text(encoding="utf-8"))["games_imported"] == 42
    _assert_no_atomic_leftovers(stats_dir)


def test_vastai_termination_guard_manifest_write_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_file = tmp_path / ".emergency_sync_manifest.json"
    prior_manifest = {"instance_id": "inst-prior", "total_games": 3}
    manifest_file.write_text(json.dumps(prior_manifest), encoding="utf-8")

    db_file = tmp_path / "selfplay.db"
    db_file.write_bytes(b"")

    cfg = vastai_termination_guard.GuardConfig(
        instance_id="inst-1",
        data_dir=str(tmp_path),
    )
    guard = vastai_termination_guard.VastaiTerminationGuard(cfg)
    monkeypatch.setattr(guard, "_count_games_in_db", lambda _p: 7)
    monkeypatch.setattr(guard, "_count_local_games", lambda: 7)

    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=1)
    result = guard._write_pre_sync_manifest([db_file])
    assert result is None
    assert json.loads(manifest_file.read_text(encoding="utf-8")) == prior_manifest
    _assert_no_atomic_leftovers(tmp_path)

    monkeypatch.undo()
    monkeypatch.setattr(guard, "_count_games_in_db", lambda _p: 7)
    monkeypatch.setattr(guard, "_count_local_games", lambda: 7)
    written = guard._write_pre_sync_manifest([db_file])
    assert written == manifest_file
    assert json.loads(manifest_file.read_text(encoding="utf-8"))["total_games"] == 7
    _assert_no_atomic_leftovers(tmp_path)


def test_monitor_48h_summary_write_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_dir = tmp_path / "monitor"
    log_dir.mkdir()
    log_file = log_dir / "cluster_status.jsonl"
    summary_file = log_dir / "summary.json"
    prior_summary = {
        "last_update": "2027-01-01T00:00:00",
        "total_checks": 4,
        "total_alerts": 1,
        "started_at": "2027-01-01T00:00:00",
    }
    summary_file.write_text(json.dumps(prior_summary), encoding="utf-8")

    monkeypatch.setattr(monitor_48h, "LOG_DIR", log_dir)
    monkeypatch.setattr(monitor_48h, "LOG_FILE", log_file)
    monkeypatch.setattr(monitor_48h, "SUMMARY_FILE", summary_file)

    status = {
        "timestamp": "2027-01-01T01:00:00",
        "cluster_reachable": True,
        "endpoints_responding": 1,
        "total_endpoints": 1,
    }

    _patch_write_failure(monkeypatch, log_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        monitor_48h.log_status(status, [])
    assert json.loads(summary_file.read_text(encoding="utf-8")) == prior_summary
    _assert_no_atomic_leftovers(log_dir)

    monkeypatch.undo()
    monkeypatch.setattr(monitor_48h, "LOG_DIR", log_dir)
    monkeypatch.setattr(monitor_48h, "LOG_FILE", log_file)
    monkeypatch.setattr(monitor_48h, "SUMMARY_FILE", summary_file)
    monitor_48h.log_status(status, [])
    saved = json.loads(summary_file.read_text(encoding="utf-8"))
    assert saved["total_checks"] == 5
    assert saved["last_update"] == "2027-01-01T01:00:00"
    _assert_no_atomic_leftovers(log_dir)
