"""Regression tests ensuring P2P Popen log handles and sync_models lock FDs close cleanly."""

from __future__ import annotations

import asyncio
import builtins
import fcntl
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"


def _load_script_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _install_tracked_open(monkeypatch, tmp_path: Path, redirected_targets: dict[str, Path]):
    real_open = builtins.open
    opened: list[tuple[str, object]] = []

    def tracking_open(file, mode="r", *args, **kwargs):
        key = str(file)
        target = redirected_targets.get(key, file)
        handle = real_open(target, mode, *args, **kwargs)
        if key in redirected_targets or str(target).startswith(str(tmp_path)):
            opened.append((key, handle))
        return handle

    monkeypatch.setattr(builtins, "open", tracking_open)
    return opened


@pytest.mark.parametrize("fail_popen", [False, True])
def test_data_pipeline_manager_closes_aggregate_and_export_log_handles(
    monkeypatch, tmp_path: Path, fail_popen: bool
):
    from scripts.p2p.managers import data_pipeline_manager as dpm_mod

    ai_root = tmp_path / "ai-service"
    selfplay_dir = ai_root / "data" / "selfplay" / "job1"
    selfplay_dir.mkdir(parents=True)
    games_dir = ai_root / "data" / "games"
    games_dir.mkdir(parents=True)
    scripts_dir = ai_root / "scripts"
    scripts_dir.mkdir(parents=True)

    # Create >1KB JSONL with >100 lines to trigger PART 1 aggregation
    jsonl_file = selfplay_dir / "games.jsonl"
    jsonl_file.write_text('{"game_id": "g", "winner": 1}\n' * 120, encoding="utf-8")
    (scripts_dir / "aggregate_jsonl_to_db.py").write_text("# stub\n", encoding="utf-8")

    # Create aggregated DB and export script to trigger PART 1b local NPZ export
    (games_dir / "jsonl_aggregated.db").write_bytes(b"placeholder")
    (scripts_dir / "export_replay_dataset.py").write_text("# stub\n", encoding="utf-8")

    manager = dpm_mod.DataPipelineManager(
        config=dpm_mod.DataPipelineConfig(consolidation_cycle_interval=1),
        orchestrator=SimpleNamespace(
            _get_ai_service_path=lambda: str(ai_root),
            node_id="node-1",
        ),
    )
    monkeypatch.setattr(manager, "get_db_game_count_sync", lambda _p: 600)
    monkeypatch.setattr(manager, "find_dbs_to_merge_sync", lambda *_a: [])

    def fake_popen(*_a, **_kw):
        if fail_popen:
            raise OSError("spawn failed")
        return SimpleNamespace(pid=4321)

    monkeypatch.setattr(dpm_mod.subprocess, "Popen", fake_popen)

    redirected = {
        "/tmp/jsonl_aggregate.log": tmp_path / "jsonl_aggregate.log",
        "/tmp/npz_export.log": tmp_path / "npz_export.log",
    }
    opened = _install_tracked_open(monkeypatch, tmp_path, redirected)

    asyncio.run(manager.consolidate_selfplay_data())

    agg_handles = [h for key, h in opened if key == "/tmp/jsonl_aggregate.log"]
    exp_handles = [h for key, h in opened if key == "/tmp/npz_export.log"]

    # When Popen fails in PART 1, outer try/except catches it before PART 1b runs.
    assert len(agg_handles) == 1
    assert agg_handles[0].closed
    if not fail_popen:
        assert len(exp_handles) == 1
        assert exp_handles[0].closed


def test_data_pipeline_manager_closes_npz_export_log_handle_on_popen_error(
    monkeypatch, tmp_path: Path
):
    from scripts.p2p.managers import data_pipeline_manager as dpm_mod

    ai_root = tmp_path / "ai-service"
    (ai_root / "data" / "selfplay").mkdir(parents=True)
    games_dir = ai_root / "data" / "games"
    games_dir.mkdir(parents=True)
    scripts_dir = ai_root / "scripts"
    scripts_dir.mkdir(parents=True)
    (games_dir / "jsonl_aggregated.db").write_bytes(b"placeholder")
    (scripts_dir / "export_replay_dataset.py").write_text("# stub\n", encoding="utf-8")

    manager = dpm_mod.DataPipelineManager(
        config=dpm_mod.DataPipelineConfig(consolidation_cycle_interval=1),
        orchestrator=SimpleNamespace(
            _get_ai_service_path=lambda: str(ai_root),
            node_id="node-1",
        ),
    )
    monkeypatch.setattr(manager, "get_db_game_count_sync", lambda _p: 600)
    monkeypatch.setattr(manager, "find_dbs_to_merge_sync", lambda *_a: [])

    def fail_popen(*_a, **_kw):
        raise OSError("export spawn failed")

    monkeypatch.setattr(dpm_mod.subprocess, "Popen", fail_popen)

    redirected = {"/tmp/npz_export.log": tmp_path / "npz_export.log"}
    opened = _install_tracked_open(monkeypatch, tmp_path, redirected)

    asyncio.run(manager.consolidate_selfplay_data())

    exp_handles = [h for key, h in opened if key == "/tmp/npz_export.log"]
    assert len(exp_handles) == 1
    assert exp_handles[0].closed


@pytest.mark.parametrize("fail_popen", [False, True])
def test_p2p_orchestrator_start_auto_training_closes_log_handle(
    monkeypatch, tmp_path: Path, fail_popen: bool
):
    from scripts import p2p_orchestrator as orch_mod

    orch = orch_mod.P2POrchestrator.__new__(orch_mod.P2POrchestrator)
    orch._get_ai_service_path = lambda: str(tmp_path)
    orch._get_script_path = lambda name: str(tmp_path / "scripts" / name)
    orch.self_info = SimpleNamespace(training_jobs=0)

    def fake_popen(*_a, **_kw):
        if fail_popen:
            raise OSError("training spawn failed")
        return SimpleNamespace(pid=9876)

    monkeypatch.setattr(orch_mod.subprocess, "Popen", fake_popen)
    opened = _install_tracked_open(monkeypatch, tmp_path, {})

    kind = SimpleNamespace(board="hex8", players=2, model_version="v2")
    asyncio.run(orch._start_auto_training(tmp_path / "train.npz", kind))

    training_logs = [h for key, h in opened if key.endswith("training.log")]
    assert len(training_logs) == 1
    assert training_logs[0].closed
    assert orch.self_info.training_jobs == (0 if fail_popen else 1)


def test_sync_models_closes_lock_fd_when_flock_contention_occurs(
    monkeypatch, tmp_path: Path
):
    mod = _load_script_module("test_sync_models_lock_mod", "sync_models.py")
    monkeypatch.setattr(sys, "argv", ["sync_models.py"])

    def busy_flock(_fd, _op):
        raise BlockingIOError("resource temporarily unavailable")

    monkeypatch.setattr(fcntl, "flock", busy_flock)
    redirected = {"/tmp/ringrift_sync_models.lock": tmp_path / "sync_models.lock"}
    opened = _install_tracked_open(monkeypatch, tmp_path, redirected)

    rc = mod.main()

    lock_handles = [h for key, h in opened if key == "/tmp/ringrift_sync_models.lock"]
    assert rc == 0
    assert len(lock_handles) == 1
    assert lock_handles[0].closed
