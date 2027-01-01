"""Regression tests for atomic JSON writes in DynamicHostRegistry and P2P managers/loops.

Verifies that mid-write failures preserve pre-existing JSON files untouched and
leave zero temporary files across:
1. app.distributed.dynamic_registry.DynamicHostRegistry._save_state()
2. scripts.p2p.managers.cmaes_coordinator.CMAESCoordinator.propagate_weights()
3. scripts.p2p.managers.cmaes_coordinator.CMAESCoordinator._save_weights()
4. scripts.p2p.managers.sync_planner.SyncPlanner.save_manifest_to_cache()
5. scripts.p2p.loops.tournament_data_pipeline_loop.TournamentDataPipelineLoop._save_exported_tracking()
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.distributed import dynamic_registry
from scripts.p2p.loops import tournament_data_pipeline_loop
from scripts.p2p.managers import cmaes_coordinator, sync_planner

_REAL_JSON_DUMP = json.dump


def _failing_json_dump(*_args: Any, **_kwargs: Any) -> None:
    fp = _args[1] if len(_args) > 1 else _kwargs.get("fp")
    if fp is not None:
        fp.write('{"partial": ')
    raise OSError("simulated disk full mid-write")


def test_dynamic_registry_save_state_preserves_existing_on_midwrite_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "dynamic_registry.json"
    original = '{"timestamp": "2026-01-01T00:00:00", "nodes": {"n1": {}}}'
    state_file.write_text(original, encoding="utf-8")

    reg = dynamic_registry.DynamicHostRegistry.__new__(
        dynamic_registry.DynamicHostRegistry
    )
    reg._lock = threading.RLock()
    reg._nodes = {}
    reg._state_file = state_file

    monkeypatch.setattr(dynamic_registry.json, "dump", _failing_json_dump)
    reg._save_state()

    assert state_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [state_file]

    monkeypatch.setattr(dynamic_registry.json, "dump", _REAL_JSON_DUMP)
    reg._save_state()
    assert json.loads(state_file.read_text(encoding="utf-8"))["nodes"] == {}
    assert list(tmp_path.iterdir()) == [state_file]


@pytest.mark.asyncio
async def test_cmaes_coordinator_propagate_and_save_weights_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coord = cmaes_coordinator.CMAESCoordinator.__new__(
        cmaes_coordinator.CMAESCoordinator
    )
    coord.config = SimpleNamespace(ai_service_path=str(tmp_path))
    coord._weight_configs = {}

    # 1. propagate_weights -> config/heuristic_weights.json
    config_path = tmp_path / "config" / "heuristic_weights.json"
    config_path.parent.mkdir(parents=True)
    orig_cfg = '{"square8_2p": {"weights": {"a": 1.0}, "updated_at": 1.0}}'
    config_path.write_text(orig_cfg, encoding="utf-8")

    # 2. _save_weights -> data/cmaes/best_weights_hex8_2p.json
    weights_file = tmp_path / "data" / "cmaes" / "best_weights_hex8_2p.json"
    weights_file.parent.mkdir(parents=True)
    orig_weights = '{"weights": {"w": 1.0}, "fitness": 0.5}'
    weights_file.write_text(orig_weights, encoding="utf-8")

    def _fail_write_text(self: Path, *_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("direct Path.write_text is not atomic")

    monkeypatch.setattr(Path, "write_text", _fail_write_text)
    monkeypatch.setattr(cmaes_coordinator.json, "dump", _failing_json_dump)
    await coord.propagate_weights("hex8", 2, {"w": 2.0})

    assert config_path.read_text(encoding="utf-8") == orig_cfg
    assert list(config_path.parent.iterdir()) == [config_path]

    monkeypatch.setattr(cmaes_coordinator.json, "dump", _REAL_JSON_DUMP)
    await coord.propagate_weights("hex8", 2, {"w": 2.0})
    loaded_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    assert loaded_cfg["hex8_2p"]["weights"] == {"w": 2.0}
    assert list(config_path.parent.iterdir()) == [config_path]

    monkeypatch.setattr(cmaes_coordinator.json, "dump", _failing_json_dump)
    await coord._save_weights("hex8", 2, {"w": 3.0}, 0.9, "job-1", 4)

    assert weights_file.read_text(encoding="utf-8") == orig_weights
    assert list(weights_file.parent.iterdir()) == [weights_file]

    monkeypatch.setattr(cmaes_coordinator.json, "dump", _REAL_JSON_DUMP)
    await coord._save_weights("hex8", 2, {"w": 3.0}, 0.9, "job-1", 4)
    loaded_weights = json.loads(weights_file.read_text(encoding="utf-8"))
    assert loaded_weights["weights"] == {"w": 3.0}
    assert loaded_weights["generation"] == 4
    assert list(weights_file.parent.iterdir()) == [weights_file]


def test_sync_planner_save_manifest_to_cache_preserves_existing_on_midwrite_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = sync_planner.SyncPlanner.__new__(sync_planner.SyncPlanner)
    planner.data_directory = tmp_path
    cache_path = planner.get_manifest_cache_path()
    original = '{"version": 1, "saved_at": 1.0, "manifest": {"keep": true}}'
    cache_path.write_text(original, encoding="utf-8")

    fake_manifest = SimpleNamespace(to_dict=lambda: {"updated": True})

    monkeypatch.setattr(json, "dump", _failing_json_dump)
    assert planner.save_manifest_to_cache(fake_manifest) is False
    assert cache_path.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [cache_path]

    monkeypatch.setattr(json, "dump", _REAL_JSON_DUMP)
    assert planner.save_manifest_to_cache(fake_manifest) is True
    assert json.loads(cache_path.read_text(encoding="utf-8"))["manifest"] == {
        "updated": True
    }
    assert list(tmp_path.iterdir()) == [cache_path]


def test_tournament_data_pipeline_loop_save_exported_tracking_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracking_path = tmp_path / "exported_tracking.json"
    original = '{"old.db": "hash1"}'
    tracking_path.write_text(original, encoding="utf-8")

    loop = tournament_data_pipeline_loop.TournamentDataPipelineLoop.__new__(
        tournament_data_pipeline_loop.TournamentDataPipelineLoop
    )
    loop.config = SimpleNamespace(exported_tracking_file=str(tracking_path))
    loop.name = "tournament_data_pipeline"
    loop._exported_databases = {"new.db": "hash2"}

    monkeypatch.setattr(json, "dump", _failing_json_dump)
    loop._save_exported_tracking()
    assert tracking_path.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [tracking_path]

    monkeypatch.setattr(json, "dump", _REAL_JSON_DUMP)
    loop._save_exported_tracking()
    assert json.loads(tracking_path.read_text(encoding="utf-8")) == {"new.db": "hash2"}
    assert list(tmp_path.iterdir()) == [tracking_path]
