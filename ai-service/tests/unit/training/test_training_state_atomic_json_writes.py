"""Regression tests ensuring training state modules write JSON files atomically."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def _failing_dump(_obj, fp, **_kwargs):
    fp.write('{"partial":')
    raise OSError("ENOSPC")


def test_curriculum_save_checkpoint_preserves_existing_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CurriculumController._save_checkpoint must not truncate an existing checkpoint on error."""
    import app.training.curriculum as mod

    ckpt = tmp_path / "curriculum.json"
    original = {"state": {"current_stage_idx": 1, "total_games": 50}, "history": []}
    ckpt.write_text(json.dumps(original), encoding="utf-8")

    ctrl = mod.CurriculumController(stages=[mod.CurriculumStage(name="s0")], checkpoint_path=ckpt)
    monkeypatch.setattr(mod.json, "dump", _failing_dump)

    with pytest.raises(OSError, match="ENOSPC"):
        ctrl._save_checkpoint()

    assert json.loads(ckpt.read_text(encoding="utf-8")) == original
    assert [p.name for p in tmp_path.iterdir()] == [ckpt.name]


def test_eval_cache_save_preserves_existing_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EvalCache._save must not truncate an existing cache JSON if write fails mid-dump."""
    import app.training.eval_cache as mod

    cache_path = tmp_path / "eval_cache.json"
    original = {"k1": {"games_played": 20, "timestamp": 1e12}}
    cache_path.write_text(json.dumps(original), encoding="utf-8")

    cache = mod.EvalCache(cache_path=cache_path)
    monkeypatch.setattr(mod.json, "dump", _failing_dump)

    cache._save()

    assert json.loads(cache_path.read_text(encoding="utf-8")) == original
    assert [p.name for p in tmp_path.iterdir()] == [cache_path.name]


def test_pfsp_pool_save_preserves_existing_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PFSPOpponentPool.save_pool must not truncate an existing pool JSON on error."""
    import app.training.pfsp_pool as mod

    pool_path = tmp_path / "pfsp_pool.json"
    original = {"opponents": {}, "config": {"max_pool_size": 10}}
    pool_path.write_text(json.dumps(original), encoding="utf-8")

    pool = mod.PFSPOpponentPool()
    monkeypatch.setattr(json, "dump", _failing_dump)

    with pytest.raises(OSError, match="ENOSPC"):
        pool.save_pool(pool_path)

    assert json.loads(pool_path.read_text(encoding="utf-8")) == original
    assert [p.name for p in tmp_path.iterdir()] == [pool_path.name]


def test_training_health_save_state_preserves_existing_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TrainingHealthMonitor._save_state must not truncate an existing state JSON on error."""
    import app.training.training_health as mod

    state_path = tmp_path / "health.json"
    original = {"configs": {}, "saved_at": 1234.5}
    state_path.write_text(json.dumps(original), encoding="utf-8")

    monitor = mod.TrainingHealthMonitor(state_path=state_path)
    monkeypatch.setattr(mod.json, "dump", _failing_dump)

    monitor._save_state()

    assert json.loads(state_path.read_text(encoding="utf-8")) == original
    assert [p.name for p in tmp_path.iterdir()] == [state_path.name]


def test_registry_backup_save_manifest_preserves_existing_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RegistryBackupManager._save_manifest must not truncate an existing manifest JSON on error."""
    import app.training.registry_backup as mod

    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    manifest_path = backup_dir / "backup_manifest.json"
    original = {"backups": [], "last_updated": "2026-12-31T00:00:00"}
    manifest_path.write_text(json.dumps(original), encoding="utf-8")

    mgr = mod.RegistryBackupManager(registry_path=tmp_path / "registry.db", backup_dir=backup_dir)
    monkeypatch.setattr(mod.json, "dump", _failing_dump)

    mgr._save_manifest()

    assert json.loads(manifest_path.read_text(encoding="utf-8")) == original
    assert [p.name for p in backup_dir.iterdir()] == [manifest_path.name]
