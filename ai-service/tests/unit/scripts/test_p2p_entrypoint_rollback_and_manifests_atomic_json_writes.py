"""Regression tests for atomic JSON writes in P2P entrypoint, rollback log, and manifest scripts."""

from __future__ import annotations

import asyncio
import builtins
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from scripts import archive_processed_jsonl, bootstrap_ladder_artifacts
from scripts.p2p import entrypoint
from scripts.p2p.managers.analytics_cache_manager import (
    AnalyticsCacheConfig,
    AnalyticsCacheManager,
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
    """Fail the first write open inside target_dir (direct or .atomic-* staged)."""
    resolved_dir = target_dir.resolve()
    armed = {"active": True}

    def _is_target_write(path_obj: Path, mode: str) -> bool:
        if "w" not in mode:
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


def test_p2p_entrypoint_write_supervisor_file_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coord_dir = tmp_path / "coord"
    coord_dir.mkdir()
    sup_path = coord_dir / "p2p_supervisor.json"
    original = {"managed_by": "manual", "pid": 999999}
    sup_path.write_text(json.dumps(original), encoding="utf-8")

    monkeypatch.setattr(entrypoint, "SUPERVISOR_FILE_PATH", sup_path)
    _patch_mid_write_failure(monkeypatch, coord_dir)

    ok = entrypoint._write_supervisor_file("master_loop", 12345, force=True)
    assert ok is False
    assert json.loads(sup_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(coord_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(entrypoint, "SUPERVISOR_FILE_PATH", sup_path)
    ok = entrypoint._write_supervisor_file("master_loop", 12345, force=True)
    assert ok is True
    saved = json.loads(sup_path.read_text(encoding="utf-8"))
    assert saved["managed_by"] == "master_loop"
    assert saved["pid"] == 12345
    assert _leftover_staging_entries(coord_dir) == []


def test_analytics_cache_manager_execute_rollback_log_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ai_root = tmp_path / "ai_root"
    models_dir = ai_root / "models"
    checkpoints_dir = models_dir / "checkpoints"
    logs_dir = ai_root / "logs"
    checkpoints_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)

    current_best = models_dir / "ringrift_best_sq8_2p.pth"
    prev_ckpt = checkpoints_dir / "ckpt_sq8_2p_old.pth"
    current_best.write_bytes(b"new-model")
    prev_ckpt.write_bytes(b"old-model")

    now = time.time()
    os.utime(current_best, (now, now))
    os.utime(prev_ckpt, (now - 3600, now - 3600))

    rollback_log = logs_dir / "rollbacks.json"
    original_entries = [{"config": "hex8_2p", "previous_model": "prev.pth"}]
    rollback_log.write_text(json.dumps(original_entries), encoding="utf-8")

    manager = AnalyticsCacheManager(
        config=AnalyticsCacheConfig(),
        get_ai_service_path=lambda: str(ai_root),
        is_in_startup_grace_period=lambda: False,
    )

    _patch_mid_write_failure(monkeypatch, logs_dir)
    res_fail = asyncio.run(manager.execute_rollback("square8_2p", dry_run=False))
    assert res_fail.success is False
    assert "simulated disk full" in res_fail.message
    assert json.loads(rollback_log.read_text(encoding="utf-8")) == original_entries
    assert _leftover_staging_entries(logs_dir) == []

    # Restore current_best mtime so the positive rollback run finds the older checkpoint.
    monkeypatch.undo()
    current_best.write_bytes(b"new-model-2")
    os.utime(current_best, (now, now))
    res_ok = asyncio.run(manager.execute_rollback("square8_2p", dry_run=False))
    assert res_ok.success is True
    entries = json.loads(rollback_log.read_text(encoding="utf-8"))
    assert len(entries) == 2
    assert entries[0] == original_entries[0]
    assert entries[1]["config"] == "square8_2p"
    assert _leftover_staging_entries(logs_dir) == []


def test_archive_processed_jsonl_save_manifest_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    manifest_path = archive_dir / "archive_manifest.json"
    original = {
        "created": "2026-01-01T00:00:00",
        "files": {"prev.jsonl": {"hash": "abc"}},
        "total_size_saved": 100,
    }
    manifest_path.write_text(json.dumps(original), encoding="utf-8")

    archiver = archive_processed_jsonl.JSONLArchiver(archive_dir=archive_dir)
    archiver.manifest["total_size_saved"] = 500

    _patch_mid_write_failure(monkeypatch, archive_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        archiver._save_manifest()

    assert json.loads(manifest_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(archive_dir) == []

    monkeypatch.undo()
    archiver._save_manifest()
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["total_size_saved"] == 500
    assert _leftover_staging_entries(archive_dir) == []


def test_bootstrap_ladder_artifacts_write_meta_if_missing_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    cpu_path = models_dir / "ringrift_v1_sq8_2p.pth"
    cpu_path.write_bytes(b"weights")
    meta_path = cpu_path.with_suffix(".meta.json")

    _patch_mid_write_failure(monkeypatch, models_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        bootstrap_ladder_artifacts._write_meta_if_missing(
            model_id="ringrift_v1_sq8_2p",
            board_type="square8",
            num_players=2,
            cpu_path=cpu_path,
        )

    # A failed write must not leave a truncated .meta.json that blocks retries.
    assert not meta_path.exists()
    assert _leftover_staging_entries(models_dir) == []

    monkeypatch.undo()
    bootstrap_ladder_artifacts._write_meta_if_missing(
        model_id="ringrift_v1_sq8_2p",
        board_type="square8",
        num_players=2,
        cpu_path=cpu_path,
    )
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["alias_id"] == "ringrift_v1_sq8_2p"
    assert meta["board_type"] == "square8"
    assert meta["num_players"] == 2
    assert _leftover_staging_entries(models_dir) == []
