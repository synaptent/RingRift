"""Regression tests for atomic JSON writes in sync_models, s3_backup, model_archival_daemon, and hot_data_path."""

from __future__ import annotations

import builtins
import datetime as real_datetime
import json
import os
from pathlib import Path
from typing import Any

import pytest

from scripts import hot_data_path, model_archival_daemon, s3_backup, sync_models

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


class _FixedDatetime(real_datetime.datetime):
    @classmethod
    def now(cls, tz: Any = None) -> _FixedDatetime:
        return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)


def test_sync_models_state_and_hashes_writes_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "sync_state"
    state_dir.mkdir()
    state_path = state_dir / "model_sync_state.json"
    orig_state = {"last_sync": "prev", "models_collected": 1}
    state_path.write_text(json.dumps(orig_state), encoding="utf-8")

    state = sync_models.ClusterModelState(last_sync="now", all_nn_models={"m1.pt"})
    _patch_mid_write_failure(monkeypatch, state_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        state.save(state_path)
    assert json.loads(state_path.read_text(encoding="utf-8")) == orig_state
    assert _leftover_staging_entries(state_dir) == []

    monkeypatch.undo()
    state.save(state_path)
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["all_nn_models"] == ["m1.pt"]
    assert _leftover_staging_entries(state_dir) == []

    hashes_dir = tmp_path / "hashes"
    hashes_dir.mkdir()
    hashes_path = hashes_dir / "model_hashes.json"
    orig_hashes = {"nn:old.pt": "aaa"}
    hashes_path.write_text(json.dumps(orig_hashes), encoding="utf-8")

    monkeypatch.setattr(sync_models, "MODEL_HASHES_PATH", hashes_path)
    _patch_mid_write_failure(monkeypatch, hashes_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        sync_models.save_model_hashes({"nn:new.pt": "bbb"})
    assert json.loads(hashes_path.read_text(encoding="utf-8")) == orig_hashes
    assert _leftover_staging_entries(hashes_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(sync_models, "MODEL_HASHES_PATH", hashes_path)
    sync_models.save_model_hashes({"nn:new.pt": "bbb"})
    assert json.loads(hashes_path.read_text(encoding="utf-8")) == {"nn:new.pt": "bbb"}
    assert _leftover_staging_entries(hashes_dir) == []


def test_s3_backup_create_backup_manifest_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ai_root = tmp_path / "ai_root"
    data_dir = ai_root / "data"
    data_dir.mkdir(parents=True)
    manifest_path = data_dir / "backup_manifest.json"
    original = {"bucket": "prev-bucket", "paths_backed_up": []}
    manifest_path.write_text(json.dumps(original), encoding="utf-8")

    def _install_fakes() -> None:
        monkeypatch.setattr(s3_backup, "AI_SERVICE_ROOT", ai_root)
        monkeypatch.setattr(s3_backup, "run_command", lambda *_a, **_k: (0, ""))

    _install_fakes()
    _patch_mid_write_failure(monkeypatch, data_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        s3_backup.create_backup_manifest(dry_run=False)
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(data_dir) == []

    monkeypatch.undo()
    _install_fakes()
    s3_backup.create_backup_manifest(dry_run=False)
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["bucket"] == s3_backup.S3_BUCKET
    assert _leftover_staging_entries(data_dir) == []


def test_model_archival_daemon_manifest_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    archive_dir = models_dir / "archive"
    date_dir = archive_dir / "202601"
    date_dir.mkdir(parents=True)

    manifest_path = date_dir / "archived_manifest.json"
    orig_manifest = [{"archived_at": "prev", "models": []}]
    manifest_path.write_text(json.dumps(orig_manifest), encoding="utf-8")

    model_a = models_dir / "old_a.pt"
    model_b = models_dir / "old_b.pt"
    model_a.write_bytes(b"weights-a")
    model_b.write_bytes(b"weights-b")

    monkeypatch.setattr(model_archival_daemon, "datetime", _FixedDatetime)
    archiver = model_archival_daemon.ModelArchiver(
        models_dir=models_dir, archive_dir=archive_dir
    )

    decision_a = model_archival_daemon.ArchivalDecision(
        path=model_a,
        should_archive=True,
        reason=model_archival_daemon.ArchivalReason.AGE,
        details="aged out",
        target_subdir="aged",
    )

    _patch_mid_write_failure(monkeypatch, date_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        archiver.execute_archival([decision_a], dry_run=False)
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == orig_manifest
    assert _leftover_staging_entries(date_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(model_archival_daemon, "datetime", _FixedDatetime)
    decision_b = model_archival_daemon.ArchivalDecision(
        path=model_b,
        should_archive=True,
        reason=model_archival_daemon.ArchivalReason.AGE,
        details="aged out",
        target_subdir="aged",
    )
    stats = archiver.execute_archival([decision_b], dry_run=False)
    assert stats["archived"] == 1
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(saved) == 2
    assert saved[0] == orig_manifest[0]
    assert _leftover_staging_entries(date_dir) == []


def test_hot_data_path_save_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "hot_data"
    ckpt_dir = tmp_path / "hot_ckpts"
    data_dir.mkdir()
    ckpt_dir.mkdir()

    cfg = hot_data_path.HotPathConfig(
        board_type="square8",
        num_players=2,
        data_dir=data_dir,
        checkpoint_dir=ckpt_dir,
    )
    original = {
        "last_processed_game_id": "g0",
        "total_games_processed": 10,
        "batches_since_eval": 1,
        "current_model_version": 1,
        "promotions": 0,
        "last_update_time": None,
        "training_history": [],
    }
    cfg.state_file.write_text(json.dumps(original), encoding="utf-8")

    hp = hot_data_path.HotDataPath(cfg)
    hp.state.total_games_processed = 42

    _patch_mid_write_failure(monkeypatch, data_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        hp._save_state()
    assert json.loads(cfg.state_file.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(data_dir) == []

    monkeypatch.undo()
    hp._save_state()
    saved = json.loads(cfg.state_file.read_text(encoding="utf-8"))
    assert saved["total_games_processed"] == 42
    assert _leftover_staging_entries(data_dir) == []
