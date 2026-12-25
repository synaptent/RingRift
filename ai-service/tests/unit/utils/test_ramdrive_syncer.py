"""Recorder-only tests proving RamdriveSyncer does not pass --delete to rsync."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.utils.ramdrive import RamdriveSyncer
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def recorder_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, list[Any]]:
    """Enforce only_inside first, then replace deletions, subprocess.run, and copy2."""
    only_inside(tmp_path, monkeypatch)

    recorded: dict[str, list[Any]] = {
        "deletions": [],
        "commands": [],
        "copies": [],
    }

    def record_path_unlink(self: Path, missing_ok: bool = False) -> None:
        recorded["deletions"].append(self)

    def record_os_delete(path: str | os.PathLike[str], *args: Any, **kwargs: Any) -> None:
        recorded["deletions"].append(Path(path))

    def record_path_move(self: Path, target: str | os.PathLike[str]) -> Path:
        recorded["deletions"].append(self)
        return Path(target)

    def record_run(cmd: list[str], *args: Any, **kwargs: Any) -> SimpleNamespace:
        recorded["commands"].append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def record_copy2(src: str | os.PathLike[str], dst: str | os.PathLike[str], **kwargs: Any) -> Path:
        recorded["copies"].append((Path(src), Path(dst)))
        return Path(dst)

    monkeypatch.setattr(Path, "unlink", record_path_unlink)
    monkeypatch.setattr(Path, "rmdir", record_path_unlink)
    monkeypatch.setattr(Path, "rename", record_path_move)
    monkeypatch.setattr(Path, "replace", record_path_move)
    monkeypatch.setattr(os, "unlink", record_os_delete)
    monkeypatch.setattr(os, "remove", record_os_delete)
    monkeypatch.setattr(os, "rmdir", record_os_delete)
    monkeypatch.setattr(os, "rename", record_os_delete)
    monkeypatch.setattr(os, "replace", record_os_delete)
    monkeypatch.setattr(shutil, "rmtree", record_os_delete)
    monkeypatch.setattr(subprocess, "run", record_run)
    monkeypatch.setattr(shutil, "copy2", record_copy2)
    return recorded


def test_rsync_files_does_not_pass_delete(
    tmp_path: Path,
    recorder_guard: dict[str, list[Any]],
) -> None:
    """RamdriveSyncer._rsync_files must never pass --delete to rsync."""
    src = tmp_path / "ramdrive"
    dst = tmp_path / "persistent"
    src.mkdir()
    dst.mkdir()

    syncer = RamdriveSyncer(
        source_dir=src,
        target_dir=dst,
        patterns=["*.db", "*.jsonl", "*.json", "*.npz"],
    )

    assert syncer._rsync_files() is True
    assert len(recorder_guard["commands"]) == 1
    cmd = recorder_guard["commands"][0]
    assert cmd[0] == "rsync"
    assert "--delete" not in cmd
    assert "--delete-before" not in cmd
    assert "--delete-during" not in cmd
    assert "--delete-after" not in cmd
    assert recorder_guard["deletions"] == []


def test_sync_now_uses_rsync_without_delete_when_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recorder_guard: dict[str, list[Any]],
) -> None:
    """sync_now delegates to rsync without --delete when rsync is available."""
    src = tmp_path / "ramdrive"
    dst = tmp_path / "persistent"
    src.mkdir()
    dst.mkdir()
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/rsync" if name == "rsync" else None)

    syncer = RamdriveSyncer(
        source_dir=src,
        target_dir=dst,
        patterns=["*.db", "*.jsonl"],
    )

    assert syncer.sync_now() is True
    assert len(recorder_guard["commands"]) == 1
    assert "--delete" not in recorder_guard["commands"][0]
    assert recorder_guard["deletions"] == []


def test_copy_files_fallback_copies_present_files_and_deletes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recorder_guard: dict[str, list[Any]],
) -> None:
    """Fallback _copy_files only copies files present in source_dir and never deletes target-only files."""
    src = tmp_path / "ramdrive"
    dst = tmp_path / "persistent"
    src.mkdir()
    dst.mkdir()

    present_src = src / "fresh.jsonl"
    present_src.write_bytes(b'{"id": "g1"}\n')
    target_only = dst / "previous_run.db"
    target_only.write_bytes(b"sqlite-bytes")

    monkeypatch.setattr(shutil, "which", lambda _name: None)

    syncer = RamdriveSyncer(
        source_dir=src,
        target_dir=dst,
        patterns=["*.db", "*.jsonl"],
    )

    assert syncer.sync_now() is True
    assert recorder_guard["commands"] == []
    assert recorder_guard["copies"] == [(present_src, dst / "fresh.jsonl")]
    assert recorder_guard["deletions"] == []
    assert target_only.exists()
