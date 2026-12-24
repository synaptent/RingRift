"""Recorder-only tests proving owc_lifecycle_manager is report-only and queue_populator does not loop-spawn it."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import owc_lifecycle_manager
from scripts.p2p.loops.queue_populator_loop import QueuePopulatorLoop
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def recorder_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, list[Any]]:
    """Enforce only_inside first, redirect OWC_BASE, and replace deletions/subprocesses."""
    only_inside(tmp_path, monkeypatch)

    fake_owc = tmp_path / "owc"
    fake_owc.mkdir()
    monkeypatch.setattr(owc_lifecycle_manager, "OWC_BASE", fake_owc)
    assert fake_owc == owc_lifecycle_manager.OWC_BASE

    recorded: dict[str, list[Any]] = {
        "deletions": [],
        "popens": [],
        "runs": [],
    }

    def record_path_unlink(self: Path, missing_ok: bool = False) -> None:
        recorded["deletions"].append(self)

    def record_os_delete(path: str | os.PathLike[str], *args: Any, **kwargs: Any) -> None:
        recorded["deletions"].append(Path(path))

    def record_path_move(self: Path, target: str | os.PathLike[str]) -> Path:
        recorded["deletions"].append(self)
        return Path(target)

    def record_popen(cmd: list[str], *args: Any, **kwargs: Any) -> SimpleNamespace:
        recorded["popens"].append(list(cmd))
        return SimpleNamespace(pid=99999, poll=lambda: 0)

    def record_run(cmd: list[str], *args: Any, **kwargs: Any) -> SimpleNamespace:
        recorded["runs"].append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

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
    monkeypatch.setattr(subprocess, "Popen", record_popen)
    monkeypatch.setattr(subprocess, "run", record_run)
    return recorded


def _age(path: Path, days: float = 45.0) -> None:
    old = time.time() - (days * 86400)
    os.utime(path, (old, old))


def _populate_fake_owc(owc_base: Path) -> list[Path]:
    models = owc_base / "canonical_models"
    models.mkdir(parents=True)
    snap = models / "canonical_sq8_2p_20260301_120000.pth"
    snap.write_bytes(b"m" * 1024)

    term_dir = owc_base / "selfplay_repository" / "lambda-gh200-1"
    term_dir.mkdir(parents=True)
    term_db = term_dir / "selfplay.db"
    term_db.write_bytes(b"d" * 2048)

    unknown_dir = owc_base / "selfplay_repository" / "mystery-node"
    unknown_dir.mkdir(parents=True)
    unknown_jsonl = unknown_dir / "games.jsonl"
    unknown_jsonl.write_bytes(b'{"id": 1}\n' * 10)

    games_dir = owc_base / "games"
    games_dir.mkdir(parents=True)
    bak = games_dir / "canonical_sq8_2p.db.bak"
    bak.write_bytes(b"b" * 4096)
    wal = games_dir / "canonical_sq8_2p.db-wal"
    wal.write_bytes(b"w" * 512)
    shm = games_dir / "canonical_sq8_2p.db-shm"
    shm.write_bytes(b"s" * 256)

    local_dir = owc_base / "selfplay_local"
    local_dir.mkdir(parents=True)
    old_jsonl = local_dir / "batch_old.jsonl"
    old_jsonl.write_bytes(b'{"id": 2}\n' * 20)
    _age(old_jsonl, days=45)
    old_partial = local_dir / "batch_cut.partial"
    old_partial.write_bytes(b"p" * 300)
    _age(old_partial, days=45)

    return [snap, term_db, unknown_jsonl, bak, wal, shm, old_jsonl, old_partial]


def test_run_cleanup_is_report_only_and_keeps_all_game_files(
    monkeypatch: pytest.MonkeyPatch,
    recorder_guard: dict[str, list[Any]],
) -> None:
    """run_cleanup reports all categories with sizes and deletes nothing."""
    files = _populate_fake_owc(owc_lifecycle_manager.OWC_BASE)
    monkeypatch.setattr(owc_lifecycle_manager, "get_owc_free_bytes", lambda: 10 * 1024 ** 3)

    result = owc_lifecycle_manager.run_cleanup(target_free_gb=500, dry_run=False, skip_s3_verify=False)
    result_skip = owc_lifecycle_manager.run_cleanup(target_free_gb=500, dry_run=False, skip_s3_verify=True)

    for res in (result, result_skip):
        assert res.freed_bytes == 0
        assert res.items_cleaned == 0
        assert res.items_reported == 8
        assert res.items_skipped == 8
        assert res.errors == []
        joined = "\n".join(res.details)
        assert "lambda-gh200-1" in joined
        assert "mystery-node" in joined
        assert "canonical_sq8_2p.db.bak" in joined
        assert "canonical_sq8_2p.db-wal" in joined
        assert "canonical_sq8_2p.db-shm" in joined
        assert "batch_old.jsonl" in joined
        assert "batch_cut.partial" in joined
        assert "bytes" in joined
        assert "0 games" not in joined.lower()
        assert "empty" not in joined.lower()

    for path in files:
        assert path.exists()
    assert recorder_guard["deletions"] == []
    assert recorder_guard["popens"] == []
    assert recorder_guard["runs"] == []


def test_cli_keeps_queue_populator_options_and_never_deletes(
    monkeypatch: pytest.MonkeyPatch,
    recorder_guard: dict[str, list[Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI still accepts --target-free-gb 500 (from queue_populator_loop) and --status/--dry-run/--skip-s3-verify."""
    _populate_fake_owc(owc_lifecycle_manager.OWC_BASE)
    monkeypatch.setattr(owc_lifecycle_manager, "get_owc_free_bytes", lambda: 10 * 1024 ** 3)
    monkeypatch.setattr(owc_lifecycle_manager, "get_owc_total_bytes", lambda: 1000 * 1024 ** 3)

    for argv in (
        ["owc_lifecycle_manager.py", "--target-free-gb", "500"],
        ["owc_lifecycle_manager.py", "--target-free-gb", "500", "--dry-run", "--skip-s3-verify"],
        ["owc_lifecycle_manager.py", "--status"],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        owc_lifecycle_manager.main()
        out = capsys.readouterr().out
        assert "Report-Only" in out

    assert recorder_guard["deletions"] == []
    assert recorder_guard["popens"] == []
    assert recorder_guard["runs"] == []


@pytest.mark.asyncio
async def test_queue_populator_loop_launches_owc_script_at_most_once_while_disk_full(
    recorder_guard: dict[str, list[Any]],
) -> None:
    """When no space is freed, QueuePopulatorLoop must not re-launch owc_lifecycle_manager repeatedly."""
    loop = QueuePopulatorLoop(
        get_role=lambda: None,  # type: ignore[arg-type]
        get_selfplay_scheduler=lambda: None,
    )

    # First 5 consecutive disk-full errors -> launches once at error #3
    for attempt in range(1, 6):
        loop._stats.consecutive_errors = attempt
        await loop._on_error(RuntimeError("sqlite3.OperationalError: disk I/O error"))

    assert recorder_guard["popens"] == [
        ["python3", "scripts/owc_lifecycle_manager.py", "--target-free-gb", "500"]
    ]

    # An intervening non-disk error while disk is still full must NOT re-arm launching
    loop._stats.consecutive_errors = 6
    await loop._on_error(RuntimeError("database is locked"))
    loop._stats.consecutive_errors = 7
    await loop._on_error(OSError("No space left on device"))
    assert len(recorder_guard["popens"]) == 1

    # Even if a cycle briefly clears the flag, the cooldown prevents rapid re-spawning
    loop._disk_full_recovery_triggered = False
    loop._stats.consecutive_errors = 3
    await loop._on_error(OSError("No space left on device"))
    assert len(recorder_guard["popens"]) == 1
