"""Regression tests ensuring AdaptiveResourceManager never deletes game files."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.adaptive_resource_manager import AdaptiveResourceManager
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def stay_in_the_test_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def _age(path: Path, hours: float = 48.0) -> None:
    old_time = time.time() - (hours * 3600)
    os.utime(path, (old_time, old_time))


@pytest.fixture
def manager(tmp_path: Path) -> AdaptiveResourceManager:
    nfs_path = tmp_path / "nfs"
    data_path = tmp_path / "data"
    nfs_path.mkdir()
    data_path.mkdir()
    return AdaptiveResourceManager(
        nfs_path=str(nfs_path),
        data_path=str(data_path),
        disk_threshold=80.0,
    )


@pytest.mark.asyncio
async def test_default_cleanup_keeps_game_files_and_deletes_tmp_and_log(
    manager: AdaptiveResourceManager,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Default cleanup deletes old *.tmp and *.log but keeps all game and quarantined files."""
    test_dir = manager.data_path / "selfplay"
    test_dir.mkdir()
    quarantine_dir = test_dir / "quarantine"
    quarantine_dir.mkdir()

    kept = {
        test_dir / "games.jsonl": b'{"game_id": "g1", "moves": [1, 2]}\n',
        test_dir / "games.jsonl.gz": b"\x1f\x8b\x08\x00fake-gzip-game-data",
        test_dir / "canonical.db": b"SQLite format 3\x00game-db-bytes",
        test_dir / "canonical.db-wal": b"wal-bytes",
        test_dir / "canonical.db-shm": b"shm-bytes",
        test_dir / "soak.log.jsonl": b'{"game_id": "g2"}\n',
        test_dir / "games.log.db": b"db-beside-logs",
        quarantine_dir / "quarantined.tmp": b"quarantined-temp",
        quarantine_dir / "quarantined.log": b"quarantined-log",
    }
    for path, content in kept.items():
        path.write_bytes(content)
        _age(path)

    tmp_file = test_dir / "scratch.tmp"
    log_file = test_dir / "worker.log"
    tmp_file.write_bytes(b"temporary scratch")
    log_file.write_bytes(b"old worker log")
    _age(tmp_file)
    _age(log_file)

    with caplog.at_level(logging.INFO):
        result = await manager.cleanup_old_files(test_dir, min_age_hours=24, dry_run=False)

    assert result.success is True
    assert result.files_deleted == 2
    assert not tmp_file.exists()
    assert not log_file.exists()

    for path, expected in kept.items():
        assert path.exists(), f"Game/quarantined file was deleted: {path}"
        assert path.read_bytes() == expected

    assert "0 games" not in caplog.text.lower()
    assert "empty" not in caplog.text.lower()


@pytest.mark.asyncio
async def test_explicit_game_patterns_never_delete_game_files(
    manager: AdaptiveResourceManager,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Explicit caller patterns like *.db or *.jsonl must report, never delete, game files."""
    test_dir = manager.data_path / "caller_patterns"
    test_dir.mkdir()
    quarantine_dir = test_dir / "quarantine"
    quarantine_dir.mkdir()

    kept = {
        test_dir / "records.jsonl": b'{"game_id": "g1"}\n',
        test_dir / "records.jsonl.gz": b"gz-game-records",
        test_dir / "selfplay.db": b"sqlite-game-db",
        test_dir / "selfplay.db-wal": b"sqlite-wal",
        test_dir / "selfplay.sqlite3": b"sqlite3-game-db",
        quarantine_dir / "kept.txt": b"quarantined-note",
    }
    for path, content in kept.items():
        path.write_bytes(content)
        _age(path)

    deletable = test_dir / "old_note.txt"
    deletable.write_bytes(b"safe-to-delete")
    _age(deletable)

    patterns = ["*.jsonl", "*.jsonl.gz", "*.db", "*.db-wal", "*.sqlite3", "*.txt"]
    with caplog.at_level(logging.INFO):
        dry_result = await manager.cleanup_old_files(
            test_dir,
            min_age_hours=24,
            patterns=["*.jsonl", "*.db"],
            dry_run=True,
        )
        result = await manager.cleanup_old_files(
            test_dir,
            min_age_hours=24,
            patterns=patterns,
            dry_run=False,
        )

    assert dry_result.success is True
    assert dry_result.files_deleted == 0
    assert dry_result.bytes_freed == 0

    assert result.success is True
    assert result.files_deleted == 1
    assert not deletable.exists()

    for path, expected in kept.items():
        assert path.exists(), f"Protected file was deleted: {path}"
        assert path.read_bytes() == expected

    assert "records.jsonl" in caplog.text
    assert "selfplay.db" in caplog.text
    assert "0 games" not in caplog.text.lower()


@pytest.mark.asyncio
async def test_wildcard_pattern_keeps_game_files_and_quarantine(
    manager: AdaptiveResourceManager,
) -> None:
    """Even a broad '*' pattern leaves game files and quarantine contents intact."""
    test_dir = manager.data_path / "wildcard_test"
    test_dir.mkdir()
    quarantine_dir = test_dir / "quarantined"
    quarantine_dir.mkdir()

    jsonl_file = test_dir / "only_copy.jsonl"
    db_file = test_dir / "only_copy.db"
    q_file = quarantine_dir / "maybe_corrupt.bin"
    tmp_file = test_dir / "ephemeral.tmp"

    jsonl_file.write_bytes(b'{"id": 1}\n')
    db_file.write_bytes(b"db-bytes")
    q_file.write_bytes(b"quarantine-bytes")
    tmp_file.write_bytes(b"tmp-bytes")
    for p in (jsonl_file, db_file, q_file, tmp_file):
        _age(p)

    result = await manager.cleanup_old_files(
        test_dir,
        min_age_hours=24,
        patterns=["*"],
        dry_run=False,
    )

    assert result.success is True
    assert result.files_deleted == 1
    assert not tmp_file.exists()
    assert jsonl_file.read_bytes() == b'{"id": 1}\n'
    assert db_file.read_bytes() == b"db-bytes"
    assert q_file.read_bytes() == b"quarantine-bytes"


@pytest.mark.asyncio
async def test_full_disk_still_warns_marks_unhealthy_and_preserves_games(
    manager: AdaptiveResourceManager,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """On a full disk, the daemon still warns/marks unhealthy and only cleans *.tmp/*.log."""
    selfplay_dir = manager.nfs_path / "ai-service" / "data" / "selfplay"
    selfplay_dir.mkdir(parents=True)

    jsonl_file = selfplay_dir / "selfplay.jsonl"
    gz_file = selfplay_dir / "selfplay.jsonl.gz"
    tmp_file = selfplay_dir / "scratch.tmp"
    log_file = selfplay_dir / "run.log"

    jsonl_file.write_bytes(b'{"moves": ["a1"]}\n')
    gz_file.write_bytes(b"gz-bytes")
    tmp_file.write_bytes(b"tmp-bytes")
    log_file.write_bytes(b"log-bytes")
    for p in (jsonl_file, gz_file, tmp_file, log_file):
        _age(p)

    def fake_disk_usage(path: Path) -> tuple[float, float, float]:
        if path == manager.nfs_path:
            return (100.0, 95.0, 5.0)
        return (100.0, 92.0, 8.0)

    with (
        patch.object(manager, "_get_disk_usage", side_effect=fake_disk_usage),
        patch.object(manager, "_get_memory_usage", return_value=(32.0, 16.0, 16.0)),
        patch.object(manager, "_get_gpu_memory", return_value=(0.0, 0.0)),
        caplog.at_level(logging.WARNING),
    ):
        result = await manager.check_and_cleanup()

    assert result["nfs_status"]["is_healthy"] is False
    assert any("NFS disk critical" in err for err in result["nfs_status"]["errors"])
    assert result["local_status"]["is_healthy"] is False
    assert any("Disk critical" in err for err in result["local_status"]["errors"])
    assert result["cleanup_triggered"] is True
    assert result["cleanup_result"]["files_deleted"] == 2
    assert "NFS disk at 95.0%, triggering cleanup" in caplog.text

    assert not tmp_file.exists()
    assert not log_file.exists()
    assert jsonl_file.read_bytes() == b'{"moves": ["a1"]}\n'
    assert gz_file.read_bytes() == b"gz-bytes"


@pytest.mark.asyncio
async def test_a_cleanup_that_could_delete_nothing_still_starts_the_waiting_time(
    manager: AdaptiveResourceManager,
) -> None:
    """Otherwise a disk full of games is searched on every check."""
    before = time.time()

    result = await manager.cleanup_old_files(manager.data_path)

    assert result.files_deleted == 0
    assert manager.last_cleanup_time >= before
