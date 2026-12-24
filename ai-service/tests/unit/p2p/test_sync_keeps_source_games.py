"""Recorder-only tests proving P2P sync and cleanup receivers keep game files."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.p2p.handlers.jobs_api import JobsApiHandlersMixin
from scripts.p2p.managers.sync_planner import SyncPlanner
from scripts.p2p.mixins.data_sync_mixin import DataSyncMixin
from scripts.p2p.mixins.relay_command_execution_mixin import RelayCommandExecutionMixin
from scripts.p2p.models import (
    ClusterDataManifest,
    DataFileInfo,
    NodeDataManifest,
    NodeInfo,
)
from scripts.p2p.orchestrators.sync_orchestrator import SyncOrchestrator
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def recorder_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Enforce only_inside first, then replace all deletion primitives with recorders."""
    only_inside(tmp_path, monkeypatch)

    recorded_deletions: list[Path] = []

    def record_path_unlink(self: Path, missing_ok: bool = False) -> None:
        recorded_deletions.append(self)

    def record_os_delete(path: str | os.PathLike[str], *args: Any, **kwargs: Any) -> None:
        recorded_deletions.append(Path(path))

    def record_path_move(self: Path, target: str | os.PathLike[str]) -> Path:
        recorded_deletions.append(self)
        return Path(target)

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
    return recorded_deletions


class _FakeJobsApiHost(JobsApiHandlersMixin):
    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir

    def get_data_directory(self) -> Path:
        return self._data_dir


class _FakeRequest:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    async def json(self) -> dict[str, Any]:
        return self._payload


class _FakeRelayHost(RelayCommandExecutionMixin):
    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self.node_id = "relay-node"
        self.relay_command_attempts: dict[str, int] = {}
        self.acks: list[str] = []
        self.results: list[dict[str, Any]] = []

    def get_data_directory(self) -> Path:
        return self._data_dir

    def _add_pending_relay_ack(self, cmd_id: str) -> None:
        self.acks.append(cmd_id)

    def _add_pending_relay_result(self, result: dict[str, Any]) -> None:
        self.results.append(result)


class _FakeDataSyncHost(DataSyncMixin):
    def __init__(self, sync_planner: Any) -> None:
        self.sync_planner = sync_planner
        self.leadership = SimpleNamespace(check_is_leader=lambda: True)
        self.cluster_data_manifest = ClusterDataManifest(collected_at=time.time())
        self.last_manifest_collection = time.time()
        self.manifest_collection_interval = 300.0
        self.last_training_sync_time = 0.0
        self.sync = SimpleNamespace(collect_cluster_manifest=lambda **kw: None)

    def _get_training_nodes_plus_coordinator(self) -> list[NodeInfo]:
        return []

    def _should_sync_to_node(self, node: NodeInfo) -> bool:
        return True

    async def _request_node_sync(self, job: Any) -> bool:
        return True

    def _get_sync_router(self) -> Any:
        return None


def test_sync_orchestrator_removed_post_sync_cleanup_methods() -> None:
    """Post-sync file deletion helpers are removed when nothing else sends them."""
    assert not hasattr(SyncOrchestrator, "cleanup_synced_files")
    assert not hasattr(SyncOrchestrator, "should_cleanup_source")


@pytest.mark.asyncio
async def test_sync_planner_keeps_source_games_and_reports_low_disk_sources(
    tmp_path: Path,
    recorder_guard: list[Path],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Training sync never asks sources to delete game files, even on full disks."""
    source_full = NodeInfo(node_id="source-full", host="127.0.0.1", port=8770, disk_percent=91.5)
    source_ok = NodeInfo(node_id="source-ok", host="127.0.0.1", port=8770, disk_percent=42.0)
    target = NodeInfo(node_id="trainer-1", host="127.0.0.1", port=8770, disk_percent=30.0)

    peers = {
        "source-full": source_full,
        "source-ok": source_ok,
        "trainer-1": target,
    }
    planner = SyncPlanner(
        node_id="leader-1",
        data_directory=tmp_path / "data",
        get_peers=lambda: peers,
        get_self_info=lambda: NodeInfo(node_id="leader-1", host="127.0.0.1", port=8770, disk_percent=20.0),
        peers_lock=threading.Lock(),
        is_leader=lambda: True,
    )

    manifest = ClusterDataManifest(
        collected_at=time.time(),
        node_manifests={
            "source-full": NodeDataManifest(
                node_id="source-full",
                collected_at=time.time(),
                files=[
                    DataFileInfo(
                        path="selfplay/full_games.db",
                        size_bytes=4096,
                        modified_time=1000.0,
                        file_type="selfplay",
                    )
                ],
            ),
            "source-ok": NodeDataManifest(
                node_id="source-ok",
                collected_at=time.time(),
                files=[
                    DataFileInfo(
                        path="selfplay/ok_games.jsonl",
                        size_bytes=2048,
                        modified_time=1000.0,
                        file_type="selfplay",
                    )
                ],
            ),
            "trainer-1": NodeDataManifest(
                node_id="trainer-1",
                collected_at=time.time(),
                files=[],
            ),
        },
    )

    async def fake_execute_sync_job(job: Any) -> bool:
        # Simulate source-ok succeeding while source-full fails (the historical bug trigger)
        return job.source_node == "source-ok"

    with caplog.at_level(logging.WARNING):
        result = await planner.sync_selfplay_to_training_nodes(
            get_training_nodes=lambda: [target],
            should_sync_to_node=lambda node: True,
            collect_manifest=lambda: manifest,
            execute_sync_job=fake_execute_sync_job,
            cluster_manifest=manifest,
            low_disk_threshold=80.0,
        )

    assert result["success"] is True
    assert result["sync_jobs_created"] == 2
    assert result["successful_syncs"] == 1
    assert "sources_cleaned" not in result
    assert result["low_disk_sources"] == {"source-full": 91.5}
    assert "source-full (91.5%)" in caplog.text
    assert recorder_guard == []


@pytest.mark.asyncio
async def test_data_sync_mixin_calls_sync_planner_without_cleanup_callbacks() -> None:
    """DataSyncMixin no longer passes post-sync cleanup callbacks to SyncPlanner."""
    captured_kwargs: dict[str, Any] = {}

    class _RecordingPlanner:
        async def sync_selfplay_to_training_nodes(self, **kwargs: Any) -> dict[str, Any]:
            captured_kwargs.update(kwargs)
            return {"success": True, "sync_jobs_created": 0, "successful_syncs": 0, "low_disk_sources": {}}

    host = _FakeDataSyncHost(_RecordingPlanner())
    result = await host._sync_selfplay_to_training_nodes()

    assert result["success"] is True
    assert "cleanup_synced_files" not in captured_kwargs
    assert "should_cleanup_source" not in captured_kwargs


@pytest.mark.asyncio
async def test_jobs_api_cleanup_files_refuses_game_files_and_reports_kept_count(
    tmp_path: Path,
    recorder_guard: list[Path],
) -> None:
    """HTTP /cleanup/files refuses every game/quarantine file and counts kept files."""
    data_dir = tmp_path / "data"
    (data_dir / "selfplay").mkdir(parents=True)
    (data_dir / "quarantine").mkdir(parents=True)
    (data_dir / "tmp").mkdir(parents=True)

    game_paths = [
        "selfplay/games.db",
        "selfplay/games.db-wal",
        "selfplay/games.db-shm",
        "selfplay/games.db-journal",
        "selfplay/run.jsonl",
        "selfplay/run.jsonl.gz",
        "quarantine/suspect.bin",
    ]
    for rel in game_paths:
        (data_dir / rel).write_bytes(b"game-bytes")

    # Symlink with a non-game name pointing to a game database must also be refused
    symlink_to_db = data_dir / "tmp" / "alias.tmp"
    symlink_to_db.symlink_to(data_dir / "selfplay" / "games.db")

    deletable = data_dir / "tmp" / "scratch.tmp"
    deletable.write_bytes(b"temp-bytes")

    outside = tmp_path / "outside.tmp"
    outside.write_bytes(b"outside-bytes")

    host = _FakeJobsApiHost(data_dir)
    resp = await host.handle_cleanup_files(
        _FakeRequest(
            {
                "files": [
                    "../outside.tmp",
                    *game_paths,
                    "tmp/alias.tmp",
                    "tmp/scratch.tmp",
                ],
                "reason": "old_leader_post_sync",
            }
        )
    )
    body = json.loads(resp.text)

    assert resp.status == 200
    assert body["success"] is True
    assert body["kept_count"] == len(game_paths) + 1  # +1 for symlink to games.db
    assert body["deleted_count"] == 1
    assert body["freed_bytes"] == len(b"temp-bytes")
    assert recorder_guard == [deletable.resolve()]


@pytest.mark.asyncio
async def test_relay_cleanup_files_skips_outside_path_and_refuses_game_files(
    tmp_path: Path,
    recorder_guard: list[Path],
) -> None:
    """Relay cleanup_files skips outside paths (no uncaught ValueError) and keeps game files."""
    data_dir = tmp_path / "data"
    (data_dir / "selfplay").mkdir(parents=True)
    (data_dir / "quarantine").mkdir(parents=True)
    (data_dir / "tmp").mkdir(parents=True)

    game_paths = [
        "selfplay/games.db",
        "selfplay/games.db-wal",
        "selfplay/games.db-shm",
        "selfplay/games.db-journal",
        "selfplay/run.jsonl",
        "selfplay/run.jsonl.gz",
        "quarantine/held.tmp",
    ]
    for rel in game_paths:
        (data_dir / rel).write_bytes(b"game-bytes")

    deletable = data_dir / "tmp" / "old.tmp"
    deletable.write_bytes(b"temp-bytes")

    outside = tmp_path / "outside.tmp"
    outside.write_bytes(b"outside-bytes")

    host = _FakeRelayHost(data_dir)
    await host._execute_relay_commands(
        [
            {
                "id": "cmd-cleanup-1",
                "type": "cleanup_files",
                "ts": time.time(),
                "payload": {
                    "files": [
                        "../outside.tmp",
                        *game_paths,
                        "tmp/old.tmp",
                    ],
                    "reason": "old_leader_relay",
                },
            }
        ]
    )

    assert host.acks == ["cmd-cleanup-1"]
    assert len(host.results) == 1
    result = host.results[0]
    assert result["id"] == "cmd-cleanup-1"
    assert result["ok"] is True
    assert result["kept_count"] == len(game_paths)
    assert result["deleted_count"] == 1
    assert result["freed_bytes"] == len(b"temp-bytes")
    assert recorder_guard == [deletable.resolve()]
