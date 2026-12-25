"""The programs for the external drive and POST /sync/push use Amazon S3 only if RINGRIFT_S3_ENABLED is on.

No drive, coordinator or bucket is used: stand-ins take their place, and files go to a temporary folder.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config.s3_switch import S3_SWITCH
from app.coordination.external_drive_sync import ExternalDriveSyncDaemon
from app.coordination.owc_sync_manager import OWCSyncConfig, OWCSyncManager
from app.distributed import cluster_manifest
from scripts.p2p.handlers import sync


@pytest.fixture(params=[None, "0", "1"])
def switch_on(monkeypatch, request) -> bool:
    if request.param is None:
        monkeypatch.delenv(S3_SWITCH, raising=False)
    else:
        monkeypatch.setenv(S3_SWITCH, request.param)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "made-up")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "made-up")
    return request.param == "1"


def test_the_drive_daemon_asks_the_switch(monkeypatch, tmp_path, switch_on):
    start = AsyncMock(return_value=SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"", b""))))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    daemon = ExternalDriveSyncDaemon(storage_config=MagicMock(path=str(tmp_path), subdirs={}))
    monkeypatch.setattr(daemon, "_emit_backup_completed", AsyncMock())
    assert daemon._has_aws_credentials()

    asyncio.run(daemon._sync_npz_from_s3())
    asyncio.run(daemon._sync_models_from_s3())

    assert [call.args[:3] for call in start.await_args_list] == [("aws", "s3", "sync")] * 2 * switch_on


def test_the_drive_manager_asks_the_switch(monkeypatch, tmp_path, switch_on):
    config = OWCSyncConfig(enabled=True, enable_push=False, enable_pull=False, enable_s3_pull=True)
    manager = OWCSyncManager(config)
    monkeypatch.setattr(manager, "_check_owc_available", AsyncMock(return_value=True))
    pulls = {name: AsyncMock(return_value=0) for name in ("_pull_npz_from_s3", "_pull_models_from_s3")}
    for name, pull in pulls.items():
        monkeypatch.setattr(manager, name, pull)
    assert manager._has_aws_credentials()

    asyncio.run(manager._run_cycle())

    assert [pull.await_count for pull in pulls.values()] == [int(switch_on)] * 2


def test_a_push_to_a_full_disk_goes_to_s3_only_with_the_switch(monkeypatch, tmp_path, switch_on):
    client = MagicMock()
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=client))
    monkeypatch.setenv("RINGRIFT_S3_BUCKET", "made-up")
    monkeypatch.setattr(sync, "OWC_MOUNT_PATHS", [])
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: SimpleNamespace(total=100, used=99, free=1))
    monkeypatch.setattr(cluster_manifest, "get_cluster_manifest", MagicMock())
    (tmp_path / "data" / "games").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    content = b"games"
    push = {
        "file_path": "data/games/a.jsonl",
        "checksum": hashlib.sha256(content).hexdigest(),
        "file_size": len(content),
        "source_node": "node",
        "content": base64.b64encode(content).decode(),
    }
    handlers = type("Handlers", (sync.SyncHandlersMixin,), {"node_id": "coordinator"})()

    response = asyncio.run(handlers.handle_sync_push(SimpleNamespace(json=AsyncMock(return_value=push))))

    assert client.called is switch_on
    assert response.status == (200 if switch_on else 503), json.loads(response.body)
    assert not list((tmp_path / "data").rglob("a.jsonl"))
