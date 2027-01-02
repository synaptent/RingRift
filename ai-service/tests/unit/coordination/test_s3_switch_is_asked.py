"""Nothing that runs by itself uses Amazon S3 while RINGRIFT_S3_ENABLED is off.

Stand-ins take the place of the aws command and of boto3, so no test reaches S3.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config.s3_switch import S3_SWITCH
from app.coordination.data_availability_daemon import DataAvailabilityDaemon, DataRequirement
from app.coordination.disk_space_manager_daemon import DiskSpaceConfig, DiskSpaceManagerDaemon
from app.coordination.mixins.import_mixin import ImportDaemonMixin
from app.coordination.s3_inventory import S3Inventory
from app.coordination.sync_router import SyncRouter
from app.coordination.training_data_manifest import DataSource, TrainingDataEntry, TrainingDataManifest
from app.coordination.training_data_sync_daemon import sync_from_s3
from scripts import export_replay_dataset
from scripts.p2p.managers.data_sync_coordinator import DataSyncCoordinator

S3_FILE = TrainingDataEntry(
    config_key="hex8_2p", source=DataSource.S3, path="s3://bucket/training/hex8_2p.npz", size_bytes=10**9
)


@pytest.fixture
def amazon(monkeypatch, tmp_path):
    """Record every command and every boto3 client. All succeed, and an "aws s3 cp" stores a file."""
    calls: list[str] = []

    def run(cmd, *_args, **_kwargs):
        calls.append(" ".join(map(str, cmd)))
        if "cp" in cmd and not cmd[4].startswith("s3://"):
            Path(cmd[4]).write_bytes(b"from S3")
        if "head-object" in cmd:
            key = cmd[cmd.index("--key") + 1]
            local = tmp_path / "models" / Path(key).name
            size = local.stat().st_size if local.exists() else len(b"only copy")
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"ContentLength": size}), stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="2025-12-27 01:17:47 123 a/hex8_2p.npz\n", stderr="")

    async def start(*cmd, **_kwargs):
        done = run(cmd)
        return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(done.stdout.encode(), b"")))

    def client(name, **_kwargs):
        calls.append(f"aws boto3 {name}")
        return MagicMock()

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=client))
    monkeypatch.chdir(tmp_path)
    return SimpleNamespace(calls=calls, used=lambda: [call for call in calls if "aws" in call.split(" ")[0]])


def _router() -> SyncRouter:
    router = SyncRouter.__new__(SyncRouter)
    router._sync_routing = {"s3": {"enabled": True, "bucket": "bucket", "push_enabled_hosts": []}}
    router._s3_last_health_check, router._s3_health_check_interval, router._s3_healthy = 0.0, 60.0, True
    router._s3_config = router._load_s3_config()
    return router


def _find_sources():
    daemon = DataAvailabilityDaemon()
    daemon.config.p2p_pull_enabled = daemon.config.owc_pull_enabled = False
    daemon.config.s3_pull_enabled = True
    requirement = DataRequirement(config_key="hex8_2p", data_type="npz", file_pattern="hex8_2p.npz")
    return daemon._find_data_sources(requirement)


USES = {
    "inventory": lambda: S3Inventory().get_full_stats(),
    "manifest listing": lambda: TrainingDataManifest().refresh_s3(),
    "manifest download": lambda: TrainingDataManifest().ensure_available(S3_FILE, Path("training")),
    "training data sync": lambda: sync_from_s3(S3_FILE, Path("training/hex8_2p.npz")),
    "import": lambda: type("Import", (ImportDaemonMixin,), {})()._download_s3("s3://bucket/a", Path("a"), 5),
    "missing data": _find_sources,
    "router": lambda: _router().is_s3_primary_for("game"),
    "P2P listing": lambda: DataSyncCoordinator().scan_s3_metadata(),
}


@pytest.mark.parametrize("name", USES)
@pytest.mark.parametrize("value", [None, "0", "1"])
def test_s3_is_only_used_with_the_switch(monkeypatch, amazon, name, value):
    if value is None:
        monkeypatch.delenv(S3_SWITCH, raising=False)
    else:
        monkeypatch.setenv(S3_SWITCH, value)

    result = USES[name]()
    if asyncio.iscoroutine(result):
        asyncio.run(result)

    assert bool(amazon.used()) == (value == "1"), amazon.calls


@pytest.mark.parametrize("switch, kept", [("0", True), ("1", False)])
def test_disk_cleanup_deletes_nothing_for_being_in_s3_without_the_switch(monkeypatch, amazon, tmp_path, switch, kept):
    monkeypatch.setenv(S3_SWITCH, switch)
    monkeypatch.setattr("app.config.env.env", SimpleNamespace(is_coordinator=False))
    file = tmp_path / "models" / "old_hex8_2p.pth"
    file.parent.mkdir()
    file.write_bytes(b"only copy")
    os.utime(file, (time.time() - 30 * 86400,) * 2)
    daemon = DiskSpaceManagerDaemon(config=DiskSpaceConfig())
    daemon._root_path = tmp_path

    freed = daemon._cleanup_s3_backed_files()

    assert file.exists() is kept
    assert (freed == 0) is kept
    assert daemon._verify_in_s3(str(file)) is not kept
    assert bool(amazon.used()) is not kept


def test_a_stored_manifest_offers_no_s3_file_without_the_switch(monkeypatch):
    here = TrainingDataEntry(config_key="hex8_2p", source=DataSource.LOCAL, path="hex8_2p.npz", size_bytes=1)
    manifest = TrainingDataManifest()
    manifest.add_entry(S3_FILE)
    manifest.add_entry(here)

    monkeypatch.setenv(S3_SWITCH, "0")
    assert manifest.get_best_data("hex8_2p") == here
    monkeypatch.setenv(S3_SWITCH, "1")
    assert manifest.get_best_data("hex8_2p", freshness_weight=0) == S3_FILE


def test_an_export_fetches_from_s3_only_with_the_switch(monkeypatch, capsys):
    monkeypatch.setenv(S3_SWITCH, "0")
    fetcher = MagicMock()
    monkeypatch.setattr("app.utils.remote_game_fetcher.RemoteGameFetcher", fetcher)

    fetched = export_replay_dataset._fetch_remote_databases("hex8", 2, False, True, False, "games")

    assert fetched == []
    assert not fetcher.called
    assert f"{S3_SWITCH} is off" in capsys.readouterr().out
