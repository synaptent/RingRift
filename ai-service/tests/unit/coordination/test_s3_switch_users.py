"""Everything that copies to Amazon S3 needs the one switch, and restoring must not lose games."""

from __future__ import annotations

import asyncio
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config.s3_switch import S3_SWITCH
from app.coordination import s3_node_sync_daemon
from app.coordination.s3_backup_daemon import S3BackupDaemon
from app.coordination.s3_import_daemon import S3ImportDaemon
from app.coordination.s3_node_sync_daemon import S3ConsolidationDaemon, S3NodeSyncConfig, S3NodeSyncDaemon
from app.coordination.s3_push_daemon import S3PushConfig, S3PushDaemon
from app.coordination.s3_sync_daemon import S3SyncConfig, S3SyncDaemon
from app.coordination.transport_manager import TransportManager
from app.coordination.unified_backup_daemon import BackupConfig
from app.coordination.unified_data_plane_daemon import DataPlaneConfig
from scripts import coordinator_s3_backup, data_aggregator, owc_s3_mirror, s3_backup
from tests.unit.coordination.test_backup_databases import games, leftovers
from tests.unit.made_databases import make

AI_SERVICE = Path(__file__).resolve().parents[3]
OWN_SWITCHES = {
    "RINGRIFT_S3_PUSH_ENABLED": lambda: S3PushConfig().enabled,
    "RINGRIFT_S3_SYNC_ENABLED": lambda: S3SyncConfig().enabled,
    "RINGRIFT_S3_NODE_SYNC": lambda: S3NodeSyncConfig().enabled,
    "RINGRIFT_S3_BACKUP_ENABLED": lambda: BackupConfig().enable_s3_backup and DataPlaneConfig.from_env().s3_enabled,
}


@pytest.fixture(autouse=True)
def switched_off(monkeypatch):
    for name in (S3_SWITCH, *OWN_SWITCHES):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("own", OWN_SWITCHES)
def test_daemons_need_both_switches(monkeypatch, own):
    is_on = OWN_SWITCHES[own]
    assert not is_on()
    monkeypatch.setenv(own, "true")
    assert not is_on()
    monkeypatch.setenv(S3_SWITCH, "1")
    assert is_on()
    monkeypatch.delenv(own)
    assert not is_on()


def test_daemons_that_are_off_listen_to_nothing_and_run_nothing(monkeypatch):
    assert S3PushDaemon()._get_event_subscriptions() == {}
    assert S3SyncDaemon()._get_event_subscriptions() == {}
    node = S3NodeSyncDaemon()
    assert node._get_event_subscriptions() == {}
    node._run_push_cycle = AsyncMock()
    consolidation = S3ConsolidationDaemon()
    consolidation._run_consolidation = AsyncMock()

    async def run():
        await node._on_start()
        await node._run_cycle()
        await node._on_stop()
        await asyncio.wait_for(consolidation.start(), 5)

    asyncio.run(run())
    node._run_push_cycle.assert_not_called()
    consolidation._run_consolidation.assert_not_called()


def test_no_event_starts_an_import_while_s3_is_off(monkeypatch):
    run = MagicMock()
    monkeypatch.setattr("app.coordination.s3_import_daemon.subprocess.run", run)
    assert not S3ImportDaemon()._get_event_subscriptions()
    asyncio.run(S3ImportDaemon().refresh_inventory())
    run.assert_not_called()
    monkeypatch.setenv(S3_SWITCH, "1")
    assert S3ImportDaemon()._get_event_subscriptions()


def test_backup_after_a_promotion_needs_the_switch(monkeypatch):
    router = importlib.import_module("app.coordination.event_router")
    subscribe = MagicMock()
    monkeypatch.setattr(router, "subscribe", subscribe)
    asyncio.run(S3BackupDaemon()._on_start())
    subscribe.assert_not_called()
    monkeypatch.setenv(S3_SWITCH, "1")
    asyncio.run(S3BackupDaemon()._on_start())
    subscribe.assert_called_once()


def test_transfer_through_s3_needs_the_switch(monkeypatch):
    start = AsyncMock()
    monkeypatch.setattr("asyncio.create_subprocess_exec", start)
    result = asyncio.run(TransportManager()._transfer_s3("a", "b", "/x.db", "/x.db"))
    assert not result.success
    assert S3_SWITCH in result.error
    start.assert_not_called()


@pytest.mark.parametrize("script", [s3_backup, coordinator_s3_backup, owc_s3_mirror])
def test_scripts_started_by_hand_need_the_switch(monkeypatch, script):
    run = MagicMock()
    monkeypatch.setattr(script.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["script"])
    if script is s3_backup:
        assert script.main() == 1
    else:
        with pytest.raises(SystemExit) as stopped:
            asyncio.run(script.main())
        assert stopped.value.code == 1
    run.assert_not_called()


@pytest.mark.parametrize("arguments", [["--once"], ["--once", "--consolidate"]])
def test_one_round_by_hand_says_that_s3_is_off(monkeypatch, arguments):
    start = AsyncMock()
    monkeypatch.setattr("asyncio.create_subprocess_exec", start)
    monkeypatch.setattr(sys, "argv", ["script", *arguments])
    with pytest.raises(SystemExit, match=S3_SWITCH):
        asyncio.run(s3_node_sync_daemon.main())
    start.assert_not_called()


def test_training_data_is_not_fetched_while_s3_is_off(tmp_path, monkeypatch):
    start = AsyncMock()
    monkeypatch.setattr("asyncio.create_subprocess_exec", start)
    monkeypatch.setattr(s3_node_sync_daemon, "S3NodeSyncConfig", lambda: S3NodeSyncConfig(npz_dir=tmp_path))
    assert not s3_node_sync_daemon.sync_ensure_training_data_from_s3("hex8_2p")
    start.assert_not_called()


def test_aggregator_still_runs_without_s3(monkeypatch):
    aggregator = data_aggregator.DataAggregator({"aggregator": {"s3_storage": {"enabled": False}}})
    aggregator.config["aggregator"]["s3_storage"]["enabled"] = True
    aggregator._s3_sync_directory = AsyncMock()
    assert asyncio.run(aggregator.run_s3_sync()) == {"uploaded": 0, "deleted": 0}
    aggregator._s3_sync_directory.assert_not_called()


@pytest.mark.parametrize("value, calls", [("", 0), ("off", 0), (" TRUE ", 1)])
def test_shell_script_asks_the_same_switch(tmp_path, value, calls):
    log = tmp_path / "calls"
    aws = tmp_path / "aws"
    aws.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nexit 1\n')
    aws.chmod(0o755)
    env = {"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp_path), S3_SWITCH: value}
    done = subprocess.run(["bash", AI_SERVICE / "scripts" / "s3_data_backup.sh"], env=env, capture_output=True, text=True)
    assert done.returncode == calls  # The made-up aws has no credentials
    assert log.exists() == bool(calls)
    assert (S3_SWITCH in done.stdout) != bool(calls)


def test_restore_goes_to_a_new_folder(tmp_path, monkeypatch):
    targets = []
    monkeypatch.setenv(S3_SWITCH, "1")
    monkeypatch.setattr(s3_backup, "RESTORE_FOLDER", tmp_path / "restored")
    monkeypatch.setattr(s3_backup, "restore_from_s3", lambda prefix, path, dry_run: targets.append(path) or (0, ""))
    monkeypatch.setattr(sys, "argv", ["s3_backup.py", "--restore", "data/games"])
    assert s3_backup.main() == 0
    assert targets[0].is_relative_to(tmp_path / "restored")
    assert targets[0].parts[-2:] == ("data", "games")
    monkeypatch.setattr(sys, "argv", ["s3_backup.py", "--restore", "../../../games"])
    assert s3_backup.main() == 1
    assert len(targets) == 1


def test_download_keeps_a_database_whose_games_it_lacks(tmp_path, monkeypatch):
    stored, local = tmp_path / "stored.db", tmp_path / "games" / "canonical_hex8_2p.db"
    make(local, "one", "two")
    make(stored, "one")

    def download(command, **kwargs):
        shutil.copy(stored, command[4])
        return MagicMock(returncode=0)

    monkeypatch.setattr("app.coordination.s3_import_daemon.subprocess.run", download)
    daemon = S3ImportDaemon()
    daemon._validate_import = AsyncMock(return_value=MagicMock(valid=True))
    asyncio.run(daemon._download_file("consolidated/games/x.db", local))
    assert games(local) == {"one", "two"}
    make(stored, "two", "three")
    assert asyncio.run(daemon._download_file("consolidated/games/x.db", local))
    assert games(local) == {"one", "two", "three"}

    imported = daemon._import_stats.total_files_imported
    stored.write_bytes(b"no database")
    assert not asyncio.run(daemon._download_file("consolidated/games/x.db", local))
    assert daemon._import_stats.total_files_imported == imported
    assert daemon._import_stats.import_errors == 1
    assert "consolidated/games/x.db" not in daemon._imported_files

    daemon._validate_import = AsyncMock(return_value=MagicMock(valid=False, error="damaged"))
    assert not asyncio.run(daemon._download_file("consolidated/games/x.db", local))
    assert games(local) == {"one", "two", "three"}
    assert not leftovers(local.parent)
