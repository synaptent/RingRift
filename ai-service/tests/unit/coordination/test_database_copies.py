"""Programs that copy a database over an older one must not lose games that only that one has."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.config.s3_switch import S3_SWITCH
from app.coordination import dual_backup_daemon, owc_push_daemon, s3_push_daemon
from app.coordination.backup_databases import SECOND_FOLDER
from app.coordination.dual_backup_daemon import BackupDestination, BackupStatus, DualBackupConfig, DualBackupDaemon
from app.coordination.owc_push_daemon import OWCPushConfig, OWCPushDaemon
from app.coordination.s3_push_daemon import S3PushConfig, S3PushDaemon
from app.coordination.unified_backup_daemon import BackupConfig, UnifiedBackupDaemon
from app.execution import backends
from app.execution.backends import SSHBackend, WorkerStatus
from tests.unit.coordination.test_backup_databases import games, leftovers, make

# Runs the command here, with its arguments after the host as the shell would see them
FAKE_SSH = """#!/bin/sh
while :; do case "$1" in -[eilopF]) shift 2;; -*) shift;; *) break;; esac; done
shift
exec /bin/sh -c "$*"
"""


@pytest.fixture
def workers(tmp_path, monkeypatch):
    """Two workers, whose folders are on this computer."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "ssh").write_text(FAKE_SSH)
    (tools / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    names = ("first", "other")
    monkeypatch.setattr(SSHBackend, "_load_hosts", lambda *_: None)

    async def available(_self):
        return [WorkerStatus(name=name, available=True) for name in names]

    monkeypatch.setattr(SSHBackend, "get_available_workers", available)
    backend = SSHBackend()
    backend._hosts = {
        name: {"ssh_host": "192.0.2.1", "ssh_port": 22, "ringrift_path": str(tmp_path / name)} for name in names
    }
    return backend, {name: tmp_path / name / "data" / "games" for name in names}


def test_workers_cannot_replace_each_others_databases(tmp_path, workers):
    backend, folders = workers
    target = tmp_path / "ours"
    make(target / "canonical_a.db", "ours")
    make(folders["first"] / "canonical_a.db", "first")
    make(folders["other"] / "canonical_a.db", "other")

    assert asyncio.run(backend.sync_data(target_path=str(target))) == {"first": 1, "other": 1}
    assert games(target / "canonical_a.db") == {"ours"}
    assert games(target / "first" / "canonical_a.db") == {"first"}
    assert games(target / "other" / "canonical_a.db") == {"other"}
    # Unchanged, so there is nothing to copy
    assert asyncio.run(backend.sync_data(target_path=str(target))) == {"first": 0, "other": 0}


def test_a_worker_that_starts_anew_does_not_replace_its_earlier_copy(tmp_path, workers):
    backend, folders = workers
    target, source = tmp_path / "ours", folders["first"] / "a.db"
    make(source, "one", "two")
    assert asyncio.run(backend.sync_data(["first"], str(target))) == {"first": 1}
    source.unlink()
    make(source, "three")
    assert asyncio.run(backend.sync_data(["first"], str(target))) == {"first": 1}
    assert games(target / "first" / "a.db") == {"one", "two"}
    assert games(target / "first" / SECOND_FOLDER / "a.db") == {"three"}
    assert not leftovers(target)


def test_worker_copies_go_where_their_games_are_merged(tmp_path, workers, monkeypatch):
    backend, folders = workers
    monkeypatch.setattr(backends, "__file__", str(tmp_path / "service" / "app" / "execution" / "backends.py"))
    make(folders["first"] / "canonical_a.db", "first")
    assert asyncio.run(backend.sync_data(["first"])) == {"first": 1}
    data = tmp_path / "service" / "data" / "games"
    assert games(data / "pulled" / "first" / "canonical_a.db") == {"first"}
    assert not list(data.glob("*.db"))


def test_a_worker_name_cannot_leave_the_folder(tmp_path, workers, monkeypatch):
    backend, folders = workers
    make(folders["first"] / "a.db", "first")
    backend._hosts["../first"] = backend._hosts["first"]

    async def available():
        return [WorkerStatus(name="../first", available=True)]

    monkeypatch.setattr(backend, "get_available_workers", available)
    assert asyncio.run(backend.sync_data(target_path=str(tmp_path / "ours" / "x"))) == {"../first": 0}
    assert not list((tmp_path / "ours").rglob("*.db"))


def test_dual_backup_is_off_by_default(monkeypatch):
    monkeypatch.delenv("RINGRIFT_DUAL_BACKUP_ENABLED", raising=False)
    off = DualBackupDaemon(DualBackupConfig())
    assert not off.config.enabled
    assert not off._get_event_subscriptions()
    monkeypatch.setenv("RINGRIFT_DUAL_BACKUP_ENABLED", "true")
    assert DualBackupDaemon(DualBackupConfig())._get_event_subscriptions()


@pytest.mark.parametrize("switched_on", [False, True])
def test_dual_backup_asks_the_switch_of_the_push_program(tmp_path, monkeypatch, switched_on):
    monkeypatch.setattr(owc_push_daemon, "_is_running_on_owc_host", lambda _host: True)
    pusher = OWCPushDaemon(OWCPushConfig(enabled=switched_on, owc_base_path=str(tmp_path / "drive")))
    monkeypatch.setattr(owc_push_daemon, "get_owc_push_daemon", lambda: pusher)
    source = tmp_path / "canonical_a.db"
    make(source, "one")

    daemon = dual_backup_daemon.DualBackupDaemon(DualBackupConfig(enabled=True, max_retries=1))
    result = asyncio.run(daemon._backup_with_retry(Path(source), BackupDestination.OWC))
    copies = list((tmp_path / "drive").rglob("*.db"))
    if switched_on:
        assert result.status == BackupStatus.COMPLETED
        assert [games(copy) for copy in copies] == [{"one"}]
    else:
        assert result.status == BackupStatus.FAILED
        assert "RINGRIFT_OWC_PUSH_ENABLED" in result.error
        assert not copies


@pytest.mark.parametrize("s3", [False, True])
@pytest.mark.parametrize("push", [False, True])
def test_dual_backup_asks_both_switches_for_s3(tmp_path, monkeypatch, s3, push):
    monkeypatch.setenv(S3_SWITCH, str(s3))
    monkeypatch.setenv("RINGRIFT_S3_PUSH_ENABLED", str(push))
    pusher = S3PushDaemon(S3PushConfig())
    pusher._push_if_modified = AsyncMock(return_value=True)  # Nothing here may reach S3
    monkeypatch.setattr(s3_push_daemon, "get_s3_push_daemon", lambda: pusher)
    source = tmp_path / "canonical_a.db"
    make(source, "one")

    daemon = DualBackupDaemon(DualBackupConfig(enabled=True, max_retries=1))
    result = asyncio.run(daemon._backup_with_retry(source, BackupDestination.S3))
    assert pusher._push_if_modified.await_count == (s3 and push)
    assert result.status == (BackupStatus.COMPLETED if s3 and push else BackupStatus.FAILED)
    assert result.error is None or S3_SWITCH in result.error


def test_the_backup_daemon_compares_databases_and_also_copies_other_files(tmp_path, workers):
    drive = tmp_path / "drive"
    daemon = UnifiedBackupDaemon(
        BackupConfig(owc_host="192.0.2.1", owc_base_path=str(drive), rsync_bwlimit=100_000)
    )
    positions = tmp_path / "training" / "a.npz"
    positions.parent.mkdir()
    for content in (b"old", b"newer"):
        positions.write_bytes(content)
        assert asyncio.run(daemon._sync_to_owc(positions)) == f"{drive}/training/a.npz"
        assert (drive / "training" / "a.npz").read_bytes() == content
    assert asyncio.run(daemon._sync_to_owc(positions.with_name("missing.npz"))) is None
    link = positions.with_name("link.npz")
    link.symlink_to(positions)
    assert asyncio.run(daemon._sync_to_owc(link))
    assert not (drive / "training" / "link.npz").is_symlink()
    assert (drive / "training" / "link.npz").read_bytes() == b"newer"

    make(tmp_path / "canonical_a.db", "one", "two")
    make(tmp_path / "anew" / "canonical_a.db", "three")
    assert asyncio.run(daemon._sync_to_owc(tmp_path / "canonical_a.db"))
    assert asyncio.run(daemon._sync_to_owc(tmp_path / "anew" / "canonical_a.db"))
    assert games(drive / "games" / "canonical_a.db") == {"one", "two"}
    assert games(drive / "games" / SECOND_FOLDER / "canonical_a.db") == {"three"}
