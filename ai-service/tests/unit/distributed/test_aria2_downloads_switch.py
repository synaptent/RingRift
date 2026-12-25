"""aria2 downloads and BitTorrent are off by default, and downloads never replace files unasked."""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.unified_distribution_daemon import DataType, DistributionConfig, UnifiedDistributionDaemon
from app.distributed.aria2_transport import BITTORRENT_OFF, DOWNLOADS_OFF, DOWNLOADS_SWITCH, Aria2Config, Aria2Transport
from app.distributed.p2p_sync_client import P2PSyncClient, SyncResult
from app.distributed.sync_coordinator import SyncCoordinator
from app.distributed.sync_utils import rsync_directory_verified
from scripts import aria2_data_sync, p2p_model_distribution
from tests.unit.coordination.test_database_copies import FAKE_SSH

URL = "http://192.0.2.1:8766/models/m.pth"  # Reserved for documentation


@pytest.fixture(autouse=True)
def switch_not_set(monkeypatch):
    monkeypatch.delenv(DOWNLOADS_SWITCH, raising=False)


def transport_with(**settings) -> Aria2Transport:
    transport = Aria2Transport(Aria2Config(**settings))
    transport._aria2_available = True
    return transport


def aria2c(files: dict[str, bytes], code: int = 0):
    """Replace aria2c by something that stores these files."""

    async def start(*command, **_options):
        directory = Path(next(part for part in command if part.startswith("--dir=")).removeprefix("--dir="))
        for name, content in files.items():
            (directory / name).write_bytes(content)
        return MagicMock(returncode=code, communicate=AsyncMock(return_value=(b"", b"")))

    return patch("asyncio.create_subprocess_exec", side_effect=start)


def test_everything_is_off_by_default(tmp_path):
    transport = transport_with()

    async def attempts():
        return [
            (await transport.download_file([URL], tmp_path))[2],
            (await transport.download_with_range(URL, tmp_path / "m.pth"))[2],
            (await transport.download_with_torrent_fallback("models/m.pth", tmp_path))[2],
            (await transport.download_torrent(tmp_path / "m.torrent", tmp_path))[2],
            (await transport.seed_file(tmp_path / "m.pth"))[1],
            *(await transport.download_batch({"m.pth": [URL]}, tmp_path, None)).errors,
        ]

    with aria2c({}) as started:
        assert asyncio.run(attempts()) == [DOWNLOADS_OFF] * 6
    started.assert_not_called()


@pytest.mark.parametrize("value", ["1", "true", "yes", "on"])
def test_the_switch_allows_downloads_but_not_bittorrent(monkeypatch, tmp_path, value):
    monkeypatch.setenv(DOWNLOADS_SWITCH, value)
    transport = transport_with()
    assert transport.why_not() is None
    assert transport.why_not(bittorrent=True) == BITTORRENT_OFF
    with aria2c({}) as started:
        assert asyncio.run(transport.download_torrent(tmp_path / "m.torrent", tmp_path))[2] == BITTORRENT_OFF
        assert asyncio.run(transport.seed_file(tmp_path / "m.pth"))[1] == BITTORRENT_OFF
    started.assert_not_called()


def test_a_single_download_replaces_a_file_only_when_complete(tmp_path):
    (tmp_path / "m.pth").write_bytes(b"ours")
    transport = transport_with(enabled=True)
    with aria2c({"m.pth": b"half"}, code=1):
        assert not asyncio.run(transport.download_file([URL], tmp_path))[0]
    assert (tmp_path / "m.pth").read_bytes() == b"ours"
    with aria2c({"m.pth": b"theirs"}):
        assert asyncio.run(transport.download_file([URL], tmp_path))[0]
    assert (tmp_path / "m.pth").read_bytes() == b"theirs"
    assert [path.name for path in tmp_path.iterdir()] == ["m.pth"]


def test_a_batch_counts_only_what_it_fetched_and_keeps_our_files(tmp_path):
    (tmp_path / "ours.pth").write_bytes(b"ours")
    (tmp_path / "missing.pth").write_bytes(b"old")
    transport = transport_with(enabled=True)
    names = ("new.pth", "ours.pth", "missing.pth")
    with aria2c({"new.pth": b"new", "ours.pth": b"theirs"}):
        result = asyncio.run(transport.download_batch({name: [URL] for name in names}, tmp_path, None))
    assert (result.success, result.files_synced, result.files_failed) == (False, 1, 2)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == {
        "new.pth": b"new",
        "ours.pth": b"ours",
        "missing.pth": b"old",
    }


def test_no_other_way_starts_for_training_data_while_downloads_are_off(tmp_path):
    coordinator = MagicMock()
    coordinator._provider.has_shared_storage = False
    coordinator._config.get_fallback_chain_for_size.return_value = ["aria2", "ssh", "p2p"]
    coordinator._init_aria2.return_value = transport_with()
    stats = asyncio.run(SyncCoordinator.sync_training_data(coordinator, ["a source"]))
    assert (stats.files_synced, stats.errors) == (0, [DOWNLOADS_OFF])
    assert not [call for call in coordinator.mock_calls if "ssh" in call[0] or "p2p" in call[0]]


@pytest.mark.parametrize("sync", [SyncCoordinator.sync_training_data, SyncCoordinator.sync_models])
@pytest.mark.parametrize("installed", [True, False])
def test_what_follows_a_failed_download_keeps_our_files(sync, installed):
    transport = transport_with(enabled=True)
    failed = SimpleNamespace(success=False, files_synced=1, bytes_transferred=1, errors=["timeout"])
    transport.sync_training_data = transport.sync_models = AsyncMock(return_value=failed)
    coordinator = MagicMock()
    coordinator._provider.has_shared_storage = False
    chain = ["aria2", "ssh", "p2p"]
    coordinator._config.fallback_chain = coordinator._config.get_fallback_chain_for_size.return_value = chain
    coordinator._init_aria2.return_value = transport if installed else None
    coordinator._sync_with_rsync = AsyncMock(return_value=(0, 0, ["no answer"]))
    coordinator._sync_with_p2p = AsyncMock(return_value=(0, 0, ["no answer"]))
    asyncio.run(sync(coordinator, sources=["a source"]))
    calls = [*coordinator._sync_with_rsync.await_args_list, *coordinator._sync_with_p2p.await_args_list]
    assert [call.kwargs["keep_existing"] for call in calls] == [installed] * 3


@pytest.mark.skipif(not shutil.which("rsync"), reason="needs rsync")
@pytest.mark.parametrize("keep_existing", [True, False])
def test_ssh_can_fetch_only_what_is_missing(tmp_path, monkeypatch, keep_existing):
    tools, theirs, ours = (tmp_path / name for name in ("tools", "theirs", "ours"))
    for folder in (tools, theirs, ours):
        folder.mkdir()
    (tools / "ssh").write_text(FAKE_SSH)
    (tools / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    (theirs / "new.npz").write_bytes(b"new")
    (theirs / "same.npz").write_bytes(b"theirs, and longer")
    (ours / "same.npz").write_bytes(b"ours")
    host = SimpleNamespace(name="node", ssh_key=None, ssh_port=22, ssh_target="user@node")
    result = rsync_directory_verified(host, str(theirs), ours, ["*.npz"], ["*"], keep_existing=keep_existing)
    assert result.success, result.error
    assert {path.name: path.read_bytes() for path in ours.iterdir()} == {
        "new.npz": b"new",
        "same.npz": b"ours" if keep_existing else b"theirs, and longer",
    }


@pytest.mark.parametrize("keep_existing", [True, False])
def test_p2p_can_fetch_only_what_is_missing(tmp_path, keep_existing):
    (tmp_path / "same.npz").write_bytes(b"ours")
    client = P2PSyncClient()
    client.check_peer_health = AsyncMock(return_value=True)
    client.sync_file = AsyncMock(return_value=SyncResult(success=True, files_synced=1))
    files = ["data/training/new.npz", "data/training/same.npz"]
    result = asyncio.run(
        client.sync_from_peer("node", 1, files=files, local_dir=tmp_path, keep_existing=keep_existing)
    )
    assert result.success
    asked_for = [call.args[2] for call in client.sync_file.await_args_list]
    assert asked_for == (files[:1] if keep_existing else files)


@pytest.mark.parametrize(
    "command",
    [
        ["seed", "--torrent", "x", "--models-dir", "y"],
        ["bt-download", "--torrent", "x", "--dest-dir", "y"],
        ["swarm-sync", "--nodes", "x", "--models-dir", "y"],
    ],
)
def test_public_sharing_needs_an_explicit_option(monkeypatch, command):
    monkeypatch.setattr(sys, "argv", ["p2p_model_distribution.py", *command])
    with patch("subprocess.Popen") as started, pytest.raises(SystemExit) as stopped:
        p2p_model_distribution.main()
    assert "public network" in str(stopped.value)
    started.assert_not_called()


def test_a_replaced_model_stays_beside_the_new_one(tmp_path):
    target = tmp_path / "models" / "m.pth"
    target.parent.mkdir()
    target.write_bytes(b"old")
    copy = tmp_path / "copy"
    copy.write_bytes(b"new")
    assert aria2_data_sync.store_download(copy, target)
    assert target.read_bytes() == b"new"
    (older,) = target.parent.glob("m.pth.replaced-*")
    assert older.read_bytes() == b"old"
    assert not aria2_data_sync.store_download(tmp_path / "nothing", target)
    assert target.read_bytes() == b"new"


def test_large_files_are_not_sent_and_not_counted(tmp_path):
    small, large = tmp_path / "small.pth", tmp_path / "large.pth"
    small.write_bytes(b"1")
    large.write_bytes(b"123")
    daemon = UnifiedDistributionDaemon(DistributionConfig(large_file_threshold_bytes=2))
    daemon._distribute_file_to_target = AsyncMock(return_value=True)
    assert not asyncio.run(daemon._run_smart_distribution([small, large], ["node"], DataType.MODEL))
    assert [call.args[0] for call in daemon._distribute_file_to_target.await_args_list] == [small]


@pytest.mark.parametrize(("checksum", "confirmed"), [("abc", True), (None, False)])
def test_only_a_confirmed_file_is_recorded_as_such(tmp_path, checksum, confirmed):
    daemon = UnifiedDistributionDaemon(DistributionConfig())
    daemon._delivery_ledger = None
    daemon._distribute_via_http = AsyncMock(return_value=True)
    daemon._verify_remote_checksum = AsyncMock(return_value=True)
    daemon._register_model_in_manifest = MagicMock()
    assert asyncio.run(daemon._distribute_file_to_target(tmp_path / "m.pth", "node", DataType.MODEL, checksum))
    delivery = daemon._delivery_history[-1]
    assert (delivery.checksum_verified, bool(delivery.error_message)) == (confirmed, not confirmed)
    assert daemon._register_model_in_manifest.called == confirmed
