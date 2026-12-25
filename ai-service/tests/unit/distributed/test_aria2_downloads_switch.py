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
from app.distributed.aria2_transport import (
    BITTORRENT_OFF,
    DOWNLOADS_OFF,
    DOWNLOADS_SWITCH,
    Aria2Config,
    Aria2Transport,
    FileInfo,
    NodeInventory,
)
from app.distributed.hybrid_transport import HybridTransport
from app.distributed.p2p_sync_client import P2PSyncClient, SyncResult
from app.distributed.resilient_transfer import ResilientTransfer
from app.distributed.sync_coordinator import SyncCoordinator
from app.distributed.sync_utils import rsync_directory_verified
from scripts import aria2_data_sync, p2p_model_distribution
from tests.unit.coordination.test_database_copies import FAKE_SSH

URL = "http://192.0.2.1:8766/models/m.pth"  # Reserved for documentation

# An ssh whose connection ends after the first megabyte. A socket, as rsync waits forever behind a pipe
BREAKS_OFF = """
import os, socket, subprocess, sys
here, there = socket.socketpair()
with subprocess.Popen([os.path.join(os.path.dirname(__file__), "whole"), *sys.argv[1:]], stdout=there) as child:
    there.close()
    os.set_blocking(1, True)
    left = 1_000_000
    while left > 0 and (data := here.recv(left)):
        while data:
            sent = os.write(1, data)
            left -= sent
            data = data[sent:]
    child.kill()
"""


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

    ours = tmp_path / "ours.pth"
    ours.write_bytes(b"ours")
    with aria2c({}) as started:
        assert asyncio.run(attempts()) == [DOWNLOADS_OFF] * 6
        assert asyncio.run(transport.download_with_smart_resume([URL], ours, expected_size=1))[2] == DOWNLOADS_OFF
        assert asyncio.run(HybridTransport()._try_aria2("node", [URL], str(ours))) == (False, None)
        assert asyncio.run(ResilientTransfer()._get_aria2_transport()) is None
    started.assert_not_called()
    assert ours.read_bytes() == b"ours"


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
    sizes = {"new.pth": 3, "ours.pth": 6, "missing.pth": 1}
    with aria2c({"new.pth": b"new", "ours.pth": b"theirs"}):
        result = asyncio.run(
            transport.download_batch({name: [URL] for name in names}, tmp_path, None, expected_sizes=sizes)
        )
    assert (result.success, result.files_synced, result.files_failed) == (False, 1, 2)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == {
        "new.pth": b"new",
        "ours.pth": b"ours",
        "missing.pth": b"old",
    }


@pytest.mark.parametrize(("size", "stored"), [(4, True), (9, False), (None, False)])
def test_a_download_that_broke_off_does_not_count(tmp_path, size, stored):
    """aria2 may end without an error if the server didn't send the length."""
    transport = transport_with(enabled=True)
    with aria2c({"m.pth": b"part"}):
        sizes = {"m.pth": size} if size else None
        batch = asyncio.run(transport.download_batch({"m.pth": [URL]}, tmp_path / "batch", None, expected_sizes=sizes))
        single = asyncio.run(transport.download_file([URL], tmp_path / "single", expected_size=size or 9))
    assert (batch.files_synced, single[0]) == (stored, stored)
    assert [path.name for path in tmp_path.rglob("*") if path.is_file()] == ["m.pth"] * 2 * stored


@pytest.mark.parametrize("ended", [True, False])
def test_complete_files_stay_after_a_timeout(tmp_path, ended):
    transport = transport_with(enabled=True)
    names = ("done.pth", "part.pth")
    # Both have their full size, as aria2 reserves the space first
    files = {"done.pth": b"1234", "part.pth": b"1200", "part.pth.aria2": b"what is missing"}
    with aria2c(files, code=7) as started:
        if not ended:
            started.side_effect = OSError("had to be killed")
        result = asyncio.run(
            transport.download_batch(
                {name: [URL] for name in names}, tmp_path, None, expected_sizes=dict.fromkeys(names, 4)
            )
        )
    assert any(part.startswith("--stop=") for part in started.call_args.args)
    assert not result.success
    assert [path.name for path in tmp_path.iterdir()] == ["done.pth"] * ended


def test_different_files_with_one_name_are_not_mixed(tmp_path):
    transport = transport_with(enabled=True)
    transport.download_batch = AsyncMock(return_value=SyncResult(success=True))
    found = {"a": (4, 10.0), "same": (4, 10.0), "other-size": (5, 10.0), "other-time": (4, 11.0)}
    inventories = [
        NodeInventory(
            url=name,
            reachable=True,
            files={"m.pth": FileInfo("m.pth", "models/m.pth", size, mtime, "models", sources=[f"http://{name}/m.pth"])},
        )
        for name, (size, mtime) in found.items()
    ]
    transport.discover_sources = AsyncMock(return_value=(inventories, {}))
    asyncio.run(transport.sync_models(list(found), tmp_path))
    assert transport.download_batch.await_args.args[0] == {"m.pth": ["http://a/m.pth", "http://same/m.pth"]}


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


@pytest.mark.skipif(not shutil.which("rsync"), reason="needs rsync")
def test_a_part_of_a_file_does_not_get_its_name(tmp_path, monkeypatch):
    tools, theirs, ours = (tmp_path / name for name in ("tools", "theirs", "ours"))
    for folder in (tools, theirs):
        folder.mkdir()
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    content = os.urandom(3_000_000)
    (theirs / "x.npz").write_bytes(content)
    host = SimpleNamespace(name="node", ssh_key=None, ssh_port=22, ssh_target="user@node")
    (tools / "whole").write_text(FAKE_SSH)
    for breaks_off in (True, False):
        (tools / "ssh").write_text(f"#!{sys.executable}\n{BREAKS_OFF}" if breaks_off else FAKE_SSH)
        for tool in tools.iterdir():
            tool.chmod(0o755)
        result = rsync_directory_verified(host, str(theirs), ours, ["*.npz"], ["*"], timeout=20, keep_existing=True)
        assert result.success != breaks_off
        assert (ours / "x.npz").exists() != breaks_off
    assert (ours / "x.npz").read_bytes() == content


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


def test_a_large_model_does_not_hold_up_the_small_ones(tmp_path):
    small, large = tmp_path / "small.pth", tmp_path / "large.pth"
    small.write_bytes(b"1")
    large.write_bytes(b"123")
    config = DistributionConfig(large_file_threshold_bytes=2, models_dir=str(tmp_path / "none"), create_symlinks=False)
    daemon = UnifiedDistributionDaemon(config)
    daemon._get_distribution_targets = MagicMock(return_value=["node"])
    daemon._distribute_file_to_target = AsyncMock(return_value=True)
    daemon._emit_distribution_started_event = AsyncMock()
    daemon._emit_completion_event = AsyncMock()
    daemon._emit_failure_event = AsyncMock()
    items = [{"path": str(small)}, {"path": str(large)}]
    asyncio.run(daemon._distribute_models(items))
    assert [call.args[0] for call in daemon._distribute_file_to_target.await_args_list] == [small]
    assert daemon._emit_completion_event.await_args.args == (DataType.MODEL, items[:1])
    assert daemon._emit_failure_event.await_args.args[1] == items[1:]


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
