"""Regression tests for SyncCoordinator data server subprocess lifecycle."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.distributed.sync_coordinator import SyncCoordinator


def _make_coordinator(tmp_path: Path) -> SyncCoordinator:
    provider = MagicMock()
    provider.provider_type.value = "local"
    provider.node_id = "test-node"
    provider.has_shared_storage = False
    provider.data_dir = tmp_path / "data"
    provider.selfplay_dir = tmp_path / "data" / "selfplay"
    provider.training_dir = tmp_path / "data" / "training"
    provider.models_dir = tmp_path / "models"
    config = MagicMock()
    return SyncCoordinator(provider=provider, config=config)


@pytest.mark.asyncio
async def test_start_data_server_restarts_after_previous_process_exited(tmp_path: Path) -> None:
    """An exited data server process must not block restarting a new one."""
    coordinator = _make_coordinator(tmp_path)
    exited_proc = MagicMock()
    exited_proc.returncode = 1
    coordinator._data_server_process = exited_proc

    new_proc = MagicMock()
    new_proc.returncode = None

    create_exec = AsyncMock(return_value=new_proc)
    with (
        patch("app.distributed.sync_coordinator.asyncio.create_subprocess_exec", create_exec),
        patch("app.distributed.sync_coordinator.asyncio.sleep", AsyncMock()),
        patch("app.distributed.sync_coordinator.update_data_server_status") as mock_status,
    ):
        started = await coordinator.start_data_server(port=8766)

    assert started is True
    assert create_exec.await_count == 1
    assert coordinator._data_server_process is new_proc
    mock_status.assert_called_once_with(8766, True)


@pytest.mark.asyncio
async def test_start_data_server_uses_devnull_instead_of_unread_pipes(tmp_path: Path) -> None:
    """The background data server must not attach unread stdout/stderr PIPEs."""
    coordinator = _make_coordinator(tmp_path)
    proc = MagicMock()
    proc.returncode = None
    create_exec = AsyncMock(return_value=proc)

    with (
        patch("app.distributed.sync_coordinator.asyncio.create_subprocess_exec", create_exec),
        patch("app.distributed.sync_coordinator.asyncio.sleep", AsyncMock()),
        patch("app.distributed.sync_coordinator.update_data_server_status"),
    ):
        started = await coordinator.start_data_server(port=8766)

    assert started is True
    _, kwargs = create_exec.call_args
    assert kwargs["stdout"] == asyncio.subprocess.DEVNULL
    assert kwargs["stderr"] == asyncio.subprocess.DEVNULL


@pytest.mark.asyncio
async def test_stop_data_server_reaps_killed_process_on_timeout(tmp_path: Path) -> None:
    """After SIGKILL on shutdown timeout, stop_data_server must await wait() to reap the child."""
    coordinator = _make_coordinator(tmp_path)
    proc = MagicMock()
    proc.returncode = None
    proc.wait = AsyncMock(side_effect=[asyncio.TimeoutError, 0])
    coordinator._data_server_process = proc

    with patch("app.distributed.sync_coordinator.update_data_server_status") as mock_status:
        await coordinator.stop_data_server()

    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()
    assert proc.wait.await_count == 2
    assert coordinator._data_server_process is None
    mock_status.assert_called_once_with(coordinator._data_server_port, False)


@pytest.mark.asyncio
async def test_stop_data_server_handles_already_exited_process(tmp_path: Path) -> None:
    """stop_data_server must clean up cleanly if the process already exited."""
    coordinator = _make_coordinator(tmp_path)
    proc = MagicMock()
    proc.returncode = None
    proc.terminate.side_effect = ProcessLookupError
    proc.wait = AsyncMock(return_value=0)
    coordinator._data_server_process = proc

    with patch("app.distributed.sync_coordinator.update_data_server_status") as mock_status:
        await coordinator.stop_data_server()

    assert coordinator._data_server_process is None
    mock_status.assert_called_once_with(coordinator._data_server_port, False)
