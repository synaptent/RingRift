"""AutoExportDaemon._run_export with a stand-in for the export process."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from app.coordination.auto_export_daemon import AutoExportConfig, AutoExportDaemon, ConfigExportState


@pytest.fixture
def daemon(tmp_path):
    config = AutoExportConfig(
        max_export_workers=2,
        output_dir=tmp_path,
        state_db_path=tmp_path / "state.db",
        persist_state=False,
    )
    daemon = AutoExportDaemon(config)
    daemon._export_states["hex8_2p"] = ConfigExportState(
        config_key="hex8_2p", board_type="hex8", num_players=2, games_since_last_export=100
    )
    with (
        patch("app.utils.resource_guard.check_memory", return_value=True),
        patch("app.utils.resource_guard.coordinator_resource_gate", return_value=True),
        patch("app.coordination.npz_validation.quick_npz_check", return_value=(True, "")),
        patch.object(daemon, "_validate_export_readiness", AsyncMock(return_value=(True, "ok"))),
        patch.object(daemon, "_emit_export_started", AsyncMock()),
        patch.object(daemon, "_emit_export_complete", AsyncMock()),
        patch.object(daemon, "_emit_new_games_available", AsyncMock()),
    ):
        yield daemon


def _run(daemon, process):
    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)) as start:
        result = asyncio.run(daemon._run_export("hex8_2p"))
    command = list(start.call_args.args)
    assert command[command.index("--workers") + 1] == "2"
    return result


def test_games_that_arrive_during_an_export_wait_for_the_next(daemon):
    state = daemon._export_states["hex8_2p"]

    class Process:
        returncode = 0

        async def communicate(self):
            state.games_since_last_export += 25
            return b"Exported 5000 samples\n", b""

    assert _run(daemon, Process())
    assert (state.last_export_games, state.games_since_last_export) == (100, 25)


def test_export_that_takes_too_long_is_killed_and_waited_for(daemon):
    calls = []

    class Process:
        returncode = None

        async def communicate(self):
            await asyncio.sleep(60)

        def kill(self):
            calls.append("kill")

        async def wait(self):
            calls.append("wait")

    daemon.config.export_timeout_seconds = 0.01
    assert not _run(daemon, Process())
    assert calls == ["kill", "wait"]
    assert daemon._export_states["hex8_2p"].games_since_last_export == 100
