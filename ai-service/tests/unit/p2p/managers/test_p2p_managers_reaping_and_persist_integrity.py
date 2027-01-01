"""Regression tests for subprocess reaping, status accuracy, temp cleanup, and atomic voter persist."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import scripts.p2p.managers.voter_config_manager as voter_mod
from scripts.p2p.managers.cmaes_coordinator import CMAESConfig, CMAESCoordinator
from scripts.p2p.managers.tournament_manager import TournamentConfig, TournamentManager
from scripts.p2p.managers.voter_config_manager import VoterConfigManager
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _sandbox_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def _make_orchestrator(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        _get_ai_service_path=lambda: str(tmp_path),
        ssh_tournament_lock=threading.Lock(),
        ssh_tournament_runs={},
    )


class TestTournamentManagerSubprocessAndStatus:
    """Tests for subprocess reaping and non-zero failure status in TournamentManager."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("exc_cls", [asyncio.TimeoutError, asyncio.CancelledError])
    async def test_play_tournament_match_kills_and_reaps_subprocess(
        self, tmp_path: Path, exc_cls: type[BaseException]
    ) -> None:
        """play_tournament_match must kill and reap its game subprocess on timeout and cancellation."""
        mgr = TournamentManager(
            config=TournamentConfig(match_timeout=0.05),
            orchestrator=_make_orchestrator(tmp_path),
        )
        proc = MagicMock()
        proc.returncode = None
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=-9)

        async def failing_communicate(_input=None):
            raise exc_cls()

        proc.communicate = failing_communicate
        match_info = {
            "agent1": "heuristic",
            "agent2": "random",
            "game_num": 1,
            "board_type": "hex8",
            "num_players": 2,
        }

        with (
            patch("app.utils.coordinator_governor.get_governor", side_effect=ImportError("no gov")),
            patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)),
        ):
            if exc_cls is asyncio.CancelledError:
                with pytest.raises(asyncio.CancelledError):
                    await mgr.play_tournament_match("job-1", match_info)
            else:
                res = await mgr.play_tournament_match("job-1", match_info)
                assert res is None
                assert mgr._stats.matches_timed_out == 1

        proc.kill.assert_called_once()
        proc.wait.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_run_model_comparison_tournament_reaps_timeout_and_marks_nonzero_failed(
        self, tmp_path: Path
    ) -> None:
        """run_model_comparison_tournament must reap timed-out processes and mark non-zero exits failed."""
        orch = _make_orchestrator(tmp_path)
        mgr = TournamentManager(config=TournamentConfig(tournament_timeout=0.05), orchestrator=orch)

        # Case 1: Timeout must kill and reap the tournament subprocess and mark status failed
        tid_timeout = "tourn-timeout"
        orch.ssh_tournament_runs[tid_timeout] = SimpleNamespace(status="pending", completed_at=None, error=None)
        hung_proc = MagicMock()
        hung_proc.returncode = None
        hung_proc.kill = MagicMock()
        hung_proc.wait = AsyncMock(return_value=-9)

        async def hang(_input=None):
            raise asyncio.TimeoutError()

        hung_proc.communicate = hang

        cfg_timeout = {
            "tournament_id": tid_timeout,
            "board_type": "hex8",
            "num_players": 2,
            "model_a": "cand.pth",
            "model_b": "base.pth",
            "games_per_matchup": 4,
        }
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=hung_proc)):
            await mgr.run_model_comparison_tournament(cfg_timeout)

        hung_proc.kill.assert_called_once()
        hung_proc.wait.assert_awaited_once()
        assert orch.ssh_tournament_runs[tid_timeout].status == "failed"

        # Case 2: Non-zero exit must mark status failed (not completed) and increment tournaments_failed
        tid_fail = "tourn-nonzero"
        orch.ssh_tournament_runs[tid_fail] = SimpleNamespace(status="pending", completed_at=None, error=None)
        fail_proc = MagicMock()
        fail_proc.returncode = 2
        fail_proc.communicate = AsyncMock(return_value=(b"", b"tournament crashed"))

        cfg_fail = {**cfg_timeout, "tournament_id": tid_fail}
        prev_failed = mgr._stats.tournaments_failed
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=fail_proc)):
            await mgr.run_model_comparison_tournament(cfg_fail)

        assert orch.ssh_tournament_runs[tid_fail].status == "failed"
        assert mgr._stats.tournaments_failed == prev_failed + 1


class TestCMAESCoordinatorIntegrity:
    """Tests for subprocess reaping, temp weights cleanup, and safe quoting in CMAESCoordinator."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("exc_cls", [asyncio.TimeoutError, asyncio.CancelledError])
    async def test_evaluate_weights_local_reaps_subprocess_and_cleans_temp_file(
        self, tmp_path: Path, exc_cls: type[BaseException]
    ) -> None:
        """evaluate_weights_local must reap child process and remove temp JSON on timeout and cancel."""
        quoted_root = tmp_path / "dir's_path"
        quoted_root.mkdir()
        coord = CMAESCoordinator(
            config=CMAESConfig(evaluation_timeout=0.05, ai_service_path=str(quoted_root))
        )

        captured_cmds: list[tuple[Any, ...]] = []
        proc = MagicMock()
        proc.returncode = None
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=-9)

        async def failing_communicate(_input=None):
            raise exc_cls()

        proc.communicate = failing_communicate

        async def fake_exec(*cmd, **_kwargs):
            captured_cmds.append(cmd)
            return proc

        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
            if exc_cls is asyncio.CancelledError:
                with pytest.raises(asyncio.CancelledError):
                    await coord.evaluate_weights_local({"w": 1.0}, 2, "hex8", 2)
            else:
                score = await coord.evaluate_weights_local({"w": 1.0}, 2, "hex8", 2)
                assert score == 0.5

        proc.kill.assert_called_once()
        proc.wait.assert_awaited_once()
        # Generated Python script must compile cleanly even with single quotes in ai_service_path
        assert len(captured_cmds) == 1
        compile(captured_cmds[0][2], "<cmaes_eval>", "exec")
        # Zero leaked temp JSON files in tmp_path
        leaked_jsons = list(tmp_path.rglob("*.json"))
        assert leaked_jsons == []


class TestVoterConfigManagerPersistIntegrity:
    """Tests for atomic writes, fsync, mode preservation, and error cleanup in VoterConfigManager."""

    def test_persist_uses_atomic_write_fsync_preserves_mode_and_cleans_on_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_persist must preserve live config on mid-write error, fsync, and keep existing file permissions."""
        persist_path = tmp_path / "voter_config.json"
        mgr = VoterConfigManager(persist_path=persist_path)
        mgr.update(["node-1", "node-2", "node-3"], created_by="leader")
        os.chmod(persist_path, 0o640)
        before_text = persist_path.read_text(encoding="utf-8")

        # 1. Mid-write failure must leave live voter_config.json untouched and leak no .tmp files
        def failing_dump(_obj, fp, **_kwargs):
            fp.write('{"partial": ')
            raise OSError("disk full")

        with patch.object(voter_mod.json, "dump", side_effect=failing_dump):
            mgr.update(["node-1", "node-2", "node-4"], created_by="leader")

        assert persist_path.read_text(encoding="utf-8") == before_text
        assert [p.name for p in tmp_path.iterdir() if ".tmp" in p.name] == []

        # 2. Successful persist must call os.fsync() and preserve existing 0o640 mode
        fsync_calls: list[int] = []
        real_fsync = os.fsync

        def tracking_fsync(fd: int) -> None:
            fsync_calls.append(fd)
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", tracking_fsync)
        mgr.update(["node-1", "node-2", "node-5"], created_by="leader")

        assert fsync_calls, "Expected os.fsync() when persisting voter config"
        assert stat.S_IMODE(persist_path.stat().st_mode) == 0o640
        saved = json.loads(persist_path.read_text(encoding="utf-8"))
        assert saved["voters"] == ["node-1", "node-2", "node-5"]
        assert [p.name for p in tmp_path.iterdir() if ".tmp" in p.name] == []
