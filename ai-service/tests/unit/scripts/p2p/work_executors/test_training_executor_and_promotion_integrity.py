"""Tests for unique atomic staging, subprocess reaping, and atomic model
promotion in training_executor and TrainingPipelineMixin.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from scripts.p2p.mixins.training_pipeline_mixin import TrainingPipelineMixin
from scripts.p2p.work_executors import training_executor


class _HangingProc:
    def __init__(self, *, cancel: bool = False) -> None:
        self.returncode: int | None = None
        self.kill = MagicMock()
        self.wait = AsyncMock(return_value=-9)
        self._cancel = cancel

    async def communicate(self):
        if self._cancel:
            raise asyncio.CancelledError()
        await asyncio.sleep(10)
        return b"", b""


def test_prepare_atomic_output_path_allocates_unique_paths_without_clobbering(
    tmp_path: Path,
) -> None:
    target = tmp_path / "hex8_2p.npz"
    _, tmp1 = training_executor._prepare_atomic_output_path(target)
    tmp1.write_bytes(b"in-flight-worker-1")

    _, tmp2 = training_executor._prepare_atomic_output_path(target)
    assert tmp2 != tmp1
    assert tmp1.exists() and tmp1.read_bytes() == b"in-flight-worker-1"


@pytest.mark.asyncio
async def test_try_push_candidate_to_s3_handles_timeout_and_reaps_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "candidate.pth"
    model.write_bytes(b"model-bytes" * 200)

    proc = _HangingProc()
    monkeypatch.setattr(training_executor.asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    real_wait_for = asyncio.wait_for

    async def fast_wait_for(coro, timeout=None):
        return await real_wait_for(coro, timeout=0.02)

    monkeypatch.setattr(training_executor.asyncio, "wait_for", fast_wait_for)

    ok = await training_executor._try_push_candidate_to_s3(
        str(model), "candidate_hex8_2p.pth", "hex8_2p"
    )
    assert ok is False
    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_s3_and_cluster_fetches_reap_process_and_clean_temp_on_timeout_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_wait_for = asyncio.wait_for

    async def fast_wait_for(coro, timeout=None):
        return await real_wait_for(coro, timeout=0.02)

    monkeypatch.setattr(training_executor.asyncio, "wait_for", fast_wait_for)

    # 1. _try_fetch_npz_from_s3 timeout -> reaps process and removes temp file
    seen_temps: list[Path] = []
    proc_npz = _HangingProc()

    async def exec_npz(*cmd, **_kwargs):
        temp = Path(cmd[4])
        temp.write_bytes(b"partial-npz")
        seen_temps.append(temp)
        return proc_npz

    monkeypatch.setattr(training_executor.asyncio, "create_subprocess_exec", exec_npz)
    assert await training_executor._try_fetch_npz_from_s3("hex8_2p", str(tmp_path / "hex8_2p.npz")) is False
    proc_npz.kill.assert_called_once()
    proc_npz.wait.assert_awaited_once()
    assert not seen_temps[-1].exists()

    # 2. _try_fetch_model_from_s3 cancellation -> reaps process, removes temp file, re-raises
    proc_cancel = _HangingProc(cancel=True)

    async def exec_cancel(*cmd, **_kwargs):
        temp = Path(cmd[4])
        temp.write_bytes(b"partial-model")
        seen_temps.append(temp)
        return proc_cancel

    monkeypatch.setattr(training_executor.asyncio, "create_subprocess_exec", exec_cancel)
    with pytest.raises(asyncio.CancelledError):
        await training_executor._try_fetch_model_from_s3("canonical_hex8_2p.pth", str(tmp_path / "m.pth"))
    proc_cancel.kill.assert_called_once()
    proc_cancel.wait.assert_awaited_once()
    assert not seen_temps[-1].exists()


@pytest.mark.asyncio
async def test_promote_model_if_better_atomic_swap_samefile_and_missing_candidate(
    tmp_path: Path,
) -> None:
    class _Harness(TrainingPipelineMixin):
        def __init__(self, root: Path, state: SimpleNamespace) -> None:
            self._root = root
            self.improvement_loop_state = {"job-1": state}

        def _get_ai_service_path(self) -> str:
            return str(self._root)

    # Case 1: Missing candidate must NOT mutate state.best_model_path
    missing_state = SimpleNamespace(
        board_type="hex8",
        num_players=2,
        evaluation_winrate=0.70,
        candidate_model_path=str(tmp_path / "does_not_exist.pt"),
        best_model_path="/old/best.pt",
        best_winrate=0.55,
    )
    h_missing = _Harness(tmp_path, missing_state)
    await h_missing._promote_model_if_better("job-1")
    assert missing_state.best_model_path == "/old/best.pt"
    assert missing_state.best_winrate == 0.55

    # Case 2: Atomic replacement preserves live best_path on copy error & preserves mode on success
    best_dir = tmp_path / "models" / "best"
    best_dir.mkdir(parents=True)
    best_path = best_dir / "hex8_2p.pt"
    best_path.write_bytes(b"OLD_BEST_WEIGHTS")
    os.chmod(best_path, 0o644)

    candidate = tmp_path / "candidate.pt"
    candidate.write_bytes(b"NEW_BETTER_WEIGHTS")
    os.chmod(candidate, 0o600)

    state = SimpleNamespace(
        board_type="hex8",
        num_players=2,
        evaluation_winrate=0.65,
        candidate_model_path=str(candidate),
        best_model_path=str(best_path),
        best_winrate=0.55,
    )
    h = _Harness(tmp_path, state)

    def fail_copy(_src, dst):
        Path(dst).write_bytes(b"PARTIAL_CORRUPT")
        raise OSError("disk full")

    with patch("shutil.copy2", side_effect=fail_copy):
        await h._promote_model_if_better("job-1")

    assert best_path.read_bytes() == b"OLD_BEST_WEIGHTS"
    assert state.best_winrate == 0.55
    assert list(best_dir.iterdir()) == [best_path]

    # Now succeed atomically and preserve mode 0644
    await h._promote_model_if_better("job-1")
    assert best_path.read_bytes() == b"NEW_BETTER_WEIGHTS"
    assert (best_path.stat().st_mode & 0o777) == 0o644
    assert state.best_model_path == str(candidate)
    assert state.best_winrate == 0.65

    # Case 3: candidate_path == best_path (samefile) must not raise SameFileError
    state.candidate_model_path = str(best_path)
    state.evaluation_winrate = 0.72
    await h._promote_model_if_better("job-1")
    assert best_path.read_bytes() == b"NEW_BETTER_WEIGHTS"
    assert state.best_winrate == 0.72
