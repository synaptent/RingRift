"""Focused tests for training executor fetch/export integrity."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest


class _FakeProc:
    def __init__(self, returncode: int, stdout: bytes = b"", stderr: bytes = b""):
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr

    async def communicate(self):
        return self._stdout, self._stderr


def _write_valid_npz(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    features = np.ones((64, 8), dtype=np.float32)
    np.savez(path, features=features)


def _set_switch(monkeypatch, value: str | None) -> None:
    monkeypatch.delenv("RINGRIFT_S3_ENABLED", raising=False)
    if value is not None:
        monkeypatch.setenv("RINGRIFT_S3_ENABLED", value)


class _TimeoutProc:
    def __init__(self):
        self.returncode = -9
        self.kill_called = False

    async def communicate(self):
        return b"CUDA stacktrace line 1\nline 2\n", b""

    def kill(self):
        self.kill_called = True

    async def wait(self):
        return self.returncode


class _SuccessProc:
    def __init__(self, candidate_path: Path, stdout: bytes):
        self.returncode = 0
        self._candidate_path = candidate_path
        self._stdout = stdout

    @staticmethod
    def save(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"candidate-model" * 256)

    async def communicate(self):
        self.save(self._candidate_path)
        return self._stdout, b""

    async def wait(self):
        return self.returncode


@pytest.mark.asyncio
async def test_try_fetch_model_from_s3_preserves_existing_file_on_failure(monkeypatch, tmp_path):
    """Failed model fetches should not clobber an existing checkpoint."""
    from scripts.p2p.work_executors import training_executor

    final_path = tmp_path / "models" / "candidate_hex8_2p.pth"
    final_path.parent.mkdir(parents=True)
    original_bytes = b"good-model" * 200
    final_path.write_bytes(original_bytes)
    seen: dict[str, Path] = {}

    async def fake_exec(*cmd, **kwargs):
        temp_path = Path(cmd[4])
        seen["temp"] = temp_path
        temp_path.write_bytes(b"partial")
        return _FakeProc(returncode=1, stderr=b"download failed")

    monkeypatch.setattr(training_executor.asyncio, "create_subprocess_exec", fake_exec)

    result = await training_executor._try_fetch_model_from_s3(
        "candidate_hex8_2p.pth",
        str(final_path),
    )

    assert result is False
    assert final_path.read_bytes() == original_bytes
    assert not seen["temp"].exists()


@pytest.mark.asyncio
async def test_try_fetch_npz_from_cluster_cleans_partial_temp_file(monkeypatch, tmp_path):
    """Failed coordinator rsync should remove its temp artifact."""
    from app.config import cluster_config
    from scripts.p2p.work_executors import training_executor

    npz_path = tmp_path / "data" / "training" / "hex8_2p.npz"
    seen: dict[str, Path] = {}

    fake_cfg = SimpleNamespace(
        _raw_config={"preferred_leader": "leader-a"},
        hosts_raw={
            "leader-a": {
                "tailscale_ip": "100.64.0.10",
                "ssh_user": "ubuntu",
                "ringrift_path": "~/ringrift/ai-service",
            }
        },
    )

    async def fake_exec(*cmd, **kwargs):
        temp_path = Path(cmd[4])
        seen["temp"] = temp_path
        temp_path.write_bytes(b"partial")
        return _FakeProc(returncode=1, stderr=b"rsync failed")

    monkeypatch.setattr(cluster_config, "load_cluster_config", lambda: fake_cfg)
    monkeypatch.setattr(training_executor.asyncio, "create_subprocess_exec", fake_exec)

    result = await training_executor._try_fetch_npz_from_cluster(
        tmp_path,
        "hex8_2p",
        npz_path,
    )

    assert result is None
    assert not npz_path.exists()
    assert not seen["temp"].exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("board", ["hex8", "hexagonal"])
async def test_try_local_jsonl_export_promotes_temp_output_on_success(monkeypatch, tmp_path, board):
    """Successful local export should write via temp path then rename into place."""
    from scripts.p2p.work_executors import training_executor

    ai_service_root = tmp_path
    jsonl_dir = ai_service_root / "data" / "selfplay" / "p2p_gpu" / f"{board}_2p"
    jsonl_dir.mkdir(parents=True)
    for idx in range(5):
        (jsonl_dir / f"game_{idx}.jsonl").write_text("{}\n")

    script_path = ai_service_root / "scripts" / "jsonl_to_npz.py"
    script_path.parent.mkdir(parents=True)
    script_path.write_text("# placeholder\n")

    final_path = ai_service_root / "data" / "training" / f"{board}_2p.npz"
    seen: dict[str, Path] = {}

    async def fake_exec(*cmd, **kwargs):
        output_idx = cmd.index("--output") + 1
        temp_path = Path(cmd[output_idx])
        seen["temp"] = temp_path
        temp_path.write_bytes(b"x" * 2048)
        return _FakeProc(returncode=0, stdout=b"ok", stderr=b"")

    monkeypatch.setattr(training_executor.asyncio, "create_subprocess_exec", fake_exec)

    result = await training_executor._try_local_jsonl_export(
        ai_service_root,
        f"{board}_2p",
        board,
        2,
    )

    assert result == final_path
    assert final_path.exists()
    assert final_path.stat().st_size == 2048
    assert not seen["temp"].exists()


@pytest.mark.asyncio
async def test_execute_training_work_records_structured_failure_when_training_disabled(
    monkeypatch,
    tmp_path,
):
    """Rejected non-training nodes should still return structured context."""
    from scripts.p2p.managers import work_discovery_manager
    from scripts.p2p.work_executors import training_executor

    monkeypatch.setattr(
        work_discovery_manager,
        "_is_training_enabled_for_node",
        lambda: False,
    )

    work_item = {"work_id": "work-1"}
    result = await training_executor.execute_training_work(
        work_item=work_item,
        config={"board_type": "hex8", "num_players": 2, "model_version": "v5-heavy"},
        node_id="lambda-gh200-10",
        ringrift_path=tmp_path,
    )

    assert result is False
    assert work_item["error"] == "training_disabled:lambda-gh200-10"
    assert work_item["result"]["failure_stage"] == "dispatch_guard"
    assert work_item["result"]["config_key"] == "hex8_2p"
    assert work_item["result"]["model_version"] == "v5-heavy"
    assert work_item["result"]["node_id"] == "lambda-gh200-10"


@pytest.mark.asyncio
async def test_execute_training_work_records_timeout_output(monkeypatch, tmp_path):
    """Timeout failures should retain the partial subprocess output.

    The model of an earlier attempt must not count as the result of this one.
    """
    import app.coordination.npz_validation as npz_validation
    from scripts.p2p.managers import work_discovery_manager
    from scripts.p2p.work_executors import training_executor

    monkeypatch.setattr(
        work_discovery_manager,
        "_is_training_enabled_for_node",
        lambda: True,
    )
    monkeypatch.setattr(npz_validation, "quick_npz_check", lambda path: (True, ""))

    npz_path = tmp_path / "data" / "training" / "hex8_2p.npz"
    _write_valid_npz(npz_path)

    async def fake_s3_fetch(*args, **kwargs):
        return False

    async def fake_exec(*args, **kwargs):
        return _TimeoutProc()

    async def fake_wait_for(awaitable, timeout):
        if timeout == 7200:
            awaitable.close()
            raise asyncio.TimeoutError
        return await awaitable

    monkeypatch.setattr(training_executor, "_try_fetch_npz_from_s3", fake_s3_fetch)
    monkeypatch.setattr(training_executor.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(training_executor.asyncio, "wait_for", fake_wait_for)

    for earlier in ("candidate_hex8_2p.pth", "candidate_hex8_2p_job-work-timeout-1a2b3c4d.pth"):
        (tmp_path / "models").mkdir(exist_ok=True)
        (tmp_path / "models" / earlier).write_bytes(b"model" * 1000)

    work_item = {"work_id": "work-timeout"}
    result = await training_executor.execute_training_work(
        work_item=work_item,
        config={"board_type": "hex8", "num_players": 2},
        node_id="lambda-gh200-10",
        ringrift_path=tmp_path,
    )

    assert result is False
    assert work_item["error"].startswith("training_timeout:7200s:hex8_2p")
    assert work_item["result"]["failure_stage"] == "training_timeout"
    assert work_item["result"]["timed_out"] is True
    assert work_item["result"]["timeout_seconds"] == 7200
    assert "CUDA stacktrace line 1" in work_item["result"]["subprocess_output_tail"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case, games",
    [("named", 3), ("unnamed", None), ("pickled", None), ("replaced", None), ("damaged", None), ("broken", None)],
)
async def test_a_training_that_runs_out_of_time_counts_its_games_or_says_unknown(monkeypatch, tmp_path, case, games):
    """640 samples would be estimated as 16 games."""
    import app.coordination.npz_validation as npz_validation
    from scripts.p2p.managers import work_discovery_manager
    from scripts.p2p.work_executors import training_executor

    monkeypatch.setattr(work_discovery_manager, "_is_training_enabled_for_node", lambda: True)
    monkeypatch.setattr(npz_validation, "quick_npz_check", lambda path: (True, ""))
    monkeypatch.setattr(training_executor, "_try_fetch_npz_from_s3", AsyncMock(return_value=False))

    npz_path = tmp_path / "data" / "training" / "hex8_2p.npz"
    npz_path.parent.mkdir(parents=True)
    columns = {name: np.zeros(640, dtype=np.float32) for name in ("features", "values")}
    named = columns | {"game_ids": np.array(["a", "b", "c", "a"] * 160)}
    if case == "pickled":  # Not unpickled here: that can run code
        named["game_ids"] = named["game_ids"].astype(object)
    np.savez(npz_path, **(columns if case == "unnamed" else named))

    async def fake_exec(*args, **kwargs):
        _SuccessProc.save(tmp_path / args[args.index("--save-path") + 1])
        return _TimeoutProc()

    async def fake_wait_for(awaitable, timeout):
        if timeout != 7200:
            return await awaitable
        awaitable.close()
        if case == "replaced":  # By the next export, while the training runs
            np.savez(npz_path, **(columns | {"game_ids": np.array(["d"] * 640)}))
        if case == "damaged":
            npz_path.write_bytes(b"PK\x03\x04 cut off")
        raise asyncio.TimeoutError

    monkeypatch.setattr(training_executor.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(training_executor.asyncio, "wait_for", fake_wait_for)
    if case == "broken":
        def broken(ids, samples):
            raise RuntimeError("made-up")

        monkeypatch.setattr("app.training.data_loader.different_games", broken)

    work_item = {"work_id": "work-timeout"}
    assert await training_executor.execute_training_work(
        work_item=work_item,
        config={"board_type": "hex8", "num_players": 2},
        node_id="lambda-gh200-10",
        ringrift_path=tmp_path,
    )

    result = work_item["result"]
    assert (result["timed_out"], result["training_samples"]) == (True, 0 if case == "damaged" else 640)
    assert result["training_games"] == games


async def _train_a_candidate(monkeypatch, tmp_path, push, games="16"):
    """The result of a made-up training that saves a candidate. push stands for the upload."""
    import app.coordination.npz_validation as npz_validation
    import app.coordination.event_emission_helpers as event_emission_helpers
    import app.training.game_gauntlet as game_gauntlet
    from scripts.p2p.managers import work_discovery_manager
    from scripts.p2p.work_executors import training_executor

    monkeypatch.setattr(
        work_discovery_manager,
        "_is_training_enabled_for_node",
        lambda: True,
    )
    monkeypatch.setattr(npz_validation, "quick_npz_check", lambda path: (True, ""))

    npz_path = tmp_path / "data" / "training" / "hex8_2p.npz"
    _write_valid_npz(npz_path)

    stdout = f"epoch 1\nTRAINING_SUMMARY: loss=0.1234 samples=640 games={games} epochs=1\n".encode()

    async def fake_s3_fetch(*args, **kwargs):
        return False

    async def fake_exec(*args, **kwargs):
        return _SuccessProc(tmp_path / args[args.index("--save-path") + 1], stdout)

    monkeypatch.setattr(training_executor, "_try_fetch_npz_from_s3", fake_s3_fetch)
    monkeypatch.setattr(training_executor, "_try_push_candidate_to_s3", push)
    monkeypatch.setattr(training_executor.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(game_gauntlet, "create_neural_ai", lambda *args, **kwargs: object())
    monkeypatch.setattr(game_gauntlet, "create_baseline_ai", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        game_gauntlet,
        "play_single_game",
        lambda *args, **kwargs: SimpleNamespace(candidate_won=True),
    )
    monkeypatch.setattr(event_emission_helpers, "safe_emit_event", lambda *args, **kwargs: False)

    work_item = {"work_id": "work-success"}
    assert await training_executor.execute_training_work(
        work_item=work_item,
        config={"board_type": "hex8", "num_players": 2},
        node_id="lambda-gh200-10",
        ringrift_path=tmp_path,
    )

    return work_item["result"]


@pytest.mark.asyncio
@pytest.mark.parametrize("games, reported", [("16", 16), ("unknown", None)])
async def test_the_number_of_games_is_passed_on_as_the_training_reports_it(monkeypatch, tmp_path, games, reported):
    """If the training doesn't know it, nothing is estimated, and loss and samples are still read."""
    result = await _train_a_candidate(monkeypatch, tmp_path, AsyncMock(return_value=True), games)

    assert (result["final_loss"], result["training_samples"]) == (0.1234, 640)
    assert result["training_games"] == reported


@pytest.mark.asyncio
async def test_execute_training_work_surfaces_event_and_s3_followup_failures(
    monkeypatch,
    tmp_path,
):
    """Post-training signaling/upload failures should not be silent."""
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")

    result = await _train_a_candidate(monkeypatch, tmp_path, push=AsyncMock(return_value=False))

    assert result["training_event_emitted"] is False
    assert result["candidate_s3_pushed"] is False
    warning_stages = {warning["stage"] for warning in result["warnings"]}
    assert "training_event_emit" in warning_stages
    assert "candidate_s3_push" in warning_stages


@pytest.mark.asyncio
@pytest.mark.parametrize("switch, uploads", [(None, 0), ("", 0), ("0", 0), ("false", 0), ("1", 1), ("True", 1)])
async def test_a_candidate_is_uploaded_after_its_training_only_if_s3_is_on(
    monkeypatch, tmp_path, caplog, switch, uploads
):
    _set_switch(monkeypatch, switch)
    push = AsyncMock(return_value=True)

    with caplog.at_level(logging.INFO, logger="p2p_orchestrator"):
        result = await _train_a_candidate(monkeypatch, tmp_path, push)

    assert push.await_count == uploads
    assert result["candidate_s3_pushed"] is bool(uploads)
    assert result["success"] and Path(result["candidate_model_path"]).exists()
    assert "candidate_s3_push" not in {warning["stage"] for warning in result.get("warnings", [])}
    assert ("RINGRIFT_S3_ENABLED is off" in caplog.text) is not bool(uploads)


@pytest.mark.asyncio
@pytest.mark.parametrize("switch, uploads", [(None, 0), ("0", 0), ("1", 2)])
async def test_the_start_uploads_waiting_candidates_only_if_s3_is_on(monkeypatch, tmp_path, caplog, switch, uploads):
    """It asked S3 and uploaded with every start, also without any training."""
    from scripts.p2p.work_executors import training_executor

    _set_switch(monkeypatch, switch)
    for name in ("candidate_hex8_2p.pth", "candidate_hex8_3p.pth"):
        (tmp_path / name).write_bytes(b"x" * 20_000)
    calls = []

    async def aws(*command, **_kwargs):
        calls.append(command[:3])
        return _FakeProc(returncode=0)

    monkeypatch.setattr(training_executor.asyncio, "create_subprocess_exec", aws)
    with caplog.at_level(logging.INFO, logger="p2p_orchestrator"):
        results = await training_executor.push_stranded_candidates_to_s3(tmp_path)

    assert len(results) == uploads
    assert calls == ([("aws", "s3", "ls")] + [("aws", "s3", "cp")] * uploads if uploads else [])
    assert caplog.text.count("RINGRIFT_S3_ENABLED is off") == (0 if uploads else 1)


@pytest.mark.asyncio
async def test_a_second_training_leaves_the_model_of_the_first_alone(monkeypatch, tmp_path):
    """The leader may still fetch the first model, whose result counts, from this computer."""
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    push = AsyncMock(return_value=True)

    results = [await _train_a_candidate(monkeypatch, tmp_path, push) for _ in range(2)]

    names = [Path(result["model_path"]).name for result in results]
    assert len(set(names)) == 2
    assert [call.args[1] for call in push.await_args_list] == names
    for result, name in zip(results, names):
        assert Path(result["candidate_model_path"]) == tmp_path / "models" / name
        assert (tmp_path / "models" / name).exists()
        assert name.startswith("candidate_hex8_2p_job-work-success-")
