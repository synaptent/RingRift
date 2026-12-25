"""Recorder-only tests verifying run_distributed_selfplay_soak.py keeps remote game files."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts import run_distributed_selfplay_soak as soak
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def test_cleanup_remote_job_artifacts_is_removed() -> None:
    """The remote deletion helper must be removed."""
    assert not hasattr(soak, "cleanup_remote_job_artifacts")


def test_fetch_single_job_keeps_remote_game_files_when_cleanup_remote_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """_fetch_single_job must never send remote SSH rm commands even with cleanup_remote=True."""
    recorded_cmds: list[list[str]] = []

    def fake_subprocess_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(soak.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(soak, "acquire_sync_lock", lambda host, timeout=60.0: True)
    monkeypatch.setattr(soak, "release_sync_lock", lambda host: None)
    monkeypatch.setitem(
        soak.REMOTE_HOSTS,
        "remote-1",
        {
            "ssh_host": "192.0.2.20",
            "ssh_user": "ubuntu",
            "ringrift_path": "~/ringrift",
        },
    )

    job = soak.JobConfig(
        job_id="square8_2p_remote-1",
        board_type="square8",
        num_players=2,
        num_games=10,
        host="remote-1",
        output_db="data/games/soak/selfplay_square8_2p_remote-1.db",
        log_jsonl="data/games/soak/selfplay_square8_2p_remote-1.jsonl",
        seed=42,
        difficulty_band="light",
        engine_mode="mixed",
        max_moves=200,
    )

    local_db = soak._fetch_single_job(
        job,
        str(tmp_path),
        fetch_jsonl=True,
        fetch_timeout_seconds=60,
        cleanup_remote=True,
    )

    assert local_db == str(tmp_path / "selfplay_square8_2p_remote-1.db")
    assert len(recorded_cmds) == 2
    assert all(cmd[0] == "scp" for cmd in recorded_cmds)
    for cmd in recorded_cmds:
        joined = " ".join(cmd)
        assert cmd[0] != "ssh"
        assert "rm " not in joined
        assert "rmdir" not in joined

    captured = capsys.readouterr()
    assert "Keeping remote game files" in captured.out
    assert "--cleanup-remote no longer deletes remote files" in captured.out
