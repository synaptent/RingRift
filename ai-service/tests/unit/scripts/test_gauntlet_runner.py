"""Focused tests for gauntlet runner download integrity."""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _load_module():
    return importlib.import_module("scripts.gauntlet_runner")


@pytest.fixture(autouse=True)
def s3_switched_on(monkeypatch):
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")


@pytest.mark.parametrize("value", [None, "", "0", "off"])
def test_without_the_switch_it_uses_no_s3_and_plays_nothing(monkeypatch, caplog, value):
    gauntlet_runner = _load_module()
    if value is None:
        monkeypatch.delenv("RINGRIFT_S3_ENABLED")
    else:
        monkeypatch.setenv("RINGRIFT_S3_ENABLED", value)
    aws, play = MagicMock(), MagicMock()
    monkeypatch.setattr(gauntlet_runner.subprocess, "run", aws)
    monkeypatch.setattr(gauntlet_runner, "run_gauntlet", play)
    monkeypatch.setattr(gauntlet_runner, "_write_status", MagicMock())
    # The first pause after a round ends the program
    monkeypatch.setattr(gauntlet_runner, "running", True)
    monkeypatch.setattr(gauntlet_runner.time, "sleep", lambda _: setattr(gauntlet_runner, "running", False))

    with caplog.at_level("INFO"):
        gauntlet_runner.main()

    aws.assert_not_called()
    play.assert_not_called()
    assert caplog.text.count("RINGRIFT_S3_ENABLED is off") == 1


def test_pull_candidate_cleans_partial_download_on_copy_failure(monkeypatch, tmp_path):
    """Failed S3 copies should not leave partial candidate artifacts behind."""
    gauntlet_runner = _load_module()
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    monkeypatch.setattr(gauntlet_runner, "MODELS_DIR", models_dir)
    monkeypatch.setattr(gauntlet_runner, "evaluated", {})

    local_path = models_dir / "candidate_hex8_2p.pth"
    sidecar_path = local_path.with_suffix(local_path.suffix + ".sha256")
    sidecar_path.write_text("stale-sidecar")

    def fake_run(cmd, capture_output, text, timeout):
        if cmd[:3] == ["aws", "s3", "ls"]:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="2026-03-31 00:00:00        123 candidate_hex8_2p.pth\n",
                stderr="",
            )
        if cmd[:3] == ["aws", "s3", "cp"] and str(cmd[2]).endswith(".sha256"):
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=1,
                stdout="",
                stderr="NoSuchKey",
            )
        if cmd[:3] == ["aws", "s3", "cp"]:
            local_path.write_text("partial-download")
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=1,
                stdout="",
                stderr="network timeout",
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(gauntlet_runner.subprocess, "run", fake_run)

    assert gauntlet_runner.pull_candidate("hex8_2p") is None
    assert not local_path.exists()
    assert not sidecar_path.exists()


def test_pull_candidate_cleans_empty_download(monkeypatch, tmp_path):
    """A zero-byte candidate should be rejected and removed immediately."""
    gauntlet_runner = _load_module()
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    monkeypatch.setattr(gauntlet_runner, "MODELS_DIR", models_dir)
    monkeypatch.setattr(gauntlet_runner, "evaluated", {})

    local_path = models_dir / "candidate_square8_2p.pth"

    def fake_run(cmd, capture_output, text, timeout):
        if cmd[:3] == ["aws", "s3", "ls"]:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="2026-03-31 00:00:00         42 candidate_square8_2p.pth\n",
                stderr="",
            )
        if cmd[:3] == ["aws", "s3", "cp"] and str(cmd[2]).endswith(".sha256"):
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=1,
                stdout="",
                stderr="NoSuchKey",
            )
        if cmd[:3] == ["aws", "s3", "cp"]:
            local_path.write_bytes(b"")
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr="",
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(gauntlet_runner.subprocess, "run", fake_run)

    assert gauntlet_runner.pull_candidate("square8_2p") is None
    assert not local_path.exists()


def test_the_newest_candidate_is_evaluated_once(monkeypatch, tmp_path):
    """Every training has a file of its own. Versions other than the default one are left out, as before."""
    gauntlet_runner = _load_module()
    monkeypatch.setattr(gauntlet_runner, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(gauntlet_runner, "evaluated", {})
    monkeypatch.setattr(gauntlet_runner, "pulled", {})
    listing = [
        "2026-12-25 10:00:00          5 candidate_hex8_2p.pth",
        "2026-12-25 11:00:00          5 candidate_hex8_2p_job-a.pth",
        "2026-12-25 12:00:00          5 candidate_hex8_2p_v5-heavy_job-x.pth",
    ]
    fetched = []

    def aws(command, **_kwargs):
        if command[2] == "ls":
            return subprocess.CompletedProcess(command, 0, stdout="\n".join(listing), stderr="")
        if command[3].endswith(".sha256") or command[4] == "/dev/stdout":
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="NoSuchKey")
        fetched.append(Path(command[4]).name)
        Path(command[4]).write_bytes(b"model")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(gauntlet_runner.subprocess, "run", aws)
    monkeypatch.setattr("app.utils.torch_utils.validate_checkpoint_magic_bytes", lambda path: (True, "zip"))

    def evaluate():
        path = gauntlet_runner.pull_candidate("hex8_2p")
        if path:
            gauntlet_runner.evaluated["hex8_2p"] = gauntlet_runner.pulled["hex8_2p"]
        return path

    assert evaluate() == tmp_path / "candidate_hex8_2p_job-a.pth"
    assert evaluate() is None

    # The next training has the same size. It ran on this computer, so its file isn't fetched
    listing.append("2026-12-25 13:00:00          5 candidate_hex8_2p_job-b.pth")
    (tmp_path / "candidate_hex8_2p_job-b.pth").write_bytes(b"other")
    assert evaluate() == tmp_path / "candidate_hex8_2p_job-b.pth"
    assert evaluate() is None
    assert fetched == ["candidate_hex8_2p_job-a.pth"]
