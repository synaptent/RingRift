"""The promoter takes the model that the gauntlet evaluated, and no other one. Nothing is downloaded."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

from scripts import s3_gauntlet_promoter as promoter

NAME = "candidate_hex8_2p_job-7-1a2b3c4d.pth"
SHA = hashlib.sha256(b"model").hexdigest()


@pytest.fixture
def fetched(monkeypatch, tmp_path):
    """The names asked for. S3 has a file under every name."""
    names = []

    def aws(command, **_kwargs):
        names.append(command[3].rsplit("/", 1)[1])
        Path(command[4]).write_bytes(b"model")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(promoter.subprocess, "run", aws)
    monkeypatch.setattr(promoter, "MODELS_DIR", tmp_path)
    return names


def test_the_evaluated_model_is_fetched(fetched, tmp_path):
    result = {"model_path": f"models/{NAME}", "model_sha256": SHA}
    assert promoter.pull_candidate_from_s3("hex8_2p", result) == tmp_path / NAME
    assert fetched == [NAME]
    assert [path.name for path in tmp_path.iterdir()] == [NAME]


@pytest.mark.parametrize("result", [
    {},
    {"model_path": None},
    {"model_path": "models/candidate_hex8_3p.pth"},
    {"model_path": "models/canonical_hex8_2p.pth"},
    {"model_path": "models/candidate_hex8_2p"},
])
def test_a_result_that_names_no_candidate_of_its_config_fetches_nothing(fetched, result):
    assert promoter.pull_candidate_from_s3("hex8_2p", result) is None
    assert fetched == []


@pytest.mark.parametrize("name", [NAME, "candidate_hex8_2p.pth"])
@pytest.mark.parametrize("before", [None, b"the evaluated model"])
def test_a_file_with_another_checksum_never_gets_the_name(fetched, tmp_path, name, before):
    """Other programs would evaluate and promote what lies there under the name of a candidate."""
    if before:
        (tmp_path / name).write_bytes(before)
    result = {"model_path": f"models/{name}", "model_sha256": "0" * 64}

    assert not promoter.execute_promotion("hex8_2p", result)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == ({name: before} if before else {})


@pytest.mark.parametrize("sha", [{}, {"model_sha256": ""}, {"model_sha256": None}])
def test_a_result_without_a_checksum_promotes_nothing(fetched, sha):
    assert not promoter.execute_promotion("hex8_2p", {"model_path": f"models/{NAME}", **sha})
    assert fetched == []


def test_a_failed_download_leaves_nothing_behind(monkeypatch, tmp_path):
    def aws(command, **_kwargs):
        Path(command[4]).write_bytes(b"mod")
        raise subprocess.TimeoutExpired(command, 300)

    monkeypatch.setattr(promoter.subprocess, "run", aws)
    monkeypatch.setattr(promoter, "MODELS_DIR", tmp_path)
    result = {"model_path": f"models/{NAME}", "model_sha256": SHA}
    assert promoter.pull_candidate_from_s3("hex8_2p", result) is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value, asks", [(None, False), ("0", False), ("1", True)])
@pytest.mark.parametrize("arguments", [[], ["--dry-run"], ["--daemon"]])
def test_only_the_switch_lets_it_use_s3(monkeypatch, tmp_path, caplog, value, asks, arguments):
    class Stop(Exception):
        pass

    commands = []

    def aws(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="")

    def stop(_seconds):
        raise Stop

    monkeypatch.delenv(promoter.S3_SWITCH, raising=False)
    if value is not None:
        monkeypatch.setenv(promoter.S3_SWITCH, value)
    monkeypatch.setattr(promoter.subprocess, "run", aws)
    monkeypatch.setattr(promoter, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(promoter.time, "sleep", stop)
    monkeypatch.setattr("sys.argv", ["promoter", *arguments])

    with caplog.at_level("INFO"):
        if asks and "--daemon" in arguments:
            with pytest.raises(Stop):
                promoter.main()
        else:
            promoter.main()

    assert len(commands) == asks
    assert ("RINGRIFT_S3_ENABLED is off" in caplog.text) is not asks
