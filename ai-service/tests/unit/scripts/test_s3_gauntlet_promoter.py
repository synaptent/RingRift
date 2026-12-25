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


@pytest.mark.parametrize("result", [
    {"model_path": f"models/{NAME}", "model_sha256": SHA},
    {"model_path": f"models/{NAME}"},
])
def test_the_evaluated_model_is_fetched(fetched, tmp_path, result):
    assert promoter.pull_candidate_from_s3("hex8_2p", result) == tmp_path / NAME
    assert fetched == [NAME]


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


def test_a_model_that_was_replaced_since_its_evaluation_is_refused(fetched):
    result = {"model_path": "models/candidate_hex8_2p.pth", "model_sha256": "0" * 64}
    assert promoter.pull_candidate_from_s3("hex8_2p", result) is None
    assert not promoter.execute_promotion("hex8_2p", result)
