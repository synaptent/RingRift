"""The script fetches the newest candidate of each config. A stand-in answers for the aws command."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[3] / "scripts" / "pull_candidates_from_s3.sh"
LISTING = """\
2026-12-25 10:00:00 5 candidate_square8_2p.pth
2026-12-25 12:00:00 5 candidate_square8_2p_job-7-1a2b3c4d.pth
2026-12-25 11:00:00 5 candidate_square8_2p_job-6-5e6f7a8b.pth
2026-12-25 13:00:00 5 candidate_square8_2p_v5-heavy_job-8-1a2b3c4d.pth
2026-12-25 13:00:00 5 candidate_square8_2p_job-7-1a2b3c4d.pth.sha256
2026-12-25 10:00:00 5 candidate_square8_4p.pth
"""
AWS = """#!/bin/bash
if [ "$2" = ls ]; then
    grep " ${3##*/}" "$LISTING"
else
    echo "${3##*/}" >> "$FETCHED"
    printf model > "$4"
    # The real command does this too
    read -r day time _ < <(grep " ${3##*/}$" "$LISTING")
    touch -d "${day}T$time" "$4"
fi
"""


@pytest.fixture
def pull(tmp_path):
    """Runs a copy of the script with this value of the switch and returns its output."""
    (tmp_path / "models").mkdir()
    (tmp_path / "listing").write_text(LISTING)
    (tmp_path / "bin").mkdir()
    # The script puts Homebrew first in the path, so the stand-in takes that place
    aws = tmp_path / "bin" / "aws"
    aws.write_text(AWS)
    aws.chmod(0o755)
    script = tmp_path / "pull.sh"
    script.write_text(
        SCRIPT.read_text()
        .replace("/opt/homebrew/bin", str(tmp_path / "bin"))
        .replace("/tmp/ringrift-s3-pull.lock", str(tmp_path / "lock"))
    )
    shutil.copytree(SCRIPT.parent / "lib", tmp_path / "lib", ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    environment = {
        **os.environ,
        "RINGRIFT_AI_PATH": str(tmp_path),
        "LISTING": str(tmp_path / "listing"),
        "FETCHED": str(tmp_path / "fetched"),
    }

    def run(switch):
        return subprocess.run(
            ["bash", str(script)], env={**environment, "RINGRIFT_S3_ENABLED": switch},
            check=True, timeout=60, capture_output=True, text=True,
        ).stdout

    return run


def test_the_newest_candidate_of_each_config_is_fetched_once(pull, tmp_path):
    # A run that broke off long ago left its lock
    (tmp_path / "lock").touch()
    os.utime(tmp_path / "lock", (1, 1))

    for _ in range(2):
        pull("1")

    names = ["candidate_square8_2p_job-7-1a2b3c4d.pth", "candidate_square8_4p.pth"]
    assert (tmp_path / "fetched").read_text().split() == names
    assert sorted(path.name for path in (tmp_path / "models").iterdir()) == names


def test_a_newer_model_of_the_same_size_is_fetched_again_under_an_old_name(pull, tmp_path):
    pull("1")
    (tmp_path / "fetched").unlink()
    (tmp_path / "listing").write_text(LISTING.replace("2026-12-25 1", "2026-12-26 1"))

    for _ in range(2):
        pull("1")

    # A name with a job is never used again
    assert (tmp_path / "fetched").read_text().split() == ["candidate_square8_4p.pth"]


@pytest.mark.parametrize("switch", ["", "0", "off"])
def test_without_the_switch_nothing_is_fetched(pull, tmp_path, switch):
    assert "RINGRIFT_S3_ENABLED is off" in pull(switch)
    assert not (tmp_path / "fetched").exists()
    assert list((tmp_path / "models").iterdir()) == []
