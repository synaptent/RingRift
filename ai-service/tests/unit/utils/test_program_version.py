"""The version of the program and of the rules that is stored with new games."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from app.utils import program_version as module


@pytest.fixture(autouse=True)
def read_afresh():
    module._versions.cache_clear()
    yield
    module._versions.cache_clear()


@pytest.fixture
def copy(tmp_path, monkeypatch):
    """A copy of the file in a repository of its own, not yet added to it."""
    file = tmp_path / "program_version.py"
    shutil.copy(module.__file__, file)
    monkeypatch.setattr(module, "__file__", str(file))
    _git(tmp_path, "init", "-q")
    return file


def _git(folder: Path, *args: str) -> str:
    who = ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
    return subprocess.run(
        ["git", *who, *args], cwd=folder, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_the_commit_is_full_and_says_if_files_were_changed(copy):
    _git(copy.parent, "add", ".")
    _git(copy.parent, "commit", "-q", "-m", "one")
    _git(copy.parent, "tag", "-a", "v1", "-m", "v1")  # Git would name the tag instead
    commit = _git(copy.parent, "rev-parse", "HEAD")
    assert module.program_version()["git_commit"] == commit

    copy.write_text("changed")
    assert module.program_version()["git_commit"] == commit  # Read once, as the program started
    module._versions.cache_clear()
    assert module.program_version()["git_commit"] == f"{commit}-dirty"


def test_a_copy_inside_another_repository_does_not_take_its_commit(copy):
    (copy.parent / "other").write_text("")
    _git(copy.parent, "add", "other")
    _git(copy.parent, "commit", "-q", "-m", "one")
    assert module.program_version()["git_commit"] == "unknown"


def test_without_git_or_rules_file_both_are_unknown(tmp_path, monkeypatch):
    def no_git(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(module.subprocess, "run", no_git)
    monkeypatch.setattr(module, "RULES_FILE", tmp_path / "missing.md")
    assert module.program_version() == {"git_commit": "unknown", "rules_version": "unknown"}


def test_the_rules_version_is_read_from_the_rules_file():
    """Fails if the line at the top of RULES_CANONICAL_SPEC.md changes its form."""
    assert re.fullmatch(r"\S+ \(\d{4}-\d\d-\d\d\)", module.program_version()["rules_version"])
