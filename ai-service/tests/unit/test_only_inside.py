"""The barrier for clean-up tests, proven without deleting anything.

Every function that searches or deletes is a recorder here, so no real file is at
risk if the barrier itself has a fault.
"""

from __future__ import annotations

import contextlib
import glob
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.fixtures.only_inside import OutsideTestFolderError, only_inside

SEARCHES = {
    "glob.glob": lambda path: glob.glob(f"{path}/*.log"),
    "glob.glob recursive": lambda path: glob.glob(f"{path}/**/__pycache__", recursive=True),
    "Path.glob": lambda path: list(Path(path).glob("*")),
    "Path.rglob": lambda path: list(Path(path).rglob("*")),
}
DELETIONS = {
    "Path.unlink": lambda path: Path(path).unlink(),
    "Path.rmdir": lambda path: Path(path).rmdir(),
    "Path.rename": lambda path: Path(path).rename(f"{path}-2"),
    "Path.replace": lambda path: Path(path).replace(f"{path}-2"),
    "os.unlink": lambda path: os.unlink(path),
    "os.remove": lambda path: os.remove(path),
    "os.rmdir": lambda path: os.rmdir(path),
    "os.rename": lambda path: os.rename(path, f"{path}-2"),
    "os.replace": lambda path: os.replace(path, f"{path}-2"),
    "shutil.rmtree": lambda path: shutil.rmtree(path),
}
ALL = {**SEARCHES, **DELETIONS}


@pytest.fixture
def calls(tmp_path: Path):
    """Calls that got past the barrier. Uses its own MonkeyPatch, undone before pytest cleans up."""
    calls: list[str] = []
    (tmp_path / "test").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "test" / "link").symlink_to(tmp_path / "elsewhere")

    with pytest.MonkeyPatch.context() as monkeypatch:

        def record(owner, name: str) -> None:
            monkeypatch.setattr(owner, name, lambda path, *args, **kwargs: calls.append(str(path)) or [])

        for name in ("glob", "rglob", "unlink", "rmdir", "rename", "replace"):
            record(Path, name)
        for name in ("unlink", "remove", "rmdir", "rename", "replace", "system"):
            record(os, name)
        record(glob, "glob")
        record(shutil, "rmtree")
        record(subprocess, "Popen")
        only_inside(tmp_path / "test", monkeypatch)
        yield calls


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("place", ["/tmp", "/tmp/worker.log", "{base}/elsewhere", "{base}/test/link/inner", "{base}/test/../elsewhere/x", "{base}/test-2"])
def test_outside_is_refused_before_anything_happens(calls: list[str], tmp_path: Path, name: str, place: str) -> None:
    with pytest.raises(OutsideTestFolderError):
        ALL[name](place.format(base=tmp_path))
    assert calls == []


@pytest.mark.parametrize("name", SEARCHES)
def test_searching_through_a_link_to_the_outside_is_refused(calls: list[str], tmp_path: Path, name: str) -> None:
    with pytest.raises(OutsideTestFolderError):
        ALL[name](tmp_path / "test" / "link")
    assert calls == []


@pytest.mark.parametrize("name", ALL)
def test_inside_is_allowed(calls: list[str], tmp_path: Path, name: str) -> None:
    ALL[name](tmp_path / "test" / "inner")
    assert len(calls) == 1


@pytest.mark.parametrize("owner", [os, Path])
@pytest.mark.parametrize("name", ["rename", "replace"])
def test_moving_a_file_to_the_outside_is_refused(calls: list[str], tmp_path: Path, owner, name: str) -> None:
    with pytest.raises(OutsideTestFolderError):
        getattr(owner, name)(tmp_path / "test" / "inner", tmp_path / "elsewhere" / "inner")
    assert calls == []


def test_a_search_result_outside_is_refused(tmp_path: Path) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(glob, "glob", lambda pattern, **kwargs: ["/tmp/worker.log"])
        only_inside(tmp_path, monkeypatch)
        with pytest.raises(OutsideTestFolderError):
            glob.glob(f"{tmp_path}/*")


def test_other_programs_are_refused(calls: list[str]) -> None:
    for run in (lambda: os.system("true"), lambda: subprocess.run(["true"]), lambda: subprocess.Popen(["true"])):
        with pytest.raises(OutsideTestFolderError):
            run()
    assert calls == []


def test_clean_up_code_cannot_swallow_the_refusal(calls: list[str]) -> None:
    with pytest.raises(OutsideTestFolderError), contextlib.suppress(Exception):
        Path("/tmp/worker.log").unlink()
    assert calls == []
