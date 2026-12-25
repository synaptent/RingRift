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
    "Path.iterdir": lambda path: list(Path(path).iterdir()),
    "os.walk": lambda path: list(os.walk(path)),
    "os.scandir": lambda path: list(os.scandir(path)),
    "os.listdir": lambda path: os.listdir(path),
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
    empty = tmp_path / "empty"
    empty.mkdir()
    real_scandir = os.scandir

    with pytest.MonkeyPatch.context() as monkeypatch:

        def record(owner, name: str) -> None:
            monkeypatch.setattr(owner, name, lambda path, *args, **kwargs: calls.append(str(path)) or [])

        for name in ("glob", "rglob", "unlink", "rmdir", "rename", "replace"):
            record(Path, name)
        for name in ("unlink", "remove", "rmdir", "rename", "replace", "system"):
            record(os, name)
        record(os, "listdir")
        monkeypatch.setattr(os, "scandir", lambda path: calls.append(str(path)) or real_scandir(empty))
        record(glob, "glob")
        record(shutil, "rmtree")
        record(subprocess, "Popen")
        only_inside(tmp_path / "test", monkeypatch)
        yield calls


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("place", ["/tmp", "/tmp/worker.log", "{base}/elsewhere", "{base}/test/link/inner", "{base}/test/../elsewhere/x", "{base}/test-2", "{base}/test/link/../sentinel"])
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


@pytest.mark.parametrize("name", ALL)
def test_a_relative_path_through_a_link_and_back_is_refused(
    calls: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The system follows the link before the "..", so this is not test/sentinel."""
    monkeypatch.chdir(tmp_path / "test")
    with pytest.raises(OutsideTestFolderError):
        ALL[name]("link/../sentinel")
    assert calls == []


@pytest.fixture
def real_searches(tmp_path: Path):
    """Real searches in a small folder; every folder they read is noted, nothing can be deleted."""
    read: list[Path] = []
    for folder in ("test/logs/inner", "elsewhere/deeper"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "elsewhere" / "sentinel.txt").write_text("keep")
    (tmp_path / "test" / "logs" / "linked").symlink_to(tmp_path / "elsewhere")
    real_scandir = os.scandir

    def scandir(path):
        read.append(Path(path).resolve())
        return real_scandir(path)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(os, "scandir", scandir)
        only_inside(tmp_path / "test", monkeypatch)
        yield read


@pytest.mark.parametrize(
    "search",
    [
        lambda logs: glob.glob(f"{logs}/**/*.log", recursive=True),
        lambda logs: list(glob.iglob(f"{logs}/**/*.log", recursive=True)),
        lambda logs: list(Path(logs).glob("*/*.log")),
        lambda logs: list(os.walk(logs, followlinks=True)),
    ],
    ids=["glob.glob", "glob.iglob", "Path.glob", "os.walk"],
)
def test_a_nested_link_to_the_outside_is_not_read_even_without_matches(
    real_searches: list[Path], tmp_path: Path, search
) -> None:
    with pytest.raises(OutsideTestFolderError):
        search(tmp_path / "test" / "logs")
    assert (tmp_path / "test" / "logs").resolve() in real_searches
    assert all((tmp_path / "test").resolve() in (path, *path.parents) for path in real_searches)


def test_walking_past_a_link_is_allowed(real_searches: list[Path], tmp_path: Path) -> None:
    logs = tmp_path / "test" / "logs"
    assert {folder for folder, _, _ in os.walk(logs)} == {str(logs), str(logs / "inner")}


@pytest.mark.parametrize("start", ["elsewhere", "test/logs/linked"])
def test_an_outside_starting_folder_is_not_read(real_searches: list[Path], tmp_path: Path, start: str) -> None:
    with pytest.raises(OutsideTestFolderError):
        next(os.walk(tmp_path / start))
    assert real_searches == []


def test_every_deletion_during_rmtree_is_checked(tmp_path: Path) -> None:
    """A real rmtree, but unlink and rmdir only write down what they were asked to do."""
    folder = tmp_path / "test" / "old"
    (folder / "inner").mkdir(parents=True)
    (folder / "inner" / "file.txt").write_text("keep")
    outside = tmp_path / "elsewhere.txt"
    outside.write_text("keep")
    calls: list[str] = []
    with pytest.MonkeyPatch.context() as monkeypatch:
        for name in ("unlink", "rmdir"):
            monkeypatch.setattr(os, name, lambda path, **kwargs: calls.append(os.path.basename(path)))
        only_inside(tmp_path / "test", monkeypatch)
        shutil.rmtree(folder)
        assert calls == ["file.txt", "inner", "old"]

        guarded_rmdir = os.rmdir

        def rmdir(path, **kwargs):
            os.unlink(outside)  # something else is deleted while rmtree runs
            guarded_rmdir(path, **kwargs)

        monkeypatch.setattr(os, "rmdir", rmdir)
        calls.clear()
        with pytest.raises(OutsideTestFolderError):
            shutil.rmtree(folder)
    assert calls == ["file.txt"]
    assert outside.read_text() == "keep"


@pytest.mark.parametrize("name", ["unlink", "remove", "rmdir"])
def test_a_name_in_an_open_folder_outside_is_refused(calls: list[str], tmp_path: Path, name: str) -> None:
    descriptor = os.open(tmp_path / "elsewhere", os.O_RDONLY)
    try:
        with pytest.raises(OutsideTestFolderError):
            getattr(os, name)("sentinel", dir_fd=descriptor)
    finally:
        os.close(descriptor)
    assert calls == []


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
