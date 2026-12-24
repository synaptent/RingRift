"""The tests must not touch the coordination folder that daemons on this machine use."""

import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests import coordination_guard as guard

SHARED = Path(guard.SHARED_FOLDERS[0])


@pytest.mark.parametrize(
    "module",
    ["cross_process_events", "orchestrator_registry", "queue_monitor", "sync_mutex"],
)
def test_modules_use_the_folder_of_the_test_run(module):
    code = f"from app.coordination.{module} import _get_user_coordination_dir as folder; print(folder())"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.splitlines()[-1] == guard.TEST_FOLDER


@pytest.mark.parametrize(
    "use",
    [
        lambda path: sqlite3.connect(path),
        lambda path: sqlite3.connect(str(path)),
        lambda path: sqlite3.connect(f"file:{path}?mode=rw", uri=True),
        lambda path: path.write_text("x"),
        lambda path: path.open("a"),
        lambda path: os.open(path, os.O_CREAT | os.O_RDWR),
        lambda path: path.mkdir(parents=True),
        lambda path: path.unlink(),
        lambda path: path.rename("/tmp/elsewhere"),
        lambda path: Path(__file__).rename(path),
    ],
)
def test_use_of_the_shared_folder_is_refused_and_noted(use):
    # A name that can't exist, in case the guard doesn't work
    path = SHARED / "no such folder" / "guard_test.db"
    with pytest.raises(PermissionError, match="Tests must not use"):
        use(path)
    assert len(guard.refused) == 1
    assert "guard_test.db" in guard.refused[0]
    guard.refused.clear()


@pytest.fixture
def run_test_file():
    """Run a test file under tests/, so that it gets its conftest.py."""
    path = Path(__file__).with_name(f"test_guard_example_{os.getpid()}.py")

    def run(code):
        path.write_text(textwrap.dedent(code))
        command = [sys.executable, "-m", "pytest", str(path), "-q", "-p", "no:cacheprovider"]
        return subprocess.run(command, capture_output=True, text=True, cwd=Path(__file__).parents[2]).stdout

    yield run
    path.unlink(missing_ok=True)


def test_a_test_fails_even_if_the_code_catches_the_error(run_test_file):
    output = run_test_file(
        f"""
        def test_writes():
            try:
                open({str(SHARED / "no such folder" / "x")!r}, "w")
            except OSError:
                pass

        def test_does_not():
            pass
        """
    )
    assert "Used the coordination folder of the daemons" in output
    # Its fixture fails after the test itself
    assert "2 passed" in output
    assert "1 error" in output


def test_similar_names_and_reading_are_allowed(tmp_path):
    (tmp_path / "ringrift_coordination").mkdir()
    sqlite3.connect(tmp_path / "ringrift_coordination" / "events.db").close()
    sqlite3.connect(":memory:").close()
    with pytest.raises(FileNotFoundError):
        (SHARED / "no such folder" / "x").read_text()
    assert not guard.refused
