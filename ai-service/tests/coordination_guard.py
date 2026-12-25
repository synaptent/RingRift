"""Keep the tests out of the coordination folder that daemons on this machine use.

Without this, tests publish made-up events (merged games, promoted models) into
/tmp/ringrift_coordination_<uid>/events.db, and a daemon started later acts on them.

conftest.py imports this module before any app module, as those fix their paths when they
are imported. So the test run has one folder of its own, not one per test.
"""

import atexit
import os
import shutil
import sys
import tempfile

_ENV = "RINGRIFT_COORDINATION_DIR"


def _shared_folders() -> tuple[str, ...]:
    folders = ["/tmp/ringrift_coordination"]
    if hasattr(os, "getuid"):
        folders.append(f"/tmp/ringrift_coordination_{os.getuid()}")
    if os.environ.get("XDG_RUNTIME_DIR"):
        folders.append(os.path.join(os.environ["XDG_RUNTIME_DIR"], "ringrift_coordination"))
    if os.environ.get(_ENV):
        folders.append(os.environ[_ENV])
    return tuple({path for folder in folders for path in (os.path.abspath(folder), os.path.realpath(folder))})


SHARED_FOLDERS = _shared_folders()
TEST_FOLDER = tempfile.mkdtemp(prefix="ringrift_test_coordination_")
os.environ[_ENV] = TEST_FOLDER
atexit.register(shutil.rmtree, TEST_FOLDER, ignore_errors=True)

# Each use of a shared folder that was refused, until a test reports it
refused: list[str] = []

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT
# Audit events that change a path, with the positions of the paths in their arguments
_CHANGES = {
    "sqlite3.connect": (0,),
    "os.mkdir": (0,),
    "os.remove": (0,),
    "os.rename": (0, 1),
    "os.rmdir": (0,),
    "os.truncate": (0,),
    "os.utime": (0,),
}


def _is_shared(path: object) -> bool:
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not isinstance(path, (str, os.PathLike)):
        return False
    path = os.path.abspath(os.fspath(path).removeprefix("file:").partition("?")[0])
    return any(path == folder or path.startswith(folder + os.sep) for folder in SHARED_FOLDERS)


def _refuse_shared_folder(event: str, args: tuple) -> None:
    if event == "open":
        path, _mode, flags = args
        if not flags & _WRITE_FLAGS or not _is_shared(path):
            return
    elif event in _CHANGES:
        path = next((args[i] for i in _CHANGES[event] if _is_shared(args[i])), None)
        if path is None:
            return
    else:
        return
    refused.append(f"{event} {path}")
    raise PermissionError(f"Tests must not use {path}, which daemons on this machine use")


sys.addaudithook(_refuse_shared_folder)
