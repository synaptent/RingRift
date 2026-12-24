"""A barrier for tests of code that deletes files."""

from __future__ import annotations

import fcntl
import glob
import os
import shutil
import subprocess
from pathlib import Path

import pytest


class OutsideTestFolderError(BaseException):
    """Not an Exception, so that clean-up code cannot catch it and go on."""


def _folder_of(descriptor: int) -> str:
    """The path of an open folder. rmtree works with open folders and bare names."""
    if hasattr(fcntl, "F_GETPATH"):  # macOS
        return os.fsdecode(fcntl.fcntl(descriptor, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0"))
    return os.readlink(f"/proc/self/fd/{descriptor}")


def only_inside(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every search, deletion and move outside folder, before it happens.

    It does not depend on any setting of the code under test. Paths are resolved
    first, so a link that leads out of folder is refused too; the link itself may go.
    glob, walk and rmtree list folders with os.scandir, so each folder they enter is
    checked before it is read, and each file rmtree removes before it is removed.
    """
    allowed = Path(os.path.realpath(folder))

    def refuse_outside(place: Path, path: object) -> None:
        if place != allowed and allowed not in place.parents:
            raise OutsideTestFolderError(f"{path} leads to {place}, outside {allowed}")

    def check(path: str | os.PathLike[str], dir_fd: int | None = None) -> None:
        """Check a file or link that is about to be deleted or moved."""
        text = os.fsdecode(path)
        # In link/../name the system follows the link first, Python's path functions do not
        if ".." in text.split(os.sep):
            raise OutsideTestFolderError(f"{text} contains '..'")
        start = os.curdir if dir_fd is None else _folder_of(dir_fd)
        parent, name = os.path.split(os.path.join(start, text))
        refuse_outside(Path(os.path.realpath(parent)) / name, text)

    def check_listing(path: str | os.PathLike[str] | int) -> None:
        """Check a folder that is about to be read. Reading follows a link."""
        refuse_outside(Path(os.path.realpath(_folder_of(path) if isinstance(path, int) else os.fsdecode(path))), path)

    def search_start(pattern: str) -> str:
        """The folder a glob pattern starts from."""
        while glob.has_magic(pattern):
            pattern = os.path.dirname(pattern)
        return pattern or os.curdir

    real_glob = glob.glob

    def guarded_glob(pattern, *args, **kwargs):
        assert not args and not (kwargs.keys() - {"recursive"}), "only_inside does not know these arguments"
        check_listing(search_start(os.fspath(pattern)))
        found = real_glob(pattern, **kwargs)
        for path in found:
            check(path)
        return found

    def guard_listing(owner, name: str) -> None:
        real = getattr(owner, name)

        def guarded(path=os.curdir, *args, **kwargs):
            check_listing(path)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(owner, name, guarded)

    def guard_deletion(owner, name: str) -> None:
        real = getattr(owner, name)

        def guarded(path, *args, **kwargs):
            check(path, kwargs.get("dir_fd", kwargs.get("src_dir_fd")))
            if name in ("rename", "replace"):
                check(args[0], kwargs.get("dst_dir_fd"))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(owner, name, guarded)

    def refuse(*args, **kwargs):
        raise OutsideTestFolderError(f"no other programs in this test: {args}")

    monkeypatch.setattr(glob, "glob", guarded_glob)
    for name in ("glob", "rglob"):
        guard_listing(Path, name)
    for name in ("scandir", "listdir"):
        guard_listing(os, name)
    guard_deletion(shutil, "rmtree")
    for name in ("unlink", "rmdir", "rename", "replace"):
        guard_deletion(Path, name)
    for name in ("unlink", "remove", "rmdir", "rename", "replace"):
        guard_deletion(os, name)
    monkeypatch.setattr(os, "system", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
