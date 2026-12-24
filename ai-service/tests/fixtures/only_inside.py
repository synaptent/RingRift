"""A barrier for tests of code that deletes files."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path

import pytest


class OutsideTestFolderError(BaseException):
    """Not an Exception, so that clean-up code cannot catch it and go on."""


def only_inside(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every search, deletion and move outside folder, before it happens.

    It does not depend on any setting of the code under test. Paths are resolved
    first, so a link that leads out of folder is refused too; the link itself may go.
    """
    allowed = Path(os.path.realpath(folder))
    inside_rmtree = False

    def check(path: str | os.PathLike[str]) -> None:
        path = Path(os.path.abspath(path))
        place = Path(os.path.realpath(path.parent)) / path.name
        if place != allowed and allowed not in place.parents:
            raise OutsideTestFolderError(f"{path} leads to {place}, outside {allowed}")

    def search_start(pattern: str) -> str:
        """The folder a glob pattern starts from."""
        start = pattern
        while glob.has_magic(start):
            start = os.path.dirname(start)
        return os.path.join(os.path.realpath(start), "")

    real_glob = glob.glob

    def guarded_glob(pattern, *args, **kwargs):
        assert not args and not (kwargs.keys() - {"recursive"}), "only_inside does not know these arguments"
        check(search_start(os.fspath(pattern)))
        found = real_glob(pattern, **kwargs)
        for path in found:
            check(path)
        return found

    def guard_search(name: str) -> None:
        real = getattr(Path, name)

        def guarded(self: Path, *args, **kwargs):
            check(os.path.realpath(self))
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, name, guarded)

    def guard_deletion(owner, name: str) -> None:
        real = getattr(owner, name)

        def guarded(path, *args, **kwargs):
            # rmtree has checked its folder and then removes what is in it by name
            if not inside_rmtree:
                check(path)
                if name in ("rename", "replace"):
                    check(args[0])
            return real(path, *args, **kwargs)

        monkeypatch.setattr(owner, name, guarded)

    real_rmtree = shutil.rmtree

    def guarded_rmtree(path, *args, **kwargs):
        nonlocal inside_rmtree
        check(path)
        inside_rmtree = True
        try:
            return real_rmtree(path, *args, **kwargs)
        finally:
            inside_rmtree = False

    def refuse(*args, **kwargs):
        raise OutsideTestFolderError(f"no other programs in this test: {args}")

    monkeypatch.setattr(glob, "glob", guarded_glob)
    monkeypatch.setattr(shutil, "rmtree", guarded_rmtree)
    for name in ("glob", "rglob"):
        guard_search(name)
    for name in ("unlink", "rmdir", "rename", "replace"):
        guard_deletion(Path, name)
    for name in ("unlink", "remove", "rmdir", "rename", "replace"):
        guard_deletion(os, name)
    monkeypatch.setattr(os, "system", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
