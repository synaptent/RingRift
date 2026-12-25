"""Back up game databases without losing games that only an older backup has.

A database is copied whole, with the games in its -wal file, and compared with the backup
before it takes its place. If it lacks games of the backup, both stay: the new copy goes to a
folder beside it. Nothing here deletes a backup.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from app.coordination.canonical_schema import import_version, refuse_damaged
from app.coordination.pulled_databases import PulledDatabaseError, fold_wal_in
from app.coordination.sync_pull_mixin import _run_command, list_remote_databases
from app.utils.file_names import SAFE_FILE_NAME
from app.utils.remote_database import (
    DatabaseReplacementRefusedError,
    push_database,
    quote_remote_path,
    replace_database_in_thread,
)
from app.utils.sqlite_utils import open_readonly_sqlite

logger = logging.getLogger(__name__)

SECOND_FOLDER = "second"
MAX_LINKS = 5  # From one link to the next
_ERRORS = (DatabaseReplacementRefusedError, PulledDatabaseError, sqlite3.Error, OSError, asyncio.TimeoutError)


def _copy_whole(source: Path, copy: Path) -> None:
    """Copy a database that other programs may be using. Raises if it is damaged."""
    with closing(open_readonly_sqlite(source, timeout=30.0)) as old, closing(sqlite3.connect(copy)) as new:
        old.backup(new)
        new.execute("PRAGMA journal_mode=DELETE")  # Or the copy would need side files again
        refuse_damaged(new, source)


def _complete_fetched(copy: Path) -> None:
    """Bring in the -wal of a fetched copy, and raise if the copy is damaged.

    rsync reads the database and its -wal one after the other, so they may not fit together.
    """
    fold_wal_in(copy)
    with closing(open_readonly_sqlite(copy, timeout=30.0)) as conn:
        refuse_damaged(conn, copy)


async def fetch_with_wal(
    host: str, path: str, folder: Path, ssh: str, timeout: int, bandwidth_kbps: int = 0, limit: float | None = None
) -> Path:
    """Copy a database of another computer, and its -wal, into a new folder below folder. Returns where it is.

    SQLite keeps the -wal beside the file itself. So if path is a link, both are fetched from where it leads.
    There may be no database afterwards, as rsync doesn't mind if a file that it should include is missing.

    Args:
        timeout: Seconds without any data after which rsync gives up
        limit: Seconds that one rsync may take, or None
    """
    for number in range(MAX_LINKS + 1):
        parent, slash, name = path.rpartition("/")
        source = f"{parent}{slash}" or "./"
        # The names come from another computer. This one becomes part of a path here, and a pattern for rsync
        if not SAFE_FILE_NAME.fullmatch(name):
            raise OSError(f"its name isn't safe: {name!r}")
        # rsync quotes a path itself since 3.2.4, but not before, so only one that needs no quotes always works
        if quote_remote_path(source) != source:
            raise OSError(f"the name of its folder can't be given to every rsync: {source}")
        incoming = folder / f"fetched_{number}"
        incoming.mkdir()
        command = ["rsync", "-az", f"--timeout={timeout}"]
        command += [f"--include=/{name}", f"--include=/{name}-wal", "--exclude=*"]
        if bandwidth_kbps > 0:
            command.append(f"--bwlimit={bandwidth_kbps}")
        returncode, _, error = await _run_command([*command, "-e", ssh, f"{host}:{source}", f"{incoming}/"], limit)
        if returncode:
            raise OSError(error.decode("utf-8", errors="replace").strip()[:200] or f"exit code {returncode}")
        copy = incoming / name
        if not copy.is_symlink():
            if any(file.is_symlink() or not file.is_file() for file in incoming.iterdir()):
                raise OSError("what arrived isn't a file")
            return copy
        # Never followed here, where it would lead to a file of this computer
        target = os.readlink(copy)
        path = target if target.startswith("/") else f"{source}{target}"
    raise OSError(f"it is a link to a link, more than {MAX_LINKS} times")


async def _install(copy: Path, backup: Path) -> None:
    """Put a copy in the place of a backup, or in the folder beside it if it lacks games."""
    second = backup.parent / SECOND_FOLDER / backup.name
    try:
        await replace_database_in_thread(copy, backup)
    except DatabaseReplacementRefusedError as e:
        second.parent.mkdir(exist_ok=True)
        await replace_database_in_thread(copy, second)
        _report_both(backup, second, e)


def _report_both(backup: object, second: object, reason: Exception) -> None:
    logger.error(f"[Backup] Kept {backup} and put the new copy at {second}. Somebody has to compare them: {reason}")


class DatabaseBackups:
    """Backs up databases, and skips those that haven't changed since."""

    def __init__(self) -> None:
        self._done: dict[tuple[str, str], object] = {}

    async def push(self, source: Path, backup: str, host: str | None, ssh: str, timeout: float) -> int | None:
        """Back up a local database, to host if there is one.

        Returns the number of bytes, 0 if it hasn't changed, or None if it failed.
        """
        key = (str(source), f"{host}:{backup}")
        target = Path(backup)
        try:
            version = import_version(source)  # Before the copy, as a game may be saved meanwhile
            if self._done.get(key) == version:
                return 0
            if host is None:
                target.parent.mkdir(parents=True, exist_ok=True)
            # Beside the backup, as only a file on the same disk can take its place in one step
            folder = target.parent if host is None else source.parent
            with tempfile.TemporaryDirectory(dir=folder, prefix=f".{source.name}.") as temporary:
                copy = Path(temporary, source.name)
                await asyncio.to_thread(_copy_whole, source, copy)
                size = copy.stat().st_size
                if host is None:
                    await _install(copy, target)
                else:
                    await self._send(copy, target, host, ssh, timeout)
        except _ERRORS as e:
            logger.error(f"[Backup] {source} isn't backed up: {e or type(e).__name__}")
            return None
        self._done[key] = version
        return size

    @staticmethod
    async def _send(copy: Path, backup: Path, host: str, ssh: str, timeout: float) -> None:
        second = backup.parent / SECOND_FOLDER / backup.name

        async def send(target: Path) -> None:
            returncode, error = await push_database(copy, host, str(target), ssh, ["-az"], timeout)
            if returncode:
                raise OSError(error.decode("utf-8", errors="replace").strip() or f"exit code {returncode}")

        try:
            await send(backup)
        except DatabaseReplacementRefusedError as e:
            await send(second)
            _report_both(f"{host}:{backup}", second, e)

    async def pull(
        self, host: str, games_dir: str, folder: Path, ssh: str, bandwidth_kbps: int, timeout: int
    ) -> tuple[int, int]:
        """Back up the databases of another computer into folder. Returns how many are new, and how many failed."""
        try:
            databases = await list_remote_databases([*shlex.split(ssh), host], games_dir)
        except (OSError, asyncio.TimeoutError) as e:
            logger.error(f"[Backup] Can't list the databases of {host}: {e or type(e).__name__}")
            return 0, 1
        pulled = failed = 0
        for path, version in databases.items():
            if version == "0 0 0 0":  # Empty
                continue
            key = (f"{host}:{games_dir}", f"{folder}/{path}")
            if version is not None and self._done.get(key) == version:
                continue
            try:
                await self._pull_one(host, games_dir, path, folder / path, ssh, bandwidth_kbps, timeout)
            except _ERRORS as e:
                logger.error(f"[Backup] {host}:{path} isn't backed up: {e or type(e).__name__}")
                failed += 1
                continue
            self._done[key] = version
            pulled += 1
        return pulled, failed

    @staticmethod
    async def _pull_one(
        host: str, games_dir: str, path: str, backup: Path, ssh: str, bandwidth_kbps: int, timeout: int
    ) -> None:
        # The names come from another computer and become part of a path here
        if not all(SAFE_FILE_NAME.fullmatch(part) for part in path.split("/")):
            raise OSError("its name isn't safe")
        backup.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=backup.parent, prefix=f".{backup.name}.") as temporary:
            # No limit for the whole transfer, as rsync stops by itself if nothing arrives any more
            copy = await fetch_with_wal(
                host, f"{games_dir.rstrip('/')}/{path}", Path(temporary), ssh, timeout, bandwidth_kbps
            )
            await asyncio.to_thread(_complete_fetched, copy)
            await _install(copy, backup)
