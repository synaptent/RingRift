"""Put downloaded game databases in place without losing games that only an earlier copy has.

For single files. DatabaseBackups.pull does the same for all databases of another computer.
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from app.coordination.backup_databases import _ERRORS, SECOND_FOLDER, DatabaseBackups, _install
from app.coordination.canonical_schema import refuse_damaged
from app.utils.file_names import SAFE_FILE_NAME
from app.utils.remote_database import DatabaseReplacementRefusedError

# What install_download raises. The copy isn't in place then, and the earlier one is unchanged
INSTALL_ERRORS = (DatabaseReplacementRefusedError, sqlite3.Error, OSError)
FETCH_ERRORS = _ERRORS  # The same for fetch_database


def address_folder(host: str, port: int | None) -> str:
    """Name the folder for the databases that come from one address."""
    return re.sub(r"[^A-Za-z0-9.-]", "_", f"{host}_{port}").lstrip(".-") or "unknown"


def _refuse_damaged_copy(copy: Path) -> None:
    with closing(sqlite3.connect(f"{copy.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as conn:
        refuse_damaged(conn, copy)


def folder_below(path: str, parent: str) -> Path:
    """Return the folders between parent and the file of another computer, to keep them here.

    Its folder of second copies gets another name, as our own second copies are in a folder with that name.
    """
    folders = path.rpartition("/")[0].partition(f"/{parent}")[2].strip("/")
    parts = folders.split("/") if folders else []
    if not all(SAFE_FILE_NAME.fullmatch(part) for part in parts):
        raise OSError(f"The folders of {path!r} aren't safe")
    return Path(*(f"their_{part}" if part.endswith(SECOND_FOLDER) else part for part in parts))


async def fetch_database(host: str, path: str, target: Path, ssh: str, timeout: int) -> None:
    """Copy one database of another computer over ssh. Raises one of FETCH_ERRORS if that fails.

    target must have the same file name. If the copy lacks games of an earlier one, both stay.
    """
    folder, _, name = path.rpartition("/")
    await DatabaseBackups._pull_one(host, folder, name, target, ssh, 0, timeout)


async def install_download(copy: Path, target: Path) -> None:
    """Replace target with a downloaded copy, or keep both if the copy lacks games.

    The copy must be on the same disk. If it lacks games, it goes to a folder beside target.
    """
    await asyncio.to_thread(_refuse_damaged_copy, copy)
    target.parent.mkdir(parents=True, exist_ok=True)
    await _install(copy, target)
