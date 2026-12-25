"""Made-up game databases for tests that copy the file itself."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from tests.unit.coordination import test_backup_databases


def make(path: Path, *game_ids: str) -> None:
    """Add these games to a database that is whole without a -wal file.

    SQLite on a Mac can't open a copy that lacks the -wal file read-only.
    """
    test_backup_databases.make(path, *game_ids)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
