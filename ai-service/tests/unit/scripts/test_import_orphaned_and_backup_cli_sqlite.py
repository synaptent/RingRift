"""Regression tests for SQLite connection closing on error paths in import/backup CLI scripts."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import consolidate_lambda_backup, import_orphaned_databases


class _TrackedConnection:
    """Proxy over a real sqlite3.Connection that records close() calls."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.closed = False

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    def close(self) -> None:
        self.closed = True
        self._conn.close()


def _make_broken_db(db_path: Path) -> None:
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("CREATE TABLE other (id INTEGER)")
        conn.commit()


def test_import_orphaned_databases_closes_connections_on_sql_errors(tmp_path: Path) -> None:
    broken_db = tmp_path / "broken.db"
    _make_broken_db(broken_db)

    manifest = MagicMock()
    manifest.find_game.return_value = []

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with patch("scripts.import_orphaned_databases.sqlite3.connect", side_effect=tracking_connect):
        is_orphaned, info = import_orphaned_databases._check_database_orphaned(
            broken_db, "node-1", manifest
        )

    assert is_orphaned is False
    assert info is None
    assert len(opened) == 1
    assert opened[0].closed


def test_consolidate_lambda_backup_closes_connections_on_sql_errors(tmp_path: Path) -> None:
    broken_db = tmp_path / "broken.db"
    _make_broken_db(broken_db)

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with patch("scripts.consolidate_lambda_backup.sqlite3.connect", side_effect=tracking_connect):
        err_stats = consolidate_lambda_backup.get_game_stats(broken_db)

    assert "error" in err_stats
    assert len(opened) == 1
    assert opened[0].closed

    # Happy path: normal DELETE-mode DB still consolidates cleanly and closes handles.
    good_db = tmp_path / "lambda-gh200-a" / "hex8_2p.db"
    good_db.parent.mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(str(good_db))) as conn:
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "moves TEXT, winner INTEGER, scores TEXT, metadata TEXT)"
        )
        conn.execute("INSERT INTO games VALUES ('g1', 'hex8', 2, '[]', 1, '{}', '{}')")
        conn.commit()

    output_db = tmp_path / "consolidated.db"
    happy_opened: list[_TrackedConnection] = []

    def tracking_happy(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        happy_opened.append(wrapped)
        return wrapped

    with patch("scripts.consolidate_lambda_backup.sqlite3.connect", side_effect=tracking_happy):
        assert consolidate_lambda_backup.find_databases(tmp_path) == [good_db]
        assert consolidate_lambda_backup.get_game_stats(good_db) == {"hex8_2p": 1}
        assert consolidate_lambda_backup.detect_schema_format(good_db) == "old"
        assert consolidate_lambda_backup.consolidate_to_config([good_db], "hex8", 2, output_db) == 1

    assert len(happy_opened) == 6
    assert all(c.closed for c in happy_opened)
