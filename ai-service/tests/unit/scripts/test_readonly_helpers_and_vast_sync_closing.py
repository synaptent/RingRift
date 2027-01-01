"""Regression tests for SQLite error-path handle leaks in read-only helpers and Vast sync."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination import canonical_schema
from app.providers.base import Provider, ProviderInstance
from app.providers.vast_manager import VastManager
from scripts import db_health_check, simple_canonical_gen


class _TrackedConnection:
    """Proxy over a real sqlite3.Connection that records close() calls."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        fail_on_sql: str | None = None,
        fail_exc: Exception | None = None,
    ) -> None:
        self._conn = conn
        self._fail_on_sql = fail_on_sql
        self._fail_exc = fail_exc
        self.closed = False

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    def execute(self, sql: str, *args, **kwargs):
        if self._fail_on_sql and self._fail_on_sql in sql:
            assert self._fail_exc is not None
            raise self._fail_exc
        return self._conn.execute(sql, *args, **kwargs)

    def close(self) -> None:
        self.closed = True
        self._conn.close()


def test_canonical_schema_connect_read_only_closes_on_pragma_failure(tmp_path: Path) -> None:
    db_path = tmp_path / "canonical.db"
    with contextlib.closing(sqlite3.connect(str(db_path))) as seed:
        seed.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        seed.commit()

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(
            real_connect(*args, **kwargs),
            fail_on_sql="PRAGMA query_only=ON",
            fail_exc=sqlite3.OperationalError("database is locked"),
        )
        opened.append(wrapped)
        return wrapped

    with (
        patch("app.coordination.canonical_schema.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.OperationalError, match="database is locked"),
    ):
        canonical_schema._connect_read_only(db_path)

    assert len(opened) == 1
    assert opened[0].closed


def test_db_health_check_open_read_only_closes_on_pragma_failure(tmp_path: Path) -> None:
    db_path = tmp_path / "health.db"
    with contextlib.closing(sqlite3.connect(str(db_path))) as seed:
        seed.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        seed.commit()

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(
            real_connect(*args, **kwargs),
            fail_on_sql="PRAGMA query_only=ON",
            fail_exc=sqlite3.OperationalError("database is locked"),
        )
        opened.append(wrapped)
        return wrapped

    with (
        patch("scripts.db_health_check.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.OperationalError, match="database is locked"),
    ):
        db_health_check._connect_readonly(db_path, in_use=False)

    assert len(opened) == 1
    assert opened[0].closed


def test_vast_manager_sync_data_closes_connection_when_games_table_missing(tmp_path: Path) -> None:
    manager = VastManager()
    instance = ProviderInstance(
        instance_id="vast-1",
        provider=Provider.VAST,
        name="worker-1",
        metadata={"ssh_host": "192.0.2.40", "ssh_port": 2200},
    )

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    async def fake_create_subprocess_exec(*cmd, **_kwargs):
        # Last arg to scp is the local_path destination.
        local_dest = Path(cmd[-1])
        with contextlib.closing(real_connect(str(local_dest))) as seed:
            seed.execute("CREATE TABLE non_games (id INTEGER)")
            seed.commit()
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with (
        patch.object(
            manager,
            "run_ssh_command",
            new=AsyncMock(return_value=(0, "/root/ringrift/ai-service/data/other.db\n", "")),
        ),
        patch(
            "app.providers.vast_manager.asyncio.create_subprocess_exec",
            side_effect=fake_create_subprocess_exec,
        ),
        patch("app.providers.vast_manager.sqlite3.connect", side_effect=tracking_connect),
    ):
        total = asyncio.run(manager.sync_data(instance, "192.0.2.41", str(tmp_path)))

    assert total == 0
    assert len(opened) == 1
    assert opened[0].closed


def test_simple_canonical_gen_create_db_closes_on_corrupt_db(tmp_path: Path) -> None:
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database file" * 16)

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with (
        patch("scripts.simple_canonical_gen.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.DatabaseError, match="not a database"),
    ):
        simple_canonical_gen.create_db(str(corrupt_db))

    assert len(opened) == 1
    assert opened[0].closed
