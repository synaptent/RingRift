"""Regression tests for read-only get_schema_version() and UTF-8 load_state_safely() in db_utils."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.distributed.db_utils import DatabaseRegistry, load_state_safely


def _fresh_registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> DatabaseRegistry:
    monkeypatch.setattr(DatabaseRegistry, "_instance", None)
    reg = DatabaseRegistry()
    reg.set_base_path(tmp_path)
    return reg


def test_get_schema_version_does_not_create_missing_db_or_parent_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Read-only get_schema_version() must return 0 without creating missing dirs or 0-byte DBs."""
    reg = _fresh_registry(monkeypatch, tmp_path)
    missing_db = tmp_path / "never_created" / "state.db"

    assert reg.get_schema_version(str(missing_db)) == 0
    assert not missing_db.exists()
    assert not missing_db.parent.exists()


def test_get_schema_version_preserves_pending_wal_beside_empty_db(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """get_schema_version() must not delete a pending -wal sidecar next to an empty DB."""
    reg = _fresh_registry(monkeypatch, tmp_path)
    db_path = tmp_path / "empty.db"
    wal_path = tmp_path / "empty.db-wal"
    wal_payload = b"pending-wal-bytes" * 4
    db_path.write_bytes(b"")
    wal_path.write_bytes(wal_payload)

    assert reg.get_schema_version(str(db_path)) == 0
    assert wal_path.exists(), "empty.db-wal was deleted by get_schema_version()"
    assert wal_path.read_bytes() == wal_payload


def test_get_schema_version_reads_closed_wal_db(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """get_schema_version() must still read version from a closed WAL database."""
    reg = _fresh_registry(monkeypatch, tmp_path)
    db_path = tmp_path / "versioned.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO schema_version (version) VALUES (4)")
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            sidecar.unlink()

    assert reg.get_schema_version(str(db_path)) == 4


def test_load_state_safely_returns_default_on_non_utf8_file(tmp_path: Path) -> None:
    """load_state_safely() must return default on non-UTF-8 files instead of crashing."""
    bad_file = tmp_path / "state.json"
    bad_file.write_bytes(b"\xff\xfe\x00bad")

    assert load_state_safely(bad_file, default={"ok": True}) == {"ok": True}
