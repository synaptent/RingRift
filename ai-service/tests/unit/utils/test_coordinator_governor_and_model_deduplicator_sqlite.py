"""Tests for SQLite rollback safety in CoordinatorGovernor and read-only reads in ModelDeduplicator."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.utils import coordinator_governor, model_deduplicator


class _SpyConnection:
    """Wrapper around sqlite3.Connection recording rollback and close calls."""

    def __init__(self, inner: sqlite3.Connection, *, fail_on_sql_substring: str | None = None) -> None:
        self._inner = inner
        self._fail_on_sql_substring = fail_on_sql_substring
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def __enter__(self) -> _SpyConnection:
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.commits += 1
        else:
            self.rollbacks += 1
        return self._inner.__exit__(exc_type, exc_val, exc_tb)

    def execute(self, sql: str, *args, **kwargs):
        if self._fail_on_sql_substring and self._fail_on_sql_substring in sql:
            raise sqlite3.OperationalError("simulated write failure")
        return self._inner.execute(sql, *args, **kwargs)

    def commit(self) -> None:
        self.commits += 1
        self._inner.commit()

    def rollback(self) -> None:
        self.rollbacks += 1
        self._inner.rollback()

    def close(self) -> None:
        self.closed = True
        self._inner.close()

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value) -> None:
        if name in {"_inner", "_fail_on_sql_substring", "commits", "rollbacks", "closed"}:
            super().__setattr__(name, value)
        else:
            setattr(self._inner, name, value)


def test_coordinator_governor_writes_roll_back_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CoordinatorGovernor try_acquire and release must roll back via `with conn:` on SQLite error."""
    budget = coordinator_governor.ResourceBudget(
        max_evaluations=2,
        max_exports=2,
        max_s3_uploads=2,
        max_tournaments=2,
        max_training=2,
        max_selfplay=2,
        max_total_heavy_ops=4,
        max_heavy_ram_gb=64.0,
        min_free_ram_gb=0.0,
    )
    gov = coordinator_governor.CoordinatorGovernor(
        db_path=tmp_path / "gov.db",
        budget=budget,
    )

    real_connect = coordinator_governor.sqlite3.connect
    spies: list[_SpyConnection] = []

    def _spy_insert(*args, **kwargs):
        spy = _SpyConnection(real_connect(*args, **kwargs), fail_on_sql_substring="INSERT INTO active_slots")
        spies.append(spy)
        return spy

    monkeypatch.setattr(coordinator_governor, "_get_free_ram_gb", lambda: 32.0)
    monkeypatch.setattr(coordinator_governor, "_count_descendant_processes", lambda: 0)
    monkeypatch.setattr(coordinator_governor.sqlite3, "connect", _spy_insert)

    slot = gov.try_acquire(coordinator_governor.OperationType.EXPORT, estimated_ram_gb=1.0)
    assert slot is not None and slot.slot_id == -1  # fail-open synthetic slot
    assert len(spies) == 1
    assert spies[0].rollbacks == 1
    assert spies[0].closed

    spies.clear()

    def _spy_delete(*args, **kwargs):
        spy = _SpyConnection(real_connect(*args, **kwargs), fail_on_sql_substring="DELETE FROM active_slots")
        spies.append(spy)
        return spy

    monkeypatch.setattr(coordinator_governor.sqlite3, "connect", _spy_delete)
    real_slot = coordinator_governor.Slot(
        slot_id=42,
        operation=coordinator_governor.OperationType.EXPORT,
        pid=1234,
        acquired_at=0.0,
        estimated_ram_gb=1.0,
    )
    gov.release(real_slot)
    assert len(spies) == 1
    assert spies[0].rollbacks == 1
    assert spies[0].closed


def test_model_deduplicator_reads_use_readonly_sqlite_and_protect_wal(
    tmp_path: Path,
) -> None:
    """ModelDeduplicator read paths must work in read-only dirs and protect -wal files beside empty DBs."""
    ro_dir = tmp_path / "ro_cache"
    ro_dir.mkdir()
    db_path = ro_dir / "checksums.db"
    dedup = model_deduplicator.ModelDeduplicator(cache_db=db_path)
    dedup._cache_checksum(Path("/tmp/model.pth"), "deadbeef", 123, 456.0)
    dedup._save_to_db(
        [
            model_deduplicator.UniqueModel(
                sha256="deadbeef",
                canonical_path=Path("/tmp/model.pth"),
                all_paths=[Path("/tmp/model.pth")],
                board_type="hex8",
                num_players=2,
                model_family="v5",
                file_size=123,
            )
        ]
    )

    db_path.chmod(0o444)
    ro_dir.chmod(0o555)
    try:
        assert dedup._get_cached_checksum(Path("/tmp/model.pth"), 123, 456.0) == "deadbeef"
        loaded = dedup.load_from_db()
        assert len(loaded) == 1 and loaded[0].sha256 == "deadbeef"
    finally:
        ro_dir.chmod(0o755)
        db_path.chmod(0o644)

    # Empty DB beside a -wal file must raise OperationalError without deleting the -wal file
    wal_dir = tmp_path / "wal_guard"
    wal_dir.mkdir()
    wal_db = wal_dir / "checksums.db"
    dedup2 = model_deduplicator.ModelDeduplicator(cache_db=wal_db)
    wal_db.write_bytes(b"")
    wal_path = Path(f"{wal_db}-wal")
    wal_path.write_bytes(b"UNCHECKPOINTED_WAL")
    with pytest.raises(sqlite3.OperationalError):
        dedup2._get_cached_checksum(Path("/tmp/model.pth"), 123, 456.0)
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"UNCHECKPOINTED_WAL"
