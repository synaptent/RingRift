from __future__ import annotations

import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

# Ensure app.* and scripts.* imports resolve when running pytest from repo root.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import scripts.generate_canonical_selfplay as gcs


def _create_games_db(db_path: Path, game_ids: list[str], *, wal_only_ids: list[str] = ()) -> None:
    """Create a tiny SQLite DB with *game_ids*, optionally leaving *wal_only_ids* in -wal."""
    conn = sqlite3.connect(str(db_path))
    try:
        if wal_only_ids:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        for gid in game_ids:
            conn.execute("INSERT INTO games VALUES (?)", (gid,))
        conn.commit()
    finally:
        conn.close()

    if wal_only_ids:
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("PRAGMA wal_autocheckpoint = 0")
            for gid in wal_only_ids:
                conn.execute("INSERT INTO games VALUES (?)", (gid,))
            conn.commit()
            wal_path = db_path.parent / f"{db_path.name}-wal"
            assert wal_path.exists() and wal_path.stat().st_size > 0
            raw_db = db_path.read_bytes()
            raw_wal = wal_path.read_bytes()
        finally:
            conn.close()
        db_path.write_bytes(raw_db)
        (db_path.parent / f"{db_path.name}-wal").write_bytes(raw_wal)


def _read_game_ids(db_path: Path) -> set[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        return {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
    finally:
        conn.close()


def test_merge_distributed_dbs_archives_existing_dest_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest_db = tmp_path / "canonical_square8.db"
    _create_games_db(dest_db, ["old_game"])
    sources = [tmp_path / "host1.db", tmp_path / "host2.db"]
    merged = []

    def fake_merge(source: Path, dest: Path, replay: object) -> tuple[int, str | None]:
        merged.append(source)
        _create_games_db(dest, ["merged_game"]) if not dest.exists() else None
        return 3, None if source == sources[0] else "2 games fail the replay check"

    monkeypatch.setattr(gcs, "merge_pulled", fake_merge)

    result = gcs.merge_distributed_dbs(source_dbs=sources, dest_db=dest_db, reset_db=True)

    archived_path = Path(result["archived_previous_db"])
    assert _read_game_ids(archived_path) == {"old_game"}
    assert _read_game_ids(dest_db) == {"merged_game"}
    assert merged == sources
    assert result["games_merged"] == 6
    # Not everything got in, so the result isn't good
    assert result["returncode"] == 1
    assert result["problems"] == {str(sources[1]): "2 games fail the replay check"}

    monkeypatch.setattr(gcs, "merge_pulled", lambda *_args: (1, None))
    assert gcs.merge_distributed_dbs(source_dbs=sources, dest_db=dest_db, reset_db=False)["returncode"] == 0


def test_merge_distributed_dbs_reset_checkpoints_wal_into_archive_and_leaves_no_stale_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest_db = tmp_path / "canonical_hex8_2p.db"
    _create_games_db(dest_db, ["base_game"], wal_only_ids=["wal_only_game"])
    wal_path = tmp_path / f"{dest_db.name}-wal"
    shm_path = tmp_path / f"{dest_db.name}-shm"
    sources = [tmp_path / "host1.db"]

    def fake_merge(source: Path, dest: Path, replay: object) -> tuple[int, str | None]:
        # Stale -wal/-shm from the old DB must already be gone before new merge opens dest.
        assert not wal_path.exists()
        assert not shm_path.exists()
        _create_games_db(dest, ["fresh_merged_game"])
        return 1, None

    monkeypatch.setattr(gcs, "merge_pulled", fake_merge)

    result = gcs.merge_distributed_dbs(source_dbs=sources, dest_db=dest_db, reset_db=True)

    archived_path = Path(result["archived_previous_db"])
    assert archived_path.exists()
    assert _read_game_ids(archived_path) == {"base_game", "wal_only_game"}
    assert _read_game_ids(dest_db) == {"fresh_merged_game"}
    assert not wal_path.exists()
    assert not shm_path.exists()


def test_merge_distributed_dbs_reset_never_overwrites_same_second_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest_db = tmp_path / "canonical_square8_2p.db"
    sources = [tmp_path / "host1.db"]
    fixed_now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(gcs, "datetime", _FixedDatetime)
    monkeypatch.setattr(gcs, "merge_pulled", lambda *_args: (1, None))

    _create_games_db(dest_db, ["first_run_game"])
    first = gcs.merge_distributed_dbs(source_dbs=sources, dest_db=dest_db, reset_db=True)
    first_archived = Path(first["archived_previous_db"])

    _create_games_db(dest_db, ["second_run_game"])
    second = gcs.merge_distributed_dbs(source_dbs=sources, dest_db=dest_db, reset_db=True)
    second_archived = Path(second["archived_previous_db"])

    assert first_archived != second_archived
    assert _read_game_ids(first_archived) == {"first_run_game"}
    assert _read_game_ids(second_archived) == {"second_run_game"}


def test_merge_distributed_dbs_reset_refuses_open_dest_db_without_moving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest_db = tmp_path / "open_dest.db"
    _create_games_db(dest_db, ["live_game"], wal_only_ids=["live_wal_game"])
    sources = [tmp_path / "host1.db"]
    merge_called = False

    def unexpected_merge(*_args: object) -> tuple[int, str | None]:
        nonlocal merge_called
        merge_called = True
        return 1, None

    monkeypatch.setattr(gcs, "merge_pulled", unexpected_merge)

    conn = sqlite3.connect(str(dest_db))
    try:
        conn.execute("SELECT COUNT(*) FROM games").fetchall()
        with pytest.raises(RuntimeError, match=r"open|locked|checkpoint"):
            gcs.merge_distributed_dbs(source_dbs=sources, dest_db=dest_db, reset_db=True)
    finally:
        conn.close()

    assert not merge_called
    assert dest_db.exists()
    assert list(tmp_path.glob("*.archived_*")) == []


def test_merge_distributed_dbs_reset_refuses_orphaned_nonempty_wal_when_dest_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest_db = tmp_path / "missing_dest.db"
    orphan_wal = tmp_path / f"{dest_db.name}-wal"
    orphan_wal.write_bytes(b"orphaned-wal-payload")
    sources = [tmp_path / "host1.db"]
    merge_called = False

    def unexpected_merge(*_args: object) -> tuple[int, str | None]:
        nonlocal merge_called
        merge_called = True
        return 1, None

    monkeypatch.setattr(gcs, "merge_pulled", unexpected_merge)

    with pytest.raises(RuntimeError, match="orphaned"):
        gcs.merge_distributed_dbs(source_dbs=sources, dest_db=dest_db, reset_db=True)

    assert not merge_called
    assert orphan_wal.read_bytes() == b"orphaned-wal-payload"
    assert not dest_db.exists()
