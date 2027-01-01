"""Data-loss and WAL-corruption regression tests for ImportDaemonMixin and OWC import daemons."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.mixins.import_mixin import ImportDaemonMixin
from app.coordination.owc_import_daemon import OWCImportConfig, OWCImportDaemon
from app.coordination.owc_model_import_daemon import (
    OWCModelImportConfig,
    OWCModelImportDaemon,
    OWCModelInfo,
)


class _DummyImportDaemon(ImportDaemonMixin):
    IMPORT_LOG_PREFIX = "[DummyImport]"


def _create_games_db(
    db_path: Path,
    game_ids: list[str],
    *,
    wal_only_ids: list[str] = (),
) -> None:
    """Create a tiny SQLite DB, optionally leaving *wal_only_ids* uncheckpointed in -wal."""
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
            wal_path = Path(f"{db_path}-wal")
            assert wal_path.exists() and wal_path.stat().st_size > 0
            raw_db = db_path.read_bytes()
            raw_wal = wal_path.read_bytes()
        finally:
            conn.close()
        db_path.write_bytes(raw_db)
        Path(f"{db_path}-wal").write_bytes(raw_wal)


def _read_game_ids(db_path: Path) -> set[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        return {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
    finally:
        conn.close()


def test_atomic_replace_preserves_existing_final_file_when_replace_fails(tmp_path: Path) -> None:
    """If replacing final_path fails (e.g. missing temp_path), final_path must NOT disappear."""
    daemon = _DummyImportDaemon()
    final_path = tmp_path / "canonical_hex8_2p.pth"
    final_path.write_bytes(b"known-good-model-weights")
    missing_temp = tmp_path / "missing_temp.pth"

    ok = asyncio.run(daemon._atomic_replace(missing_temp, final_path))

    assert ok is False
    assert final_path.exists()
    assert final_path.read_bytes() == b"known-good-model-weights"
    assert not final_path.with_suffix(".pth.bak").exists()


def test_atomic_replace_cleans_stale_wal_when_replacing_db(tmp_path: Path) -> None:
    """Replacing a WAL-mode .db must remove stale -wal/-shm so old rows cannot replay."""
    daemon = _DummyImportDaemon()
    final_db = tmp_path / "staged.db"
    _create_games_db(final_db, ["old_base"], wal_only_ids=["stale_wal_game"])

    fresh_db = tmp_path / "fresh.db"
    _create_games_db(fresh_db, ["new_imported_game"])

    ok = asyncio.run(daemon._atomic_replace(fresh_db, final_db))

    assert ok is True
    assert _read_game_ids(final_db) == {"new_imported_game"}
    wal_path = Path(f"{final_db}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0


def test_owc_import_local_captures_wal_and_preserves_valid_staged_db_on_corrupt_source(
    tmp_path: Path,
) -> None:
    """Local OWC DB sync must snapshot WAL rows and never delete a prior valid DB on bad import."""
    owc_root = tmp_path / "owc"
    owc_root.mkdir()
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()

    source_db = owc_root / "selfplay_hex8_2p.db"
    _create_games_db(source_db, ["base_game"], wal_only_ids=["wal_only_game"])

    daemon = OWCImportDaemon(
        OWCImportConfig(owc_base_path=str(owc_root), staging_dir=staging_dir)
    )
    daemon._is_local = True

    with (
        patch("app.coordination.owc_import_daemon.is_pull_to_internal_allowed", return_value=True),
        patch("app.coordination.owc_import_daemon.should_backoff_internal_write", return_value=False),
    ):
        staged = asyncio.run(daemon._sync_database("selfplay_hex8_2p.db"))

    assert staged == staging_dir / "selfplay_hex8_2p.db"
    assert _read_game_ids(staged) == {"base_game", "wal_only_game"}

    # Now corrupt the OWC source and re-sync: validation must fail WITHOUT deleting staged DB.
    source_db.write_bytes(b"corrupted-owc-file")
    Path(f"{source_db}-wal").unlink(missing_ok=True)
    with (
        patch("app.coordination.owc_import_daemon.is_pull_to_internal_allowed", return_value=True),
        patch("app.coordination.owc_import_daemon.should_backoff_internal_write", return_value=False),
    ):
        failed = asyncio.run(daemon._sync_database("selfplay_hex8_2p.db"))

    assert failed is None
    assert staged.exists()
    assert _read_game_ids(staged) == {"base_game", "wal_only_game"}


def test_owc_import_remote_preserves_valid_staged_db_on_corrupt_rsync_and_kills_on_timeout(
    tmp_path: Path,
) -> None:
    """Remote OWC rsync must stage before replacing and kill+reap subprocess on timeout."""
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    existing_db = staging_dir / "sub_selfplay.db"
    _create_games_db(existing_db, ["existing_good_game"])

    daemon = OWCImportDaemon(
        OWCImportConfig(staging_dir=staging_dir, rsync_timeout=0.05)
    )
    daemon._is_local = False

    # Case 1: rsync writes corrupt bytes -> existing_db must remain intact.
    async def fake_corrupt_rsync(*cmd, **_kwargs):
        Path(cmd[-1]).write_bytes(b"corrupt-remote-db")
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    with (
        patch("app.coordination.owc_import_daemon.is_pull_to_internal_allowed", return_value=True),
        patch("app.coordination.owc_import_daemon.should_backoff_internal_write", return_value=False),
        patch("asyncio.create_subprocess_exec", side_effect=fake_corrupt_rsync),
    ):
        assert asyncio.run(daemon._sync_database("sub/selfplay.db")) is None

    assert existing_db.exists()
    assert _read_game_ids(existing_db) == {"existing_good_game"}

    # Case 2: rsync times out -> subprocess must be killed and reaped.
    hung_proc = MagicMock()
    hung_proc.returncode = None
    hung_proc.kill = MagicMock()
    hung_proc.wait = AsyncMock(return_value=-9)

    async def slow_communicate():
        await asyncio.sleep(5)
        return b"", b""

    hung_proc.communicate = slow_communicate

    with (
        patch("app.coordination.owc_import_daemon.is_pull_to_internal_allowed", return_value=True),
        patch("app.coordination.owc_import_daemon.should_backoff_internal_write", return_value=False),
        patch("asyncio.create_subprocess_exec", return_value=hung_proc),
    ):
        assert asyncio.run(daemon._sync_database("sub/selfplay.db")) is None

    hung_proc.kill.assert_called_once()
    hung_proc.wait.assert_awaited_once()
    assert _read_game_ids(existing_db) == {"existing_good_game"}


def test_owc_model_import_preserves_existing_valid_model_on_invalid_import(
    tmp_path: Path,
) -> None:
    """OWCModelImportDaemon must stage before validating so bad imports never delete valid models."""
    owc_root = tmp_path / "owc"
    owc_root.mkdir()
    import_dir = tmp_path / "models_imported"
    import_dir.mkdir()

    existing_model = import_dir / "canonical_hex8_2p.pth"
    existing_model.write_bytes(b"existing-valid-checkpoint-bytes")

    corrupt_source = owc_root / "models" / "canonical_hex8_2p.pth"
    corrupt_source.parent.mkdir(parents=True)
    corrupt_source.write_bytes(b"corrupt-new-checkpoint")

    daemon = OWCModelImportDaemon(
        OWCModelImportConfig(owc_base_path=str(owc_root), import_dir=import_dir)
    )
    daemon._is_local = True

    model_info = OWCModelInfo(
        path="models/canonical_hex8_2p.pth",
        file_name="canonical_hex8_2p.pth",
        board_type="hex8",
        num_players=2,
        architecture_version=None,
        file_size=corrupt_source.stat().st_size,
    )

    with patch.object(
        daemon,
        "_validate_import",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(valid=False, error="corrupt checkpoint"),
    ):
        result = asyncio.run(daemon._import_model(model_info))

    assert result is None
    assert existing_model.exists()
    assert existing_model.read_bytes() == b"existing-valid-checkpoint-bytes"
