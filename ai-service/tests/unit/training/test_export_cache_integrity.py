"""Regression tests for data-loss and stale-cache bugs in app.training.export_cache."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from app.training.export_cache import (
    ExportCache,
    _get_game_ids_from_db,
    merge_npz_files,
)
from app.training.replay_filter import filter_marks


def _create_canonical_games_db(
    db_path: Path,
    rows: list[tuple[str, str, int, str]],
) -> str:
    """Create a SQLite DB using GameReplayDB's canonical games schema (game_status, no completed col)."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                game_status TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO games (game_id, board_type, num_players, game_status) VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return str(db_path)


def _write_checked_npz(
    path: Path,
    *,
    board_type: str = "square8",
    policy_encoding: str = "board_aware",
    rows: int = 2,
) -> Path:
    marks = filter_marks({"illegal_move": 0}, {})
    np.savez(
        path,
        features=np.zeros((rows, 4, 8, 8), dtype=np.float32),
        globals=np.zeros((rows, 3), dtype=np.float32),
        values=np.ones((rows,), dtype=np.float32),
        policy_indices=np.zeros((rows, 1), dtype=np.int32),
        policy_values=np.ones((rows, 1), dtype=np.float32),
        board_type=np.asarray(board_type),
        board_size=np.asarray(8),
        history_length=np.asarray(3),
        policy_encoding=np.asarray(policy_encoding),
        **marks,
    )
    return path


def test_require_completed_reads_canonical_game_status_and_detects_new_games(
    tmp_path: Path,
) -> None:
    """Canonical GameReplayDB stores game_status='completed' (no 'completed' column)."""
    db_path = _create_canonical_games_db(
        tmp_path / "selfplay.db",
        [
            ("g-1", "hex8", 2, "completed"),
            ("g-2", "hex8", 2, "in_progress"),
        ],
    )
    output_path = tmp_path / "train.npz"
    output_path.write_bytes(b"v1")

    ids, max_id = _get_game_ids_from_db(
        db_path,
        board_type="hex8",
        num_players=2,
        require_completed=True,
    )
    assert ids == ["g-1"]
    assert max_id == 1

    cache = ExportCache(tmp_path / "cache")
    cache.record_export(
        db_paths=[db_path],
        output_path=str(output_path),
        board_type="hex8",
        num_players=2,
        require_completed=True,
        samples_exported=10,
        games_exported=1,
    )

    # Add a newly completed game to the same canonical DB
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("INSERT INTO games VALUES ('g-3', 'hex8', 2, 'completed')")
        conn.commit()
    finally:
        conn.close()

    delta = cache.get_delta_info(
        db_paths=[db_path],
        output_path=str(output_path),
        board_type="hex8",
        num_players=2,
        require_completed=True,
    )
    assert delta["needs_full_export"] is False
    assert delta["can_merge"] is True
    assert delta["total_new_games"] == 1
    assert list(delta["new_game_ids"].values()) == [["g-3"]]


def test_get_delta_info_requires_full_export_on_unreadable_missing_removed_or_deleted_games(
    tmp_path: Path,
) -> None:
    """Delta checks must fail closed (needs_full_export=True) instead of claiming up to date."""
    db_a = _create_canonical_games_db(
        tmp_path / "a.db",
        [("g-1", "square8", 2, "completed"), ("g-2", "square8", 2, "completed")],
    )
    db_b = _create_canonical_games_db(
        tmp_path / "b.db",
        [("g-3", "square8", 2, "completed")],
    )
    output_path = tmp_path / "out.npz"
    output_path.write_bytes(b"v1")

    cache = ExportCache(tmp_path / "cache")
    cache.record_export(
        db_paths=[db_a, db_b],
        output_path=str(output_path),
        board_type="square8",
        num_players=2,
        require_completed=True,
        samples_exported=30,
        games_exported=3,
    )

    # 1. Removing a previously exported DB from db_paths must require full export
    delta_removed_input = cache.get_delta_info(
        db_paths=[db_a],
        output_path=str(output_path),
        board_type="square8",
        num_players=2,
        require_completed=True,
    )
    assert delta_removed_input["needs_full_export"] is True

    # 2. Deleting a previously exported game from an existing DB must require full export
    conn = sqlite3.connect(db_a)
    try:
        conn.execute("DELETE FROM games WHERE game_id = 'g-2'")
        conn.commit()
    finally:
        conn.close()
    delta_deleted_game = cache.get_delta_info(
        db_paths=[db_a, db_b],
        output_path=str(output_path),
        board_type="square8",
        num_players=2,
        require_completed=True,
    )
    assert delta_deleted_game["needs_full_export"] is True

    # Restore g-2, then test unreadable DB (missing games table)
    conn = sqlite3.connect(db_a)
    try:
        conn.execute("DROP TABLE games")
        conn.commit()
    finally:
        conn.close()
    delta_unreadable = cache.get_delta_info(
        db_paths=[db_a, db_b],
        output_path=str(output_path),
        board_type="square8",
        num_players=2,
        require_completed=True,
    )
    assert delta_unreadable["needs_full_export"] is True

    # 4. Missing DB on disk must require full export
    Path(db_b).unlink()
    delta_missing = cache.get_delta_info(
        db_paths=[db_a, db_b],
        output_path=str(output_path),
        board_type="square8",
        num_players=2,
        require_completed=True,
    )
    assert delta_missing["needs_full_export"] is True


def test_unguarded_needs_export_invalidates_on_removed_missing_older_and_wal_changes(
    tmp_path: Path,
) -> None:
    """Callers without export_context (e.g. OptimizedTrainingPipeline) must still invalidate safely."""
    db_a = _create_canonical_games_db(
        tmp_path / "a.db",
        [("g-1", "square8", 2, "completed")],
    )
    db_b = _create_canonical_games_db(
        tmp_path / "b.db",
        [("g-2", "square8", 2, "completed")],
    )
    output_path = tmp_path / "out.npz"
    output_path.write_bytes(b"v1")

    cache = ExportCache(tmp_path / "cache")
    cache.record_export(
        db_paths=[db_a, db_b],
        output_path=str(output_path),
        board_type="square8",
        num_players=2,
    )
    assert cache.needs_export([db_a, db_b], str(output_path), "square8", 2) is False

    # 1. Removing a DB from db_paths must invalidate cache
    assert cache.needs_export([db_a], str(output_path), "square8", 2) is True

    # 2. Replacing a DB with an older-mtime backup (same game count) must invalidate cache
    stamp_ns = Path(db_a).stat().st_mtime_ns
    backup = tmp_path / "a_backup.db"
    _create_canonical_games_db(backup, [("g-999", "square8", 2, "completed")])
    os.utime(backup, ns=(stamp_ns, stamp_ns - 5_000_000_000))
    backup.replace(db_a)
    assert cache.needs_export([db_a, db_b], str(output_path), "square8", 2) is True

    # Re-record, then verify uncheckpointed WAL write (same main DB mtime & row count) invalidates
    writer = sqlite3.connect(db_a)
    try:
        assert writer.execute("PRAGMA journal_mode=wal").fetchone()[0] == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.commit()
        cache.record_export(
            db_paths=[db_a, db_b],
            output_path=str(output_path),
            board_type="square8",
            num_players=2,
        )
        assert cache.needs_export([db_a, db_b], str(output_path), "square8", 2) is False

        main_stamp_ns = Path(db_a).stat().st_mtime_ns
        writer.execute("UPDATE games SET game_id = 'g-updated'")
        writer.commit()
        assert Path(db_a).stat().st_mtime_ns == main_stamp_ns
        assert Path(f"{db_a}-wal").stat().st_size > 0
        assert cache.needs_export([db_a, db_b], str(output_path), "square8", 2) is True
    finally:
        writer.close()

    # 4. Missing cached DB on disk must invalidate cache
    cache.record_export(
        db_paths=[db_a, db_b],
        output_path=str(output_path),
        board_type="square8",
        num_players=2,
    )
    assert cache.needs_export([db_a, db_b], str(output_path), "square8", 2) is False
    Path(db_b).unlink()
    assert cache.needs_export([db_a, db_b], str(output_path), "square8", 2) is True


def test_merge_npz_files_rejects_incompatible_board_and_encoding_metadata(
    tmp_path: Path,
) -> None:
    """merge_npz_files must refuse to silently merge shards from different boards or encodings."""
    existing = _write_checked_npz(
        tmp_path / "existing.npz",
        board_type="square8",
        policy_encoding="board_aware",
    )
    wrong_board = _write_checked_npz(
        tmp_path / "wrong_board.npz",
        board_type="hex8",
        policy_encoding="board_aware",
    )
    wrong_encoding = _write_checked_npz(
        tmp_path / "wrong_encoding.npz",
        board_type="square8",
        policy_encoding="legacy_max_n",
    )
    out = tmp_path / "merged.npz"

    with pytest.raises(ValueError, match="board_type"):
        merge_npz_files(existing, wrong_board, out)
    assert not out.exists()

    with pytest.raises(ValueError, match="policy_encoding"):
        merge_npz_files(existing, wrong_encoding, out)
    assert not out.exists()

    # Negative control: matching metadata still merges cleanly
    compatible = _write_checked_npz(
        tmp_path / "compatible.npz",
        board_type="square8",
        policy_encoding="board_aware",
        rows=3,
    )
    total, added = merge_npz_files(existing, compatible, out)
    assert (total, added) == (5, 3)
    assert out.exists()


def test_record_export_does_not_store_empty_game_ids_on_unreadable_db(
    tmp_path: Path,
) -> None:
    """If game ID tracking fails during record_export, delta must fall back to full export."""
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    try:
        conn.execute("CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER)")
        conn.execute("INSERT INTO games VALUES ('g-1', 'square8', 2)")
        conn.commit()
    finally:
        conn.close()

    output_path = tmp_path / "out.npz"
    output_path.write_bytes(b"v1")

    cache = ExportCache(tmp_path / "cache")
    cache.record_export(
        db_paths=[str(broken_db)],
        output_path=str(output_path),
        board_type="square8",
        num_players=2,
        require_completed=True,
        samples_exported=10,
        games_exported=1,
    )

    info = cache.get_cache_info(
        str(output_path),
        board_type="square8",
        num_players=2,
        require_completed=True,
    )
    assert info is not None
    assert info["exported_game_ids"] is None

    delta = cache.get_delta_info(
        db_paths=[str(broken_db)],
        output_path=str(output_path),
        board_type="square8",
        num_players=2,
        require_completed=True,
    )
    assert delta["needs_full_export"] is True


def test_symlinked_wal_db_writes_invalidate_both_guarded_and_unguarded_export_cache(
    tmp_path: Path,
) -> None:
    """Uncheckpointed writes to real.db-wal must invalidate cache entries keyed through alias.db -> real.db."""
    target_dir = tmp_path / "target"
    link_dir = tmp_path / "link"
    target_dir.mkdir()
    link_dir.mkdir()

    real_db = _create_canonical_games_db(
        target_dir / "real.db",
        [("g-1", "square8", 2, "completed")],
    )
    alias = link_dir / "alias.db"
    alias.symlink_to(real_db)

    output_path = tmp_path / "out.npz"
    output_path.write_bytes(b"v1")
    cache = ExportCache(tmp_path / "cache")
    ctx = {"board_type": "square8", "num_players": 2}

    writer = sqlite3.connect(real_db)
    try:
        assert writer.execute("PRAGMA journal_mode=wal").fetchone()[0] == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.commit()

        before_identity = cache.capture_sources([str(alias)])
        assert before_identity != ""

        cache.record_export(
            db_paths=[str(alias)],
            output_path=str(output_path),
            board_type="square8",
            num_players=2,
            export_context=ctx,
            source_snapshot=before_identity,
        )
        assert cache.needs_export([str(alias)], str(output_path), "square8", 2, export_context=ctx) is False
        assert cache.needs_export([str(alias)], str(output_path), "square8", 2) is False

        main_stamp_ns = Path(real_db).stat().st_mtime_ns
        writer.execute("UPDATE games SET game_id = 'g-updated'")
        writer.commit()
        assert Path(real_db).stat().st_mtime_ns == main_stamp_ns
        assert Path(f"{real_db}-wal").stat().st_size > 0
        assert not Path(f"{alias}-wal").exists()

        assert cache.capture_sources([str(alias)]) != before_identity
        assert cache.needs_export([str(alias)], str(output_path), "square8", 2, export_context=ctx) is True
        assert cache.needs_export([str(alias)], str(output_path), "square8", 2) is True
    finally:
        writer.close()


def test_capture_sources_and_db_stats_reject_directory_paths(tmp_path: Path) -> None:
    """Directory paths must not produce a verifiable source_identity or exists=True db stats."""
    from app.training.export_cache import _get_db_stats

    assert ExportCache.capture_sources([str(tmp_path)]) == ""
    assert _get_db_stats(str(tmp_path)) == {"exists": False}


def test_broken_symlink_wal_sidecar_fails_closed(tmp_path: Path) -> None:
    """A broken-symlink -wal sidecar must fail closed in capture_sources and needs_export."""
    db_path = _create_canonical_games_db(
        tmp_path / "games.db",
        [("g-1", "square8", 2, "completed")],
    )
    output_path = tmp_path / "out.npz"
    output_path.write_bytes(b"v1")
    cache = ExportCache(tmp_path / "cache")

    Path(f"{db_path}-wal").symlink_to(tmp_path / "missing-target-wal")

    assert cache.capture_sources([str(db_path)]) == ""
    cache.record_export(
        db_paths=[str(db_path)],
        output_path=str(output_path),
        board_type="square8",
        num_players=2,
    )
    assert cache.needs_export([str(db_path)], str(output_path), "square8", 2) is True

