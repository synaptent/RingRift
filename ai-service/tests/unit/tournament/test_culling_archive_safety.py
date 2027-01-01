"""Tests for collision-safe archival, active symlink-target protection, and
DB-commit rollback in ModelCullingController and HierarchicalCompositeCuller.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.tournament.composite_culling import HierarchicalCullingController
from app.tournament.model_culling import ModelCullingController, ModelInfo


def _init_elo_db(db_path: Path, rows: list[tuple[str, str, int]]) -> None:
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL DEFAULT 1400.0,
                games_played INTEGER DEFAULT 30,
                archived_at REAL,
                archive_reason TEXT,
                PRIMARY KEY (participant_id, board_type, num_players)
            )
            """
        )
        for pid, board, np in rows:
            conn.execute(
                "INSERT INTO elo_ratings (participant_id, board_type, num_players) VALUES (?, ?, ?)",
                (pid, board, np),
            )
        conn.commit()


def test_model_culling_archive_does_not_overwrite_existing_archive(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    elo_db = tmp_path / "unified_elo.db"
    _init_elo_db(elo_db, [("weak_model", "hex8", 2)])

    archive_dir = models_dir / "archived" / "hex8_2p"
    archive_dir.mkdir(parents=True)
    earlier = archive_dir / "weak_model.pth"
    earlier.write_bytes(b"EARLIER_ARCHIVE")

    live = models_dir / "weak_model.pth"
    live.write_bytes(b"NEWER_ARCHIVE")

    controller = ModelCullingController(elo_db_path=elo_db, model_dir=models_dir)
    info = ModelInfo(
        model_id="weak_model",
        filename="weak_model.pth",
        elo=1300.0,
        games_played=30,
        config_key="hex8_2p",
    )
    assert controller._archive_model(info, "hex8_2p") is True

    assert not live.exists()
    archived_files = sorted(archive_dir.glob("weak_model*.pth"))
    assert len(archived_files) == 2
    assert {f.read_bytes() for f in archived_files} == {b"EARLIER_ARCHIVE", b"NEWER_ARCHIVE"}


def test_model_culling_refuses_to_archive_active_canonical_or_best_symlink_target(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    elo_db = tmp_path / "unified_elo.db"
    _init_elo_db(elo_db, [("candidate_42", "hex8", 2)])

    target_model = models_dir / "candidate_42.pth"
    target_model.write_bytes(b"ACTIVE_PRODUCTION_WEIGHTS")
    canonical_link = models_dir / "canonical_hex8_2p.pth"
    canonical_link.symlink_to(target_model.name)

    controller = ModelCullingController(elo_db_path=elo_db, model_dir=models_dir)
    info = ModelInfo(
        model_id="candidate_42",
        filename="candidate_42.pth",
        elo=1300.0,
        games_played=30,
        config_key="hex8_2p",
    )

    assert controller._archive_model(info, "hex8_2p") is False
    assert target_model.exists()
    assert canonical_link.resolve() == target_model.resolve()
    with closing(sqlite3.connect(str(elo_db))) as conn:
        archived_at = conn.execute(
            "SELECT archived_at FROM elo_ratings WHERE participant_id = 'candidate_42'"
        ).fetchone()[0]
    assert archived_at is None


def test_composite_culling_same_second_archive_avoids_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    archive_dir = models_dir / "archived"
    archive_dir.mkdir()
    earlier = archive_dir / "weak_nn_1700000000.pth"
    earlier.write_bytes(b"OLD_SAME_SECOND")

    live = models_dir / "weak_nn.pth"
    live.write_bytes(b"NEW_SAME_SECOND")

    elo_db = tmp_path / "unified_elo.db"
    _init_elo_db(elo_db, [("weak_nn:gumbel_mcts:d2", "square8", 2)])

    conn = sqlite3.connect(str(elo_db))
    elo_service = MagicMock()
    elo_service._get_connection.return_value = conn
    elo_service.get_rating.return_value = None

    monkeypatch.setattr("app.tournament.composite_culling.time.time", lambda: 1700000000.0)
    culler = HierarchicalCullingController(
        board_type="square8",
        num_players=2,
        model_dir=models_dir,
    )
    culler.elo_service = elo_service
    try:
        culler._execute_culling(["weak_nn:gumbel_mcts:d2"], culled_nn_ids={"weak_nn"})
    finally:
        conn.close()

    assert not live.exists()
    archived_files = sorted(archive_dir.glob("weak_nn_1700000000*.pth"))
    assert len(archived_files) == 2
    assert {f.read_bytes() for f in archived_files} == {b"OLD_SAME_SECOND", b"NEW_SAME_SECOND"}


def test_composite_culling_rolls_back_moved_files_when_db_commit_fails(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    live = models_dir / "weak_nn.pth"
    live.write_bytes(b"LIVE_MODEL_BYTES")

    elo_db = tmp_path / "unified_elo.db"
    _init_elo_db(elo_db, [("weak_nn:gumbel_mcts:d2", "square8", 2)])

    real_conn = sqlite3.connect(str(elo_db))

    class _FailingCommitConn:
        def execute(self, *args, **kwargs):
            return real_conn.execute(*args, **kwargs)

        def commit(self):
            raise sqlite3.OperationalError("database is locked")

        def rollback(self):
            return real_conn.rollback()

    elo_service = MagicMock()
    elo_service._get_connection.return_value = _FailingCommitConn()
    elo_service.get_rating.return_value = None

    culler = HierarchicalCullingController(
        board_type="square8",
        num_players=2,
        model_dir=models_dir,
    )
    culler.elo_service = elo_service
    try:
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            culler._execute_culling(["weak_nn:gumbel_mcts:d2"], culled_nn_ids={"weak_nn"})
    finally:
        real_conn.close()

    # Moved file must be rolled back to its live location
    assert live.exists()
    assert live.read_bytes() == b"LIVE_MODEL_BYTES"
    assert list((models_dir / "archived").glob("weak_nn*.pth")) == []


def test_composite_culling_protects_active_canonical_or_best_symlink_target(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    live = models_dir / "nn_v7.pth"
    live.write_bytes(b"ACTIVE_BEST_WEIGHTS")
    best_link = models_dir / "ringrift_best_square8_2p.pth"
    best_link.symlink_to(live.name)

    elo_db = tmp_path / "unified_elo.db"
    _init_elo_db(elo_db, [("nn_v7:gumbel_mcts:d2", "square8", 2)])

    conn = sqlite3.connect(str(elo_db))
    elo_service = MagicMock()
    elo_service._get_connection.return_value = conn
    elo_service.get_rating.return_value = None

    culler = HierarchicalCullingController(
        board_type="square8",
        num_players=2,
        model_dir=models_dir,
    )
    culler.elo_service = elo_service
    try:
        culler._execute_culling(["nn_v7:gumbel_mcts:d2"], culled_nn_ids={"nn_v7"})
    finally:
        conn.close()

    assert live.exists()
    assert best_link.resolve() == live.resolve()
    with closing(sqlite3.connect(str(elo_db))) as verify_conn:
        archived_at = verify_conn.execute(
            "SELECT archived_at FROM elo_ratings WHERE participant_id = 'nn_v7:gumbel_mcts:d2'"
        ).fetchone()[0]
    assert archived_at is None
