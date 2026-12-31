"""Regression tests for canonical model protection in scripts/prune_models.py."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

from scripts import prune_models


def _create_unified_elo_db(db_path: Path, rows: list[tuple[object, ...]]) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                games_played INTEGER,
                wins INTEGER,
                losses INTEGER,
                draws INTEGER,
                last_update REAL
            )
            """
        )
        conn.executemany(
            "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def test_prune_models_protects_best_model_per_config_using_participant_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = tmp_path / "models"
    archive_dir = models_dir / "archive"
    models_dir.mkdir()

    hex_best = models_dir / "hex8_2p_best.pth"
    hex_weak = models_dir / "hex8_2p_weak.pth"
    sq_best = models_dir / "square8_2p_best.pth"
    sq_weak = models_dir / "square8_2p_weak.pth"
    for p in (hex_best, hex_weak, sq_best, sq_weak):
        p.write_bytes(b"temp-model-bytes")

    elo_db = tmp_path / "unified_elo.db"
    _create_unified_elo_db(
        elo_db,
        [
            # Bare participant_id without .pth extension (must resolve to hex8_2p_best.pth)
            ("hex8_2p_best", "hex8", 2, 1380.0, 40, 20, 20, 0, 1700000000.0),
            ("nn:models/hex8_2p_weak.pth", "hex8", 2, 1200.0, 40, 10, 30, 0, 1700000000.0),
            # Non-model baseline & deleted model must not shadow the best existing model file
            ("heuristic", "square8", 2, 1800.0, 50, 40, 10, 0, 1700000000.0),
            ("nn:models/deleted_best.pth", "square8", 2, 1750.0, 50, 38, 12, 0, 1700000000.0),
            ("nn:models/square8_2p_best.pth", "square8", 2, 1390.0, 40, 21, 19, 0, 1700000000.0),
            ("square8_2p_weak", "square8", 2, 1150.0, 40, 8, 32, 0, 1700000000.0),
        ],
    )

    monkeypatch.setattr(prune_models, "MODELS_DIR", models_dir)
    monkeypatch.setattr(prune_models, "ARCHIVE_DIR", archive_dir)
    monkeypatch.setattr(prune_models, "ELO_DB_PATH", elo_db)

    canonical = prune_models.get_canonical_models()
    assert "hex8_2p_best.pth" in canonical
    assert "square8_2p_best.pth" in canonical
    assert "hex8_2p_weak.pth" not in canonical
    assert "square8_2p_weak.pth" not in canonical

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prune_models.py",
            "--min-elo",
            "1400",
            "--min-games",
            "30",
            "--min-age-days",
            "0",
            "--force",
        ],
    )
    rc = prune_models.main()
    assert rc == 0
    assert hex_best.exists()
    assert sq_best.exists()
    assert not hex_weak.exists()
    assert not sq_weak.exists()


def test_prune_models_refuses_pruning_when_canonical_query_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    models_dir = tmp_path / "models"
    archive_dir = models_dir / "archive"
    models_dir.mkdir()
    candidate = models_dir / "hex8_candidate.pth"
    candidate.write_bytes(b"temp-model-bytes")

    broken_db = tmp_path / "broken_elo.db"
    conn = sqlite3.connect(broken_db)
    try:
        conn.execute("CREATE TABLE elo_ratings (wrong_col TEXT)")
        conn.commit()
    finally:
        conn.close()

    monkeypatch.setattr(prune_models, "MODELS_DIR", models_dir)
    monkeypatch.setattr(prune_models, "ARCHIVE_DIR", archive_dir)
    monkeypatch.setattr(prune_models, "ELO_DB_PATH", broken_db)

    with pytest.raises(sqlite3.OperationalError):
        prune_models.get_canonical_models()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prune_models.py",
            "--min-elo",
            "1600",
            "--min-games",
            "0",
            "--min-age-days",
            "0",
            "--force",
        ],
    )
    rc = prune_models.main()
    captured = capsys.readouterr()
    assert rc == 1
    assert "canonical" in captured.err.lower() or "elo" in captured.err.lower()
    assert candidate.exists(), "Failed canonical query must prune nothing"


def test_prune_models_refuses_pruning_on_empty_db_with_pending_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    models_dir = tmp_path / "models"
    archive_dir = models_dir / "archive"
    models_dir.mkdir()
    candidate = models_dir / "hex8_candidate.pth"
    candidate.write_bytes(b"temp-model-bytes")

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-prune-canonical-wal")

    monkeypatch.setattr(prune_models, "MODELS_DIR", models_dir)
    monkeypatch.setattr(prune_models, "ARCHIVE_DIR", archive_dir)
    monkeypatch.setattr(prune_models, "ELO_DB_PATH", empty_db)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prune_models.py",
            "--min-elo",
            "1600",
            "--min-games",
            "0",
            "--min-age-days",
            "0",
            "--force",
        ],
    )
    rc = prune_models.main()
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.err.strip()
    assert candidate.exists(), "Unreadable Elo DB must prune nothing"
    assert wal.exists() and wal.read_bytes() == b"pending-prune-canonical-wal"
