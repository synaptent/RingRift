"""Tests that external-DB readers open SQLite read-only without mutating WAL sidecars."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest


def _make_empty_db_with_pending_wal(db_path: Path) -> tuple[Path, bytes]:
    """Create a 0-byte DB file beside a non-empty -wal sidecar (interrupted copy/sync)."""
    db_path.write_bytes(b"")
    wal_path = Path(f"{db_path}-wal")
    wal_bytes = b"pending-wal-frame-data" * 16
    wal_path.write_bytes(wal_bytes)
    return wal_path, wal_bytes


def test_adversarial_replay_reader_preserves_pending_wal_on_empty_db(tmp_path: Path) -> None:
    """_generate_replay_based must not open an empty DB read-write and wipe its -wal sidecar."""
    from app.training.adversarial_positions import AdversarialConfig, AdversarialGenerator

    db_path = tmp_path / "games.db"
    wal_path, wal_bytes = _make_empty_db_with_pending_wal(db_path)

    gen = AdversarialGenerator(
        config=AdversarialConfig(min_game_length=1),
        game_db_path=db_path,
    )
    gen._generate_replay_based(count=1, board_type="square8", num_players=2)

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_cluster_model_enumerator_preserves_pending_wal_on_empty_elo_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_load_evaluation_status_sync must not open an empty Elo DB read-write and wipe its -wal."""
    from app.distributed.cluster_model_enumerator import ClusterModelEnumerator

    elo_db = tmp_path / "unified_elo.db"
    wal_path, wal_bytes = _make_empty_db_with_pending_wal(elo_db)
    monkeypatch.setenv("RINGRIFT_ELO_DB", str(elo_db))

    enumerator = ClusterModelEnumerator()
    enumerator._load_evaluation_status_sync([])

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_cluster_model_enumerator_reads_closed_wal_elo_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_load_evaluation_status_sync reads a closed WAL Elo DB cleanly via open_readonly_sqlite."""
    from app.distributed.cluster_model_enumerator import ClusterModelEnumerator, ModelInfo

    elo_db = tmp_path / "unified_elo.db"
    conn = sqlite3.connect(str(elo_db))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "CREATE TABLE ratings (participant_id TEXT, elo REAL, games_played INTEGER, last_updated TEXT)"
    )
    conn.execute(
        "INSERT INTO ratings VALUES (?, ?, ?, ?)",
        ("abc123:gumbel_mcts:square8_2p", 1850.0, 20, "2026-12-31T12:00:00"),
    )
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{elo_db}{suffix}")
        if sidecar.exists():
            sidecar.unlink()

    monkeypatch.setenv("RINGRIFT_ELO_DB", str(elo_db))
    model = ModelInfo(
        model_path="models/canonical_square8_2p.pth",
        model_hash="abc123",
        model_type="nn",
        board_type="square8",
        num_players=2,
    )

    enumerator = ClusterModelEnumerator()
    enumerator._load_evaluation_status_sync([model])

    assert len(model.evaluations) == 1
    assert model.evaluations[0].elo_rating == 1850.0
