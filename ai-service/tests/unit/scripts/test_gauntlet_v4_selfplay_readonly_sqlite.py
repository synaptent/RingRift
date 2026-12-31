"""Regression tests for read-only SQLite opens and WAL preservation in gauntlet/v4/selfplay scripts."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import evaluate_v4_models, run_targeted_gauntlet, trigger_priority_selfplay


def _make_empty_db_with_wal(path: Path) -> tuple[Path, Path, bytes]:
    path.write_bytes(b"")
    wal = Path(f"{path}-wal")
    payload = b"UNCOMMITTED-WAL-DATA-PRESERVE" * 8
    wal.write_bytes(payload)
    return path, wal, payload


def test_run_targeted_gauntlet_preserves_wal_and_returns_low_game_models(tmp_path: Path) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "empty_elo.db")
    with pytest.raises(sqlite3.OperationalError):
        run_targeted_gauntlet.get_low_game_models(empty_db, "hex8_2p", max_games=20)
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: returns active models with games_played < max_games ordered ASC
    valid_db = tmp_path / "valid_elo.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                games_played INTEGER,
                archived_at REAL
            )
            """
        )
        conn.execute("INSERT INTO elo_ratings VALUES ('m_low', 'hex8', 2, 1400.0, 5, NULL)")
        conn.execute("INSERT INTO elo_ratings VALUES ('m_mid', 'hex8', 2, 1450.0, 12, 0)")
        conn.execute("INSERT INTO elo_ratings VALUES ('m_arch', 'hex8', 2, 1300.0, 3, 1700000000)")
        conn.execute("INSERT INTO elo_ratings VALUES ('m_high', 'hex8', 2, 1600.0, 30, NULL)")
        conn.commit()

    rows = run_targeted_gauntlet.get_low_game_models(valid_db, "hex8_2p", max_games=20)
    assert [r["participant_id"] for r in rows] == ["m_low", "m_mid"]
    assert [r["games_played"] for r in rows] == [5, 12]


def test_evaluate_v4_models_preserves_wal_and_returns_evaluated_models(tmp_path: Path) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "empty_v4.db")
    assert evaluate_v4_models.get_evaluated_models(SimpleNamespace(db_path=empty_db)) == set()
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: returns only participants with games_played > 0
    valid_db = tmp_path / "valid_v4.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute("CREATE TABLE elo_ratings (participant_id TEXT, games_played INTEGER)")
        conn.execute("INSERT INTO elo_ratings VALUES ('v4_a', 10)")
        conn.execute("INSERT INTO elo_ratings VALUES ('v4_zero', 0)")
        conn.commit()

    evaluated = evaluate_v4_models.get_evaluated_models(SimpleNamespace(db_path=valid_db))
    assert evaluated == {"v4_a"}


def test_trigger_priority_selfplay_preserves_wal_and_reports_valid_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    _empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(games_dir / "canonical_hex8_2p.db")
    err_status = trigger_priority_selfplay.check_database_status("hex8_2p")
    assert err_status["status"].startswith("ERROR:")
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: valid canonical DB reports exact game counts and SPARSE status
    valid_db = games_dir / "canonical_square8_2p.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, game_status TEXT)")
        conn.execute("INSERT INTO games VALUES ('g-1', 'completed')")
        conn.execute("INSERT INTO games VALUES ('g-2', 'active')")
        conn.commit()

    ok_status = trigger_priority_selfplay.check_database_status("square8_2p")
    assert ok_status["game_count"] == 2
    assert ok_status["completed_games"] == 1
    assert ok_status["status"] == "SPARSE"
