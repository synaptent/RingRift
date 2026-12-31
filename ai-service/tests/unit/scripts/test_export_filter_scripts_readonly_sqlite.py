"""Regression tests for read-only/closing SQLite handles in export/filter scripts."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    auto_export_training_data,
    export_jsonl_db_to_npz,
    filter_training_data,
    scheduled_npz_export,
)


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch, *modules: Any) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    for mod in (*modules, sqlite_utils):
        if hasattr(mod, "sqlite3"):
            monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_auto_export_count_available_games_counts_valid_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Positive control 1: DB with excluded_from_training column
    db_with_excl = tmp_path / "with_excl.db"
    with sqlite3.connect(db_with_excl) as conn:
        conn.execute(
            "CREATE TABLE games (game_id TEXT, game_status TEXT, excluded_from_training INTEGER)"
        )
        conn.executemany(
            "INSERT INTO games VALUES (?, ?, ?)",
            [
                ("g1", "completed", 0),
                ("g2", "completed", 0),
                ("g3", "completed", 1),
                ("g4", "in_progress", 0),
            ],
        )

    # Positive control 2: legacy DB without excluded_from_training column
    db_legacy = tmp_path / "legacy.db"
    with sqlite3.connect(db_legacy) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT, game_status TEXT)")
        conn.executemany(
            "INSERT INTO games VALUES (?, ?)",
            [
                ("l1", "completed"),
                ("l2", "completed"),
                ("l3", "completed"),
                ("l4", "abandoned"),
            ],
        )

    # Negative control: empty DB beside pending -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-auto-export-wal")

    opened = _install_tracker(monkeypatch, auto_export_training_data)
    with caplog.at_level("WARNING"):
        count = auto_export_training_data.count_available_games([db_with_excl, db_legacy, empty_db])

    assert count == 5
    assert wal.exists() and wal.read_bytes() == b"pending-auto-export-wal"
    assert any("Error counting games" in rec.message for rec in caplog.records)
    assert len(opened) >= 2
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection in count_available_games"


def test_scheduled_npz_export_find_databases_selects_valid_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Positive control: valid DB with >10 matching completed games
    valid_dir = tmp_path / "selfplay_repository" / "raw" / "run_valid"
    valid_dir.mkdir(parents=True)
    valid_db = valid_dir / "jsonl_aggregated.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            "CREATE TABLE games (board_type TEXT, num_players INTEGER, game_status TEXT, total_moves INTEGER)"
        )
        conn.executemany(
            "INSERT INTO games VALUES (?, ?, ?, ?)",
            [("hex8", 2, "completed", 12)] * 12 + [("hex8", 2, "completed", 3)] * 5,
        )

    # Positive control: valid DB with <=10 matching games must not be selected
    small_dir = tmp_path / "selfplay_repository" / "raw" / "run_small"
    small_dir.mkdir(parents=True)
    small_db = small_dir / "jsonl_aggregated.db"
    with sqlite3.connect(small_db) as conn:
        conn.execute(
            "CREATE TABLE games (board_type TEXT, num_players INTEGER, game_status TEXT, total_moves INTEGER)"
        )
        conn.executemany("INSERT INTO games VALUES (?, ?, ?, ?)", [("hex8", 2, "completed", 12)] * 5)

    # Negative controls: missing table + empty DB beside pending -wal
    raw_dir = tmp_path / "selfplay_repository" / "raw" / "run1"
    raw_dir.mkdir(parents=True)
    broken_db = raw_dir / "jsonl_aggregated.db"
    with sqlite3.connect(broken_db) as conn:
        conn.execute("CREATE TABLE other (id INTEGER)")

    raw_dir2 = tmp_path / "selfplay_repository" / "raw" / "run2"
    raw_dir2.mkdir(parents=True)
    empty_db = raw_dir2 / "jsonl_aggregated.db"
    empty_db.write_bytes(b"")
    wal = raw_dir2 / "jsonl_aggregated.db-wal"
    wal.write_bytes(b"pending-sched-wal")

    monkeypatch.setattr(scheduled_npz_export, "OWC_DATA_PATH", tmp_path)
    exporter = scheduled_npz_export.ScheduledExportDaemon(output_dir=tmp_path / "out")

    opened = _install_tracker(monkeypatch, scheduled_npz_export)
    dbs = exporter._find_databases("hex8", 2)
    assert dbs == [valid_db]
    assert wal.exists() and wal.read_bytes() == b"pending-sched-wal"
    assert len(opened) >= 3
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection in _find_databases"


def test_filter_training_data_get_elo_ratings_reads_valid_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Positive control: valid Elo DB returns ratings >= 5 games with unprefixed aliases
    valid_db = tmp_path / "elo_valid.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            "CREATE TABLE elo_ratings (participant_id TEXT, rating REAL, games_played INTEGER)"
        )
        conn.executemany(
            "INSERT INTO elo_ratings VALUES (?, ?, ?)",
            [
                ("nn:models/model_a.pth", 1620.5, 12),
                ("heuristic_v1", 1410.0, 8),
                ("underplayed", 1700.0, 4),
            ],
        )

    opened = _install_tracker(monkeypatch, filter_training_data)
    monkeypatch.setattr(filter_training_data, "ELO_DB_PATH", valid_db)
    ratings = filter_training_data.get_elo_ratings()
    assert ratings == {
        "nn:models/model_a.pth": 1620.5,
        "models/model_a.pth": 1620.5,
        "model_a.pth": 1620.5,
        "heuristic_v1": 1410.0,
    }
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control: empty DB beside pending -wal preserves -wal and reports DB error
    empty_db = tmp_path / "elo.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "elo.db-wal"
    wal.write_bytes(b"pending-filter-elo-wal")

    monkeypatch.setattr(filter_training_data, "ELO_DB_PATH", empty_db)
    empty_ratings = filter_training_data.get_elo_ratings()
    assert empty_ratings == {}
    assert "Database error:" in capsys.readouterr().out
    assert wal.exists() and wal.read_bytes() == b"pending-filter-elo-wal"


def test_export_jsonl_db_to_npz_reads_valid_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Positive control: valid DB with correct (db_path, board_type, num_players, output_path) order
    valid_db = tmp_path / "valid_jsonl.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            "CREATE TABLE games (board_type TEXT, num_players INTEGER, game_status TEXT, metadata_json TEXT, winner INTEGER)"
        )
        conn.execute(
            "INSERT INTO games VALUES (?, ?, ?, ?, ?)",
            ("hex8", 2, "completed", '{"moves": []}', 1),
        )

    opened = _install_tracker(monkeypatch, export_jsonl_db_to_npz)
    exported = export_jsonl_db_to_npz.export_database(
        str(valid_db),
        "hex8",
        2,
        str(tmp_path / "valid_out.npz"),
    )
    assert exported == 0
    assert len(opened) == 1
    assert opened[0].closed_by_caller, "Leaked SQLite connection on valid export_database"

    # Negative control 1: schema error raises and closes handle
    broken_db = tmp_path / "broken.db"
    with sqlite3.connect(broken_db) as conn:
        conn.execute("CREATE TABLE other (id INTEGER)")

    opened.clear()
    with pytest.raises(sqlite3.Error):
        export_jsonl_db_to_npz.export_database(
            str(broken_db),
            "hex8",
            2,
            str(tmp_path / "out.npz"),
        )
    assert len(opened) == 1
    assert opened[0].closed_by_caller, "Leaked SQLite connection in export_jsonl_db_to_npz"

    # Negative control 2: unreadable empty DB beside pending -wal raises and preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-jsonl-export-wal")

    with pytest.raises(sqlite3.OperationalError):
        export_jsonl_db_to_npz.export_database(
            str(empty_db),
            "hex8",
            2,
            str(tmp_path / "out2.npz"),
        )
    assert wal.exists() and wal.read_bytes() == b"pending-jsonl-export-wal"
