"""Regression tests for read-only/closing SQLite handles in dashboard/analysis scripts."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    analyze_surprise_metric,
    dashboard,
    generate_opening_book,
    validate_models,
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


def test_dashboard_reads_valid_games_and_preserves_pending_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)
    db_path = games_dir / "selfplay.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE games (board_type TEXT, num_players INTEGER)")
    conn.executemany(
        "INSERT INTO games VALUES (?, ?)",
        [("hex8", 2), ("hex8", 2), ("square8", 2)],
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, dashboard)
    monkeypatch.setattr(dashboard, "AI_SERVICE_ROOT", tmp_path)

    counts = dashboard.get_game_counts()
    assert counts == {"hex8_2p": 2, "square8_2p": 1}
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control: empty DB beside pending -wal preserves -wal and returns {}
    empty_root = tmp_path / "empty_root"
    empty_games_dir = empty_root / "data" / "games"
    empty_games_dir.mkdir(parents=True)
    empty_db = empty_games_dir / "selfplay.db"
    empty_db.write_bytes(b"")
    wal = empty_games_dir / "selfplay.db-wal"
    wal.write_bytes(b"pending-dashboard-wal")

    monkeypatch.setattr(dashboard, "AI_SERVICE_ROOT", empty_root)
    assert dashboard.get_game_counts() == {}
    assert wal.exists() and wal.read_bytes() == b"pending-dashboard-wal"


def test_validate_models_update_elo_database_dry_run_apply_and_error_closing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "elo.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE elo_ratings (participant_id TEXT, rating REAL)")
    conn.execute("CREATE TABLE match_history (model_a_id TEXT, model_b_id TEXT)")
    conn.execute("CREATE TABLE rating_history (participant_id TEXT, rating REAL)")
    conn.executemany(
        "INSERT INTO elo_ratings VALUES (?, ?)",
        [("bad_model", 1200.0), ("good_model", 1600.0)],
    )
    conn.execute("INSERT INTO match_history VALUES ('bad_model', 'good_model')")
    conn.execute("INSERT INTO rating_history VALUES ('bad_model', 1200.0)")
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, validate_models)

    # Dry-run counts matching entry without deleting
    dry_count = validate_models.update_elo_database(
        db_path, [Path("models/bad_model.pth")], dry_run=True
    )
    assert dry_count == 1
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Apply deletes exact matching entry and keeps good_model
    apply_count = validate_models.update_elo_database(
        db_path, [Path("models/bad_model.pth")], dry_run=False
    )
    assert apply_count == 1
    assert len(opened) == 2 and opened[1].closed_by_caller

    check_conn = sqlite3.connect(db_path)
    remaining = [r[0] for r in check_conn.execute("SELECT participant_id FROM elo_ratings").fetchall()]
    check_conn.close()
    assert remaining == ["good_model"]

    # Negative control 1: schema error closes connection instead of leaking
    opened.clear()
    with pytest.raises(sqlite3.Error):
        validate_models.update_elo_database(broken_db, [Path("m.pth")], dry_run=True)
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal on dry_run=True
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-validate-elo-wal")

    with pytest.raises(sqlite3.OperationalError):
        validate_models.update_elo_database(empty_db, [Path("m.pth")], dry_run=True)
    assert wal.exists() and wal.read_bytes() == b"pending-validate-elo-wal"


def test_analyze_surprise_metric_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Positive control: valid DB with 0 move_probs returns clean dict and closes conn
    valid_db = tmp_path / "surprise.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE games (game_id TEXT, game_status TEXT, winner INTEGER)")
    conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, turn_number INTEGER, player INTEGER, move_type TEXT, move_json TEXT, move_probs TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1', 'completed', 1)")
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, analyze_surprise_metric)
    res = analyze_surprise_metric.analyze_database(str(valid_db), sample_size=5)
    assert res == {"error": "No games with move probabilities found"}
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: broken schema closes connection
    opened.clear()
    with pytest.raises(sqlite3.Error):
        analyze_surprise_metric.analyze_database(str(broken_db), sample_size=5)
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-surprise-wal")

    with pytest.raises(sqlite3.OperationalError):
        analyze_surprise_metric.analyze_database(str(empty_db), sample_size=5)
    assert wal.exists() and wal.read_bytes() == b"pending-surprise-wal"


def test_generate_opening_book_reads_valid_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    valid_db = tmp_path / "openings.db"
    moves_json = json.dumps(["a1", "b2", "c3"])
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER, status TEXT, winner INTEGER, moves_json TEXT, player_elos TEXT)"
    )
    conn.executemany(
        "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("g1", "hex8", 2, "completed", 0, moves_json, json.dumps([1650.0, 1600.0])),
            ("g2", "hex8", 2, "completed", 0, moves_json, json.dumps([1620.0, 1580.0])),
            ("g3", "hex8", 2, "completed", 1, moves_json, json.dumps([1400.0, 1400.0])),
        ],
    )
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, generate_opening_book)

    games = generate_opening_book.extract_games_from_db(str(valid_db), "hex8", 2, min_elo=1500.0)
    assert len(games) == 2
    assert games[0]["moves"] == ["a1", "b2", "c3"]

    book = generate_opening_book.extract_opening_sequences(
        str(valid_db), board_type="hex8", num_players=2, max_depth=2, min_games=2, min_win_rate=0.55
    )
    assert "a1" in book
    assert book["a1"]["games"] == 3
    assert len(opened) == 2 and all(c.closed_by_caller for c in opened)

    # Negative control 1: schema error in extract_opening_sequences closes connection
    opened.clear()
    with pytest.raises(sqlite3.Error):
        generate_opening_book.extract_opening_sequences(str(broken_db), board_type="hex8", num_players=2)
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-opening-book-wal")

    with pytest.raises(sqlite3.OperationalError):
        generate_opening_book.extract_games_from_db(str(empty_db), "hex8", 2)
    with pytest.raises(sqlite3.OperationalError):
        generate_opening_book.extract_opening_sequences(str(empty_db), board_type="hex8", num_players=2)
    assert wal.exists() and wal.read_bytes() == b"pending-opening-book-wal"

    # Multi-DB main(): empty DB sorted before valid DB still processes valid DB, warns, and returns 1
    out_book = tmp_path / "book.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_opening_book.py",
            "--db",
            str(empty_db),
            str(valid_db),
            "--board",
            "hex8",
            "--players",
            "2",
            "--min-games",
            "1",
            "--min-elo",
            "1500",
            "--output",
            str(out_book),
        ],
    )
    rc = generate_opening_book.main()
    assert rc == 1
    captured = capsys.readouterr()
    assert str(empty_db) in captured.err
    assert out_book.exists()
    saved = json.loads(out_book.read_text(encoding="utf-8"))
    assert saved["total_games"] == 2
    assert wal.exists() and wal.read_bytes() == b"pending-opening-book-wal"
