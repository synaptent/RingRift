"""Regression tests for read-only/closing SQLite handles in parity, NNUE, hot-path, and P2P Elo scripts."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    hot_data_path,
    run_multiconfig_nnue_training,
    run_p2p_elo_tournament,
    run_parity_validation,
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


def test_run_parity_validation_preserves_wal_fails_unreadable_and_closes_replay_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Negative control: empty DB beside pending -wal must fail with error and preserve -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-parity-val-wal")

    res = run_parity_validation.validate_database(empty_db)
    assert res["error"] is not None
    assert wal.exists() and wal.read_bytes() == b"pending-parity-val-wal"

    # Positive control: valid DB closes GameReplayDB after validating games
    valid_db = tmp_path / "valid.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
    conn.execute("INSERT INTO games VALUES ('g1')")
    conn.commit()
    conn.close()

    closed_flags: list[bool] = []

    class _FakeReplayDB:
        def __init__(self, path: str) -> None:
            self.path = path
            self.closed = False

        def __enter__(self) -> _FakeReplayDB:
            return self

        def __exit__(self, *exc: object) -> None:
            self.close()

        def close(self) -> None:
            self.closed = True
            closed_flags.append(True)

    monkeypatch.setattr(run_parity_validation, "GameReplayDB", _FakeReplayDB)
    monkeypatch.setattr(
        run_parity_validation,
        "compare_game_with_typescript",
        lambda replay_db, db_path, game_id: None,
    )

    ok_res = run_parity_validation.validate_database(valid_db)
    assert ok_res["error"] is None
    assert ok_res["games_passed"] == 1
    assert closed_flags == [True], "validate_database leaked GameReplayDB without closing it"


def test_run_multiconfig_nnue_training_get_game_count_closes_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games_dir = tmp_path / "games"
    games_dir.mkdir()

    good_db = games_dir / "canonical_hex8_2p.db"
    conn = sqlite3.connect(good_db)
    conn.execute("CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER)")
    conn.execute("INSERT INTO games VALUES ('g1', 'hex8', 2)")
    conn.execute("INSERT INTO games VALUES ('g2', 'hex8', 2)")
    conn.commit()
    conn.close()

    broken_db = games_dir / "canonical_hex8.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    empty_db = games_dir / "hex8_selfplay.db"
    empty_db.write_bytes(b"")
    wal = games_dir / "hex8_selfplay.db-wal"
    wal.write_bytes(b"pending-nnue-count-wal")

    opened = _install_tracker(monkeypatch, run_multiconfig_nnue_training)
    count = run_multiconfig_nnue_training.get_game_count_for_config("hex8", 2, games_dir)
    assert count == 2
    assert wal.exists() and wal.read_bytes() == b"pending-nnue-count-wal"
    assert len(opened) == 2
    assert all(c.closed_by_caller for c in opened)


def test_hot_data_path_count_new_games_closes_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_db = tmp_path / "good.db"
    conn = sqlite3.connect(good_db)
    conn.execute("CREATE TABLE games (game_id TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1')")
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-hot-path-wal")

    cfg = hot_data_path.HotPathConfig(
        board_type="hex8",
        num_players=2,
        data_dir=tmp_path / "data",
        checkpoint_dir=tmp_path / "models",
    )
    trainer = hot_data_path.HotDataPath(cfg)

    opened = _install_tracker(monkeypatch, hot_data_path)
    total = trainer.count_new_games([good_db, broken_db, empty_db])
    assert total == 1
    assert wal.exists() and wal.read_bytes() == b"pending-hot-path-wal"
    assert len(opened) == 2
    assert all(c.closed_by_caller for c in opened)


def test_run_p2p_elo_tournament_closes_handles_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    elo_db = tmp_path / "elo.db"
    tournament = run_p2p_elo_tournament.P2PEloTournament(elo_db_path=elo_db)

    opened = _install_tracker(monkeypatch, run_p2p_elo_tournament)
    match = run_p2p_elo_tournament.MatchResult(
        match_id="m1",
        agent_a="random",
        agent_b="heuristic",
        winner="agent_b",
        game_length=25,
        duration_sec=1.2,
        worker_node="host-1",
    )
    tournament.save_ratings_to_db({"random": 1480.0, "heuristic": 1520.0}, [match])
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Positive control: print_leaderboard reads persisted ratings and closes handle
    opened.clear()
    tournament.print_leaderboard()
    out = capsys.readouterr().out
    assert "heuristic" in out
    assert "1520.0" in out
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control: empty DB beside pending -wal preserves -wal in print_leaderboard
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-p2p-elo-wal")

    tournament_empty = run_p2p_elo_tournament.P2PEloTournament(elo_db_path=empty_db)
    with pytest.raises(sqlite3.OperationalError):
        tournament_empty.print_leaderboard()
    assert wal.exists() and wal.read_bytes() == b"pending-p2p-elo-wal"
