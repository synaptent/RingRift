"""Safety tests for scripts/aggregate_cluster_dbs.py WAL handling and output installation."""

from __future__ import annotations

import logging
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import aggregate_cluster_dbs
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _guard_fs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


@pytest.fixture(scope="module")
def played_game():
    """Play 8 real moves on HEX8 2p for real GameReplayDB test databases."""
    initial = state = create_initial_state(BoardType.HEX8, num_players=2)
    moves, states = [], [initial]
    for _ in range(8):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            requirement = GameEngine.get_phase_requirement(state, state.current_player)
            move = GameEngine.synthesize_bookkeeping_move(requirement, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move)
        states.append(state)
    return moves, states


@pytest.fixture
def make_real_db(played_game):
    """Create a real GameReplayDB database with real moves."""
    moves, states = played_game

    def _make(path: Path, game_move_counts: dict[str, int]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        db = GameReplayDB(str(path))
        for game_id, count in game_move_counts.items():
            db.store_game(
                game_id=game_id,
                initial_state=states[0],
                final_state=states[count],
                moves=moves[:count],
                metadata={"source": "test_aggregate"},
            )
        db.close()
        with closing(sqlite3.connect(str(path))) as conn, conn:
            for game_id in game_move_counts:
                conn.execute(
                    "UPDATE games SET game_status = 'completed' WHERE game_id = ?",
                    (game_id,),
                )
        return path

    return _make


def _make_wal_with_uncheckpointed_game(db_path: Path, game_id: str, make_real_db) -> Path:
    """Create a real GameReplayDB in WAL mode and leave an uncheckpointed update in -wal."""
    make_real_db(db_path, {game_id: 8})
    wal_path = db_path.with_name(f"{db_path.name}-wal")
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        with conn:
            conn.execute(
                "UPDATE games SET source = 'only-in-wal' WHERE game_id = ?",
                (game_id,),
            )
        saved_db = db_path.read_bytes()
        saved_wal = wal_path.read_bytes()
    db_path.write_bytes(saved_db)
    wal_path.write_bytes(saved_wal)
    assert wal_path.exists() and wal_path.stat().st_size > 0
    return wal_path


def test_existing_output_wal_is_folded_into_backup_before_installing_new_db(
    tmp_path: Path, make_real_db, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "inputs"
    make_real_db(input_dir / "node1.db", {"new-game-1": 8})

    output_dir = tmp_path / "out"
    output_path = output_dir / "aggregated.db"
    wal_path = _make_wal_with_uncheckpointed_game(output_path, "old-wal-game", make_real_db)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aggregate_cluster_dbs.py",
            "--input-dir",
            str(input_dir),
            "--output",
            str(output_path),
        ],
    )
    aggregate_cluster_dbs.main()

    # Old -wal must not stay beside the new output DB.
    assert not wal_path.exists()
    assert not output_path.with_name(f"{output_path.name}-shm").exists()

    # Exactly one backup DB exists and contains the old WAL game data!
    backups = list(output_dir.glob("aggregated.backup_*.db"))
    assert len(backups) == 1
    with closing(sqlite3.connect(str(backups[0]))) as conn:
        assert conn.execute(
            "SELECT game_id, source FROM games WHERE game_id = 'old-wal-game'"
        ).fetchall() == [("old-wal-game", "only-in-wal")]

    # New output contains the newly aggregated game and has no stray temp files.
    with closing(sqlite3.connect(str(output_path))) as conn:
        assert conn.execute("SELECT original_id FROM games").fetchall() == [("new-game-1",)]
    assert list(output_dir.glob(".aggregated.db.*.tmp")) == []


def test_open_wal_output_stops_leaves_old_output_and_keeps_temp_with_path_in_error(
    tmp_path: Path,
    make_real_db,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir = tmp_path / "inputs"
    make_real_db(input_dir / "node1.db", {"new-game-1": 8})

    output_dir = tmp_path / "out"
    output_path = output_dir / "aggregated.db"
    wal_path = _make_wal_with_uncheckpointed_game(output_path, "old-wal-game", make_real_db)
    old_db_bytes = output_path.read_bytes()
    old_wal_bytes = wal_path.read_bytes()

    # Hold an open read transaction on the existing output DB so another program has it open.
    reader = sqlite3.connect(str(output_path), isolation_level=None)
    try:
        reader.execute("BEGIN DEFERRED")
        reader.execute("SELECT COUNT(*) FROM games").fetchone()

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "aggregate_cluster_dbs.py",
                "--input-dir",
                str(input_dir),
                "--output",
                str(output_path),
            ],
        )
        with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as exc_info:
            aggregate_cluster_dbs.main()

        # Check while reader is still open (closing reader checkpoints WAL itself).
        assert output_path.read_bytes() == old_db_bytes
        assert wal_path.read_bytes() == old_wal_bytes
    finally:
        reader.execute("ROLLBACK")
        reader.close()

    assert exc_info.value.code == 1
    assert list(output_dir.glob("aggregated.backup_*.db")) == []

    # New aggregated DB stays on disk under its temp name, and its path is in the error message.
    temps = list(output_dir.glob(".aggregated.db.*.tmp"))
    assert len(temps) == 1
    assert str(temps[0]) in caplog.text
    with closing(sqlite3.connect(str(temps[0]))) as conn:
        assert conn.execute("SELECT original_id FROM games").fetchall() == [("new-game-1",)]


def test_busy_wal_checkpoint_answer_refuses_and_keeps_temp(
    tmp_path: Path, make_real_db
) -> None:
    """Even if open-fd/lock checks pass, a busy wal_checkpoint(TRUNCATE) answer must stop."""
    output_path = make_real_db(tmp_path / "busy_ckpt.db", {"old-1": 8})
    tmp_output = make_real_db(tmp_path / ".busy_ckpt.db.new.tmp", {"new-1": 8})

    class _BusyConn:
        def execute(self, sql: str):
            cur = type("C", (), {"fetchone": lambda self: (1, 4, 2)})()
            return cur

        def close(self) -> None:
            pass

    with (
        patch("scripts.aggregate_cluster_dbs.sqlite3.connect", return_value=_BusyConn()),
        pytest.raises(aggregate_cluster_dbs.OutputInstallError) as exc_info,
    ):
        aggregate_cluster_dbs._install_output_database(tmp_output, output_path)

    assert "busy=1" in str(exc_info.value)
    assert str(tmp_output) in str(exc_info.value)
    assert output_path.exists()
    assert tmp_output.exists()


def test_locked_existing_output_keeps_both_old_and_temp_files(
    tmp_path: Path, make_real_db
) -> None:
    output_path = make_real_db(tmp_path / "existing.db", {"old-1": 8})
    tmp_output = make_real_db(tmp_path / ".existing.db.new.tmp", {"new-1": 8})
    old_bytes = output_path.read_bytes()

    with (
        patch(
            "scripts.aggregate_cluster_dbs.fcntl.lockf",
            side_effect=BlockingIOError("Resource temporarily unavailable"),
        ),
        pytest.raises(aggregate_cluster_dbs.OutputInstallError) as exc_info,
    ):
        aggregate_cluster_dbs._install_output_database(tmp_output, output_path)

    assert str(tmp_output) in str(exc_info.value)
    assert output_path.read_bytes() == old_bytes
    assert tmp_output.exists()


def test_stray_wal_beside_missing_or_non_wal_output_refuses_and_keeps_temp(
    tmp_path: Path, make_real_db
) -> None:
    # Case 1: output_path missing but stray -wal exists
    missing_out = tmp_path / "missing.db"
    stray_wal = tmp_path / "missing.db-wal"
    stray_wal.write_bytes(b"orphaned-wal-games")
    tmp1 = make_real_db(tmp_path / ".missing.db.1.tmp", {"g1": 8})

    with pytest.raises(aggregate_cluster_dbs.OutputInstallError) as exc1:
        aggregate_cluster_dbs._install_output_database(tmp1, missing_out)
    assert str(tmp1) in str(exc1.value)
    assert not missing_out.exists()
    assert stray_wal.read_bytes() == b"orphaned-wal-games"
    assert tmp1.exists()

    # Case 2: non-WAL output_path with stray -wal beside it (must not open SQLite or delete -wal)
    non_wal_out = make_real_db(tmp_path / "nonwal.db", {"g0": 8})
    with closing(sqlite3.connect(str(non_wal_out))) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
    non_wal_stray = tmp_path / "nonwal.db-wal"
    non_wal_stray.write_bytes(b"stray-wal-bytes")
    tmp2 = make_real_db(tmp_path / ".nonwal.db.2.tmp", {"g2": 8})

    with pytest.raises(aggregate_cluster_dbs.OutputInstallError) as exc2:
        aggregate_cluster_dbs._install_output_database(tmp2, non_wal_out)
    assert str(tmp2) in str(exc2.value)
    assert non_wal_stray.read_bytes() == b"stray-wal-bytes"
    assert tmp2.exists()
