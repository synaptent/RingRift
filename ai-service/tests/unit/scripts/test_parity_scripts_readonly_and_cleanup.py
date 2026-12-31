"""Regression tests for empty-DB WAL guards, store closure, and subprocess cleanup in parity scripts."""

from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import generate_parity_vectors, run_canonical_guards, run_python_parity_gate


def _make_valid_replay_db(path: Path, game_id: str = "g1") -> Path:
    initial = state = create_initial_state(BoardType.HEX8, num_players=2)
    moves = []
    for _ in range(8):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        move = (
            legal[0]
            if legal
            else GameEngine.synthesize_bookkeeping_move(
                GameEngine.get_phase_requirement(state, state.current_player), state
            )
        )
        moves.append(move)
        state = GameEngine.apply_move(state, move)

    with GameReplayDB(str(path)) as db:
        db.store_game(
            game_id=game_id,
            initial_state=initial,
            final_state=state,
            moves=moves,
            metadata={"source": "test_parity_scripts"},
        )
    with closing(sqlite3.connect(str(path))) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.commit()
    return path


def test_run_canonical_guards_preserves_wal_and_closes_dbs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_db = tmp_path / "canonical_hex8_2p.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "canonical_hex8_2p.db-wal"
    wal.write_bytes(b"pending-wal")

    assert run_canonical_guards._infer_board_type(empty_db) is None
    assert wal.exists() and wal.read_bytes() == b"pending-wal"

    monkeypatch.setattr(run_canonical_guards, "_canonical_db_paths", lambda: [empty_db])
    with pytest.raises(sqlite3.OperationalError):
        run_canonical_guards.run_history_validator()
    assert wal.exists() and wal.read_bytes() == b"pending-wal"

    with pytest.raises(sqlite3.OperationalError):
        run_canonical_guards.run_parity_sample(max_games_per_db=1)
    assert wal.exists() and wal.read_bytes() == b"pending-wal"

    valid_db = _make_valid_replay_db(tmp_path / "valid_canonical_hex8_2p.db")
    opened: list[tuple[bool, GameReplayDB]] = []
    orig_init = GameReplayDB.__init__

    def tracked_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        opened.append((bool(kwargs.get("read_only", False)), self))

    monkeypatch.setattr(GameReplayDB, "__init__", tracked_init)
    monkeypatch.setattr(run_canonical_guards, "_canonical_db_paths", lambda: [valid_db])
    monkeypatch.setattr(run_canonical_guards, "_run_parity_sample", lambda **_kwargs: True)

    assert run_canonical_guards._infer_board_type(valid_db) == "hex8"
    assert opened == []
    assert run_canonical_guards.run_history_validator() is True
    assert run_canonical_guards.run_parity_sample(max_games_per_db=1) is True

    assert len(opened) == 2
    assert all(ro is False for ro, _ in opened)
    assert all(db._closed is True for _, db in opened)


def test_run_python_parity_gate_check_ts_hash_status_preserves_wal_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_db = tmp_path / "empty.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "empty.db-wal"
    wal.write_bytes(b"pending-wal")

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_python_parity_gate.py", "--db", str(empty_db), "--check-ts-hash-status"],
    )
    assert run_python_parity_gate.main() == 0
    assert wal.exists() and wal.read_bytes() == b"pending-wal"

    valid_db = _make_valid_replay_db(tmp_path / "valid.db")
    opened: list[tuple[bool, GameReplayDB]] = []
    orig_init = GameReplayDB.__init__

    def tracked_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        opened.append((bool(kwargs.get("read_only", False)), self))

    monkeypatch.setattr(GameReplayDB, "__init__", tracked_init)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_python_parity_gate.py", "--db", str(valid_db), "--check-ts-hash-status"],
    )
    assert run_python_parity_gate.main() == 0
    assert len(opened) == 1
    assert opened[0][0] is False
    assert opened[0][1]._closed is True


def test_generate_parity_vectors_preserves_wal_closes_db_and_cleans_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_db = tmp_path / "empty.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "empty.db-wal"
    wal.write_bytes(b"pending-wal")

    with pytest.raises(sqlite3.OperationalError):
        generate_parity_vectors.generate_vectors(
            db_path=str(empty_db),
            output_dir=str(tmp_path / "out"),
            dry_run=True,
        )
    assert wal.exists() and wal.read_bytes() == b"pending-wal"

    valid_db = _make_valid_replay_db(tmp_path / "valid.db")
    opened: list[tuple[bool, GameReplayDB]] = []
    orig_init = GameReplayDB.__init__

    def tracked_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        opened.append((bool(kwargs.get("read_only", False)), self))

    monkeypatch.setattr(GameReplayDB, "__init__", tracked_init)
    generate_parity_vectors.generate_vectors(
        db_path=str(valid_db),
        output_dir=str(tmp_path / "out"),
        min_moves=999,
        dry_run=True,
    )
    assert len(opened) == 1
    assert opened[0][0] is False
    assert opened[0][1]._closed is True

    events: list[str] = []

    class FakeProc:
        returncode = 0

        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *_args):
            events.append("exit")
            return False

        def communicate(self):
            events.append("communicate")
            raise KeyboardInterrupt("user interrupt")

        def kill(self):
            events.append("kill")

        def wait(self):
            events.append("wait")
            return -9

    monkeypatch.setattr(generate_parity_vectors, "_find_npx", lambda: "/usr/bin/npx")
    monkeypatch.setattr(generate_parity_vectors.subprocess, "Popen", lambda *_a, **_kw: FakeProc())

    with pytest.raises(KeyboardInterrupt):
        generate_parity_vectors.run_ts_replay(valid_db, "g1")

    assert events == ["enter", "communicate", "kill", "wait", "exit"]
