"""Regression tests for SQLite setup/SQL error leaks and unclosed np.load() in CLI scripts."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from scripts import (
    chunked_jsonl_converter,
    holdout_validation,
    test_gpu_data_generation,
    truncate_games_at_victory,
)


class _TrackedConnection:
    """Proxy over a real sqlite3.Connection that records close() calls."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.closed = False

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    @property
    def row_factory(self):
        return self._conn.row_factory

    @row_factory.setter
    def row_factory(self, value) -> None:
        self._conn.row_factory = value

    def close(self) -> None:
        self.closed = True
        self._conn.close()


def test_chunked_jsonl_converter_closes_connection_on_corrupt_db_setup(tmp_path: Path) -> None:
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database" * 16)

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with (
        patch("scripts.chunked_jsonl_converter.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.DatabaseError),
    ):
        chunked_jsonl_converter.get_db_connection(corrupt_db)

    assert len(opened) == 1
    assert opened[0].closed


def test_holdout_validation_closes_connection_on_corrupt_db_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corrupt_db = tmp_path / "corrupt_holdout.db"
    corrupt_db.write_bytes(b"not a valid sqlite database" * 16)
    monkeypatch.setattr(holdout_validation, "HOLDOUT_DB_PATH", corrupt_db)

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with (
        patch("scripts.holdout_validation.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.DatabaseError),
    ):
        holdout_validation.get_db_connection()

    assert len(opened) == 1
    assert opened[0].closed


def test_truncate_games_at_victory_closes_connection_on_truncate_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "games.db"
    parity_out = (
        '"game_id": "game-0001-0002",\n'
        '"diverged_at": 12,\n'
        '"current_phase": "game_over",\n'
    )
    monkeypatch.setattr(sys, "argv", ["truncate_games_at_victory.py", "--db", str(db_path)])

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with (
        patch.object(
            truncate_games_at_victory.subprocess,
            "run",
            return_value=MagicMock(stdout=parity_out, stderr="", returncode=0),
        ),
        patch.object(truncate_games_at_victory.sqlite3, "connect", side_effect=tracking_connect),
        patch.object(
            truncate_games_at_victory,
            "truncate_game",
            side_effect=sqlite3.OperationalError("database is locked"),
        ),
        pytest.raises(sqlite3.OperationalError, match="database is locked"),
    ):
        truncate_games_at_victory.main()

    assert len(opened) == 1
    assert opened[0].closed


def test_gpu_data_generation_closes_npz_archives_in_performance_comparison() -> None:
    tester = test_gpu_data_generation.GPUDataGenTester.__new__(
        test_gpu_data_generation.GPUDataGenTester
    )
    tester.has_gpu = True
    tester.device = SimpleNamespace(type="cpu")
    tester.verbose = False
    tester.results = []

    def fake_gen(*, output_file: str, **_kwargs):
        np.savez(output_file, values=np.zeros(4, dtype=np.float32))

    real_np_load = np.load
    closed_flags: list[list[bool]] = []

    def tracking_np_load(*args, **kwargs):
        loaded = real_np_load(*args, **kwargs)
        flag = [False]
        closed_flags.append(flag)
        orig_close = loaded.close

        def wrapped_close() -> None:
            flag[0] = True
            orig_close()

        loaded.close = wrapped_close
        return loaded

    with (
        patch.object(test_gpu_data_generation, "generate_dataset_gpu_parallel", side_effect=fake_gen),
        patch.object(test_gpu_data_generation, "generate_dataset", side_effect=fake_gen),
        patch.object(test_gpu_data_generation.np, "load", side_effect=tracking_np_load),
    ):
        tester.test_performance_vs_cpu(num_games=2)

    assert len(closed_flags) == 2
    assert all(flag[0] for flag in closed_flags)
