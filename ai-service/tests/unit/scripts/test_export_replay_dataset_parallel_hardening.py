"""Regression tests for scripts/export_replay_dataset_parallel.py hardening."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.models import BoardType
from app.training.export_cache import ExportCache
from scripts import export_replay_dataset_parallel as parallel


def _create_min_games_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                game_status TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES ('completed-1', 'square8', 2, 'completed')"
        )
        conn.execute(
            "INSERT INTO games VALUES ('in-progress-1', 'square8', 2, 'in_progress')"
        )
        conn.commit()
    finally:
        conn.close()


def _stub_parallel_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ExportCache:
    cache = ExportCache(cache_dir=tmp_path / "cache")
    monkeypatch.setattr(parallel, "get_export_cache", lambda: cache)
    monkeypatch.setattr(
        parallel,
        "load_games_from_db",
        lambda **_kw: [{"key": "k1", "used_id": "completed-1"}],
    )

    class _FakeEncoder:
        def __init__(self, *args, **kwargs):
            self._tally = kwargs.get("tally")

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def encode_games_batch(self, games, num_players, show_progress=True, max_samples=None):
            if self._tally is not None:
                self._tally.games_used = 1
            return ([object(), object()], [])

    def _fake_samples_to_arrays(_samples):
        return {
            "features": np.ones((2, 56, 8, 8), dtype=np.float32),
            "globals": np.zeros((2, 20), dtype=np.float32),
            "values": np.array([1.0, -1.0], dtype=np.float32),
            "values_mp": np.zeros((2, 4), dtype=np.float32),
            "policy_indices": np.array([np.array([0], dtype=np.int32), np.array([1], dtype=np.int32)], dtype=object),
            "policy_values": np.array([np.array([1.0], dtype=np.float32), np.array([1.0], dtype=np.float32)], dtype=object),
            "game_ids": np.array(["completed-1", "completed-1"]),
            "move_numbers": np.array([0, 1], dtype=np.int32),
            "total_game_moves": np.array([2, 2], dtype=np.int32),
            "phases": np.array(["ring_placement", "movement"], dtype=object),
            "num_players": np.array([2, 2], dtype=np.int32),
        }

    import app.training.parallel_encoding as pe

    monkeypatch.setattr(pe, "ParallelEncoder", _FakeEncoder)
    monkeypatch.setattr(pe, "samples_to_arrays", _fake_samples_to_arrays)
    return cache


def test_export_parallel_forwards_cache_filter_and_encoder_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "games.db"
    _create_min_games_db(db_path)
    cache = _stub_parallel_pipeline(monkeypatch, tmp_path)

    out = tmp_path / "experimental_out.npz"
    count = parallel.export_parallel(
        db_paths=[str(db_path)],
        board_type=BoardType.SQUARE8,
        num_players=2,
        output_path=str(out),
        use_cache=True,
        require_completed=True,
        encoder_version="v2",
        include_heuristics=True,
        full_heuristics=True,
    )
    assert count == 2

    # Cache entry must live under the key matching those exact options and
    # must only record completed game IDs when require_completed=True.
    info = cache.get_cache_info(
        str(out),
        "square8",
        2,
        history_length=3,
        feature_version=2,
        policy_encoding="legacy_max_n",
        require_completed=True,
        encoder_version="v2",
        include_heuristics=True,
        full_heuristics=True,
    )
    assert info is not None
    norm_db = str(db_path.resolve())
    assert info["exported_game_ids"][norm_db] == ["completed-1"]

    # Exporting with a different encoder_version must write to a distinct cache
    # entry instead of colliding with and overwriting the v2 cache file.
    count_v3 = parallel.export_parallel(
        db_paths=[str(db_path)],
        board_type=BoardType.SQUARE8,
        num_players=2,
        output_path=str(out),
        use_cache=True,
        require_completed=True,
        encoder_version="v3",
        include_heuristics=True,
        full_heuristics=True,
    )
    assert count_v3 == 2
    assert len(list((tmp_path / "cache").glob("export_*.json"))) == 2


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"history_length": -1}, "history_length"),
        ({"sample_every": 0}, "sample_every"),
        ({"num_workers": 0}, "num_workers"),
    ],
)
def test_export_parallel_validates_numeric_options_before_loading_dbs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, int],
    match: str,
) -> None:
    load_mock = MagicMock(side_effect=AssertionError("must not load DBs for invalid options"))
    monkeypatch.setattr(parallel, "load_games_from_db", load_mock)

    with pytest.raises(ValueError, match=match):
        parallel.export_parallel(
            db_paths=[str(tmp_path / "missing.db")],
            board_type=BoardType.SQUARE8,
            num_players=2,
            output_path=str(tmp_path / "experimental_out.npz"),
            **kwargs,
        )
    load_mock.assert_not_called()


def test_export_parallel_guards_zero_elapsed_time_before_recording_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "games.db"
    _create_min_games_db(db_path)
    cache = _stub_parallel_pipeline(monkeypatch, tmp_path)

    # Simulate zero elapsed wall time (e.g. coarse clock or clock step-back).
    monkeypatch.setattr(parallel.time, "time", lambda: 1000.0)

    out = tmp_path / "experimental_zero_time.npz"
    count = parallel.export_parallel(
        db_paths=[str(db_path)],
        board_type=BoardType.SQUARE8,
        num_players=2,
        output_path=str(out),
        use_cache=True,
    )
    assert count == 2
    assert out.is_file()
    assert len(list(cache.cache_dir.glob("export_*.json"))) == 1


def test_export_parallel_cache_hit_uses_matching_filter_and_encoder_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "games.db"
    _create_min_games_db(db_path)
    _stub_parallel_pipeline(monkeypatch, tmp_path)

    out = tmp_path / "experimental_cache_hit.npz"
    first = parallel.export_parallel(
        db_paths=[str(db_path)],
        board_type=BoardType.SQUARE8,
        num_players=2,
        output_path=str(out),
        use_cache=True,
        require_completed=True,
        encoder_version="v2",
        include_heuristics=True,
        full_heuristics=True,
    )
    assert first == 2

    # Second run with identical options must hit cache (returning 0) without loading DBs.
    load_mock = MagicMock(side_effect=AssertionError("cache hit must not reload DBs"))
    monkeypatch.setattr(parallel, "load_games_from_db", load_mock)

    second = parallel.export_parallel(
        db_paths=[str(db_path)],
        board_type=BoardType.SQUARE8,
        num_players=2,
        output_path=str(out),
        use_cache=True,
        require_completed=True,
        encoder_version="v2",
        include_heuristics=True,
        full_heuristics=True,
    )
    assert second == 0
    load_mock.assert_not_called()
