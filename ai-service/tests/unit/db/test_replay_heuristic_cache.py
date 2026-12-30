"""Cached features are optional. A bad row must not invalidate its neighbors."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest

from app.db.game_replay import GameReplayDB


def archive(path, *, cache=True):
    column = ", heuristic_features BLOB" if cache else ""
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE games(game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('test')")
        conn.execute(f"CREATE TABLE game_moves(game_id TEXT, move_number INTEGER{column})")
        conn.executemany("INSERT INTO game_moves(game_id, move_number) VALUES ('test', ?)", [(0,), (1,)])


@pytest.mark.parametrize("mode", ["read_only_snapshot", "read_only"])
def test_normalized_archive_without_cache_is_readable_and_not_migrated(tmp_path, mode):
    path = tmp_path / "legacy_moves.db"
    archive(path, cache=False)
    before = path.read_bytes()
    with GameReplayDB(str(path), **{mode: True}) as db:
        assert db.get_move_heuristics("test", 0) is None
        assert db.get_game_heuristics_batch("test") == {}
        assert not db.has_heuristics("test")
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"short",
        "text",
        np.array([np.nan], dtype=np.float32).tobytes(),
        np.array([np.inf], dtype=np.float32).tobytes(),
        np.array([-np.inf], dtype=np.float32).tobytes(),
    ],
)
def test_malformed_or_nonfinite_cache_is_a_miss_for_only_that_move(tmp_path, bad):
    path = tmp_path / "experimental_cache.db"
    archive(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE game_moves SET heuristic_features = ? WHERE move_number = 0", (bad,))
    with GameReplayDB(str(path), read_only_snapshot=True) as db:
        assert db.get_move_heuristics("test", 0) is None
        assert not db.has_heuristics("test")
        assert db.get_game_heuristics_batch("test") == {}

    good = np.array([0.0, 0.25, -0.5], dtype=np.float32)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE game_moves SET heuristic_features = ? WHERE move_number = 1", (good.tobytes(),))
    with GameReplayDB(str(path), read_only_snapshot=True) as db:
        assert db.has_heuristics("test")
        assert db.get_move_heuristics("test", 0) is None
        assert db.get_move_heuristics("test", 2) is None
        batch = db.get_game_heuristics_batch("test")
        assert list(batch) == [1]
        np.testing.assert_array_equal(batch[1], good)
        np.testing.assert_array_equal(db.get_move_heuristics("test", 1), good)


def test_non_utf8_text_does_not_abort_cache_reads(tmp_path):
    path = tmp_path / "experimental_invalid_text.db"
    archive(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE game_moves SET heuristic_features = CAST(x'FFFFFFFF' AS TEXT) WHERE move_number = 0")
        conn.execute("UPDATE game_moves SET heuristic_features = zeroblob(4) WHERE move_number = 1")
    with GameReplayDB(str(path), read_only=True) as db:
        assert db.get_move_heuristics("test", 0) is None
        assert list(db.get_game_heuristics_batch("test")) == [1]
