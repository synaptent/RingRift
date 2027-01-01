"""Query combinations on made-up cache rows. No network or actual replay data."""

from __future__ import annotations

import numpy as np
import pytest

from app.db.game_replay import GameReplayDB


@pytest.fixture
def cache(tmp_path):
    db = GameReplayDB(str(tmp_path / "synthetic_cache.db"))
    try:
        for game, board, players in (("a", "square8", 2), ("b", "hex8", 2), ("c", "square8", 3)):
            with db._get_conn() as conn:
                conn.execute(
                    """INSERT INTO games
                    (game_id, board_type, num_players, created_at, game_status, total_moves, total_turns, schema_version)
                    VALUES (?, ?, ?, '2026-01-01', 'active', 2, 1, 18)""",
                    (game, board, players),
                )
                conn.commit()
            db.store_nnue_features_batch(
                [
                    (game, move, seat, np.array([move, seat], dtype=np.float32), 0.0, board)
                    for move in (1, 0)
                    for seat in range(players, 0, -1)
                ]
            )
        yield db
    finally:
        db.close()


@pytest.mark.parametrize(
    "filters, expected",
    [
        ({}, [(0, 1), (0, 2), (1, 1), (1, 2)]),
        ({"move_number": 0}, [(0, 1), (0, 2)]),
        ({"player_perspective": 2}, [(0, 2), (1, 2)]),
        ({"player_perspective": 3}, []),
        ({"move_number": 1, "player_perspective": 1}, [(1, 1)]),
    ],
)
def test_read_filters_independently_and_in_order(cache, filters, expected):
    rows = cache.get_nnue_features("a", **filters)
    assert [(move, seat) for move, seat, _, _ in rows] == expected
    for move, seat, features, value in rows:
        np.testing.assert_array_equal(features, [move, seat])
        assert features.dtype == np.float32 and features.flags.writeable
        assert value == 0


@pytest.mark.parametrize(
    "filters, expected",
    [
        ({}, 14),
        ({"board_type": "square8"}, 10),
        ({"num_players": 2}, 8),
        ({"num_players": 3}, 6),
        ({"num_players": 4}, 0),
        ({"num_players": 3, "board_type": "hex8"}, 0),
        ({"num_players": 2, "board_type": "hex8"}, 4),
    ],
)
def test_count_uses_every_requested_filter(cache, filters, expected):
    assert cache.count_nnue_features(**filters) == expected


def test_training_query_windows_do_not_repeat_or_drop_rows(cache):
    read = cache.get_nnue_features_for_training
    assert list(read("square8", 2, limit=0)) == []
    joined = list(read("square8", 2, limit=1)) + list(read("square8", 2, offset=1))
    assert [row[:3] for row in joined] == [("a", 0, 1), ("a", 0, 2), ("a", 1, 1), ("a", 1, 2)]
    assert len(joined) == cache.count_nnue_features("square8", 2)


@pytest.mark.parametrize("kwargs", [{"limit": -1}, {"offset": -1}, {"offset": -1, "limit": 1}])
def test_negative_windows_are_not_unlimited_or_silently_reset(cache, kwargs):
    with pytest.raises(ValueError, match="non-negative"):
        list(cache.get_nnue_features_for_training("square8", 2, **kwargs))


def test_both_readers_reject_a_dimension_mismatch_only_when_selected(cache):
    with cache._get_conn() as conn:
        conn.execute("UPDATE game_nnue_features SET feature_dim=9 WHERE game_id='a' AND player_perspective=2")
        conn.commit()
    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        cache.get_nnue_features("a")
    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        list(cache.get_nnue_features_for_training("square8", 2))
    assert len(cache.get_nnue_features("a", player_perspective=1)) == 2
    assert len(list(cache.get_nnue_features_for_training("square8", 2, limit=1))) == 1
