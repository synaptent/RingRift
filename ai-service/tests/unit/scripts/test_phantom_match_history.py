"""A model name in Elo maintenance identifies one participant, even in a four-way match."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest

from scripts.cleanup_phantom_elo_entries import delete_phantom_entries


def _database(tmp_path, layout="participant_ids TEXT"):
    path = tmp_path / "synthetic_elo.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE participants (participant_id TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE elo_ratings (participant_id TEXT, board_type TEXT)")
        conn.execute(f"CREATE TABLE match_history (id TEXT PRIMARY KEY, {layout})")
    return path


@pytest.mark.parametrize(
    ("target", "other"),
    [
        ("model_a", "modelXa"),
        ("best%1", "best-rival1"),
        ("model_a", "MODEL_A"),
        ('mix"ed', "mixed"),
        ("snow☃", "snow"),
        ("model", "model2"),
    ],
)
def test_only_exact_json_members_match(tmp_path, target, other):
    path = _database(tmp_path)
    with closing(sqlite3.connect(path)) as conn, conn:
        for name in (target, other):
            conn.execute("INSERT INTO participants VALUES (?)", (name,))
            conn.execute("INSERT INTO elo_ratings VALUES (?, 'hex8')", (name,))
        conn.executemany(
            "INSERT INTO match_history VALUES (?, ?)",
            [
                ("keep", json.dumps([other, "opponent"])),
                ("first", json.dumps([target, "opponent"])),
                ("fourth", json.dumps([other, "b", "c", target])),
            ],
        )

    deleted = delete_phantom_entries(path, [{"participant_id": target}])
    assert deleted == {"participants": 1, "elo_ratings": 1, "match_history": 2}
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT id FROM match_history").fetchall() == [("keep",)]
        assert conn.execute("SELECT participant_id FROM participants").fetchall() == [(other,)]
        assert conn.execute("SELECT participant_id FROM elo_ratings").fetchall() == [(other,)]


def test_only_use_old_seats_when_the_list_is_absent(tmp_path):
    path = _database(tmp_path, "participant_ids TEXT, participant_a TEXT, participant_b TEXT")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executemany(
            "INSERT INTO match_history VALUES (?, ?, ?, ?)",
            [
                ("old", None, "a", "b"),
                ("both", '["a", "b"]', "a", "b"),
                ("stale", '["c", "d"]', "a", "b"),
                ("broken", '["a",', "a", "b"),
                ("object", '{"a": "b"}', None, None),
                ("nested", '["a", ["b"]]', None, None),
                ("partial", None, "a", None),
            ],
        )

    deleted = delete_phantom_entries(path, [{"participant_id": p} for p in ("a", "a", "b")])
    assert deleted["match_history"] == 2
    with closing(sqlite3.connect(path)) as conn:
        assert {row[0] for row in conn.execute("SELECT id FROM match_history")} == {
            "stale",
            "broken",
            "object",
            "nested",
            "partial",
        }


@pytest.mark.parametrize(
    "layout",
    [
        "participant_a TEXT, participant_b TEXT",
        "model_a_id TEXT, model_b_id TEXT",
        "model_a TEXT, model_b TEXT",
    ],
)
def test_old_pair_columns_without_a_json_column(tmp_path, layout):
    path = _database(tmp_path, layout)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executemany(
            "INSERT INTO match_history VALUES (?, ?, ?)",
            [
                ("first", "a_b", "c"),
                ("second", "c", "a_b"),
                ("other", "c", "axb"),
            ],
        )
    assert delete_phantom_entries(path, [{"participant_id": "a_b"}])["match_history"] == 2
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT id FROM match_history").fetchall() == [("other",)]


def test_incomplete_layout_rolls_back_ratings(tmp_path):
    path = _database(tmp_path, "participant_a TEXT")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO elo_ratings VALUES ('a', 'hex8')")
        conn.execute("INSERT INTO match_history VALUES ('first', 'a')")

    with pytest.raises(ValueError, match="no complete participant"):
        delete_phantom_entries(path, [{"participant_id": "a"}])
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT * FROM elo_ratings").fetchall() == [("a", "hex8")]
        assert conn.execute("SELECT * FROM match_history").fetchall() == [("first", "a")]
