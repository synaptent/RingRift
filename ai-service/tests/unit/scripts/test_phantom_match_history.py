"""A model name in Elo maintenance identifies one participant, even in a four-way match."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing

import pytest

from scripts import cleanup_phantom_elo_entries as cleanup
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


def _multi_config(tmp_path, monkeypatch):
    path = _database(tmp_path, "participant_ids TEXT, board_type TEXT, num_players INTEGER")
    monkeypatch.setattr(cleanup, "find_model_locally", lambda *args: False)
    monkeypatch.setattr(cleanup, "find_model_by_participant_id", lambda *args: False)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            ALTER TABLE participants ADD COLUMN model_path TEXT;
            ALTER TABLE participants ADD COLUMN ai_type TEXT;
            ALTER TABLE elo_ratings ADD COLUMN num_players INTEGER;
            ALTER TABLE elo_ratings ADD COLUMN rating REAL;
            ALTER TABLE elo_ratings ADD COLUMN games_played INTEGER;
            INSERT INTO participants VALUES ('shared', 'missing', 'neural');
        """)
        for board, count in (("square8", 2), ("hex8", 2), ("square8", 4)):
            for name in ("shared", "orphan"):
                conn.execute("INSERT INTO elo_ratings VALUES (?, ?, ?, 1500, 1)", (name, board, count))
            players = ["shared", "orphan", "third", "fourth"][:count]
            conn.execute(
                "INSERT INTO match_history VALUES (?, ?, ?, ?)",
                (f"{board}_{count}p", json.dumps(players), board, count),
            )
    return path


def test_execute_respects_the_preview_for_ratings_and_matches(tmp_path, monkeypatch):
    path = _multi_config(tmp_path, monkeypatch)
    entries = cleanup.get_phantom_entries(path, config_filter="square8_2p")["phantoms"]
    assert sorted((p["participant_id"], p["board_type"], p["num_players"]) for p in entries) == [
        ("orphan", "square8", 2),
        ("shared", "square8", 2),
    ]
    assert delete_phantom_entries(path, entries) == {"participants": 0, "elo_ratings": 2, "match_history": 1}
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT participant_id FROM participants").fetchall() == [("shared",)]
        assert set(conn.execute("SELECT id FROM match_history")) == {("square8_4p",), ("hex8_2p",)}
        assert set(conn.execute("SELECT * FROM elo_ratings")) == {
            (name, board, count, 1500, 1)
            for name in ("shared", "orphan")
            for board, count in (("hex8", 2), ("square8", 4))
        }
    remaining = cleanup.get_phantom_entries(path)["phantoms"]
    assert delete_phantom_entries(path, remaining) == {"participants": 1, "elo_ratings": 4, "match_history": 2}


@pytest.mark.parametrize("config", ["", "square8", "hex8_2p_more", "square8_0p"])
def test_incomplete_filter_never_selects_all_configs(tmp_path, monkeypatch, config):
    path = _multi_config(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="config"):
        cleanup.get_phantom_entries(path, config_filter=config)


def test_partial_selection_does_not_remove_any_rating(tmp_path, monkeypatch):
    path = _multi_config(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="config"):
        delete_phantom_entries(path, [{"participant_id": "shared", "board_type": "hex8"}])
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT count(*) FROM elo_ratings").fetchone() == (6,)


def test_missing_match_config_rolls_back_selected_rating(tmp_path):
    path = _database(tmp_path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("ALTER TABLE elo_ratings ADD COLUMN num_players INTEGER")
        conn.execute("INSERT INTO elo_ratings VALUES ('a', 'hex8', 2)")
        conn.execute("""INSERT INTO match_history VALUES ('one', '["a", "b"]')""")
    with pytest.raises(ValueError, match="cannot distinguish"):
        delete_phantom_entries(path, [{"participant_id": "a", "board_type": "hex8", "num_players": 2}])
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT * FROM elo_ratings").fetchall() == [("a", "hex8", 2)]
        assert conn.execute("SELECT id FROM match_history").fetchall() == [("one",)]


def test_cli_dry_run_keeps_all_records_and_rejects_an_incomplete_filter(tmp_path, monkeypatch, capsys):
    path = _multi_config(tmp_path, monkeypatch)
    args = ["cleanup", "--db", str(path), "--config"]
    before = path.read_bytes()
    monkeypatch.setattr(sys, "argv", [*args, "hex8_2p"])
    cleanup.main()
    text = capsys.readouterr().out
    assert "[hex8_2p]" in text and "[square8" not in text
    assert "DRY RUN" in text
    monkeypatch.setattr(sys, "argv", [*args, "hex8"])
    with pytest.raises(SystemExit) as error:
        cleanup.main()
    assert error.value.code == 2
    assert "Invalid config" in capsys.readouterr().err
    assert path.read_bytes() == before
