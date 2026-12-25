"""Tests for consolidate_selfplay.py, which must never lose a canonical game.

See incident on Jan 2, 2026, where 235K+ games were lost.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from scripts import consolidate_selfplay
from tests.fixtures.only_inside import only_inside
from tests.fixtures.replay_check import every_game_passes
from tests.unit.coordination.test_data_consolidation_keeps_games import _free_used_pages, _hide_last_moves
from tests.unit.coordination.test_sync_pull_mixin_safety import _move_counts, make_db, played


@pytest.fixture(autouse=True)
def _only_inside(tmp_path, monkeypatch):
    only_inside(tmp_path, monkeypatch)
    every_game_passes(monkeypatch)


@pytest.fixture
def consolidate(tmp_path):
    (tmp_path / "games").mkdir()
    return lambda: consolidate_selfplay.main(base_dir=tmp_path / "source", dest_dir=tmp_path / "games")


@pytest.fixture
def canonical(tmp_path):
    return tmp_path / "games" / "canonical_hex8_2p.db"


def _source(tmp_path: Path, node: str = "node1", config: str = "hex8_2p") -> Path:
    return tmp_path / "source" / config / node / "games.db"


def test_all_sources_are_merged_and_stay(tmp_path, consolidate, canonical, make_db):
    make_db(canonical, {"old": 8, "both": 8})
    first = make_db(_source(tmp_path), {"a": 8, "both": 8})
    second = make_db(_source(tmp_path, "node2"), {"b": 10, "a": 8})
    for _ in range(2):
        assert consolidate() == 0
        assert _move_counts(canonical) == {"old": 8, "both": 8, "a": 8, "b": 10}
    assert first.exists() and second.exists()


def test_game_that_cannot_be_copied_leaves_no_part_and_is_reported(
    tmp_path, consolidate, canonical, make_db, capsys
):
    source = make_db(_source(tmp_path), {"good": 8, "gap": 8})
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("DELETE FROM game_moves WHERE game_id = 'gap' AND move_number = 4")
    assert consolidate() == 1
    assert _move_counts(canonical) == {"good": 8}
    assert "hex8_2p" in capsys.readouterr().err


@pytest.mark.parametrize("damage", [_free_used_pages, _hide_last_moves])
def test_damaged_canonical_is_left_alone_and_other_configs_go_on(
    tmp_path, consolidate, canonical, make_db, capsys, damage
):
    make_db(canonical, {"a": 8})
    damage(canonical)
    before = canonical.read_bytes()
    make_db(_source(tmp_path), {"new": 8})
    make_db(_source(tmp_path, config="square8_2p"), {"other": 8})

    assert consolidate() == 1

    assert "is damaged" in capsys.readouterr().err
    assert canonical.read_bytes() == before
    assert _move_counts(tmp_path / "games" / "canonical_square8_2p.db") == {"other": 8}


def test_mark_against_training_is_kept(tmp_path, consolidate, canonical, make_db):
    """A mark that canonical lacks for a game it already has is reported."""
    make_db(canonical, {"old": 8})
    source = make_db(_source(tmp_path), {"biased": 8, "fine": 8})
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("ALTER TABLE games ADD COLUMN excluded_from_training INTEGER DEFAULT 0")
        conn.execute("UPDATE games SET excluded_from_training = 1 WHERE game_id = 'biased'")
    assert consolidate() == 0
    with closing(sqlite3.connect(canonical)) as conn:
        marks = dict(conn.execute("SELECT game_id, excluded_from_training FROM games"))
    assert marks == {"old": 0, "biased": 1, "fine": 0}

    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("UPDATE games SET excluded_from_training = 1 WHERE game_id = 'fine'")
    assert consolidate() == 1


@pytest.mark.parametrize("where", ["source", "canonical"])
def test_empty_database_keeps_its_wal(tmp_path, consolidate, canonical, make_db, where):
    make_db(_source(tmp_path, "node2"), {"a": 8})
    empty = canonical if where == "canonical" else _source(tmp_path)
    empty.parent.mkdir(parents=True, exist_ok=True)
    empty.touch()
    wal = empty.with_name(empty.name + "-wal")
    wal.write_bytes(b"games")

    assert consolidate() == 1

    assert wal.read_bytes() == b"games"
    assert empty.stat().st_size == 0
    if where == "source":
        assert _move_counts(canonical) == {"a": 8}


def test_canonical_that_another_program_writes_to_is_reported(
    tmp_path, consolidate, canonical, make_db, monkeypatch
):
    make_db(canonical, {"old": 8})
    make_db(_source(tmp_path), {"new": 8})
    monkeypatch.setattr("app.coordination.canonical_schema.SQLITE_TIMEOUT", 0.1)
    monkeypatch.setattr("app.coordination.pulled_databases.SQLITE_TIMEOUT", 0.1)
    with closing(sqlite3.connect(canonical)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        assert consolidate() == 1
        writer.rollback()
    assert _move_counts(canonical) == {"old": 8}
    assert consolidate() == 0
    assert _move_counts(canonical) == {"old": 8, "new": 8}


def test_column_that_canonical_lacks_is_reported(tmp_path, consolidate, canonical, make_db):
    """A source with more than canonical can hold isn't fully merged, but its games are."""
    make_db(canonical, {"old": 8})
    source = make_db(_source(tmp_path), {"new": 8})
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("INSERT INTO game_choices VALUES ('new', 1, 'x', 1, '[]', '{}', NULL)")
    assert consolidate() == 1
    assert _move_counts(canonical) == {"old": 8, "new": 8}
