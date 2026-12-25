"""Regression tests for EXT24-RR-12: sibling consolidation daemons keep move_json, multi-game merges, triggers, and SAVEPOINT atomicity."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.canonical_schema import LostMovesError, copy_game_data, ensure_canonical_schema
from app.coordination.cluster_consolidation_daemon import (
    ClusterConsolidationConfig,
    ClusterConsolidationDaemon,
)
from app.coordination.comprehensive_consolidation_daemon import (
    ComprehensiveConsolidationConfig,
    ComprehensiveConsolidationDaemon,
)
from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from tests.fixtures.replay_check import every_game_passes
from tests.unit.coordination.test_data_consolidation_keeps_games import _free_used_pages, _hide_last_moves

SQUARE8_2P = (BoardType.SQUARE8, 2)


@pytest.fixture(autouse=True)
def _every_game_passes(monkeypatch):
    every_game_passes(monkeypatch)


def _play(board_type: BoardType, num_players: int, num_moves: int = 8):
    initial = state = create_initial_state(board_type, num_players=num_players)
    moves = []
    for _ in range(num_moves):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            requirement = GameEngine.get_phase_requirement(state, state.current_player)
            move = GameEngine.synthesize_bookkeeping_move(requirement, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move)
    return initial, state, moves


def _make_db(path: Path, games: dict[str, tuple[BoardType, int]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = GameReplayDB(str(path))
    for game_id, config in games.items():
        initial, final, moves = _play(*config)
        db.store_game(
            game_id=game_id,
            initial_state=initial,
            final_state=final,
            moves=moves,
            metadata={"source": "test"},
            store_history_entries=False,
        )
    db.close()
    _run_sql(path, "UPDATE games SET game_status = 'completed'")
    return path


def _run_sql(path: Path, sql: str, *args):
    with closing(sqlite3.connect(path)) as conn, conn:
        return conn.execute(sql, args).fetchall()


def _moves_by_game(path: Path) -> dict[str, list]:
    db = GameReplayDB(str(path))
    games = {meta["game_id"]: [(m.type, m.to) for m in moves] for meta, _, moves in db.iterate_games()}
    db.close()
    return games


def _expected(config: tuple[BoardType, int]) -> list:
    return [(m.type, m.to) for m in _play(*config)[2]]


def _make_daemon(kind: str, tmp_path: Path):
    if kind == "cluster":
        return ClusterConsolidationDaemon(
            ClusterConsolidationConfig(
                canonical_dir=tmp_path / "canonical",
                synced_dir=tmp_path / "synced",
            )
        )
    if kind == "comprehensive":
        return ComprehensiveConsolidationDaemon(
            ComprehensiveConsolidationConfig(
                data_dir=tmp_path / "games",
                canonical_dir=tmp_path / "canonical",
                tracking_db_path=tmp_path / "tracking.db",
            )
        )
    raise AssertionError(kind)


def _merge(kind: str, daemon, source: Path, canonical: Path) -> dict:
    if kind == "cluster":
        with patch("app.coordination.cluster_consolidation_daemon.safe_emit_event"):
            return daemon._merge_config_sync("square8_2p", "square8", 2, [source], canonical)
    ensure_canonical_schema(canonical)
    existing_ids = daemon._get_existing_game_ids(canonical)
    return daemon._merge_database_sync(source, canonical, "square8", 2, existing_ids)


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
def test_new_canonical_db_keeps_all_games_and_moves(kind: str, tmp_path: Path) -> None:
    """Both daemons must preserve move_json and merge every game in a multi-game source DB."""
    daemon = _make_daemon(kind, tmp_path)
    source = _make_db(tmp_path / "source.db", {"g1": SQUARE8_2P, "g2": SQUARE8_2P, "g3": SQUARE8_2P})
    canonical = tmp_path / "canonical" / "canonical_square8_2p.db"

    stats = _merge(kind, daemon, source, canonical)
    assert stats["merged"] == 3
    expected = _expected(SQUARE8_2P)
    assert _moves_by_game(canonical) == {"g1": expected, "g2": expected, "g3": expected}


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
def test_older_canonical_db_without_move_json_is_migrated(kind: str, tmp_path: Path) -> None:
    """An existing canonical DB lacking move_json must be upgraded before copying moves."""
    daemon = _make_daemon(kind, tmp_path)
    canonical = tmp_path / "canonical" / "canonical_square8_2p.db"
    ensure_canonical_schema(canonical)
    for column in ("move_json", "turn_number", "phase", "timestamp", "think_time_ms"):
        cols = {row[1] for row in _run_sql(canonical, "PRAGMA table_info(game_moves)")}
        if column in cols:
            _run_sql(canonical, f"ALTER TABLE game_moves DROP COLUMN {column}")

    source = _make_db(tmp_path / "source.db", {"g1": SQUARE8_2P})
    stats = _merge(kind, daemon, source, canonical)
    assert stats["merged"] == 1
    assert _moves_by_game(canonical) == {"g1": _expected(SQUARE8_2P)}


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
def test_merge_into_gamereplaydb_canonical_preserves_and_restores_trigger(kind: str, tmp_path: Path) -> None:
    """Merging into a GameReplayDB-created canonical DB must work with enforce_moves_on_insert and restore it."""
    daemon = _make_daemon(kind, tmp_path)
    canonical = tmp_path / "canonical" / "canonical_square8_2p.db"
    canonical.parent.mkdir(parents=True, exist_ok=True)
    GameReplayDB(str(canonical)).close()
    assert _run_sql(canonical, "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='enforce_moves_on_insert'")

    source = _make_db(tmp_path / "source.db", {"g1": SQUARE8_2P, "g2": SQUARE8_2P})
    stats = _merge(kind, daemon, source, canonical)
    assert stats["merged"] == 2
    expected = _expected(SQUARE8_2P)
    assert _moves_by_game(canonical) == {"g1": expected, "g2": expected}
    assert _run_sql(canonical, "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='enforce_moves_on_insert'")


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
def test_mid_copy_game_moves_failure_rolls_back_only_that_game(kind: str, tmp_path: Path) -> None:
    """If copying game_moves fails for game b, b must be rolled back completely while a and c merge cleanly."""
    daemon = _make_daemon(kind, tmp_path)
    canonical = tmp_path / "canonical" / "canonical_square8_2p.db"
    ensure_canonical_schema(canonical)
    _run_sql(
        canonical,
        "CREATE TRIGGER fail_b BEFORE INSERT ON game_moves "
        "WHEN NEW.game_id = 'b' AND NEW.move_number = 5 "
        "BEGIN SELECT RAISE(ABORT, 'disk trouble'); END",
    )
    source = _make_db(tmp_path / "source.db", {"a": SQUARE8_2P, "b": SQUARE8_2P, "c": SQUARE8_2P})

    stats = _merge(kind, daemon, source, canonical)
    assert stats["merged"] == 2
    expected = _expected(SQUARE8_2P)
    assert _moves_by_game(canonical) == {"a": expected, "c": expected}
    assert _run_sql(canonical, "SELECT COUNT(*) FROM games WHERE game_id = 'b'") == [(0,)]
    assert _run_sql(canonical, "SELECT COUNT(*) FROM game_moves WHERE game_id = 'b'") == [(0,)]

    _run_sql(canonical, "DROP TRIGGER fail_b")
    retry_stats = _merge(kind, daemon, source, canonical)
    assert retry_stats["merged"] == 1
    assert _moves_by_game(canonical)["b"] == expected


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
def test_orphan_game_with_fewer_than_five_actual_moves_is_fully_rolled_back(kind: str, tmp_path: Path) -> None:
    """A source game claiming total_moves >= 5 but storing only 2 game_moves rows must leave zero rows in target."""
    daemon = _make_daemon(kind, tmp_path)
    canonical = tmp_path / "canonical" / "canonical_square8_2p.db"
    source = _make_db(tmp_path / "source.db", {"good": SQUARE8_2P, "orphan": SQUARE8_2P})
    _run_sql(source, "DELETE FROM game_moves WHERE game_id = 'orphan' AND move_number >= 2")

    stats = _merge(kind, daemon, source, canonical)
    assert stats["merged"] == 1
    assert _moves_by_game(canonical) == {"good": _expected(SQUARE8_2P)}
    for table in ("games", "game_moves", "game_initial_state", "game_players"):
        assert _run_sql(canonical, f"SELECT COUNT(*) FROM {table} WHERE game_id = 'orphan'") == [(0,)]


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
def test_source_that_lost_its_moves_does_not_keep_a_good_copy_out(kind: str, tmp_path: Path) -> None:
    """Databases made without move_json still exist, and one may be read before a good one."""
    daemon = _make_daemon(kind, tmp_path)
    canonical = tmp_path / "canonical" / "canonical_square8_2p.db"
    lost = _make_db(tmp_path / "lost.db", {"g1": SQUARE8_2P})
    _run_sql(lost, "ALTER TABLE game_moves DROP COLUMN move_json")

    assert _merge(kind, daemon, lost, canonical)["merged"] == 0
    assert _merge(kind, daemon, _make_db(tmp_path / "good.db", {"g1": SQUARE8_2P}), canonical)["merged"] == 1
    assert _moves_by_game(canonical) == {"g1": _expected(SQUARE8_2P)}


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
def test_damaged_canonical_database_is_not_touched(kind: str, tmp_path: Path) -> None:
    daemon = _make_daemon(kind, tmp_path)
    canonical = _make_db(tmp_path / "canonical" / "canonical_square8_2p.db", {"old": SQUARE8_2P})
    _free_used_pages(canonical)
    before = canonical.read_bytes()

    with pytest.raises(sqlite3.DatabaseError, match="is damaged"):
        _merge(kind, daemon, _make_db(tmp_path / "a.db", {"a": SQUARE8_2P}), canonical)

    assert canonical.read_bytes() == before


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
def test_canonical_database_that_lost_moves_is_not_touched(kind: str, tmp_path: Path) -> None:
    daemon = _make_daemon(kind, tmp_path)
    canonical = _make_db(tmp_path / "canonical" / "canonical_square8_2p.db", {"lost": SQUARE8_2P})
    _run_sql(canonical, "ALTER TABLE game_moves DROP COLUMN move_json")
    before = canonical.read_bytes()

    with pytest.raises(LostMovesError, match="1 games whose moves were lost"):
        _merge(kind, daemon, _make_db(tmp_path / "a.db", {"a": SQUARE8_2P}), canonical)

    assert canonical.read_bytes() == before


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
@pytest.mark.parametrize("damage", ["hidden by an index", "last moves gone"])
def test_shortened_game_does_not_keep_the_full_copy_out(kind: str, damage: str, tmp_path: Path, caplog) -> None:
    daemon = _make_daemon(kind, tmp_path)
    canonical = tmp_path / "canonical" / "canonical_square8_2p.db"
    source = _make_db(tmp_path / "source.db", {"a": SQUARE8_2P})
    if damage == "hidden by an index":
        _hide_last_moves(source)
    else:
        _run_sql(source, "DELETE FROM game_moves WHERE move_number > 5")
    assert _merge(kind, daemon, source, canonical)["merged"] == 0
    assert ("is damaged" if damage == "hidden by an index" else "Left out game a: it has 6 moves") in caplog.text

    assert _merge(kind, daemon, _make_db(tmp_path / "full.db", {"a": SQUARE8_2P}), canonical)["merged"] == 1
    assert _moves_by_game(canonical) == {"a": _expected(SQUARE8_2P)}


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
@pytest.mark.parametrize("number", ["x", (3).to_bytes(8, "little")])
def test_game_with_a_bad_move_number_is_left_out_alone(kind: str, number, tmp_path: Path) -> None:
    daemon = _make_daemon(kind, tmp_path)
    canonical = tmp_path / "canonical" / "canonical_square8_2p.db"
    games = {"a": SQUARE8_2P, "b": SQUARE8_2P, "c": SQUARE8_2P}
    source = _make_db(tmp_path / "source.db", games)
    _run_sql(source, "UPDATE game_moves SET move_number = ? WHERE game_id = 'b' AND move_number = 3", number)
    assert _merge(kind, daemon, source, canonical)["merged"] == 2
    assert _moves_by_game(canonical) == dict.fromkeys(("a", "c"), _expected(SQUARE8_2P))

    assert _merge(kind, daemon, _make_db(tmp_path / "full.db", games), canonical)["merged"] == 1
    assert _moves_by_game(canonical) == dict.fromkeys(games, _expected(SQUARE8_2P))


@pytest.mark.parametrize("kind", ["cluster", "comprehensive"])
def test_unexpected_error_leaves_no_part_of_a_game(kind: str, tmp_path: Path) -> None:
    def fail_after_b(source, target, game_id):
        copy_game_data(source, target, game_id)
        if game_id == "b":
            raise TypeError("made up")

    daemon = _make_daemon(kind, tmp_path)
    canonical = tmp_path / "canonical" / "canonical_square8_2p.db"
    source = _make_db(tmp_path / "source.db", {"a": SQUARE8_2P, "b": SQUARE8_2P, "c": SQUARE8_2P})
    with patch(f"app.coordination.{kind}_consolidation_daemon.copy_game_data", fail_after_b):
        assert _merge(kind, daemon, source, canonical)["merged"] == 2
    assert _moves_by_game(canonical) == dict.fromkeys(("a", "c"), _expected(SQUARE8_2P))
    assert _run_sql(canonical, "SELECT COUNT(*) FROM game_moves WHERE game_id = 'b'") == [(0,)]
