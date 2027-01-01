"""DataConsolidationDaemon must not lose games: made-up databases, real replays."""

import asyncio
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.canonical_schema import _open_read_only, copy_game_data, ensure_canonical_schema
from app.coordination.data_consolidation_daemon import ConsolidationConfig, DataConsolidationDaemon
from app.coordination.disk_space_manager_daemon import DiskSpaceConfig, DiskSpaceManagerDaemon, DiskStatus
from app.db import GameReplayDB
from app.db.replay_serialization import _compress_json
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from tests.fixtures.replay_check import every_game_passes

SQUARE8_2P = (BoardType.SQUARE8, 2)
HEX8_3P = (BoardType.HEX8, 3)


@pytest.fixture(autouse=True)
def _every_game_passes(monkeypatch):
    every_game_passes(monkeypatch)


def _play(board_type, num_players, num_moves=8):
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


def _make_db(path, games, history=False):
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
            store_history_entries=history,
        )
    db.close()
    _run_sql(path, "UPDATE games SET game_status = 'completed'")
    return path


def _run_sql(path, sql, *args):
    with closing(sqlite3.connect(path)) as conn, conn:
        return conn.execute(sql, args).fetchall()


def _moves_by_game(path):
    db = GameReplayDB(str(path))
    games = {meta["game_id"]: [(m.type, m.to) for m in moves] for meta, _, moves in db.iterate_games()}
    db.close()
    return games


def _expected(config):
    return [(m.type, m.to) for m in _play(*config)[2]]


@pytest.fixture
def daemon(tmp_path):
    with patch("app.coordination.data_consolidation_daemon.safe_emit_event"):
        yield DataConsolidationDaemon(
            ConsolidationConfig(data_dir=tmp_path, canonical_dir=tmp_path, min_games_for_consolidation=1)
        )


def _consolidate(daemon, config=SQUARE8_2P):
    return asyncio.run(daemon._consolidate_config(config[0].value, config[1]))


def test_new_canonical_database_keeps_the_moves(daemon, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})

    assert _consolidate(daemon).games_merged == 1

    assert _moves_by_game(tmp_path / "canonical_square8_2p.db") == {"a": _expected(SQUARE8_2P)}
    assert not source.exists()


def test_canonical_database_of_an_earlier_version_keeps_new_moves(daemon, tmp_path):
    canonical = tmp_path / "canonical_square8_2p.db"
    ensure_canonical_schema(canonical)
    for column in ("move_json", "turn_number", "phase", "timestamp", "think_time_ms"):
        _run_sql(canonical, f"ALTER TABLE game_moves DROP COLUMN {column}")
    _make_db(tmp_path / "selfplay" / "a.db", {"a": SQUARE8_2P})

    assert _consolidate(daemon).games_merged == 1

    assert _moves_by_game(canonical) == {"a": _expected(SQUARE8_2P)}


def _lose_moves(path):
    """Leave a database as the versions without move_json made it."""
    _run_sql(path, "ALTER TABLE game_moves DROP COLUMN move_json")


@pytest.mark.parametrize("empty_column", [False, True])
def test_canonical_database_that_lost_moves_is_not_touched(daemon, tmp_path, empty_column):
    """Nor is an import with the good copies."""
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"lost": SQUARE8_2P})
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"lost": SQUARE8_2P, "a": SQUARE8_2P})
    _lose_moves(canonical)
    if empty_column:
        _run_sql(canonical, "ALTER TABLE game_moves ADD COLUMN move_json TEXT")
    before = canonical.read_bytes()

    stats = _consolidate(daemon)

    assert not stats.success
    assert "1 games whose moves were lost" in stats.error
    assert canonical.read_bytes() == before
    assert source.exists()


@pytest.mark.parametrize(
    "difference",
    [
        "UPDATE game_moves SET move_json = json_set(move_json, '$.to.x', 7) WHERE move_number = 6 AND game_id = 'a'",
        "UPDATE game_moves SET player = 2 WHERE move_number = 0 AND game_id = 'a'",
        "DELETE FROM game_moves WHERE move_number = 7 AND game_id = 'a'",
        "UPDATE game_moves SET move_json = '{' WHERE move_number = 6 AND game_id = 'a'",
    ],
)
def test_import_stays_while_a_move_differs(daemon, tmp_path, difference):
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P, "b": SQUARE8_2P})
    _run_sql(canonical, difference)
    assert _consolidate(daemon).games_merged == 1
    assert source.exists()

    copy = _make_db(tmp_path / "owc_imports" / "b.db", {"b": SQUARE8_2P})
    assert _consolidate(daemon).games_duplicate == 3
    assert not copy.exists()


def _check_again(daemon, tmp_path, *, in_import="", in_canonical=""):
    """Consolidate an import whose only game canonical has already, and tell whether the import stays."""
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    for path, sql in ((source, in_import), (canonical, in_canonical)):
        if sql:
            _run_sql(path, sql)
    assert _consolidate(daemon).games_duplicate == 1
    return source.exists()


SET_START = "UPDATE game_initial_state SET initial_state_json = "


@pytest.mark.parametrize(
    ("change", "stays"),
    [
        ("DELETE FROM game_initial_state", True),
        (SET_START + "json_set(initial_state_json, '$.currentPlayer', 2)", True),
        (SET_START + "json_set(initial_state_json, '$.id', 'other', '$.createdAt', '2026-01-01T00:00:00')", False),
        ("UPDATE games SET winner = 2", True),
        ("UPDATE games SET termination_reason = 'other'", True),
        ("UPDATE games SET game_status = 'finished'", True),
        ("UPDATE games SET source = 'other', quality_score = 1", False),
    ],
)
def test_import_stays_while_start_or_result_differ(daemon, tmp_path, change, stays):
    assert _check_again(daemon, tmp_path, in_canonical=change) == stays


def test_import_with_the_winner_that_canonical_lacks_stays(daemon, tmp_path):
    assert _check_again(daemon, tmp_path, in_import="UPDATE games SET winner = 1")


def test_import_with_move_probs_that_canonical_lacks_stays(daemon, tmp_path):
    assert _check_again(daemon, tmp_path, in_import="UPDATE game_moves SET move_probs = '{}' WHERE move_number = 3")


def test_import_without_what_canonical_has_goes(daemon, tmp_path):
    assert not _check_again(
        daemon, tmp_path, in_import="DELETE FROM game_initial_state", in_canonical="UPDATE game_moves SET move_probs = '{}'"
    )


@pytest.mark.parametrize("start", ["cut off", "[]", "5"])
def test_import_whose_start_cannot_be_read_stays(daemon, tmp_path, start):
    """Even if canonical has the very same data."""
    change = SET_START + f"'{start}'"
    assert _check_again(daemon, tmp_path, in_import=change, in_canonical=change)


def test_starting_position_can_be_compressed_in_one_of_them(daemon, tmp_path):
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    ((start,),) = _run_sql(source, "SELECT initial_state_json FROM game_initial_state")
    _run_sql(canonical, "UPDATE game_initial_state SET initial_state_json = ?, compressed = 1", _compress_json(start))
    _consolidate(daemon)
    assert not source.exists()


@pytest.mark.parametrize("table", ["game_moves", "game_initial_state", "game_state_snapshots", "game_players"])
def test_import_with_rows_of_an_unknown_game_stays(daemon, tmp_path, table):
    source = _make_db(tmp_path / "owc_imports" / "b.db", {"a": SQUARE8_2P, "lost": SQUARE8_2P})
    for other in {"games", "game_moves", "game_initial_state", "game_state_snapshots", "game_players"} - {table}:
        _run_sql(source, f"DELETE FROM {other} WHERE game_id = 'lost'")
    _consolidate(daemon)
    assert source.exists()


def _hide_last_moves(path):
    """Damage a database: 3 moves stay in the table, but its indexes don't list them."""
    _run_sql(path, "PRAGMA journal_mode = DELETE")
    ((page_size,),) = _run_sql(path, "PRAGMA page_size")
    indexes = _run_sql(path, "SELECT rootpage FROM sqlite_master WHERE type = 'index' AND tbl_name = 'game_moves'")
    data = bytearray(path.read_bytes())
    for (page,) in indexes:
        start = (page - 1) * page_size
        assert data[start] == 10  # A leaf, with its number of entries in bytes 3 and 4
        entries = int.from_bytes(data[start + 3 : start + 5], "big")
        data[start + 3 : start + 5] = (entries - 3).to_bytes(2, "big")
    path.write_bytes(data)
    assert _run_sql(path, "PRAGMA integrity_check(1)") != [("ok",)]
    assert len(_run_sql(path, "SELECT 1 FROM game_moves NOT INDEXED")) == 8
    assert len(_run_sql(path, "SELECT move_json FROM game_moves WHERE game_id = 'a'")) == 5


def _free_used_pages(path):
    """Damage a database: its list of free pages names pages in use. All games stay readable.

    New rows are then written over old ones, without an error.
    """
    _run_sql(path, "PRAGMA journal_mode = DELETE")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE gone (value BLOB)")
        conn.executemany("INSERT INTO gone VALUES (zeroblob(3000))", [()] * 10)
        conn.execute("DROP TABLE gone")
    ((page_size,),) = _run_sql(path, "PRAGMA page_size")
    used = _run_sql(path, "SELECT rootpage FROM sqlite_master WHERE type = 'table' AND name IN ('games', 'game_moves')")
    data = bytearray(path.read_bytes())
    trunk = (int.from_bytes(data[32:36], "big") - 1) * page_size
    for i, (page,) in enumerate(used):
        data[trunk + 8 + 4 * i : trunk + 12 + 4 * i] = page.to_bytes(4, "big")
    path.write_bytes(data)
    assert _run_sql(path, "PRAGMA integrity_check(1)") != [("ok",)]


def test_damaged_canonical_database_gets_no_games(daemon, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "b.db", {"b": SQUARE8_2P})
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    _free_used_pages(canonical)
    before = canonical.read_bytes()
    for _ in range(2):
        assert "is damaged" in _consolidate(daemon).error
    assert canonical.read_bytes() == before
    assert _moves_by_game(canonical) == {"a": _expected(SQUARE8_2P)}
    assert source.exists()


def test_import_stays_if_canonical_has_its_games_but_is_damaged(disk_manager, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    _free_used_pages(_make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P}))
    assert "is damaged" in disk_manager._why_import_stays(source)


def test_canonical_database_is_checked_again_only_once_it_changed(tmp_path):
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    ensure_canonical_schema(canonical)  # Adds a column, so the next one checks again
    ensure_canonical_schema(canonical)
    with patch("app.coordination.canonical_schema.refuse_damaged") as check:
        ensure_canonical_schema(canonical)
        check.assert_not_called()
    _free_used_pages(canonical)
    with pytest.raises(sqlite3.DatabaseError, match="is damaged"):
        ensure_canonical_schema(canonical)


@pytest.mark.parametrize("missing", [True, False])
def test_empty_canonical_database_keeps_its_wal(tmp_path, missing):
    canonical = tmp_path / "canonical_square8_2p.db"
    if not missing:
        canonical.touch()
    wal = tmp_path / "canonical_square8_2p.db-wal"
    wal.write_bytes(b"games")
    with pytest.raises(sqlite3.DatabaseError, match="may hold them"):
        ensure_canonical_schema(canonical)
    assert wal.read_bytes() == b"games"


@pytest.mark.parametrize("damaged", ["import", "canonical"])
def test_import_stays_if_an_index_hides_moves(daemon, tmp_path, damaged):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    if damaged == "canonical":
        _hide_last_moves(_make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P}))
    else:
        _hide_last_moves(source)
    _consolidate(daemon)
    assert source.exists()


def test_damaged_import_stays_if_canonical_has_the_part_it_shows(daemon, tmp_path, caplog):
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    _run_sql(canonical, "DELETE FROM game_moves WHERE move_number > 4")
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    _hide_last_moves(source)
    assert _consolidate(daemon).games_duplicate == 1
    assert source.exists()
    assert "is damaged" in caplog.text


@pytest.mark.parametrize("damage", ["hidden by an index", "last moves gone", "first moves gone", "gap"])
def test_shortened_game_does_not_keep_the_full_copy_out(daemon, tmp_path, caplog, damage):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    if damage == "hidden by an index":
        _hide_last_moves(source)
    elif damage == "last moves gone":
        _run_sql(source, "DELETE FROM game_moves WHERE move_number > 5")
    else:
        first = 0 if damage == "first moves gone" else 3
        _run_sql(source, "DELETE FROM game_moves WHERE move_number IN (?, ? + 1)", first, first)
        _run_sql(source, "UPDATE games SET total_moves = 6")
    assert _consolidate(daemon).games_merged == 0
    assert source.exists()
    assert ("is damaged" if damage == "hidden by an index" else "Error inserting game a: it has") in caplog.text

    full = _make_db(tmp_path / "owc_imports" / "b.db", {"a": SQUARE8_2P})
    assert _consolidate(daemon).games_merged == 1
    assert _moves_by_game(tmp_path / "canonical_square8_2p.db") == {"a": _expected(SQUARE8_2P)}
    assert not full.exists()


@pytest.mark.parametrize("number", ["x", (3).to_bytes(8, "little")])
def test_game_with_a_bad_move_number_is_left_out_alone(daemon, tmp_path, number):
    games = {"a": SQUARE8_2P, "b": SQUARE8_2P, "c": SQUARE8_2P}
    source = _make_db(tmp_path / "owc_imports" / "a.db", games)
    _run_sql(source, "UPDATE game_moves SET move_number = ? WHERE game_id = 'b' AND move_number = 3", number)
    assert _consolidate(daemon).games_merged == 2
    assert source.exists()
    canonical = tmp_path / "canonical_square8_2p.db"
    assert _moves_by_game(canonical) == dict.fromkeys(("a", "c"), _expected(SQUARE8_2P))

    _make_db(tmp_path / "owc_imports" / "b.db", games)
    assert _consolidate(daemon).games_merged == 1
    assert _moves_by_game(canonical) == dict.fromkeys(games, _expected(SQUARE8_2P))


def test_unexpected_error_leaves_no_part_of_a_game(daemon, tmp_path):
    def fail_after_b(source, target, game_id):
        copy_game_data(source, target, game_id)
        if game_id == "b":
            raise TypeError("made up")

    _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P, "b": SQUARE8_2P, "c": SQUARE8_2P})
    with patch("app.coordination.data_consolidation_daemon.copy_game_data", fail_after_b):
        assert _consolidate(daemon).games_merged == 2
    canonical = tmp_path / "canonical_square8_2p.db"
    assert _moves_by_game(canonical) == dict.fromkeys(("a", "c"), _expected(SQUARE8_2P))
    assert _run_sql(canonical, "SELECT COUNT(*) FROM game_moves WHERE game_id = 'b'") == [(0,)]


def test_moves_can_be_numbered_from_1(daemon, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    _run_sql(source, "UPDATE game_moves SET move_number = move_number + 100")
    _run_sql(source, "UPDATE game_moves SET move_number = move_number - 99")
    assert _consolidate(daemon).games_merged == 1
    assert not source.exists()


CHOICE = "INSERT INTO game_choices VALUES ('a', 3, 'line', 1, '[1, 2]', '1', NULL)"


@pytest.mark.parametrize(
    "extra",
    [
        "UPDATE game_moves SET move_json = json_set(move_json, '$.note', 'x') WHERE move_number = 4",
        "UPDATE games SET rng_seed = 42",
        "UPDATE games SET metadata_json = json_set(metadata_json, '$.note', 'x')",
        "UPDATE games SET metadata_json = 'cut off'",
        "UPDATE game_players SET player_number = 3 WHERE player_number = 2",
        CHOICE,
    ],
)
def test_import_with_more_than_canonical_has_stays(daemon, tmp_path, extra):
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    _run_sql(source, extra)
    assert _consolidate(daemon).games_duplicate == 1
    assert source.exists()

    _run_sql(canonical, extra)
    _consolidate(daemon)
    assert not source.exists()


def test_import_with_choices_stays_if_canonical_has_no_table_for_them(daemon, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    _run_sql(source, CHOICE)
    assert _consolidate(daemon).games_merged == 1
    assert source.exists()


def test_import_goes_if_only_canonical_has_more(daemon, tmp_path):
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    _run_sql(canonical, "UPDATE games SET rng_seed = 42, metadata_json = json_set(metadata_json, '$.note', 'x')")
    _run_sql(canonical, "UPDATE game_moves SET move_json = json_set(move_json, '$.note', 'x')")
    _run_sql(source, "DELETE FROM game_players")
    _consolidate(daemon)
    assert not source.exists()


def test_lost_history_entries_are_logged(daemon, tmp_path, caplog):
    """Nearly every import has them, so they don't keep it."""
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P}, history=True)
    with caplog.at_level("INFO"):
        assert _consolidate(daemon).games_merged == 1
    assert not source.exists()
    assert "Only the import has its 8 rows of game_history_entries" in caplog.text


def test_import_that_changes_during_the_check_stays(daemon, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})

    def save_another(*_):
        _make_db(source, {"late": SQUARE8_2P})

    with patch("app.coordination.data_consolidation_daemon.find_game_not_in_canonical", side_effect=save_another):
        assert _consolidate(daemon).games_merged == 1
    assert source.exists()
    assert _consolidate(daemon).games_merged == 1
    assert not source.exists()


def _count_rows(path, game_id):
    tables = ("game_moves", "game_initial_state", "game_state_snapshots", "game_players")
    return [_run_sql(path, f"SELECT COUNT(*) FROM {t} WHERE game_id = ?", game_id)[0][0] for t in tables]


def test_rows_left_under_an_id_are_replaced(daemon, tmp_path):
    """Those of a game that is at most as long as the new copy."""
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    _run_sql(canonical, "DELETE FROM games")
    _run_sql(canonical, "UPDATE game_moves SET move_number = move_number + 20 WHERE move_number < 5")
    _run_sql(canonical, "UPDATE game_state_snapshots SET move_number = 3")
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})

    assert _consolidate(daemon).games_merged == 1

    assert _moves_by_game(canonical) == {"a": _expected(SQUARE8_2P)}
    assert _count_rows(canonical, "a") == [8, 1, 1, 2]
    assert not source.exists()


@pytest.mark.parametrize("left", ["game_moves", "game_state_snapshots", "game_history_entries"])
def test_rows_left_of_a_longer_game_stay(daemon, tmp_path, caplog, left):
    """Where its moves were lost, the last state still has the history."""
    canonical = _make_db(
        tmp_path / "canonical_square8_2p.db", {"a": (*SQUARE8_2P, 12)}, history=left == "game_history_entries"
    )
    _run_sql(canonical, "DELETE FROM games")
    if left != "game_moves":
        _run_sql(canonical, "DELETE FROM game_moves WHERE move_number > 4")
    if left == "game_history_entries":
        _run_sql(canonical, "DELETE FROM game_state_snapshots")
    before = _count_rows(canonical, "a")
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P, "b": SQUARE8_2P})

    assert _consolidate(daemon).games_merged == 1

    assert _moves_by_game(canonical) == {"b": _expected(SQUARE8_2P)}
    assert _count_rows(canonical, "a") == before
    assert source.exists()
    assert "Error inserting game a: rows left under this id hold 12 moves, more than the 8" in caplog.text


@pytest.fixture
def disk_manager(tmp_path):
    manager = DiskSpaceManagerDaemon(DiskSpaceConfig(emit_events=False))
    manager._root_path = tmp_path
    manager.config.games_dir = "."
    return manager


@pytest.mark.parametrize("damaged", [7, 12])
def test_damaged_rows_left_of_a_longer_game_stay(daemon, tmp_path, damaged):
    """Its readable moves can be fewer than those of the new copy, and still be later ones."""
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": (*SQUARE8_2P, 12)})
    for table in ("games", "game_state_snapshots"):
        _run_sql(canonical, f"DELETE FROM {table}")
    _run_sql(canonical, "UPDATE game_moves SET move_json = 'cut off' WHERE move_number < ?", damaged)
    query = "SELECT move_number, move_json FROM game_moves WHERE game_id = 'a' ORDER BY 1"
    before = _run_sql(canonical, query)
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})

    assert _consolidate(daemon).games_merged == 0

    assert _run_sql(canonical, query) == before
    assert source.exists()


def _make_old(path):
    os.utime(path, (time.time() - 5 * 86400,) * 2)


def _fill_disk(manager, percent):
    manager._current_status = DiskStatus(
        path="", total_gb=100, used_gb=percent, free_gb=100 - percent, usage_percent=percent,
        needs_cleanup=True, is_warning=True, is_critical=True, is_emergency=True,
    )  # fmt: skip


def test_disk_cleanup_deletes_only_imports_that_are_merged(daemon, disk_manager, tmp_path, caplog):
    imports = tmp_path / "owc_imports"
    _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    merged = _make_db(imports / "merged.db", {"a": SQUARE8_2P})
    new = _make_db(imports / "new.db", {"a": SQUARE8_2P, "b": SQUARE8_2P})
    broken = imports / "broken.db"
    broken.write_bytes(b"not a database" * 100)
    for path in (merged, new, broken):
        _make_old(path)
    recent = _make_db(imports / "recent.db", {"a": SQUARE8_2P})
    _fill_disk(disk_manager, 97)

    for _ in range(2):  # While the disk is full, each cycle names them again
        caplog.clear()
        disk_manager._cleanup_old_owc_imports()
        assert "The disk is 97% full. Not deleting 2 owc_imports" in caplog.text
        assert "new.db (0.0GB: game b isn't in full in its canonical database" in caplog.text
        assert "broken.db (0.0GB: it can't be checked: file is not a database" in caplog.text
    assert [path.exists() for path in (merged, new, broken, recent)] == [False, True, True, True]

    # Once the games are merged, it goes
    assert _consolidate(daemon).games_merged == 1
    assert not new.exists()


def test_disk_cleanup_looks_again_once_an_import_changed(disk_manager, tmp_path):
    _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P, "b": SQUARE8_2P})
    with closing(sqlite3.connect(source)) as conn:
        _make_old(source)
        disk_manager._cleanup_old_owc_imports()
        assert source.exists()
        # This change is only in the WAL file
        for table in ("game_moves", "game_initial_state", "game_state_snapshots", "game_players", "games"):
            conn.execute(f"DELETE FROM {table} WHERE game_id = 'b'")
        conn.commit()
        disk_manager._cleanup_old_owc_imports()
    assert not source.exists()


def test_disk_cleanup_of_an_import_left_by_a_crash(disk_manager, tmp_path):
    """The check writes its WAL file into it, which makes it a new file once."""
    _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    source = tmp_path / "owc_imports" / "a.db"
    writing = _make_db(tmp_path / "writing.db", {"a": SQUARE8_2P})
    source.parent.mkdir()
    with closing(sqlite3.connect(writing)) as conn:
        conn.execute("UPDATE games SET source = 'late'")
        conn.commit()
        for suffix in ("", "-wal"):
            path = source.with_name(source.name + suffix)
            path.write_bytes(writing.with_name(writing.name + suffix).read_bytes())
            _make_old(path)
    disk_manager._cleanup_old_owc_imports()
    assert source.exists()
    _make_old(source)
    disk_manager._cleanup_old_owc_imports()
    assert not source.exists()


def test_disk_cleanup_keeps_an_import_that_changes_during_the_check(disk_manager, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    _make_old(source)

    def change(*_):
        source.touch()

    with patch("app.coordination.disk_space_manager_daemon.find_game_not_in_canonical", side_effect=change):
        disk_manager._cleanup_old_owc_imports()
    assert source.exists()


def test_disk_cleanup_over_the_size_limit_keeps_what_is_not_merged(disk_manager, tmp_path, monkeypatch, caplog):
    imports = tmp_path / "owc_imports"
    _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    new = [_make_db(imports / f"{name}.db", {name: SQUARE8_2P}) for name in ("b", "c")]
    merged = _make_db(imports / "merged.db", {"a": SQUARE8_2P})
    real_stat = Path.stat

    def huge(path, **kwargs):
        stat = real_stat(path, **kwargs)
        if path.suffix != ".db":
            return stat
        return os.stat_result((*stat[:6], 40 * 1024**3, *stat[7:]))

    monkeypatch.setattr(Path, "stat", huge)
    disk_manager._cleanup_old_owc_imports()
    monkeypatch.undo()

    assert all(path.exists() for path in new)
    assert "The folder has 80GB, over its limit of 50GB. Not deleting 2 owc_imports" in caplog.text
    assert not merged.exists()


def test_disk_cleanup_does_not_compare_a_kept_import_every_time(disk_manager, tmp_path, caplog):
    new = _make_db(tmp_path / "owc_imports" / "new.db", {"b": SQUARE8_2P})
    _make_old(new)
    with patch("app.coordination.disk_space_manager_daemon.find_game_not_in_canonical", return_value="b") as find:
        for _ in range(3):
            disk_manager._cleanup_old_owc_imports()
        assert find.call_count == 1
        assert caplog.text.count("Not deleting") == 1

        checked_at, version, reason = disk_manager._imports_kept[new]
        disk_manager._imports_kept[new] = (checked_at - 86401, version, reason)
        disk_manager._cleanup_old_owc_imports()
        assert find.call_count == 2
    assert new.exists()


def test_disk_cleanup_keeps_a_wal_file_without_a_filled_database(disk_manager, tmp_path, caplog):
    """All games may be in it, and SQLite would delete it on opening the empty database."""
    imports = tmp_path / "owc_imports"
    imports.mkdir()
    for name in ("empty.db", "started.db"):
        (imports / name).touch()
    for name in ("started.db-wal", "missing.db-wal"):
        (imports / name).write_bytes(b"x" * 100)
    before = set(imports.iterdir())

    for _ in range(3):  # Without a full disk, they are named once a day
        disk_manager._cleanup_old_owc_imports()

    assert set(imports.iterdir()) == before  # The empty one may be a copy that has just started
    assert caplog.text.count("Not deleting 2 owc_imports") == 1
    for name in ("started", "missing"):
        assert f"{name}.db-wal (0.0GB: its database is empty or missing)" in caplog.text


def test_import_with_an_unfinished_game_stays(daemon, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P, "b": SQUARE8_2P})
    _run_sql(source, "UPDATE games SET game_status = 'active' WHERE game_id = 'b'")
    assert _consolidate(daemon).games_merged == 1
    assert source.exists()


def test_import_that_lost_its_moves_is_neither_merged_nor_deleted(daemon, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    _lose_moves(source)

    assert _consolidate(daemon).games_merged == 0

    assert source.exists()
    assert _moves_by_game(tmp_path / "canonical_square8_2p.db") == {}


def test_import_goes_only_after_its_last_config(daemon, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "both.db", {"a": SQUARE8_2P, "b": HEX8_3P})

    assert _consolidate(daemon, SQUARE8_2P).games_merged == 1
    assert source.exists()
    assert _consolidate(daemon, SQUARE8_2P).games_duplicate == 1
    assert source.exists()

    assert _consolidate(daemon, HEX8_3P).games_merged == 1
    assert not source.exists()
    assert _moves_by_game(tmp_path / "canonical_hex8_3p.db") == {"b": _expected(HEX8_3P)}


def test_folder_with_a_similar_name_is_left_alone(daemon, tmp_path):
    backup = _make_db(tmp_path / "owc_imports_backup" / "a.db", {"a": SQUARE8_2P})
    assert _consolidate(daemon).games_merged == 1
    assert backup.exists()


@pytest.mark.parametrize("table", ["games", "game_moves"])
def test_game_that_cannot_be_copied_stays_in_its_import(daemon, tmp_path, table):
    """Nothing of it is kept, the other games are, and a later attempt succeeds."""
    canonical = tmp_path / "canonical_square8_2p.db"
    ensure_canonical_schema(canonical)
    column = "move_number = 5 AND NEW.game_id" if table == "game_moves" else "game_id"
    _run_sql(
        canonical,
        f"CREATE TRIGGER fail BEFORE INSERT ON {table} WHEN NEW.{column} = 'b' "
        "BEGIN SELECT RAISE(ABORT, 'disk trouble'); END",
    )
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P, "b": SQUARE8_2P, "c": SQUARE8_2P})

    assert _consolidate(daemon).games_merged == 2
    assert source.exists()
    assert _moves_by_game(canonical).keys() == {"a", "c"}
    assert _run_sql(canonical, "SELECT COUNT(*) FROM game_moves WHERE game_id = 'b'") == [(0,)]

    _run_sql(canonical, "DROP TRIGGER fail")
    assert _consolidate(daemon).games_merged == 1
    assert not source.exists()
    assert _moves_by_game(canonical)["b"] == _expected(SQUARE8_2P)


def test_locked_canonical_database_keeps_the_import(daemon, tmp_path, monkeypatch):
    canonical = tmp_path / "canonical_square8_2p.db"
    ensure_canonical_schema(canonical)
    monkeypatch.setattr("app.coordination.data_consolidation_daemon.ensure_canonical_schema", lambda path: None)
    monkeypatch.setattr("app.coordination.data_consolidation_daemon.SQLITE_TIMEOUT", 0.1)
    monkeypatch.setattr("app.coordination.canonical_replay_check.SQLITE_TIMEOUT", 0.1)
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})

    with closing(sqlite3.connect(canonical)) as other:
        other.execute("BEGIN IMMEDIATE")
        assert _consolidate(daemon).games_merged == 0
    assert source.exists()

    assert _consolidate(daemon).games_merged == 1
    assert not source.exists()


def test_failed_merge_puts_the_trigger_back(daemon, tmp_path, monkeypatch):
    canonical = tmp_path / "canonical_square8_2p.db"
    GameReplayDB(str(canonical)).close()
    _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})

    def fail(*args):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(daemon, "_batch_count_moves", fail)
    assert _consolidate(daemon).games_merged == 0
    assert (tmp_path / "owc_imports" / "a.db").exists()
    assert _run_sql(canonical, "SELECT 1 FROM sqlite_master WHERE name = 'enforce_moves_on_insert'")


def test_moves_are_counted_within_sqlites_limit(daemon, tmp_path):
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
        conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER)")
        game_ids = [f"g{i}" for i in range(1200)]
        conn.executemany("INSERT INTO game_moves VALUES (?, 0)", [(g,) for g in game_ids])
        assert daemon._batch_count_moves(conn, game_ids) == dict.fromkeys(game_ids, 1)


def test_config_in_its_cooldown_stays_queued(daemon):
    daemon._pending_configs = {"hex8_2p"}
    daemon._last_consolidation["hex8_2p"] = time.time()
    with patch("app.utils.resource_guard.coordinator_resource_gate", return_value=True):
        asyncio.run(daemon._process_pending_consolidations())
    assert daemon._pending_configs == {"hex8_2p"}


def test_closed_wal_database_can_be_checked(tmp_path):
    canonical = _make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P})
    assert _run_sql(canonical, "PRAGMA journal_mode") == [("wal",)]
    for suffix in ("-wal", "-shm"):
        canonical.with_name(canonical.name + suffix).unlink(missing_ok=True)
    before = canonical.read_bytes()
    with _open_read_only(canonical) as conn:
        assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (1,)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM games")
    assert canonical.read_bytes() == before
