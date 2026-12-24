"""DataConsolidationDaemon must not lose games: made-up databases, real replays."""

import asyncio
import sqlite3
import time
from contextlib import closing
from unittest.mock import patch

import pytest

from app.coordination.canonical_schema import _open_read_only, ensure_canonical_schema
from app.coordination.data_consolidation_daemon import ConsolidationConfig, DataConsolidationDaemon
from app.db import GameReplayDB
from app.db.replay_serialization import _compress_json
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state

SQUARE8_2P = (BoardType.SQUARE8, 2)
HEX8_3P = (BoardType.HEX8, 3)


def _play(board_type, num_players):
    initial = state = create_initial_state(board_type, num_players=num_players)
    moves = []
    for _ in range(8):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            requirement = GameEngine.get_phase_requirement(state, state.current_player)
            move = GameEngine.synthesize_bookkeeping_move(requirement, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move)
    return initial, state, moves


def _make_db(path, games):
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


@pytest.mark.parametrize("damaged", ["import", "canonical"])
def test_import_stays_if_an_index_hides_moves(daemon, tmp_path, damaged):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})
    if damaged == "canonical":
        _hide_last_moves(_make_db(tmp_path / "canonical_square8_2p.db", {"a": SQUARE8_2P}))
    else:
        _hide_last_moves(source)
    _consolidate(daemon)
    assert source.exists()


def test_import_that_changes_during_the_check_stays(daemon, tmp_path):
    source = _make_db(tmp_path / "owc_imports" / "a.db", {"a": SQUARE8_2P})

    def save_another(*_):
        _make_db(source, {"late": SQUARE8_2P})

    with patch("app.coordination.data_consolidation_daemon.find_game_not_in_canonical", side_effect=save_another):
        assert _consolidate(daemon).games_merged == 1
    assert source.exists()
    assert _consolidate(daemon).games_merged == 1
    assert not source.exists()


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
