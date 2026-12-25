"""A game gets into a canonical database only if it passes the replay check. Whole made-up games."""

from __future__ import annotations

import asyncio
import logging
import random
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.coordination import canonical_replay_check, canonical_schema, pulled_databases
from app.coordination.canonical_replay_check import ReplayRound, failing_files, warn_about_failing_files
from app.coordination.canonical_schema import ensure_canonical_schema
from app.coordination.cluster_consolidation_daemon import (
    ClusterConsolidationConfig,
    ClusterConsolidationDaemon,
    SyncStats,
)
from app.coordination.comprehensive_consolidation_daemon import (
    ComprehensiveConsolidationConfig,
    ComprehensiveConsolidationDaemon,
)
from app.coordination.data_consolidation_daemon import ConsolidationConfig, DataConsolidationDaemon
from app.coordination.sync_pull_mixin import MAX_KEPT_MERGE_ATTEMPTS
from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.training import replay_filter
from app.training.initial_state import create_initial_state
from app.training.replay_filter import REPLAY_FILTER_VERSION, stored_game_problem
from app.training.search_policy import policy_moves
from app.utils.game_discovery import GameDiscovery
from scripts import report_canonical_replay
from tests.unit.coordination.test_sync_pull_mixin_safety import _Daemon, _pull

WAYS = ["data", "cluster", "comprehensive", "pulled"]
CANONICAL = "canonical_hex8_2p.db"


@pytest.fixture(scope="module")
def game():
    """A whole game: its start, moves and end."""
    rng = random.Random(1)
    start = state = create_initial_state(BoardType.HEX8, num_players=2)
    moves = []
    while state.game_status == GameStatus.ACTIVE:
        moves.append(rng.choice(policy_moves(state)))
        state = GameEngine.apply_move(state, moves[-1])
    return start, moves, state


@pytest.fixture(autouse=True)
def _nothing_seen_yet(monkeypatch):
    monkeypatch.setattr(canonical_replay_check, "_files_with_failing_games", {})
    monkeypatch.setattr(canonical_replay_check, "_files_with_waiting_games", {})
    for name in ("data", "cluster", "comprehensive"):
        monkeypatch.setattr(f"app.coordination.{name}_consolidation_daemon.safe_emit_event", lambda *a, **k: None)


@pytest.fixture
def canonical(tmp_path):
    return tmp_path / CANONICAL


@pytest.fixture
def replays(monkeypatch):
    """The ids of the games that were replayed."""
    seen = []
    real = canonical_replay_check.find_problem

    def find_problem(conn, game_id):
        seen.append(game_id)
        return real(conn, game_id)

    monkeypatch.setattr(canonical_replay_check, "find_problem", find_problem)
    return seen


def _sql(path: Path, *statements: str) -> list:
    rows = []
    with closing(sqlite3.connect(path)) as conn, conn:
        for statement in statements:
            rows = conn.execute(statement).fetchall()
    return rows


DAMAGE = {
    "other_winner": ["UPDATE games SET winner = 3 - winner WHERE game_id = 'other_winner'"],
    "illegal_move": [
        """UPDATE game_moves SET move_json = (
            SELECT move_json FROM game_moves WHERE game_id = 'illegal_move' AND move_number = 0
        ) WHERE game_id = 'illegal_move' AND move_number = (
            SELECT MAX(move_number) FROM game_moves WHERE game_id = 'illegal_move' AND player = 1
        )"""
    ],
    "incomplete": ["DELETE FROM game_moves WHERE game_id = 'incomplete' AND move_number = 20"],
    "unreadable_moves": [
        "UPDATE game_moves SET move_json = '{' WHERE game_id = 'unreadable_moves' AND move_number = 20"
    ],
}


def _make(path: Path, game, *game_ids: str) -> Path:
    """Store a game under these ids. An id that is the name of a problem gets this problem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    start, moves, final = game
    db = GameReplayDB(str(path))
    for game_id in game_ids:
        db.store_game(
            game_id=game_id, initial_state=start, final_state=final, moves=moves,
            metadata={"source": "test"}, store_history_entries=False,
        )
    db.close()
    _sql(path, *(statement for game_id in game_ids for statement in DAMAGE.get(game_id, [])))
    # As a copy arrives: only the .db
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
    return path


def _merge(way: str, canonical: Path, *sources: Path, seconds: float = 60.0) -> dict:
    """Run one round, and return how many games were merged, left out and are waiting."""
    folder = canonical.parent
    if way == "pulled":
        replay = ReplayRound(canonical, seconds)
        merged = sum(pulled_databases.merge_pulled(source, canonical, replay)[0] for source in sources)
        return {"merged": merged, "left_out": sum(replay.failed.values()), "waiting": replay.waiting}
    if way == "cluster":
        daemon = ClusterConsolidationDaemon(
            ClusterConsolidationConfig(canonical_dir=folder, synced_dir=folder, replay_check_seconds=seconds)
        )
        stats = daemon._merge_config_sync("hex8_2p", "hex8", 2, list(sources), canonical)
        return {key: stats[key] for key in ("merged", "left_out", "waiting")}
    if way == "data":
        daemon = DataConsolidationDaemon(
            ConsolidationConfig(data_dir=folder, canonical_dir=folder, replay_check_seconds=seconds)
        )
        with patch.object(daemon, "_find_source_databases", return_value=list(sources)):
            stats = asyncio.run(daemon._consolidate_config("hex8", 2))
        assert ("hex8_2p" in daemon._pending_configs) == bool(stats.games_waiting)
    else:
        daemon = ComprehensiveConsolidationDaemon(
            ComprehensiveConsolidationConfig(
                data_dir=folder, canonical_dir=folder, tracking_db_path=folder / "tracking.db",
                replay_check_seconds=seconds,
            )
        )
        found = [type("Info", (), {"path": source, "source_pattern": "test"}) for source in sources]
        with patch.object(daemon, "_find_all_sources", return_value=found):
            stats = asyncio.run(daemon._consolidate_config_comprehensive("hex8", 2))
    assert stats.success
    assert stats.complete == (not stats.games_waiting and not stats.files_with_errors)
    return {
        "merged": stats.games_merged, "left_out": sum(stats.games_left_out.values()), "waiting": stats.games_waiting,
    }


def _marks(canonical: Path) -> dict:
    return dict(_sql(canonical, "SELECT game_id, replay_filter_version FROM games"))


def _failures(canonical: Path) -> dict:
    return dict(_sql(canonical, "SELECT game_id, problem FROM replay_checks"))


@pytest.mark.parametrize("way", WAYS)
def test_only_games_that_pass_get_in(tmp_path, canonical, game, way):
    source = _make(tmp_path / "in" / "a.db", game, "good", *DAMAGE)
    before = source.read_bytes()

    assert _merge(way, canonical, source) == {"merged": 1, "left_out": len(DAMAGE), "waiting": 0}

    assert _marks(canonical) == {"good": REPLAY_FILTER_VERSION}
    assert _failures(canonical) == {reason: reason for reason in DAMAGE}
    assert source.read_bytes() == before
    # Nothing is left of the others
    assert _sql(canonical, "SELECT DISTINCT game_id FROM game_moves") == [("good",)]


@pytest.mark.parametrize("way", WAYS)
def test_a_failure_is_remembered_until_the_record_or_the_check_changes(
    tmp_path, canonical, game, way, replays, monkeypatch
):
    source = _make(tmp_path / "in" / "a.db", game, "other_winner")
    for _ in range(2):
        assert _merge(way, canonical, source) == {"merged": 0, "left_out": 1, "waiting": 0}
    assert replays == ["other_winner"]

    # A repaired check looks again. The older one said it failed
    monkeypatch.setattr(replay_filter, "REPLAY_FILTER_VERSION", REPLAY_FILTER_VERSION + 1)
    assert _merge(way, canonical, source)["left_out"] == 1
    assert len(replays) == 2

    # So does this one, once the record is another. A better one with the same id gets in
    _sql(source, "UPDATE games SET winner = 3 - winner")
    assert _merge(way, canonical, source) == {"merged": 1, "left_out": 0, "waiting": 0}
    assert _marks(canonical) == {"other_winner": REPLAY_FILTER_VERSION + 1}


@pytest.mark.parametrize("way", WAYS)
def test_a_good_copy_gets_in_beside_a_bad_one(tmp_path, canonical, game, way):
    bad = _make(tmp_path / "in" / "a.db", game, "other_winner")
    good = _make(tmp_path / "in" / "b.db", game, "other_winner")
    _sql(good, "UPDATE games SET winner = 3 - winner")
    assert _merge(way, canonical, bad, good) == {"merged": 1, "left_out": 1, "waiting": 0}
    assert _marks(canonical) == {"other_winner": REPLAY_FILTER_VERSION}


@pytest.mark.parametrize("way", WAYS)
def test_a_game_that_changes_after_the_check_stays_out(tmp_path, canonical, game, way, monkeypatch):
    source = _make(tmp_path / "in" / "a.db", game, "good", "changed")
    real = ReplayRound.check

    def check_then_change(self, source_db, game_ids):
        found = real(self, source_db, game_ids)
        _sql(source, *(statement.replace("'illegal_move'", "'changed'") for statement in DAMAGE["illegal_move"]))
        return found

    monkeypatch.setattr(ReplayRound, "check", check_then_change)
    assert _merge(way, canonical, source)["merged"] == 1
    assert set(_marks(canonical)) == {"good"}


@pytest.mark.parametrize("way", WAYS)
def test_a_mark_is_not_taken_over_and_old_games_have_none(tmp_path, canonical, game, way, replays):
    _make(canonical, game, "old", "both")
    source = _make(tmp_path / "in" / "a.db", game, "both", "good", "other_winner")
    _sql(
        source,
        "ALTER TABLE games ADD COLUMN replay_filter_version INTEGER",
        "UPDATE games SET replay_filter_version = 99",
    )
    assert _merge(way, canonical, source) == {"merged": 1, "left_out": 1, "waiting": 0}
    assert _marks(canonical) == {"old": None, "both": None, "good": REPLAY_FILTER_VERSION}
    assert replays == ["good", "other_winner"]


@pytest.mark.parametrize("way", WAYS)
def test_a_marked_game_stays_out_until_the_mark_is_gone(tmp_path, canonical, game, way, replays):
    marks = ["failed", "non_canonical_history"]
    source = _make(tmp_path / "in" / "a.db", game, *marks, "pending", "none")
    _sql(source, "UPDATE games SET parity_status = NULLIF(game_id, 'none')")
    before = source.read_bytes()

    assert _merge(way, canonical, source) == {"merged": 2, "left_out": 2, "waiting": 0}
    assert set(_marks(canonical)) == {"pending", "none"}
    assert _failures(canonical) == {mark: f"marked_{mark}" for mark in marks}
    assert source.read_bytes() == before

    _sql(source, "UPDATE games SET parity_status = 'passed'")
    assert _merge(way, canonical, source) == {"merged": 2, "left_out": 0, "waiting": 0}


@pytest.mark.parametrize("way", WAYS)
def test_a_mark_counts_even_if_the_game_passed_before(tmp_path, canonical, game, way):
    source = _make(tmp_path / "in" / "a.db", game, "g")
    ensure_canonical_schema(canonical)
    assert ReplayRound(canonical).check(source, ["g"]).passed
    _sql(source, "UPDATE games SET parity_status = 'failed'")
    assert _merge(way, canonical, source) == {"merged": 0, "left_out": 1, "waiting": 0}


def test_a_copy_that_was_marked_since_is_kept(tmp_path, canonical, game):
    source = _make(tmp_path / "in" / "a.db", game, "g")
    assert pulled_databases.merge_pulled(source, canonical) == (1, None)
    _sql(source, "UPDATE games SET parity_status = 'failed'")
    merged, reason = pulled_databases.merge_pulled(source, canonical)
    assert merged == 0 and "doesn't have game g as it is" in reason


@pytest.mark.parametrize("older", [False, True])
@pytest.mark.parametrize("way", WAYS)
def test_a_merge_drops_no_column(tmp_path, canonical, game, way, older, monkeypatch, caplog):
    if older:  # Made before canonical databases had all columns
        with monkeypatch.context() as patched:
            patched.setattr(canonical_schema, "_stored_columns", lambda: [("game_moves", "move_json TEXT")])
            ensure_canonical_schema(canonical)
    source = _make(tmp_path / "in" / "a.db", game, "g")
    tables = ("games", "game_moves", "game_initial_state", "game_state_snapshots", "game_players")
    columns = {table: [row[1] for row in _sql(source, f"PRAGMA table_info({table})")] for table in tables}
    # So that a column that gets lost can't look like an empty one
    for table in tables:
        _sql(source, *(f"UPDATE {table} SET {c} = '7' WHERE {c} IS NULL" for c in columns[table]))
    _sql(source, "UPDATE games SET parity_status = 'passed'", "ALTER TABLE games ADD COLUMN new_one TEXT")

    assert _merge(way, canonical, source)["merged"] == 1

    for table in tables:
        query = f"SELECT {','.join(columns[table])} FROM {table} ORDER BY 1, 2"
        rows = _sql(source, query)
        assert rows and _sql(canonical, query) == rows
    # One that no version knows doesn't get in, but not silently
    assert f"{CANONICAL} has no column for games.new_one of {source}" in caplog.text


@pytest.mark.parametrize("way", WAYS)
def test_without_time_games_wait_and_get_in_later(tmp_path, canonical, game, way):
    sources = [_make(tmp_path / "in" / "a.db", game, "a", "other_winner"), _make(tmp_path / "in" / "b.db", game, "b")]
    assert _merge(way, canonical, *sources, seconds=0) == {"merged": 0, "left_out": 0, "waiting": 3}
    assert _failures(canonical) == {}

    # The first replay uses up the time of the whole round
    assert _merge(way, canonical, *sources, seconds=1e-9) == {"merged": 1, "left_out": 0, "waiting": 2}
    assert _merge(way, canonical, *sources, seconds=1e-9) == {"merged": 0, "left_out": 1, "waiting": 1}
    # The failure is known by now, so the time goes to the last game
    assert _merge(way, canonical, *sources, seconds=1e-9) == {"merged": 1, "left_out": 1, "waiting": 0}
    assert set(_marks(canonical)) == {"a", "b"}


@pytest.mark.parametrize("way", WAYS)
def test_others_can_write_to_canonical_during_the_check(tmp_path, canonical, game, way, monkeypatch):
    source = _make(tmp_path / "in" / "a.db", game, "good")
    real = canonical_replay_check.find_problem

    def find_problem(conn, game_id):
        with closing(sqlite3.connect(canonical, timeout=0)) as other:
            other.execute("BEGIN IMMEDIATE")
            other.rollback()
        return real(conn, game_id)

    monkeypatch.setattr(canonical_replay_check, "find_problem", find_problem)
    assert _merge(way, canonical, source)["merged"] == 1


def test_a_check_that_breaks_off_only_costs_that_game(tmp_path, canonical, game, monkeypatch):
    source = _make(tmp_path / "in" / "a.db", game, "bad", "good")
    real = canonical_replay_check.find_problem

    def find_problem(conn, game_id):
        if game_id == "bad":
            raise RuntimeError("made up")
        return real(conn, game_id)

    with monkeypatch.context() as patched:
        patched.setattr(canonical_replay_check, "find_problem", find_problem)
        assert _merge("pulled", canonical, source) == {"merged": 1, "left_out": 1, "waiting": 0}
    assert _failures(canonical) == {}
    assert _merge("pulled", canonical, source) == {"merged": 1, "left_out": 0, "waiting": 0}


def test_an_interrupted_check_keeps_its_results(tmp_path, canonical, game, monkeypatch):
    ensure_canonical_schema(canonical)
    source = _make(tmp_path / "in" / "a.db", game, "good", "stop")
    real = canonical_replay_check.find_problem

    def find_problem(conn, game_id):
        if game_id == "stop":
            raise KeyboardInterrupt
        return real(conn, game_id)

    monkeypatch.setattr(canonical_replay_check, "find_problem", find_problem)
    with pytest.raises(KeyboardInterrupt):
        ReplayRound(canonical).check(source, ["good", "stop"])
    assert _failures(canonical) == {"good": None}


@pytest.mark.parametrize(
    "statements",
    [
        [],
        ["DELETE FROM game_initial_state"],
        ["UPDATE game_initial_state SET initial_state_json = '{', compressed = 0"],
        ["DELETE FROM game_state_snapshots"],
        ["UPDATE game_state_snapshots SET state_json = '{', compressed = 0"],
        ["UPDATE games SET total_moves = total_moves + 1"],
        ["UPDATE game_moves SET move_number = -1 - move_number", "UPDATE game_moves SET move_number = -move_number"],
        ["UPDATE games SET winner = NULL"],
        *([statement.replace("'" + name + "'", "'g'") for statement in DAMAGE[name]] for name in DAMAGE),
    ],
)
def test_the_answer_is_that_of_the_export(tmp_path, game, statements):
    path = _make(tmp_path / "a.db", game, "g")
    _sql(path, *statements)
    with closing(sqlite3.connect(path)) as conn:
        problem = canonical_replay_check.find_problem(conn, "g")

    db = GameReplayDB(str(path))
    try:
        start = db.get_initial_state("g")
    except ValueError:
        expected = replay_filter.UNREADABLE_POSITION
    else:
        try:
            expected = stored_game_problem(path, "g", start, db.get_moves("g"))
        except ValueError:
            expected = replay_filter.UNREADABLE_MOVES
    assert problem == expected


def test_an_import_stays_as_long_as_a_game_of_it_fails_or_waits(tmp_path, canonical, game):
    whole = _make(tmp_path / "owc_imports" / "a.db", game, "a")
    failing = _make(tmp_path / "owc_imports" / "b.db", game, "b", "other_winner")
    assert _merge("data", canonical, whole, failing, seconds=0)["waiting"] == 3
    assert whole.exists() and failing.exists()
    assert _merge("data", canonical, whole, failing)["merged"] == 2
    assert not whole.exists() and failing.exists()


def test_the_end_of_a_round_with_waiting_games_is_not_reported_as_complete(tmp_path, canonical, game):
    source = _make(tmp_path / "in" / "a.db", game, "a")
    for seconds, complete in ((0, False), (60, True)):
        with patch("app.coordination.data_consolidation_daemon.safe_emit_event") as emit:
            _merge("data", canonical, source, seconds=seconds)
        name, payload = emit.call_args.args
        assert (name, payload["complete"], payload["games_waiting"]) == (
            "consolidation_complete", complete, int(not complete),
        )


def test_files_with_failing_games_are_counted(tmp_path, canonical, game, monkeypatch, caplog):
    sources = [_make(tmp_path / "in" / f"{name}.db", game, name, "other_winner") for name in ("a", "b", "c")]
    _merge("data", canonical, *sources, _make(tmp_path / "in" / "good.db", game, "good"))
    size = sources[0].stat().st_size
    assert failing_files() == {"files": 3, "bytes": sum(s.stat().st_size for s in sources)}

    caplog.set_level(logging.WARNING, canonical_replay_check.__name__)
    caplog.clear()
    warn_about_failing_files()
    assert not caplog.records
    monkeypatch.setattr(canonical_replay_check, "WARN_ABOVE_GB", size / 1e9)
    warn_about_failing_files()
    assert "3 files" in caplog.text and "above the limit" in caplog.text

    sources[0].unlink()
    _sql(sources[1], "DELETE FROM game_moves WHERE game_id = 'other_winner'", "DELETE FROM games WHERE winner != 0")
    _merge("data", canonical, *sources[1:])
    assert failing_files() == {"files": 1, "bytes": sources[2].stat().st_size}


def test_waiting_games_of_a_kept_copy_are_tried_again_without_end(tmp_path, game, monkeypatch):
    monkeypatch.setattr(canonical_replay_check, "SECONDS_PER_ROUND", 0)
    node_dir = tmp_path / "pulled" / "node1"
    kept = _make(node_dir / "selfplay_hex8_2p.db", game, "a")
    daemon = _Daemon()

    def merge() -> int:
        return asyncio.run(daemon._merge_kept_databases("node1", node_dir, tmp_path))

    for _ in range(MAX_KEPT_MERGE_ATTEMPTS + 1):
        assert merge() == 0
        assert kept.exists()
    monkeypatch.setattr(canonical_replay_check, "SECONDS_PER_ROUND", 60)
    assert merge() == 1
    assert not kept.exists()


def test_copies_with_failing_games_do_not_stop_the_pull(tmp_path, game, monkeypatch):
    """A node that starts a new file each time. Each file has one good and one failing game."""
    disk = SimpleNamespace(total=100, free=50)
    monkeypatch.setattr(pulled_databases.shutil, "disk_usage", lambda path: disk)
    daemon = _Daemon()
    games_dir = tmp_path / "data" / "games"
    for number in range(6):
        def download(path, number=number):
            _make(path, game, f"good{number}", "other_winner")
            _sql(path, *(f"UPDATE {table} SET game_id = 'bad{number}' WHERE game_id = 'other_winner'"
                         for (table,) in _sql(path, "SELECT name FROM sqlite_master WHERE type = 'table'")
                         if "game_id" in {row[1] for row in _sql(path, f"PRAGMA table_info({table})")}))
            return path

        assert _pull(daemon, tmp_path, download) == 1, number
    assert sorted(_marks(games_dir / CANONICAL)) == [f"good{number}" for number in range(6)]
    assert len(list(games_dir.glob("pulled/**/*.db"))) == 6  # Each still holds its failing game

    # On a nearly full disk these copies count as well
    kept = games_dir / "pulled" / "node-a" / "selfplay_hex8_2p.db"
    pulled_databases.check_kept(kept)
    disk.free = 5
    with pytest.raises(pulled_databases.PulledDatabaseError, match="5 older copies") as error:
        pulled_databases.check_kept(kept)
    assert "The disk is 95% full" in str(error.value)
    assert "and 2 more" in str(error.value)
    disk.free = 50

    # A copy that lacks more than failing games counts as before
    for copy in kept.parent.glob("older-*/*.db"):
        _sql(copy, "INSERT INTO game_moves (game_id, move_number, turn_number, player, phase, move_type, move_json) "
                   "VALUES ('lost', 1, 1, 1, 'x', 'x', '{}')")
        assert "lost" in pulled_databases.merge_pulled(copy, games_dir / CANONICAL)[1]
    with pytest.raises(pulled_databases.PulledDatabaseError, match="5 older copies"):
        pulled_databases.check_kept(kept)


def test_a_pull_that_kept_copies_have_stopped_is_reported(tmp_path, game, monkeypatch):
    """Each copy has an unfinished game. That may still be finished, so the copy counts."""
    monkeypatch.setattr(pulled_databases.shutil, "disk_usage", lambda path: SimpleNamespace(total=100, free=50))
    daemon = _Daemon()

    def pull(number, name="selfplay_hex8_2p.db"):
        def download(path):
            _make(path, game, f"good{number}", f"open{number}")
            _sql(path, f"UPDATE games SET game_status = 'active' WHERE game_id = 'open{number}'")
            return path

        return _pull(daemon, tmp_path, download, names=(name,))

    for number in range(4):
        assert pull(number) == 1
        assert not daemon.stopped_pulls()
    copies = sorted((tmp_path / "data" / "games" / "pulled" / "node-a").glob("older-*/*.db"))
    copies[0].write_bytes(b"not a database" * 1000)
    assert pull(4) == 0
    [(name, reason)] = daemon.stopped_pulls().items()
    assert name == "node-a/selfplay_hex8_2p.db"
    assert "3 older copies" in reason
    assert f"{copies[0].parent.name}: " in reason
    assert "not a database" in reason
    assert reason.count("isn't finished") == 2
    assert "disk" not in reason

    for copy in copies:
        copy.unlink()
    assert pull(4) == 1
    assert not daemon.stopped_pulls()


@pytest.mark.parametrize("way", ["data", "cluster", "comprehensive"])
@pytest.mark.parametrize("damage", ["not a database", "damaged"])
def test_a_round_with_a_file_that_cannot_be_read_is_not_complete(tmp_path, game, way, damage):
    folder = tmp_path / "data" / "games"
    source = _make(folder / "in" / "selfplay_hex8_2p.db", game, "a")
    if damage == "damaged":  # Its games can be read, but not their moves
        [(root,)] = _sql(source, "SELECT rootpage FROM sqlite_master WHERE name = 'game_moves'")
        [(size,)] = _sql(source, "PRAGMA page_size")
        content = bytearray(source.read_bytes())
        content[(root - 1) * size : root * size] = b"x" * size
        source.write_bytes(content)
    else:
        source.write_bytes(b"not a database" * 100)
    good = _make(folder / "in" / "selfplay_hex8_2p_2.db", game, "b")
    other = folder / "in" / "ratings.db"
    _sql(other, "CREATE TABLE ratings (player TEXT)")  # Isn't an error, as it has no games

    def run():
        """Return the statistics of a round that finds the files itself."""
        if way == "data":
            daemon = DataConsolidationDaemon(ConsolidationConfig(data_dir=folder, canonical_dir=folder))
            return asyncio.run(daemon._consolidate_config("hex8", 2))
        if way == "cluster":
            daemon = ClusterConsolidationDaemon(
                ClusterConsolidationConfig(canonical_dir=folder, synced_dir=folder / "in")
            )
            merged = asyncio.run(daemon._merge_all_configs())
            return SyncStats(
                games_merged=merged["merged"], files_with_errors=len(merged["files_with_errors"]),
                errors=merged["errors"],
            )
        daemon = ComprehensiveConsolidationDaemon(
            ComprehensiveConsolidationConfig(
                data_dir=folder, canonical_dir=folder, tracking_db_path=tmp_path / "tracking.db"
            )
        )
        daemon._discovery = GameDiscovery(tmp_path)
        daemon._discovery.DB_PATTERNS = [("data/games/in/*.db", False)]
        return asyncio.run(daemon._consolidate_config_comprehensive("hex8", 2))

    stats = run()
    assert (stats.games_merged, stats.files_with_errors, stats.complete) == (1, 1, False)
    source.unlink()
    stats = run()
    assert (stats.files_with_errors, stats.complete) == (0, True)
    assert good.exists()


def test_a_damaged_file_is_only_read_completely_once(tmp_path, canonical, game, monkeypatch):
    """Otherwise it could use up the time of every round, before any other file gets some."""
    ensure_canonical_schema(canonical)
    source = _make(tmp_path / "in" / "a.db", game, "a")
    looks = []
    answers = [sqlite3.OperationalError("database is locked"), sqlite3.DatabaseError("damaged"), None]

    def refuse_damaged(conn, path):
        looks.append(path)
        if error := answers[len(looks) - 1]:
            raise error

    monkeypatch.setattr(canonical_schema, "refuse_damaged", refuse_damaged)
    for error, seen in (("locked", 1), ("damaged", 2), ("damaged", 2)):
        replay = ReplayRound(canonical)
        with pytest.raises(sqlite3.DatabaseError, match=error):
            replay.check(source, ["a"])
        assert (len(looks), replay.files_with_errors) == (seen, {source})
    _sql(source, "CREATE TABLE changed (x)")
    assert list(ReplayRound(canonical).check(source, ["a"]).passed) == ["a"]
    assert len(looks) == 3


def test_a_long_look_for_damage_leaves_time_for_the_other_files(tmp_path, canonical, game, monkeypatch):
    ensure_canonical_schema(canonical)
    clock = [0.0]
    monkeypatch.setattr(canonical_replay_check.time, "monotonic", lambda: clock[0])

    def refuse_damaged_file(path):
        clock[0] += 100

    monkeypatch.setattr(canonical_replay_check, "refuse_damaged_file", refuse_damaged_file)
    changing = tmp_path / "in" / "a.db"
    other = _make(tmp_path / "in" / "b.db", game, "good")
    for number in range(2):
        _make(changing, game, f"new{number}")
        replay = ReplayRound(canonical, 60)
        assert list(replay.check(changing, [f"new{number}"]).passed) == [f"new{number}"]
        assert list(replay.check(other, ["good"]).passed) == ["good"]


def test_a_read_error_that_may_pass_is_not_remembered(tmp_path, canonical, game, monkeypatch):
    ensure_canonical_schema(canonical)
    source = _make(tmp_path / "in" / "a.db", game, "a")
    with monkeypatch.context() as patched:
        patched.setattr(
            canonical_replay_check, "_fingerprint", MagicMock(side_effect=sqlite3.OperationalError("disk I/O error"))
        )
        assert ReplayRound(canonical).check(source, ["a"]).failed == {"a": canonical_replay_check.CHECK_FAILED}
    assert list(ReplayRound(canonical).check(source, ["a"]).passed) == ["a"]


def test_a_round_does_not_read_on_when_its_time_is_up(tmp_path, canonical, game, monkeypatch):
    """Reading the games takes time as well, not only replaying them."""
    clock = [0.0]
    read = []
    real = canonical_replay_check._fingerprint

    def fingerprint(conn, game_id):
        clock[0] += 1
        read.append(game_id)
        return real(conn, game_id)

    monkeypatch.setattr(canonical_replay_check, "_fingerprint", fingerprint)
    monkeypatch.setattr(canonical_replay_check.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(canonical_replay_check, "find_problem", lambda conn, game_id: "bad")
    ensure_canonical_schema(canonical)
    ids = [f"g{number}" for number in range(5)]
    source = _make(tmp_path / "in" / "a.db", game, *ids)

    def check():
        read.clear()
        found = ReplayRound(canonical, 2).check(source, ids)
        return list(read), sorted(found.failed), found.waiting

    # Each round goes on where the last one stopped, although every game fails
    assert check() == (ids[:2], ids[:2], 3)
    assert check() == (ids[2:4], ids[:4], 1)
    assert check() == (ids[4:], ids, 0)
    assert check() == ([], ids, 0)

    # In a file that changes, too. The games that failed are read again last
    _sql(source, "UPDATE games SET winner = NULL WHERE game_id = 'g0'")
    ids.append("new")
    _make(source, game, "new")
    assert check()[0] == ["new", "g0"]


def test_the_report_counts_and_names_but_writes_nothing(tmp_path, canonical, game, capsys):
    _make(canonical, game, "old", "incomplete")
    _merge("pulled", canonical, _make(tmp_path / "in" / "a.db", game, "good", "other_winner"))
    before = _sql(canonical, "SELECT * FROM games"), _sql(canonical, "SELECT * FROM replay_checks")

    assert report_canonical_replay.main([str(canonical), "--failed", "--replay", "10"]) == 0

    text = capsys.readouterr().out
    assert "1 games passed the check, 0 passed another version of it, 2 not checked" in text
    assert "left out, other_winner: 1" in text and "other_winner: other_winner, seen in" in text
    assert "incomplete: incomplete" in text and "replayed 2 games: 1 pass, 1 fail" in text
    assert (_sql(canonical, "SELECT * FROM games"), _sql(canonical, "SELECT * FROM replay_checks")) == before


def test_the_report_reads_a_database_from_before_the_check(tmp_path, game, capsys):
    path = _make(tmp_path / CANONICAL, game, "old")
    assert report_canonical_replay.main([str(path)]) == 0
    assert "1 not checked" in capsys.readouterr().out
