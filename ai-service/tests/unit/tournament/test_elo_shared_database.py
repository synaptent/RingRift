"""EloService and EloDatabase must be able to share one database file.

Both use data/unified_elo.db by default, and whichever comes first decides the
layout. The databases here are made by the two classes, never by a schema
written in the test.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from app.tournament import elo_sync_manager
from app.tournament.elo_sync_manager import EloSyncManager, NodeInfo
from app.tournament.unified_elo_db import EloDatabase
from app.training import elo_api
from app.training.elo_service import EloService

BOARD = ("square8", 2)
REMOTE_DB = "/root/ringrift/ai-service/data/unified_elo.db"


def _service(path: Path) -> EloService:
    return EloService(db_path=path, enforce_single_writer=False, use_raft=False)


def _open(path: Path, order: str) -> tuple[EloService, EloDatabase]:
    """Open one file with both classes. The first one makes it."""
    if order == "service first":
        service = _service(path)
        return service, EloDatabase(path)
    database = EloDatabase(path)
    return _service(path), database


def _play_service(service: EloService, a: str, b: str, winner: str | None) -> str:
    return service.record_match(
        a, b, winner, *BOARD, game_length=40, duration_sec=1.5, tournament_id="t",
        metadata={"source": "service"},
    ).match_id


def _play_database(
    database: EloDatabase, a: str, b: str, winner: str | None, game_id: str
) -> str:
    rankings = {a: [0, 1], b: [1, 0], None: [0, 0]}[winner]
    database.record_match_and_update(
        [a, b], rankings, *BOARD, "t", game_length=50, duration_sec=2.5, game_id=game_id,
        worker="w", metadata={"source": "database"},
    )
    return game_id


def _rows(path: Path, table: str = "match_history") -> list[dict]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]
    finally:
        conn.close()


def _match_id(row: dict) -> str:
    return row.get("game_id") or row["id"]


def _results(path: Path) -> dict[str, tuple]:
    """What each match was, by its id, whatever the layout."""
    return {
        _match_id(row): (
            json.loads(row["participant_ids"]), row["winner_id"], row["board_type"],
            row["num_players"], row["game_length"], row["duration_sec"], row["tournament_id"],
        )
        for row in _rows(path)
    }


def _record(path: Path) -> dict[str, tuple]:
    """Games, wins, losses and draws of each player."""
    return {
        row["participant_id"]: (row["games_played"], row["wins"], row["losses"], row["draws"])
        for row in _rows(path, "elo_ratings")
    }


ORDERS = ["service first", "database first"]


# --- Recording and reading back --------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
def test_both_classes_record_into_one_file(tmp_path, order):
    path = tmp_path / "elo.db"
    service, database = _open(path, order)
    ids = [
        _play_service(service, "m1", "m2", "m1"),
        _play_database(database, "m1", "m2", "m2", "g1"),
        _play_service(service, "m1", "m2", None),
        _play_database(database, "m1", "m2", None, "g2"),
        _play_service(service, "m1", "m2", "m2"),
    ]

    assert list(_results(path)) == ids
    assert [r[1] for r in _results(path).values()] == ["m1", "m2", None, None, "m2"]
    assert _record(path) == {"m1": (5, 1, 2, 2), "m2": (5, 2, 1, 2)}
    # Each class continues from the rating that the other one left
    for player in ("m1", "m2"):
        assert service.get_rating(player, *BOARD).rating == pytest.approx(
            database.get_rating(player, *BOARD).rating
        )
        assert service.get_rating(player, *BOARD).games_played == 5
    assert sum(database.get_rating(p, *BOARD).rating for p in ("m1", "m2")) == pytest.approx(3000)


@pytest.mark.parametrize("order", ORDERS)
def test_the_times_can_be_compared(tmp_path, order):
    """Everything that sorts or filters by time needs one format in one file."""
    path = tmp_path / "elo.db"
    service, database = _open(path, order)
    ids = [
        _play_database(database, "m1", "m2", "m1", "g1"),
        _play_service(service, "m1", "m2", "m1"),
        _play_database(database, "m1", "m2", "m1", "g2"),
    ]
    assert len({type(row["timestamp"]) for row in _rows(path)}) == 1
    newest_first = database.get_match_history(limit=10)
    assert [_match_id(row) for row in newest_first] == ids[::-1]
    assert all(isinstance(row["timestamp"], float) for row in newest_first)
    assert [_match_id(row) for row in elo_api.get_match_history(service)] == ids[::-1]


@pytest.mark.parametrize("order", ORDERS)
def test_each_class_reads_the_matches_of_the_other(tmp_path, order):
    path = tmp_path / "elo.db"
    service, database = _open(path, order)
    by_service = _play_service(service, "m1", "m2", "m1")
    _play_service(service, "m1", "m2", None)
    _play_database(database, "m1", "m2", "m2", "g1")
    _play_database(database, "m1", "m3", "m1", "g2")

    expected = {"total_games": 3, "a_wins": 1, "b_wins": 1, "draws": 1}
    for found in (
        database.get_head_to_head("m1", "m2"),
        elo_api.get_head_to_head(service, "m1", "m2"),
    ):
        assert {name: found[name] for name in expected} == expected
    assert service.get_win_rate_vs_baseline("m1", "m2", *BOARD) == (0.5, 3)

    assert len(database.get_match_history(participant_id="m1")) == 4
    [other] = database.get_match_history(participant_id="m3")
    assert (other["participant_ids"], other["winner"], other["worker"]) == (["m1", "m3"], "m1", "w")
    oldest = database.get_match_history(participant_id="m2")[-1]
    assert _match_id(oldest) == by_service
    assert (oldest["participant_ids"], oldest["winner"]) == (["m1", "m2"], "m1")
    assert (oldest["participant_a"], oldest["participant_b"]) == ("m1", "m2")
    assert oldest["metadata"]["source"] == "service"
    assert database.check_winner_consistency() == []
    assert database.verify_database_integrity()["all_valid"]


@pytest.mark.parametrize("order", ORDERS)
def test_a_wrong_winner_is_found_in_either_layout(tmp_path, order):
    path = tmp_path / "elo.db"
    service, database = _open(path, order)
    _play_service(service, "m1", "m2", "m1")
    _play_database(database, "m1", "m2", "m1", "g1")
    conn = sqlite3.connect(path)
    conn.execute("UPDATE match_history SET winner_id = 'm9'")
    if order == "database first":
        conn.execute("UPDATE match_history SET winner = 'm9'")
    conn.commit()
    conn.close()
    assert [issue["winner_id"] for issue in database.check_winner_consistency()] == ["m9", "m9"]


@pytest.mark.parametrize("order", ORDERS)
def test_recording_without_a_rating_update(tmp_path, order):
    path = tmp_path / "elo.db"
    _, database = _open(path, order)
    database.record_match(["m1", "m2"], [1, 0], *BOARD, "t", game_id="g1")
    assert {name: result[:2] for name, result in _results(path).items()} == {
        "g1": (["m1", "m2"], "m2")
    }
    assert _record(path) == {}


@pytest.mark.parametrize("order", ORDERS)
def test_a_match_of_three_players_keeps_all_of_them(tmp_path, order):
    path = tmp_path / "elo.db"
    _, database = _open(path, order)
    database.record_match_and_update(["m1", "m2", "m3"], [2, 0, 1], "hex8", 3, "t", game_id="g1")
    [match] = database.get_match_history()
    assert match["participant_ids"] == ["m1", "m2", "m3"]
    assert match["rankings"] == [2, 0, 1]
    assert match["winner"] == "m2"
    assert database.get_rating("m2", "hex8", 3).wins == 1
    assert {row["match_id"] for row in _rows(path, "rating_history")} == (
        {"g1"} if order == "service first" else {str(match["id"])}
    )


@pytest.mark.parametrize("order", ORDERS)
def test_a_repeated_game_id_is_refused_and_changes_nothing(tmp_path, order):
    path = tmp_path / "elo.db"
    _, database = _open(path, order)
    _play_database(database, "m1", "m2", "m1", "g1")
    before = _rows(path), _rows(path, "elo_ratings"), _rows(path, "rating_history")
    with pytest.raises(sqlite3.IntegrityError):
        _play_database(database, "m1", "m2", "m2", "g1")
    assert (_rows(path), _rows(path, "elo_ratings"), _rows(path, "rating_history")) == before


@pytest.mark.parametrize("order", ORDERS)
def test_opening_a_file_with_the_other_class_keeps_its_data(tmp_path, order):
    path = tmp_path / "elo.db"
    if order == "service first":
        service = _service(path)
        for winner in ("m1", "m2", None):
            _play_service(service, "m1", "m2", winner)
    else:
        database = EloDatabase(path)
        for number, winner in enumerate(("m1", "m2", None)):
            _play_database(database, "m1", "m2", winner, f"g{number}")
    tables = ("match_history", "elo_ratings", "participants")
    before = {table: _rows(path, table) for table in tables}

    service, database = _open(path, order)
    for table in tables:
        kept = [
            {name: row[name] for name in old}
            for row, old in zip(_rows(path, table), before[table], strict=True)
        ]
        assert kept == before[table]
    _play_service(service, "m1", "m2", "m1")
    _play_database(database, "m1", "m2", "m1", "new")
    after = _rows(path)
    assert len(after) == 5
    for row, old in zip(after[:3], before["match_history"], strict=True):
        assert {name: row[name] for name in old} == old
    assert _record(path)["m1"] == (5, 3, 1, 1)


# --- The sync manager --------------------------------------------------------------


class Node:
    """A database made by one of the classes, perhaps also opened by the other."""

    def __init__(self, path: Path, kind: str):
        self.path, self.kind = path, kind
        if kind in ORDERS:
            self.service, self.database = _open(path, kind)
        elif kind == "service only":
            self.service, self.database = _service(path), None
        else:
            self.service, self.database = None, EloDatabase(path)
        self.played = 0

    def play(self, a: str, b: str, winner: str | None) -> str:
        """Let the classes take turns if there are two."""
        self.played += 1
        if self.database is None or (self.service and self.played % 2):
            return _play_service(self.service, a, b, winner)
        return _play_database(self.database, a, b, winner, f"{self.path.stem}-{self.played}")

    def copy(self, to: Path) -> Path:
        """What rsync brings to the manager, which deletes it after merging."""
        source, target = sqlite3.connect(self.path), sqlite3.connect(to)
        source.backup(target)
        source.close()
        target.close()
        return to


KINDS = ["service only", "database only", *ORDERS]


@pytest.fixture
def make_manager(monkeypatch, tmp_path):
    monkeypatch.setattr(elo_sync_manager, "SYNC_STATE_PATH", tmp_path / "state.json")
    return lambda path: EloSyncManager(db_path=path, coordinator_host="test", sync_interval=60)


@pytest.mark.parametrize("to_kind", KINDS)
@pytest.mark.parametrize("from_kind", KINDS)
def test_manager_merges_every_layout_into_every_other(tmp_path, make_manager, from_kind, to_kind):
    local, remote = Node(tmp_path / "local.db", to_kind), Node(tmp_path / "remote.db", from_kind)
    own = [local.play("m1", "m2", winner) for winner in ("m1", None)]
    # Two draws, so that each class saves one where there are two
    sent = [remote.play("m1", "m3", winner) for winner in ("m1", "m3", None, None)]
    manager = make_manager(local.path)
    own_rows = _rows(local.path)

    assert asyncio.run(manager._merge_databases(remote.copy(tmp_path / "copy.db"))) is True
    assert manager._elo_state.merge_conflicts == 4
    assert _rows(local.path)[:2] == own_rows
    results = _results(local.path)
    assert list(results) == own + sent
    assert {name: results[name] for name in sent} == _results(remote.path)
    assert _record(local.path) == {"m1": (6, 2, 1, 3), "m2": (2, 0, 1, 1), "m3": (4, 1, 1, 2)}

    before = _rows(local.path), _rows(local.path, "elo_ratings")
    assert manager._merge_databases_sync(remote.copy(tmp_path / "again.db")) == 0
    # And back: each side knows the matches it already has
    back = make_manager(remote.path)
    assert back._merge_databases_sync(local.copy(tmp_path / "back.db")) == 2
    assert back._merge_databases_sync(local.copy(tmp_path / "back2.db")) == 0
    assert manager._merge_databases_sync(remote.copy(tmp_path / "third.db")) == 0
    assert (_rows(local.path), _rows(local.path, "elo_ratings")) == before
    assert _record(remote.path) == _record(local.path)
    # Both nodes can go on recording
    local.play("m1", "m2", "m1")
    remote.play("m1", "m2", "m1")
    assert _record(local.path)["m1"] == _record(remote.path)["m1"] == (7, 3, 1, 3)


@pytest.mark.parametrize("to_kind", KINDS)
def test_manager_skips_a_damaged_match_and_merges_the_rest(
    tmp_path, make_manager, caplog, to_kind
):
    local, remote = Node(tmp_path / "local.db", to_kind), Node(tmp_path / "r.db", "database only")
    good = [remote.play("m1", "m2", "m1"), remote.play("m1", "m2", "m2")]
    remote.play("m1", "m2", "m1")
    conn = sqlite3.connect(remote.path)
    conn.execute(
        "UPDATE match_history SET participant_ids = NULL, participant_a = NULL WHERE game_id NOT IN (?, ?)",
        good,
    )
    conn.commit()
    conn.close()
    assert make_manager(local.path)._merge_databases_sync(remote.copy(tmp_path / "c.db")) == 2
    assert list(_results(local.path)) == good
    assert "1 match" in caplog.text


@pytest.mark.parametrize("to_kind", KINDS)
def test_manager_does_not_turn_an_unfinished_game_into_a_draw(tmp_path, make_manager, to_kind):
    """In an EloDatabase file no winner and no rankings mean that there is no result."""
    local, remote = Node(tmp_path / "local.db", to_kind), Node(tmp_path / "r.db", "database only")
    remote.play("m1", "m2", "m1")
    remote.play("m1", "m2", "m2")
    conn = sqlite3.connect(remote.path)
    conn.execute(
        "UPDATE match_history SET winner = NULL, winner_id = NULL, rankings = NULL WHERE id = 2"
    )
    conn.commit()
    conn.close()
    make_manager(local.path)._merge_databases_sync(remote.copy(tmp_path / "c.db"))
    assert _record(local.path) == {"m1": (1, 1, 0, 0), "m2": (1, 0, 1, 0)}


MATCHES = [
    {"game_id": "g1", "participant_a": "m1", "participant_b": "m2", "board_type": "square8",
     "num_players": 2, "winner": "m1", "timestamp": 1_760_000_000.25, "game_length": 40,
     "duration_sec": 1.5, "tournament_id": "t"},
    {"game_id": "g2", "participant_a": "a:minimax:d3", "participant_b": "m2", "board_type": "square8",
     "num_players": 2, "winner": "m2"},
]


def _check_pushed(path: Path) -> None:
    rows = _rows(path)
    assert [_match_id(row) for row in rows] == ["g1", "g2"]
    assert [json.loads(row["participant_ids"]) for row in rows] == [["m1", "m2"], ["a:minimax:d3", "m2"]]
    assert [row["winner_id"] for row in rows] == ["m1", "m2"]
    assert [row["harness_type"] for row in rows] == [None, "minimax"]


@pytest.mark.parametrize("kind", KINDS)
def test_manager_inserts_pushed_matches_once(tmp_path, make_manager, kind):
    node = Node(tmp_path / "elo.db", kind)
    manager = make_manager(node.path)
    assert manager._insert_matches_locally(MATCHES + MATCHES) == 2
    _check_pushed(node.path)
    before = _rows(node.path)
    assert manager._insert_matches_locally(MATCHES) == 0
    assert _rows(node.path) == before


@pytest.fixture
def ssh(tmp_path, monkeypatch):
    """Replace ssh with a program that runs the command here, on a given file."""
    program = tmp_path / "bin" / "ssh"
    program.parent.mkdir()
    program.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys\n"
        "command = sys.argv[-1]\n"
        f"assert {REMOTE_DB!r} in command\n"
        f"command = command.replace({REMOTE_DB!r}, os.environ['TEST_REMOTE_DB'])\n"
        # The remote login folder is not the repository
        "os.chdir('/')\n"
        "sys.exit(subprocess.run(['/bin/sh', '-c', command]).returncode)\n"
    )
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{program.parent}:{Path(sys.executable).parent}:/usr/bin:/bin")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    return lambda path: monkeypatch.setenv("TEST_REMOTE_DB", str(path))


@pytest.mark.parametrize("kind", KINDS)
def test_manager_pushes_matches_over_ssh_once(tmp_path, make_manager, ssh, kind):
    local, remote = Node(tmp_path / "local.db", "service only"), Node(tmp_path / "remote.db", kind)
    ssh(remote.path)
    manager = make_manager(local.path)
    manager.nodes["test"] = NodeInfo(name="test", tailscale_ip="100.64.0.1")

    for inserted in (2, 0):
        assert asyncio.run(manager.push_new_matches(MATCHES)) == inserted
        assert manager._elo_state.sync_errors == []
        _check_pushed(remote.path)
        _check_pushed(local.path)
