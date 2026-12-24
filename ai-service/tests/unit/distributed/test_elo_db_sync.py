"""Elo sync must work on databases that the services really create.

The databases here are made by the application's own code, never by a schema
written in the test, and the pushes run over a real socket.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.config import cluster_auth
from app.tournament.unified_elo_db import EloDatabase
from app.training.elo_match_layout import epoch_seconds
from app.training.elo_reconciliation import EloReconciler
from app.training.elo_service import EloService
from scripts import elo_db_sync
from scripts.migrate_elo_to_unified import migrate_match_history
from tests.unit.distributed.test_data_server import (
    AUTH,
    LOOPBACK,
    TOKEN,
    _free_port,
    _request,
    _wait_until_up,
)

BOARD = ("square8", 2)


class ServiceNode:
    """A node whose database EloService made."""

    def __init__(self, path: Path):
        self.path = path
        self.db = EloService(db_path=path, enforce_single_writer=False, use_raft=False)

    def play(self, a: str, b: str, winner: str | None) -> str:
        return self.db.record_match(a, b, winner, *BOARD, tournament_id="t").match_id


class DatabaseNode:
    """A node whose database the older EloDatabase made."""

    def __init__(self, path: Path):
        self.path = path
        self.db = EloDatabase(path)

    def play(self, a: str, b: str, winner: str | None) -> str:
        rankings = {a: [0, 1], b: [1, 0], None: [0, 0]}[winner]
        game_id = f"game-{time.time_ns()}"
        self.db.record_match_and_update([a, b], rankings, *BOARD, "t", game_id=game_id)
        return game_id


class SharedNode(ServiceNode):
    """An EloService database that EloDatabase has opened and added columns to."""

    def __init__(self, path: Path):
        super().__init__(path)
        EloDatabase(path).close()


NODES = [ServiceNode, DatabaseNode, SharedNode]


def _rows(path: Path, table: str = "match_history") -> list[dict]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY timestamp")]
    finally:
        conn.close()


def _ratings(path: Path) -> dict[str, tuple]:
    conn = sqlite3.connect(path)
    try:
        return {
            name: tuple(row)
            for name, *row in conn.execute(
                "SELECT participant_id, games_played, wins, losses, draws, rating, peak_rating"
                " FROM elo_ratings"
            )
        }
    finally:
        conn.close()


def _results(path: Path) -> dict[str, tuple]:
    """What each match was, by its id, whatever the layout."""
    return {
        row.get("game_id") or row["id"]: (
            json.loads(row["participant_ids"]),
            row["winner_id"],
            row["board_type"],
            row["num_players"],
            row["tournament_id"],
        )
        for row in _rows(path)
    }


@pytest.fixture
def worker(tmp_path):
    return ServiceNode(tmp_path / "worker.db")


@pytest.fixture
def coordinator(tmp_path):
    return ServiceNode(tmp_path / "coordinator.db")


# --- Merging -------------------------------------------------------------------


def test_merge_into_a_current_database(worker, coordinator):
    own = coordinator.play("m1", "m3", "m3")
    sent = [
        worker.play("m1", "m2", "m1"),
        worker.play("m1", "m2", "m2"),
        worker.play("m1", "m2", None),
        worker.play("m1", "m2", "m1"),
    ]
    matches = elo_db_sync.get_new_matches(worker.path, 0)

    assert elo_db_sync.merge_matches_into_db(coordinator.path, matches) == 4
    merged = {row["id"]: row for row in _rows(coordinator.path)}
    assert set(merged) == {own, *sent}
    # Nothing is lost on the way, not even the exact time
    assert [merged[row["id"]] for row in _rows(worker.path)] == _rows(worker.path)
    rating = coordinator.db.get_rating("m1", *BOARD)
    assert (rating.games_played, rating.wins, rating.losses, rating.draws) == (5, 2, 2, 1)
    rating = coordinator.db.get_rating("m2", *BOARD)
    assert (rating.games_played, rating.wins, rating.losses, rating.draws) == (4, 1, 2, 1)


def test_merging_again_changes_nothing(worker, coordinator):
    for winner in ("m1", "m2", None):
        worker.play("m1", "m2", winner)
    matches = elo_db_sync.get_new_matches(worker.path, 0)
    assert elo_db_sync.merge_matches_into_db(coordinator.path, matches + matches) == 3
    before = _rows(coordinator.path), _ratings(coordinator.path)

    assert elo_db_sync.merge_matches_into_db(coordinator.path, matches) == 0
    assert elo_db_sync.merge_matches_into_db(worker.path, matches) == 0
    assert (_rows(coordinator.path), _ratings(coordinator.path)) == before


def test_merge_keeps_the_peak_rating(worker, coordinator):
    for winner in ("m1", "m1", "m2"):
        worker.play("m1", "m2", winner)
    elo_db_sync.merge_matches_into_db(
        coordinator.path, elo_db_sync.get_new_matches(worker.path, 0)
    )
    *_, rating, peak = _ratings(coordinator.path)["m1"]
    assert 1500 < rating < peak


@pytest.mark.parametrize("to_kind", NODES)
@pytest.mark.parametrize("from_kind", NODES)
def test_every_layout_merges_into_every_other(tmp_path, from_kind, to_kind):
    source, target = ServiceNode(tmp_path / "a.db"), to_kind(tmp_path / "b.db")
    if from_kind is DatabaseNode:
        source = DatabaseNode(tmp_path / "old.db")
    ids = [source.play("m1", "m2", winner) for winner in ("m1", "m2", None)]
    if from_kind is SharedNode:
        source = SharedNode(source.path)

    matches = elo_db_sync.get_new_matches(source.path, 0)
    assert elo_db_sync.merge_matches_into_db(target.path, matches) == 3
    assert elo_db_sync.merge_matches_into_db(target.path, matches) == 0
    assert list(_results(target.path)) == ids
    assert _results(target.path) == _results(source.path)
    assert _ratings(target.path)["m1"][:4] == (3, 1, 1, 1)
    assert [epoch_seconds(row["timestamp"]) for row in _rows(target.path)] == (
        pytest.approx([m["timestamp"] for m in matches], abs=1e-6)
    )
    # And back again: the source knows its own matches
    returned = elo_db_sync.get_new_matches(target.path, 0)
    assert elo_db_sync.merge_matches_into_db(source.path, returned) == 0


@pytest.mark.parametrize("kind", [ServiceNode, DatabaseNode])
def test_accepts_plain_rows_from_nodes_with_the_older_script(tmp_path, coordinator, kind):
    """The script used to send the rows of match_history as they were."""
    node = kind(tmp_path / "node.db")
    match_id = node.play("m1", "m2", "m2")
    rows = json.loads(json.dumps(_rows(node.path)))
    assert elo_db_sync.merge_matches_into_db(coordinator.path, rows) == 1
    assert elo_db_sync.merge_matches_into_db(coordinator.path, rows) == 0
    assert list(_results(coordinator.path)) == [match_id]
    assert _ratings(coordinator.path)["m2"][:4] == (1, 1, 0, 0)


@pytest.mark.parametrize("kind", [ServiceNode, DatabaseNode])
def test_migrated_matches_have_no_id_but_are_not_repeated(tmp_path, kind):
    """migrate_elo_to_unified.py leaves game_id empty and writes the time as text."""
    legacy = sqlite3.connect(":memory:")
    legacy.row_factory = sqlite3.Row
    legacy.execute(
        "CREATE TABLE match_history (id INTEGER PRIMARY KEY, model_a, model_b, board_type,"
        " num_players, winner, game_length, duration_sec, timestamp, tournament_id)"
    )
    legacy.executemany(
        "INSERT INTO match_history VALUES (?, 'm1', 'm2', 'square8', 2, 'm1', 40, 1.0, ?, 't')",
        [(1, 1_760_000_000.25), (2, 1_760_000_001.5)],
    )
    source = DatabaseNode(tmp_path / "source.db")
    migrate_match_history(legacy, source.db)
    assert [row["game_id"] for row in _rows(source.path)] == [None, None]

    target = kind(tmp_path / "target.db")
    matches = elo_db_sync.get_new_matches(source.path, 0)
    assert elo_db_sync.merge_matches_into_db(target.path, matches) == 2
    assert elo_db_sync.merge_matches_into_db(target.path, matches) == 0
    assert elo_db_sync.merge_matches_into_db(source.path, matches) == 0
    assert _ratings(target.path)["m1"][:4] == (2, 2, 0, 0)


def test_a_bad_match_leaves_the_database_alone(worker, coordinator):
    worker.play("m1", "m2", "m1")
    good = elo_db_sync.get_new_matches(worker.path, 0)
    with pytest.raises(ValueError, match="does not name its participants"):
        elo_db_sync.merge_matches_into_db(
            coordinator.path, [*good, {**good[0], "participant_ids": None, "participant_a": None}]
        )
    assert _rows(coordinator.path) == []
    assert _ratings(coordinator.path) == {}


def test_says_so_if_the_layout_is_unknown(tmp_path, worker):
    """EloReconciler makes a third layout if it is the first to need the file."""
    path = tmp_path / "reconciler.db"
    reconciler = EloReconciler(local_db_path=path)
    reconciler._import_matches(
        "node",
        "2026-12-23T00:00:00+00:00",
        [{"match_id": "x", "player1_id": "m1", "player2_id": "m2", "winner_id": "m1"}],
    )
    worker.play("m1", "m2", "m1")
    before = _rows(path)
    assert len(before) == 1
    with pytest.raises(ValueError, match="no column for the match id"):
        elo_db_sync.merge_matches_into_db(path, elo_db_sync.get_new_matches(worker.path, 0))
    assert _rows(path) == before


@pytest.mark.parametrize("kind", NODES)
def test_reads_only_the_matches_after_the_given_time(tmp_path, kind):
    node = ServiceNode(tmp_path / "node.db") if kind is SharedNode else kind(tmp_path / "node.db")
    node.play("m1", "m2", "m1")
    time.sleep(0.01)
    between = time.time()
    later = node.play("m1", "m2", "m2")
    if kind is SharedNode:
        SharedNode(node.path)
    assert len(elo_db_sync.get_new_matches(node.path, 0)) == 2
    assert [m["game_id"] for m in elo_db_sync.get_new_matches(node.path, between)] == [later]
    assert elo_db_sync.get_new_matches(node.path, time.time()) == []


# --- Over the network ----------------------------------------------------------


@pytest.fixture
def network(tmp_path, monkeypatch):
    """Start a real coordinator on loopback, with a token that the clients also have."""
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    monkeypatch.setattr(cluster_auth, "_process_token", "")
    monkeypatch.setattr(elo_db_sync, "SYNC_STATE_FILE", tmp_path / "state.json")
    # Restored afterwards, because run_coordinator() sets it on the class
    monkeypatch.setattr(elo_db_sync.SyncHandler, "db_path", elo_db_sync.SyncHandler.db_path)

    def start(path: Path) -> SimpleNamespace:
        port = _free_port()
        monkeypatch.setattr(
            elo_db_sync,
            "get_all_sync_targets",
            lambda: [{"name": "coordinator", "ip": LOOPBACK, "port": port}],
        )
        threading.Thread(
            target=elo_db_sync.run_coordinator, args=(port, path), daemon=True
        ).start()
        _wait_until_up(port)
        return SimpleNamespace(
            port=port,
            push=lambda node: elo_db_sync.push_to_coordinator(LOOPBACK, node.path, port),
        )

    with patch("app.config.cluster_listener.get_local_tailscale_ips", return_value=("", "")):
        yield start


@pytest.mark.parametrize("to_kind", NODES)
@pytest.mark.parametrize("from_kind", [ServiceNode, DatabaseNode])
def test_push_to_a_coordinator(network, tmp_path, capsys, from_kind, to_kind):
    worker, coordinator = from_kind(tmp_path / "w.db"), to_kind(tmp_path / "c.db")
    server = network(coordinator.path)
    ids = [worker.play("m1", "m2", "m1"), worker.play("m1", "m2", None)]

    server.push(worker)
    assert "accepted 2 matches" in capsys.readouterr().out
    assert list(_results(coordinator.path)) == ids
    server.push(worker)
    elo_db_sync.cluster_sync_push(worker.path)
    assert "accepted 0 matches" in capsys.readouterr().out
    ids.append(worker.play("m1", "m2", "m2"))
    server.push(worker)
    assert "accepted 1 matches" in capsys.readouterr().out
    assert _results(coordinator.path) == _results(worker.path)
    assert list(_results(coordinator.path)) == ids
    assert _ratings(coordinator.path)["m1"][:4] == (3, 1, 1, 1)


def test_a_push_sends_only_what_is_new(network, worker, coordinator, monkeypatch, capsys):
    monkeypatch.setattr(elo_db_sync, "SYNC_OVERLAP_SEC", 0, raising=False)
    server = network(coordinator.path)
    worker.play("m1", "m2", "m1")
    server.push(worker)
    worker.play("m1", "m2", "m2")
    server.push(worker)
    server.push(worker)
    lines = [line for line in capsys.readouterr().out.splitlines() if "new matches to" in line]
    assert lines == [f"Pushing 1 new matches to {LOOPBACK}"] * 2 + ["No new matches to push"]


@pytest.mark.parametrize("push", ["push", "cluster-sync"])
def test_a_match_saved_during_a_push_goes_with_the_next(
    network, worker, coordinator, monkeypatch, push
):
    server = network(coordinator.path)
    worker.play("m1", "m2", "m1")
    build_request = elo_db_sync.cluster_request

    def play_and_build(url, matches=None):
        worker.play("m1", "m2", "m2")
        return build_request(url, matches)

    def run():
        server.push(worker) if push == "push" else elo_db_sync.cluster_sync_push(worker.path)

    monkeypatch.setattr(elo_db_sync, "cluster_request", play_and_build)
    run()
    monkeypatch.setattr(elo_db_sync, "cluster_request", build_request)
    assert len(_rows(coordinator.path)) == 1
    run()
    assert _results(coordinator.path) == _results(worker.path)
    assert len(_rows(coordinator.path)) == 2


@pytest.mark.parametrize("kind", NODES)
def test_status_metrics_and_pull(network, tmp_path, worker, kind):
    coordinator = kind(tmp_path / "c.db")
    server = network(coordinator.path)
    worker.play("m1", "m2", "m1")
    server.push(worker)

    status = elo_db_sync.cluster_sync_status(coordinator.path)
    local, remote = status["nodes"]
    assert (remote["reachable"], remote["matches"], remote["models"]) == (True, 1, 2)
    assert remote["db_hash"] == local["db_hash"]
    code, body = _request(server.port, "/metrics", AUTH)
    assert code == 200
    assert b"\nringrift_elo_matches_total 1\n" in body
    assert b"\nringrift_elo_active_models 2\n" in body

    pulled = tmp_path / "pulled.db"
    elo_db_sync.pull_from_coordinator(LOOPBACK, pulled, server.port, use_aria2=False)
    assert _rows(pulled) == _rows(coordinator.path)
