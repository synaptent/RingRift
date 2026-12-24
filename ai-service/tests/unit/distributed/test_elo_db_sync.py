"""Elo sync must work on databases that the services really create.

The databases here are made by the application's own code, never by a schema
written in the test, and the pushes run over a real socket.
"""

from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.config import cluster_auth
from app.tournament import elo_facade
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


# --- Ratings after a merge ------------------------------------------------------
#
# The reference is always EloService (or its facade) recording the same matches in
# the same order. It runs the same operations, so the numbers must be identical.


def _play_all(service: EloService, matches: list[tuple], num_players: int) -> None:
    for a, b, winner in matches:
        service.record_match(a, b, winner, "square8", num_players)


def _mixed_matches(count: int) -> list[tuple]:
    """Matches between models and baselines, with wins for either side and draws."""
    rng = random.Random(1223)
    players = ["m1", "m2", "m3", "random", "heuristic", "none:random:d1", "random_model"]
    matches = []
    for _ in range(count):
        a, b = rng.sample(players, 2)
        matches.append((a, b, rng.choice([a, a, b, None])))
    return matches


@pytest.mark.parametrize("num_players", [2, 3, 4])
@pytest.mark.parametrize("to_kind", NODES)
def test_merged_ratings_are_those_of_elo_service(tmp_path, worker, to_kind, num_players):
    _play_all(worker.db, _mixed_matches(150), num_players)
    target = to_kind(tmp_path / "target.db")
    elo_db_sync.merge_matches_into_db(target.path, elo_db_sync.get_new_matches(worker.path, 0))
    assert _ratings(target.path) == _ratings(worker.path)
    assert _ratings(target.path)["random"][-2] == 400
    assert _ratings(target.path)["heuristic"][-2] == 1200


@pytest.mark.parametrize("winner", ["m1", "random", None])
def test_a_baseline_keeps_its_rating(worker, coordinator, winner):
    worker.play("m1", "random", winner)
    elo_db_sync.merge_matches_into_db(
        coordinator.path, elo_db_sync.get_new_matches(worker.path, 0)
    )
    assert _ratings(coordinator.path) == _ratings(worker.path)
    assert _ratings(coordinator.path)["random"][-2] == 400


def test_a_win_against_random_is_worth_almost_nothing(worker, coordinator):
    worker.play("m1", "random", "m1")
    elo_db_sync.merge_matches_into_db(
        coordinator.path, elo_db_sync.get_new_matches(worker.path, 0)
    )
    assert _ratings(coordinator.path)["m1"][-2] == pytest.approx(1500.09, abs=0.01)


def test_ratings_move_less_after_many_games(worker, coordinator):
    """The K-factor changes when both players have 30, 100 and 300 games."""
    _play_all(worker.db, [("m1", "m2", ("m1", "m1", "m2", None)[i % 4]) for i in range(310)], 2)
    elo_db_sync.merge_matches_into_db(
        coordinator.path, elo_db_sync.get_new_matches(worker.path, 0)
    )
    assert _ratings(coordinator.path) == _ratings(worker.path)


def test_a_merge_continues_from_the_ratings_already_there(tmp_path, worker, coordinator):
    own, sent = _mixed_matches(60)[:30], _mixed_matches(60)[30:]
    _play_all(coordinator.db, own, 2)
    _play_all(worker.db, sent, 2)
    reference = ServiceNode(tmp_path / "reference.db")
    _play_all(reference.db, own + sent, 2)
    elo_db_sync.merge_matches_into_db(
        coordinator.path, elo_db_sync.get_new_matches(worker.path, 0)
    )
    assert _ratings(coordinator.path) == _ratings(reference.path)


def test_a_merge_leaves_other_stored_ratings_alone(tmp_path, worker, coordinator):
    """Old merges let baselines drift. Only a player's next match puts that right."""
    reference = ServiceNode(tmp_path / "reference.db")
    for node in (coordinator, reference):
        conn = sqlite3.connect(node.path)
        conn.executemany(
            "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating,"
            " games_played, wins) VALUES (?, 'square8', 2, ?, 1, 1)",
            [("random", 1484.0), ("heuristic", 1530.0), ("m1", 1516.0), ("m2", 1516.0)],
        )
        conn.commit()
        conn.close()
    before = _ratings(coordinator.path)
    worker.play("m1", "random", "random")
    reference.play("m1", "random", "random")
    elo_db_sync.merge_matches_into_db(
        coordinator.path, elo_db_sync.get_new_matches(worker.path, 0)
    )
    after = _ratings(coordinator.path)
    assert after == _ratings(reference.path)
    assert after["random"][-2] == 400
    assert {name: after[name] for name in ("heuristic", "m2")} == {
        name: before[name] for name in ("heuristic", "m2")
    }


def test_a_renamed_model_starts_from_the_rating_of_the_original(tmp_path, worker, coordinator):
    """EloService knows two ids of one model file by participant_aliases."""
    reference = ServiceNode(tmp_path / "reference.db")
    import hashlib
    renamed_file = tmp_path / "renamed.pth"
    renamed_file.write_bytes(b"renamed-model-content")
    renamed_hash = hashlib.sha256(renamed_file.read_bytes()).hexdigest()
    for node in (coordinator, reference, worker):
        with node.db._transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO model_identities (model_path, content_sha256, file_size, last_verified_at) "
                "VALUES (?, ?, ?, ?)",
                (str(renamed_file), renamed_hash, renamed_file.stat().st_size, renamed_file.stat().st_ctime + 1.0),
            )
            for name in ("original", "copy", "copy-of-copy"):
                conn.execute(
                    "INSERT OR REPLACE INTO participants (participant_id, model_path, created_at) VALUES (?, ?, 1.0)",
                    (name, str(renamed_file)),
                )
    for node in (coordinator, reference):
        for _ in range(3):
            node.play("original", "m2", "original")
        node.db._create_participant_alias("original", "copy", renamed_hash)
        node.db._create_participant_alias("copy", "copy-of-copy", renamed_hash)
    sent = [("copy", "m2", "copy"), ("m2", "copy-of-copy", "m2"), ("copy", "m2", None)]
    for node in (worker, reference):
        _play_all(node.db, sent, 2)
    elo_db_sync.merge_matches_into_db(
        coordinator.path, elo_db_sync.get_new_matches(worker.path, 0)
    )
    ratings, expected = _ratings(coordinator.path), _ratings(reference.path)
    assert {n: r[:-1] for n, r in ratings.items()} == {n: r[:-1] for n, r in expected.items()}


@pytest.mark.parametrize("to_kind", NODES)
@pytest.mark.parametrize(
    "games",
    [
        [[0, 1, 2]],
        [[2, 1, 0]],  # Won by the third
        [[1, 1, 0]],
        [[0, 0, 1]],
        [[0, 0, 0]],
        [[3, 2, 1, 0]],  # Won by the fourth
        [[1, 0, 1, 2]],
        [[2, 0, 1], [0, 2, 1], [1, 1, 0], [2, 1, 0]] * 10,
    ],
)
def test_a_match_stored_whole_is_rated_by_its_rankings(tmp_path, monkeypatch, to_kind, games):
    """EloDatabase keeps 3 or 4 players in one row, EloService one row for each pair."""
    source, target = DatabaseNode(tmp_path / "source.db"), to_kind(tmp_path / "target.db")
    reference = ServiceNode(tmp_path / "reference.db")
    monkeypatch.setattr(elo_facade, "get_elo_service", lambda: reference.db)
    for rankings in games:
        names = ["m1", "m2", "heuristic", "m4"][: len(rankings)]
        for db in (source.db, elo_facade.EloServiceFacade()):
            db.record_match_and_update(names, rankings, "square8", len(names), "t")

    matches = elo_db_sync.get_new_matches(source.path, 0)
    assert elo_db_sync.merge_matches_into_db(target.path, matches) == len(games)
    assert elo_db_sync.merge_matches_into_db(target.path, matches) == 0
    assert _ratings(target.path) == _ratings(reference.path)


@pytest.mark.parametrize(
    ("winner", "pairs"),
    [
        ("m3", [("m3", "m1", "m3"), ("m3", "m2", "m3")]),
        (None, [("m1", "m2", None), ("m1", "m3", None), ("m2", "m3", None)]),
    ],
)
def test_without_rankings_only_the_known_results_count(tmp_path, coordinator, winner, pairs):
    """An EloService database has no place for the rankings of a match that it is sent."""
    match = {
        "id": "x",
        "participant_ids": '["m1", "m2", "m3"]',
        "winner_id": winner,
        "board_type": "square8",
        "num_players": 3,
        "timestamp": "2026-12-23T00:00:00+00:00",
    }
    elo_db_sync.merge_matches_into_db(coordinator.path, [match])
    reference = ServiceNode(tmp_path / "reference.db")
    _play_all(reference.db, pairs, 3)
    assert _ratings(coordinator.path) == _ratings(reference.path)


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
    elo_db_sync.pull_from_coordinator(LOOPBACK, pulled, server.port)
    assert _rows(pulled) == _rows(coordinator.path)


# --- A pull keeps what is only here --------------------------------------------


def _pull(server, node) -> None:
    elo_db_sync.pull_from_coordinator(LOOPBACK, node.path, server.port)


@pytest.mark.parametrize("to_kind", NODES)
@pytest.mark.parametrize("from_kind", NODES)
def test_a_pull_keeps_matches_that_the_coordinator_lacks(network, tmp_path, from_kind, to_kind):
    coordinator, node = from_kind(tmp_path / "c.db"), to_kind(tmp_path / "n.db")
    server = network(coordinator.path)
    theirs = [coordinator.play("m1", "m2", "m1"), coordinator.play("m3", "m2", "m2")]
    mine = node.play("m1", "m2", "m2")
    before = _results(node.path)

    _pull(server, node)
    assert set(_results(node.path)) == {*theirs, mine}
    assert _ratings(node.path)["m1"][:4] == (2, 1, 1, 0)
    assert _results(Path(f"{node.path}.backup")) == before

    # The coordinator then rates it the same way, and nothing counts twice
    server.push(node)
    assert _results(coordinator.path) == _results(node.path)
    ratings = _ratings(coordinator.path)
    assert _ratings(node.path) == ratings
    _pull(server, node)
    assert _ratings(node.path) == ratings


def test_a_match_that_a_pull_found_only_here_is_pushed_later(network, worker, coordinator, capsys):
    """The time of the last sync must not move past it."""
    server = network(coordinator.path)
    coordinator.play("m1", "m2", "m1")
    match_id = "mine"
    row = {**elo_db_sync.get_new_matches(coordinator.path, 0)[0], "game_id": match_id}
    elo_db_sync.merge_matches_into_db(worker.path, [{**row, "timestamp": time.time() - 3600}])

    elo_db_sync.save_sync_timestamp(time.time())  # A push that reached other nodes only
    _pull(server, worker)
    assert "1 matches are only here" in capsys.readouterr().out
    server.push(worker)
    assert match_id in _results(coordinator.path)
    _pull(server, worker)
    capsys.readouterr()
    assert elo_db_sync.get_last_sync_timestamp() == pytest.approx(
        time.time() - elo_db_sync.SYNC_OVERLAP_SEC, abs=30
    )


def test_a_pull_names_the_ratings_that_it_drops(network, worker, coordinator, capsys):
    server = network(coordinator.path)
    coordinator.play("m1", "m2", "m1")
    conn = sqlite3.connect(worker.path)
    conn.execute("INSERT INTO elo_ratings (participant_id, board_type, num_players, rating) "
                 "VALUES ('by_hand', 'square8', 2, 1700)")
    conn.commit()
    conn.close()
    _pull(server, worker)
    assert "1 ratings that the coordinator lacks were dropped or lost games: by_hand square8 2p" in (
        capsys.readouterr().out
    )
    assert "by_hand" in _ratings(Path(f"{worker.path}.backup"))
    _pull(server, worker)
    assert "dropped" not in capsys.readouterr().out


def test_a_pull_does_not_disturb_programs_that_have_the_database_open(network, worker, coordinator):
    server = network(coordinator.path)
    coordinator.play("m1", "m2", "m1")
    worker.play("m1", "m2", "m2")
    _pull(server, worker)
    worker.play("m1", "m2", "m1")  # With the connection from before
    assert len(_rows(worker.path)) == 3
    assert worker.db.get_rating("m1", *BOARD).games_played == 3


@pytest.mark.parametrize("sent", [b"", b"not a database", "empty", "half"])
def test_a_bad_download_changes_nothing(network, tmp_path, worker, coordinator, monkeypatch, capsys, sent):
    server = network(coordinator.path)
    worker.play("m1", "m2", "m1")
    before = _rows(worker.path), _ratings(worker.path)
    if sent != "empty":
        for _ in range(200):
            coordinator.play("m1", "m2", "m2")
        if sent == "half":
            sqlite3.connect(coordinator.path).execute("PRAGMA wal_checkpoint(TRUNCATE)")
            sent = coordinator.path.read_bytes()[: coordinator.path.stat().st_size // 2]
        file = tmp_path / "sent.db"
        file.write_bytes(sent)
        monkeypatch.setattr(elo_db_sync, "cluster_request", lambda url: file.as_uri())
    _pull(server, worker)
    assert "Pull failed" in capsys.readouterr().out
    assert (_rows(worker.path), _ratings(worker.path)) == before
    assert list(tmp_path.glob("*incoming*")) == []
