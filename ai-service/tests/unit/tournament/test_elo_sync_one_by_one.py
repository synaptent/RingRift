"""Sharing Elo matches between nodes: each match is rated once, and none is lost.

EloSyncManager used to recalculate every rating after a merge, and to push the
coordinator's file over the database of each node.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

from app.tournament import elo_sync_manager
from app.tournament.elo_sync_manager import EloSyncManager, NodeInfo
from app.tournament.unified_elo_db import EloDatabase
from app.training import elo_merge
from app.training.elo_service import EloService

BOARD = ("square8", 2)
KINDS = ["service", "database"]
# Rsync on Linux passes "-l user host" to it, and on macOS "user@host"
FAKE_SSH = """#!/bin/sh
while case $1 in 100.64.0.1 | *@100.64.0.1) false ;; esac; do shift; done
shift
cd "$HOME" && exec /bin/sh -c "$*"
"""


@pytest.fixture(autouse=True)
def _any_file_is_a_model(monkeypatch):
    monkeypatch.setattr(EloService, "_validate_model_player_count", lambda *a, **k: (True, 2))


class Recorder:
    """A node's open Elo class, which keeps recording into the same database."""

    def __init__(self, path: Path, kind: str = "service"):
        self.path, self.kind, self.played = path, kind, 0
        if kind == "service":
            self.elo = EloService(db_path=path, enforce_single_writer=False, use_raft=False)
        else:
            self.elo = EloDatabase(path)

    def play(self, a: str, b: str, winner: str | None) -> str:
        self.played += 1
        if self.kind == "service":
            return self.elo.record_match(a, b, winner, *BOARD).match_id
        game_id = f"{self.path.parent.name}-{self.played}"
        rankings = {a: [0, 1], b: [1, 0], None: [0, 0]}[winner]
        self.elo.record_match_and_update([a, b], rankings, *BOARD, "t", game_id=game_id)
        return game_id


def query(path: Path, sql: str, *values) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, values).fetchall()
    finally:
        conn.close()


def change(path: Path, sql: str, *values) -> None:
    conn = sqlite3.connect(path)
    conn.execute(sql, values)
    conn.commit()
    conn.close()


def ratings(path: Path) -> dict[str, tuple]:
    rows = query(path, "SELECT participant_id, rating, games_played, wins, losses, draws FROM elo_ratings")
    return {name: (round(rating, 6), *counts) for name, rating, *counts in rows}


def match_ids(path: Path) -> list[str]:
    columns = {row[1] for row in query(path, "PRAGMA table_info(match_history)")}
    name = "COALESCE(game_id, id)" if "game_id" in columns else "id"
    return [row[0] for row in query(path, f"SELECT {name} FROM match_history ORDER BY rowid")]


def unrated(path: Path) -> list[str]:
    found = query(path, "SELECT metadata FROM match_history WHERE metadata LIKE '%elo_unrated%'")
    return [json.loads(metadata)["elo_unrated"] for (metadata,) in found]


def copy_of(path: Path, to: Path) -> Path:
    source, target = sqlite3.connect(path), sqlite3.connect(to)
    source.backup(target)
    source.close()
    target.close()
    return to


@pytest.fixture
def coordinator_path(tmp_path):
    (tmp_path / "coordinator").mkdir()
    return tmp_path / "coordinator" / "unified_elo.db"


@pytest.fixture
def make_manager(monkeypatch, tmp_path):
    monkeypatch.setattr(elo_sync_manager, "SYNC_STATE_PATH", tmp_path / "state.json")
    return lambda path: EloSyncManager(db_path=path, coordinator_host="test", sync_interval=60)


@pytest.fixture
def node_path(tmp_path, monkeypatch):
    """The database of a node that ssh and rsync reach, with this code installed."""
    tools, root = tmp_path / "tools", tmp_path / "home" / "ringrift" / "ai-service"
    tools.mkdir()
    (tools / "ssh").write_text(FAKE_SSH)
    (tools / "ssh").chmod(0o755)
    (root / "data").mkdir(parents=True)
    (root / "app").symlink_to(Path(elo_sync_manager.__file__).parents[1])
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    return root / "data" / "unified_elo.db"


NODE = NodeInfo(name="node", tailscale_ip="100.64.0.1")
needs_rsync = pytest.mark.skipif(not shutil.which("rsync"), reason="rsync not installed")


# --- Merging -----------------------------------------------------------------------


def test_a_merge_leaves_all_other_ratings_alone(tmp_path, coordinator_path, make_manager):
    coordinator, worker = Recorder(coordinator_path), Recorder(tmp_path / "worker.db")
    coordinator.play("m1", "m2", "m1")
    change(coordinator_path, "UPDATE elo_ratings SET rating = 1800 WHERE participant_id = 'm1'")
    change(
        coordinator_path,
        "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating) VALUES ('imported', ?, ?, 1700)",
        *BOARD,
    )
    before = ratings(coordinator_path)
    worker.play("m3", "m4", "m3")

    assert make_manager(coordinator_path)._merge_databases_sync(copy_of(worker.path, tmp_path / "c.db")) == 1
    assert ratings(coordinator_path) == {**before, **ratings(worker.path)}


def test_a_merge_rates_like_one_service_that_saw_every_match(tmp_path, coordinator_path, make_manager):
    coordinator, worker = Recorder(coordinator_path), Recorder(tmp_path / "worker.db")
    alone = Recorder(tmp_path / "alone.db")
    for recorder, games in (
        (coordinator, [("m1", "m2", "m1"), ("m1", "m3", None)]),
        (worker, [("m2", "m3", "m3"), ("m1", "m2", "m2"), ("m1", "m3", "m1")]),
    ):
        for game in games:
            recorder.play(*game)
            alone.play(*game)
    make_manager(coordinator_path)._merge_databases_sync(copy_of(worker.path, tmp_path / "c.db"))
    assert ratings(coordinator_path) == ratings(alone.path)


def test_names_of_one_model_keep_one_rating(tmp_path, coordinator_path, make_manager):
    """The recalculation split the results of a promoted model between its names."""
    coordinator, worker = Recorder(coordinator_path), Recorder(tmp_path / "worker.db")
    for name in ("model", "ringrift_best_square8_2p"):
        for recorder in (coordinator, worker):
            file = tmp_path / f"{name}.pth"
            file.write_bytes(b"the same model")
            recorder.elo.register_model(name, *BOARD, model_path=str(file))
    worker.play("model", "m2", "model")
    worker.play("ringrift_best_square8_2p", "m2", "ringrift_best_square8_2p")

    make_manager(coordinator_path)._merge_databases_sync(copy_of(worker.path, tmp_path / "c.db"))
    merged = ratings(coordinator_path)
    assert merged["model"][1:] == (2, 2, 0, 0)
    assert merged["model"] == ratings(worker.path)["model"]
    assert unrated(coordinator_path) == []


@pytest.mark.parametrize("kind", KINDS)
def test_matches_of_candidates_are_saved_but_not_rated(
    tmp_path, coordinator_path, make_manager, caplog, kind
):
    coordinator, worker = Recorder(coordinator_path, kind), Recorder(tmp_path / "worker.db")
    coordinator.play("m1", "m2", "m1")
    before = ratings(coordinator_path)
    game = worker.play("candidate_square8_2p", "m1", "candidate_square8_2p")

    assert make_manager(coordinator_path)._merge_databases_sync(copy_of(worker.path, tmp_path / "c.db")) == 1
    assert match_ids(coordinator_path)[1:] == [game]
    assert ratings(coordinator_path) == before
    assert unrated(coordinator_path) == ["candidate_square8_2p is a name that is reused for each candidate"]
    assert "1 left unrated" in caplog.text


def test_each_database_decides_for_itself_what_is_unrated(tmp_path, coordinator_path, make_manager):
    Recorder(coordinator_path)
    worker = Recorder(tmp_path / "worker.db")
    worker.play("m1", "m2", "m1")
    change(worker.path, """UPDATE match_history SET metadata = '{"a": 1, "elo_unrated": "unknown"}'""")
    make_manager(coordinator_path)._merge_databases_sync(copy_of(worker.path, tmp_path / "c.db"))
    assert query(coordinator_path, "SELECT metadata FROM match_history") == [('{"a": 1}',)]
    assert ratings(coordinator_path)["m1"][1:] == (1, 1, 0, 0)


def test_a_failed_merge_changes_nothing(tmp_path, coordinator_path, make_manager, monkeypatch):
    """Matches used to stay saved without a rating if the recalculation failed."""
    coordinator, worker = Recorder(coordinator_path), Recorder(tmp_path / "worker.db")
    coordinator.play("m1", "m2", "m1")
    before = ratings(coordinator_path), match_ids(coordinator_path)
    for winner in ("m1", "m2"):
        worker.play("m1", "m2", winner)
    results = iter([elo_merge.compute_elo_update])
    monkeypatch.setattr(elo_merge, "compute_elo_update", lambda **k: next(results)(**k))

    manager = make_manager(coordinator_path)
    with pytest.raises(StopIteration):
        manager._merge_databases_sync(copy_of(worker.path, tmp_path / "c.db"))
    assert (ratings(coordinator_path), match_ids(coordinator_path)) == before
    monkeypatch.undo()
    assert manager._merge_databases_sync(tmp_path / "c.db") == 2


# --- Pushing the coordinator's database ----------------------------------------------


@needs_rsync
@pytest.mark.parametrize("node_kind", KINDS)
@pytest.mark.parametrize("kind", KINDS)
def test_a_push_keeps_matches_that_the_node_records_meanwhile(
    tmp_path, coordinator_path, node_path, make_manager, monkeypatch, kind, node_kind
):
    coordinator, node = Recorder(coordinator_path, kind), Recorder(node_path, node_kind)
    manager = make_manager(coordinator_path)
    coordinator.play("m1", "m2", "m1")
    pulled = [node.play("m1", "m3", winner) for winner in ("m1", None)]
    assert manager._merge_databases_sync(copy_of(node_path, tmp_path / "pull.db")) == 2
    coordinator.play("m2", "m3", "m2")

    # One match between the pull and the push, one while the file is on its way
    late = [node.play("m1", "m3", "m3")]
    send = manager._rsync_push_with_retry

    async def send_slowly(**options):
        sent = await send(**options)
        late.append(node.play("m2", "m1", "m2"))
        return sent

    monkeypatch.setattr(manager, "_rsync_push_with_retry", send_slowly)
    folder_mode = node_path.parent.stat().st_mode
    file = node_path.stat().st_ino
    assert asyncio.run(manager._push_to_node("node", NODE)) is True

    assert set(match_ids(node_path)) == {*pulled, *late, *match_ids(coordinator_path)}
    assert len(match_ids(node_path)) == 6
    # The same file, and nothing left beside it
    assert node_path.stat().st_ino == file
    assert node_path.parent.stat().st_mode == folder_mode
    assert not list(node_path.parent.glob("*.incoming*"))

    # The node has the coordinator's ratings with its own two matches on top,
    # which is what the coordinator gets when it pulls them
    on_node = ratings(node_path)
    assert manager._merge_databases_sync(copy_of(node_path, tmp_path / "pull.db")) == 2
    assert ratings(coordinator_path) == on_node
    assert {name: row[1] for name, row in on_node.items()} == {"m1": 5, "m2": 3, "m3": 4}

    # The service that was open all the time goes on from there
    node.play("m1", "m2", "m1")
    assert ratings(node_path)["m1"][1:] == (6, 3, 2, 1)


@needs_rsync
def test_a_node_without_a_database_gets_one(coordinator_path, node_path, make_manager):
    coordinator = Recorder(coordinator_path)
    coordinator.play("m1", "m2", "m1")
    assert asyncio.run(make_manager(coordinator_path)._push_to_node("node", NODE)) is True
    assert ratings(node_path) == ratings(coordinator_path)
    assert match_ids(node_path) == match_ids(coordinator_path)
    assert [path.name for path in node_path.parent.iterdir()] == ["unified_elo.db"]


@needs_rsync
def test_a_node_with_older_code_keeps_its_database(coordinator_path, node_path, make_manager, caplog):
    Recorder(coordinator_path).play("m1", "m2", "m1")
    node = Recorder(node_path)
    node.play("m1", "m2", "m2")
    before = ratings(node_path), match_ids(node_path)
    (node_path.parents[1] / "app").unlink()
    assert asyncio.run(make_manager(coordinator_path)._push_to_node("node", NODE)) is False
    assert (ratings(node_path), match_ids(node_path)) == before
    assert "exit code" in caplog.text
    node.play("m1", "m2", "m1")


@pytest.fixture
def received(tmp_path, coordinator_path):
    """What the node receives."""
    coordinator = Recorder(coordinator_path)
    coordinator.play("m1", "m2", "m1")
    return copy_of(coordinator_path, tmp_path / "received.db")


def test_a_damaged_file_is_refused(received, tmp_path):
    node = Recorder(tmp_path / "node.db")
    node.play("m1", "m2", "m2")
    before = ratings(node.path)
    with pytest.raises(ValueError, match="damaged or incomplete"):
        elo_merge.main(["take-in", str(received), "--db", str(node.path), "--sha256", "0" * 64])
    assert ratings(node.path) == before
    assert not received.exists()


def test_a_file_without_matches_is_refused(tmp_path):
    node = Recorder(tmp_path / "node.db")
    node.play("m1", "m2", "m2")
    before = ratings(node.path)
    with pytest.raises(ValueError, match="no matches"):
        elo_merge.take_in_database(node.path, copy_of(Recorder(tmp_path / "new.db").path, tmp_path / "r.db"))
    assert ratings(node.path) == before


def test_a_failure_halfway_changes_nothing(received, tmp_path, monkeypatch):
    node = Recorder(tmp_path / "node.db")
    node.play("m1", "m2", "m2")
    before = ratings(node.path), match_ids(node.path)

    def fail(**_):
        raise RuntimeError("stop")

    with monkeypatch.context() as patch:
        patch.setattr(elo_merge, "compute_elo_update", fail)
        with pytest.raises(RuntimeError, match="stop"):
            elo_merge.take_in_database(node.path, received)
    assert (ratings(node.path), match_ids(node.path)) == before
    assert elo_merge.take_in_database(node.path, received) == {"added": 1, "only_here": 1, "unrated": 0}
    assert ratings(node.path)["m1"][1:] == (2, 1, 1, 0)
    # The node's match counts as its own until the coordinator has it, but only once
    copy = copy_of(received, tmp_path / "again.db")
    again = ratings(node.path)
    assert elo_merge.take_in_database(node.path, copy) == {"added": 0, "only_here": 1, "unrated": 0}
    assert ratings(node.path) == again


def test_the_node_takes_over_corrections(received, tmp_path):
    """All ratings are the coordinator's, except those of the node's own candidates."""
    node = Recorder(tmp_path / "node.db")
    node.play("m1", "gone", "m1")
    game = node.play("candidate_x", "other", "candidate_x")
    change(node.path, "UPDATE elo_ratings SET rating = 1300 WHERE participant_id = 'candidate_x'")
    change(received, "UPDATE elo_ratings SET rating = 1800 WHERE participant_id = 'm2'")
    change(received, "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating) VALUES ('candidate_x', ?, ?, 1900)", *BOARD)

    result = elo_merge.take_in_database(node.path, received)
    after = ratings(node.path)
    assert result == {"added": 1, "only_here": 2, "unrated": 1}
    assert after["m2"][0] == 1800
    assert after["candidate_x"][0] == 1300
    assert after["m1"][1] == 2
    assert "other" not in after
    assert query(node.path, "SELECT id FROM match_history WHERE metadata LIKE '%elo_unrated%'") == [(game,)]


def test_repeated_pushes_count_a_linked_name_once(received, tmp_path):
    """The node rates the matches of a promoted model under another name than the match has."""
    node = Recorder(tmp_path / "node.db")
    for name in ("model", "ringrift_best_square8_2p"):
        file = tmp_path / f"{name}.pth"
        file.write_bytes(b"the same model")
        node.elo.register_model(name, *BOARD, model_path=str(file))
    node.play("ringrift_best_square8_2p", "m2", "ringrift_best_square8_2p")
    for number in range(3):
        elo_merge.take_in_database(node.path, copy_of(received, tmp_path / f"{number}.db"))
        assert ratings(node.path)["model"][1:] == (1, 1, 0, 0)
        assert ratings(node.path)["m2"][1:] == (2, 0, 2, 0)


def test_a_name_that_holds_another_model_gets_the_rating_of_that_model(tmp_path):
    """The coordinator has promoted v2 already. On the node the name still stands for v1."""
    best = "ringrift_best_square8_2p"
    coordinator, node = (Recorder(tmp_path / f"{name}.db") for name in ("coordinator", "node"))
    for recorder, promoted in ((coordinator, "v2"), (node, "v1")):
        folder = tmp_path / f"{promoted} promoted"
        folder.mkdir()
        # On the node, "best" is registered first, so it holds the rating of v1 too
        for name, model in ((best, promoted), ("v1", "v1"), ("v2", "v2")):
            (folder / f"{name}.pth").write_bytes(model.encode() * 100)
            recorder.elo.register_model(name, *BOARD, model_path=str(folder / f"{name}.pth"))
    for opponent, model in (("m1", "v1"), ("m1", best), ("m2", best)):
        coordinator.play(model, opponent, model)
    node.play(best, "m3", best)

    elo_merge.take_in_database(node.path, copy_of(coordinator.path, tmp_path / "received.db"))
    shown = {name: node.elo.get_rating(name, *BOARD) for name in ("v1", "v2", best)}
    assert {name: rating.games_played for name, rating in shown.items()} == {"v1": 2, "v2": 2, best: 2}
    assert shown["v1"].rating == shown[best].rating
    assert shown["v2"].rating == coordinator.elo.get_rating("v2", *BOARD).rating


@pytest.mark.parametrize("marked_there", [True, False])
def test_the_node_takes_over_the_mark_of_a_shared_match(tmp_path, coordinator_path, marked_there):
    node = Recorder(tmp_path / "node.db")
    node.play("m1", "m2", "m1")
    received = copy_of(node.path, tmp_path / "received.db")
    marked = received if marked_there else node.path
    change(marked, """UPDATE match_history SET metadata = '{"elo_unrated": "unknown"}'""")
    elo_merge.take_in_database(node.path, received)
    assert unrated(node.path) == (["unknown"] if marked_there else [])


def test_the_node_checks_its_own_model_files(received, tmp_path):
    """A path can hold another model on the node than on the coordinator."""
    file = tmp_path / "canonical_x.pth"
    file.write_bytes(b"theirs")
    coordinator = Recorder(tmp_path / "theirs.db")
    coordinator.elo.register_model("canonical_x", *BOARD, model_path=str(file))
    coordinator.play("canonical_x", "m2", "canonical_x")
    received = copy_of(coordinator.path, tmp_path / "received2.db")
    file.write_bytes(b"ours, which is longer")
    node = Recorder(tmp_path / "node.db")
    node.play("m1", "m2", "m1")
    elo_merge.take_in_database(node.path, received)

    # A later match of the node is saved with the hash of the file that it has
    node.play("canonical_x", "m2", "canonical_x")
    [(metadata,)] = query(
        node.path, "SELECT metadata FROM match_history WHERE participant_ids LIKE '%canonical_x%' ORDER BY rowid DESC LIMIT 1"
    )
    assert json.loads(metadata)["content_sha256"]["canonical_x"] == hashlib.sha256(file.read_bytes()).hexdigest()
