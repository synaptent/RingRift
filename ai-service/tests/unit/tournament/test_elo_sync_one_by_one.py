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

from app.coordination.database_sync_manager import SyncNodeInfo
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


def counts(result: dict) -> dict[str, int]:
    return {name: result[name] for name in ("added", "only_here", "unrated")}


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
    assert counts(elo_merge.take_in_database(node.path, received)) == {"added": 1, "only_here": 1, "unrated": 0}
    assert ratings(node.path)["m1"][1:] == (2, 1, 1, 0)
    # The node's match counts as its own until the coordinator has it, but only once
    copy = copy_of(received, tmp_path / "again.db")
    again = ratings(node.path)
    assert counts(elo_merge.take_in_database(node.path, copy)) == {"added": 0, "only_here": 1, "unrated": 0}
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
    assert counts(result) == {"added": 1, "only_here": 2, "unrated": 1}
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


# --- Reused names, damaged rows and older databases ------------------------------------


class Coordinator(Recorder):
    """Its model files are not on the node: they are gone while the node takes the database in."""

    def __init__(self, folder: Path):
        super().__init__(folder / "coordinator.db")
        self.folder = folder
        self.models: dict[str, bytes] = {}

    def hold(self, name: str, model: bytes) -> None:
        self.models[name] = model
        self._write_files()
        self.elo.register_model(name, *BOARD, model_path=str(self.folder / f"{name}.pth"))

    def _write_files(self) -> None:
        for name, model in self.models.items():
            file = self.folder / f"{name}.pth"
            if not file.exists() or file.read_bytes() != model * 100:
                file.write_bytes(model * 100)

    def push_to(self, node: Recorder, *files_here: str) -> dict[str, int]:
        copy = copy_of(self.path, self.folder / "push.db")
        for name in self.models:
            if name not in files_here:
                (self.folder / f"{name}.pth").unlink(missing_ok=True)
        result = elo_merge.take_in_database(node.path, copy)
        self._write_files()
        return result


def links(path: Path) -> set[tuple]:
    return set(query(path, "SELECT primary_participant_id, alias_participant_id, content_sha256 FROM participant_aliases"))


def identities(path: Path) -> dict[str, str]:
    return dict(query(path, "SELECT model_path, content_sha256 FROM model_identities ORDER BY last_verified_at, rowid"))


@pytest.mark.parametrize("another_name", [False, True])
def test_a_promotion_reaches_a_node_without_the_files(tmp_path, another_name):
    """What the node knows about these files came from an earlier push, so it is not its own."""
    coordinator, node = Coordinator(tmp_path), Recorder(tmp_path / "node.db")
    coordinator.hold("canonical_x", b"A")
    if another_name:
        coordinator.hold("v1", b"A")
    coordinator.play("canonical_x", "m1", "canonical_x")
    coordinator.push_to(node)
    assert ratings(node.path)["canonical_x"] == ratings(coordinator.path)["canonical_x"]

    coordinator.hold("canonical_x", b"B")
    for _ in range(3):
        coordinator.play("canonical_x", "m1", "m1")
    coordinator.push_to(node)
    assert ratings(node.path) == ratings(coordinator.path)
    assert links(node.path) == links(coordinator.path)
    assert identities(node.path) == identities(coordinator.path)
    shown, right = (recorder.elo.get_rating("canonical_x", *BOARD) for recorder in (node, coordinator))
    assert (shown.rating, shown.games_played) == (right.rating, right.games_played)


@pytest.mark.parametrize("linked", [False, True])
def test_a_name_never_loses_its_rating_when_the_node_has_the_old_file(tmp_path, linked):
    """No name of the coordinator holds that model any more, so nothing says how strong it is."""
    coordinator, node = Coordinator(tmp_path), Recorder(tmp_path / "node.db")
    coordinator.hold("canonical_x", b"A")
    file = str(tmp_path / "canonical_x.pth")
    if linked:
        own = tmp_path / "own.pth"
        own.write_bytes(b"A" * 100)
        node.elo.register_model("own", *BOARD, model_path=str(own))
    node.elo.register_model("canonical_x", *BOARD, model_path=file)
    assert bool(links(node.path)) == linked
    coordinator.hold("canonical_x", b"B")
    for _ in range(3):
        coordinator.play("canonical_x", "m1", "canonical_x")
    copy = copy_of(coordinator.path, tmp_path / "push.db")
    Path(file).write_bytes(b"A" * 100)

    elo_merge.take_in_database(node.path, copy)
    assert ratings(node.path) == ratings(coordinator.path)
    assert node.elo.get_rating("canonical_x", *BOARD).games_played == 3


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize("model", [b"A", b"B"])
def test_a_moved_model_file_keeps_its_history(tmp_path, model, checked):
    """The node has a file at the new place, which it may not have checked yet."""
    coordinator, node = Coordinator(tmp_path), Recorder(tmp_path / "node.db")
    old, new = tmp_path / "old.pth", tmp_path / "x.pth"
    old.write_bytes(b"A" * 100)
    node.elo.register_model("x", *BOARD, model_path=str(old))
    if checked:
        new.write_bytes(b"C" * 100)
        node.elo.register_model("other", *BOARD, model_path=str(new))
    old.unlink()
    node.play("x", "m1", "x")
    change(node.path, "UPDATE match_history SET metadata = NULL")
    coordinator.hold("x", model)
    coordinator.play("x", "m1", "x")
    counts = coordinator.push_to(node, "x")

    known = {content for (content,) in query(
        node.path, "SELECT content_sha256 FROM model_identities WHERE model_path = ?", str(new))}
    contents = {b"A", model, *([b"C"] if checked else [])}
    assert known == {hashlib.sha256(content * 100).hexdigest() for content in contents}
    # Nobody can say which of several models played
    assert counts["unrated"] == (len(contents) > 1)


def test_a_match_without_a_hash_is_not_rated_if_only_the_coordinator_knows_the_name_is_reused(tmp_path):
    coordinator, node = Coordinator(tmp_path), Recorder(tmp_path / "node.db")
    coordinator.hold("canonical_x", b"A")
    coordinator.hold("canonical_x", b"B")
    coordinator.play("canonical_x", "m1", "canonical_x")
    node.play("canonical_x", "m1", "m1")
    assert counts(coordinator.push_to(node, "canonical_x")) == {"added": 1, "only_here": 1, "unrated": 1}
    assert unrated(node.path) == ["missing content_sha256 for canonical_x"]


def test_a_push_without_news_changes_no_rating(tmp_path):
    """Old databases have rows of linked names that the name they are linked to does not have."""
    coordinator, node = Coordinator(tmp_path), Recorder(tmp_path / "node.db")
    coordinator.hold("v1", b"A")
    coordinator.hold("canonical_x", b"A")
    coordinator.play("canonical_x", "m1", "canonical_x")
    for board, rating in (("square8", 1025), ("hex8", 1562)):
        change(
            coordinator.path,
            "INSERT OR REPLACE INTO elo_ratings (participant_id, board_type, num_players, rating, games_played) "
            "VALUES ('canonical_x', ?, 2, ?, 9)", board, rating,
        )
    rows = "SELECT participant_id, board_type, num_players, rating, games_played, peak_rating FROM elo_ratings ORDER BY 1, 2"
    for _ in range(2):
        coordinator.push_to(node)
        assert query(node.path, rows) == query(coordinator.path, rows)


def damage(path: Path, kind: str) -> None:
    """Change the only match."""
    if kind == "bytes":  # What EloService saved for a numpy number until December 2026
        change(path, "UPDATE match_history SET num_players = ?", (2).to_bytes(8, "little"))
        return
    three = '["m1", "m2", "m3"]'
    change(path, "UPDATE match_history SET num_players = 3, participant_ids = ?, rankings = ?", three, kind)


DAMAGED = ["bytes", "not JSON", "[0, 1]", '["a", 1, 2]']


@pytest.mark.parametrize("kind", DAMAGED)
def test_a_damaged_match_does_not_stop_a_merge(tmp_path, coordinator_path, make_manager, kind):
    Recorder(coordinator_path)
    worker = Recorder(tmp_path / "worker.db", "database")
    damaged = worker.play("m1", "m2", "m1")
    damage(worker.path, kind)
    fine = worker.play("m4", "m5", "m4")
    assert make_manager(coordinator_path)._merge_databases_sync(copy_of(worker.path, tmp_path / "c.db")) == 2
    assert match_ids(coordinator_path) == [damaged, fine]
    assert set(ratings(coordinator_path)) == {"m4", "m5"}
    assert len(unrated(coordinator_path)) == 1


@pytest.mark.parametrize("kind", DAMAGED)
def test_a_damaged_match_does_not_stop_a_push(received, tmp_path, kind):
    node = Recorder(tmp_path / "node.db", "database")
    node.play("m1", "m2", "m1")
    damage(node.path, kind)
    node.play("m4", "m5", "m4")
    assert counts(elo_merge.take_in_database(node.path, received)) == {"added": 1, "only_here": 2, "unrated": 1}
    assert set(ratings(node.path)) == {"m1", "m2", "m4", "m5"}
    assert ratings(node.path)["m1"][1] == 1


def test_archived_models_stay_archived_on_an_older_node(received, tmp_path):
    change(received, "ALTER TABLE elo_ratings ADD COLUMN archived_at REAL")
    change(received, "ALTER TABLE elo_ratings ADD COLUMN archive_reason TEXT")
    change(received, "UPDATE elo_ratings SET archived_at = 5.0, archive_reason = 'weak' WHERE participant_id = 'm2'")
    node = Recorder(tmp_path / "node.db")
    node.play("m1", "m3", "m1")
    elo_merge.take_in_database(node.path, received)
    marks = dict(query(node.path, "SELECT participant_id, archived_at || archive_reason FROM elo_ratings"))
    assert marks == {"m1": None, "m2": "5.0weak", "m3": None}
    node.play("m1", "m3", "m1")


def test_the_same_file_can_be_sent_twice(received, tmp_path):
    """The second way to reach a node is tried when the first one takes too long."""
    node = Recorder(tmp_path / "node.db")
    node.play("m1", "m3", "m3")
    sent, digest = received.read_bytes(), hashlib.sha256(received.read_bytes()).hexdigest()
    arguments = ["take-in", str(received), "--db", str(node.path), "--sha256", digest]
    assert elo_merge.main(arguments) == 0
    first = ratings(node.path), match_ids(node.path)
    assert first[0]["m1"][1:] == (2, 1, 1, 0)
    received.write_bytes(sent)
    assert elo_merge.main(arguments) == 0
    assert (ratings(node.path), match_ids(node.path)) == first
    # The first run has deleted the file that the second one was about to read
    with pytest.raises(FileNotFoundError):
        elo_merge.main(arguments)
    assert (ratings(node.path), match_ids(node.path)) == first


def test_a_file_without_ratings_is_refused(received, tmp_path):
    node = Recorder(tmp_path / "node.db")
    node.play("m1", "m2", "m2")
    before = ratings(node.path)
    change(received, "DELETE FROM elo_ratings")
    with pytest.raises(ValueError, match="no ratings"):
        elo_merge.take_in_database(node.path, received)
    assert ratings(node.path) == before


@pytest.mark.parametrize("on_both", [False, True])
def test_databases_without_the_newer_tables(received, tmp_path, on_both):
    node = Recorder(tmp_path / "node.db")
    node.play("m1", "m3", "m1")
    for path in (node.path, received) if on_both else (received,):
        for table in elo_merge.MODEL_TABLES:
            change(path, f"DROP TABLE {table}")
    assert counts(elo_merge.take_in_database(node.path, received)) == {"added": 1, "only_here": 1, "unrated": 0}
    assert ratings(node.path)["m1"][1:] == (2, 2, 0, 0)


def test_a_database_without_the_tables_gets_them(received, tmp_path):
    empty = tmp_path / "node.db"
    change(empty, "CREATE TABLE something_else (a TEXT)")
    assert counts(elo_merge.take_in_database(empty, received)) == {"added": 1, "only_here": 0, "unrated": 0}
    node = Recorder(empty)
    assert ratings(empty) == ratings(received)
    node.play("m1", "m2", "m1")


# --- What a merge reports --------------------------------------------------------------


def as_models(path: Path, *models: str) -> None:
    """Say in each match which model played as "champion"."""
    for number, model in enumerate(models, 1):
        change(path, "UPDATE match_history SET metadata = ? WHERE rowid = ?",
               json.dumps({"content_sha256": {"champion": model}}), number)


def test_two_models_under_an_unknown_name_are_reported_and_rated(tmp_path, coordinator_path, caplog):
    coordinator, node = Recorder(coordinator_path), Recorder(tmp_path / "node.db")
    for _ in range(5):
        node.play("champion", "m1", "champion")
    as_models(node.path, "A", "A", "B", "B", "B")
    matches = elo_merge.sort_by_time(elo_merge.read_matches(sqlite3.connect(node.path)))
    mixed = {}
    assert elo_merge.merge_matches(coordinator.path, matches[:2], [], mixed) == (2, 0)
    assert (mixed, caplog.text.count("one rating for")) == ({}, 0)
    # Also if the first model came with an earlier merge
    assert elo_merge.merge_matches(coordinator.path, matches, [], mixed) == (3, 0)
    assert mixed == {"champion": [3, 2]}
    assert "champion has one rating for 2 models (3 and 2 matches)" in caplog.text
    assert ratings(coordinator.path) == ratings(node.path)
    # Not again without a new match
    elo_merge.merge_matches(coordinator.path, matches, [], again := {})
    assert again == {}


def test_a_name_with_a_known_model_is_not_reported(tmp_path, coordinator_path):
    coordinator, node = Recorder(coordinator_path), Recorder(tmp_path / "node.db")
    file = tmp_path / "champion.pth"
    file.write_bytes(b"A" * 100)
    coordinator.elo.register_model("champion", *BOARD, model_path=str(file))
    for _ in range(2):
        node.play("champion", "m1", "champion")
    as_models(node.path, hashlib.sha256(file.read_bytes()).hexdigest(), "B")
    matches = list(elo_merge.read_matches(sqlite3.connect(node.path)))
    mixed = {}
    assert elo_merge.merge_matches(coordinator.path, matches, [], mixed) == (2, 1)
    assert mixed == {}


def test_a_push_reports_mixed_models_and_dropped_ratings(tmp_path, coordinator_path, caplog):
    coordinator, node = Recorder(coordinator_path), Recorder(tmp_path / "node.db")
    coordinator.play("champion", "m1", "champion")
    as_models(coordinator.path, "A")
    node.play("champion", "m1", "champion")
    as_models(node.path, "B")
    node.play("mine", "m1", "m1")
    # Gauntlets count games without saving matches. The coordinator has a rating for m1 too
    change(node.path, "UPDATE elo_ratings SET games_played = 30 WHERE participant_id IN ('mine', 'm1')")
    change(node.path, "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating) "
                      "VALUES ('by_hand', 'square8', 2, 1700), ('candidate_1', 'square8', 2, 1600)")
    since = query(node.path, "SELECT MIN(timestamp) FROM match_history")[0][0]
    result = elo_merge.take_in_database(node.path, copy_of(coordinator.path, tmp_path / "r.db"))
    assert result == {
        "added": 1, "only_here": 2, "unrated": 0, "only_here_since": elo_merge.epoch_seconds(since),
        "dropped": ["by_hand square8 2p", "m1 square8 2p", "mine square8 2p"], "mixed": {"champion": [1, 1]},
    }
    assert "3 rating(s) were dropped or lost games" in caplog.text
    assert "candidate_1" in ratings(node.path)


@pytest.mark.asyncio
async def test_a_pull_over_http_succeeds_with_one_download(tmp_path, coordinator_path, make_manager):
    """The merge deletes the downloaded file, which is not an error."""
    coordinator, node = Recorder(coordinator_path), Recorder(tmp_path / "node.db")
    node.play("m1", "m2", "m1")
    sent = copy_of(node.path, tmp_path / "sent.db").read_bytes()
    downloads = []

    async def answer(reader, writer):
        downloads.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.0 200 OK\r\n\r\n" + sent)
        await writer.drain()
        writer.close()

    async with await asyncio.start_server(answer, "127.0.0.1", 0) as listener:
        port = listener.sockets[0].getsockname()[1]
        source = SyncNodeInfo(name="n", http_url=f"http://127.0.0.1:{port}")
        assert await make_manager(coordinator.path)._sync_via_http(source)
    assert len(downloads) == 1
    assert match_ids(coordinator.path) == match_ids(node.path)
