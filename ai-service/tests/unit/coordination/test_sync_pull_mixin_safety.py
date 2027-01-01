"""A pulled database is only deleted once canonical, or a newer copy, has all of its games."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination import pulled_databases
from app.coordination.sync_integrity import IntegrityStatus, SqliteIntegrityResult, check_sqlite_integrity
from app.coordination.sync_pull_mixin import MAX_KEPT_MERGE_ATTEMPTS, SyncPullMixin
from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts.p2p.managers.sync_planner import SyncPlanner  # Here, since it loads torch from outside tmp_path
from tests.fixtures.only_inside import only_inside
from tests.fixtures.replay_check import every_game_passes
from tests.unit.coordination.test_data_consolidation_keeps_games import _free_used_pages, _hide_last_moves

DB = "selfplay_hex8_2p.db"


@pytest.fixture(autouse=True)
def _only_inside(tmp_path, monkeypatch):
    only_inside(tmp_path, monkeypatch)
    every_game_passes(monkeypatch)


@pytest.fixture
def games(tmp_path):
    folder = tmp_path / "data" / "games"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture(scope="module")
def played():
    """The start, and the position and moves after each of 12 moves."""
    initial = state = create_initial_state(BoardType.HEX8, num_players=2)
    moves, states = [], [initial]
    for _ in range(12):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            requirement = GameEngine.get_phase_requirement(state, state.current_player)
            move = GameEngine.synthesize_bookkeeping_move(requirement, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move)
        states.append(state)
    return moves, states


@pytest.fixture
def make_db(played):
    """Make a database as our programs do. A game is given as its number of moves, negative if unfinished."""
    moves, states = played

    def make(path: Path, contents: dict[str, int]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        db = GameReplayDB(str(path))
        for game_id, count in contents.items():
            db.store_game(
                game_id=game_id,
                initial_state=states[0],
                final_state=states[abs(count)],
                moves=moves[: abs(count)],
                metadata={"source": "test"},
            )
        db.close()
        with closing(sqlite3.connect(path)) as conn, conn:
            for game_id, count in contents.items():
                status = "completed" if count > 0 else "active"
                conn.execute("UPDATE games SET game_status = ? WHERE game_id = ?", (status, game_id))
        # As a pulled copy arrives: only the .db, in WAL mode
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        for suffix in ("-wal", "-shm"):
            path.with_name(path.name + suffix).unlink(missing_ok=True)
        return path

    return make


def _move_counts(path: Path) -> dict[str, int]:
    with closing(sqlite3.connect(path)) as conn:
        return dict(
            conn.execute(
                "SELECT game_id, (SELECT COUNT(*) FROM game_moves m WHERE m.game_id = g.game_id) FROM games g"
            )
        )


def _all_files(folder: Path) -> set[str]:
    """All files, without the empty ones that reading a WAL database leaves next to it."""
    return {
        str(p.relative_to(folder))
        for p in folder.rglob("*")
        if p.is_file() and not p.name.endswith("-shm") and not (p.name.endswith("-wal") and not p.stat().st_size)
    }


class _Daemon(SyncPullMixin):
    def __init__(self):
        self.node_id = "coordinator-test"
        self._stats = self._sync_stats = MagicMock()
        self._circuit_breaker = None

    async def _emit_sync_failure(self, *args, **kwargs):
        pass

    async def _emit_sync_stalled(self, *args, **kwargs):
        pass

    def _validate_database_completeness(self, db_path):
        return True, "OK"


@pytest.fixture
def daemon():
    return _Daemon()


def _pull(daemon, tmp_path, download, node="node-a", names=(DB,), version=None):
    """One round of pulling. download(path) puts the remote file there."""

    async def fake_pull(host, user, key, remote_path, name, local_dir, source_node=None):
        return download(local_dir / name)

    config = MagicMock(best_ip="192.0.2.10", ssh_user="tester", ssh_key="/nonexistent/key")
    config.get_storage_path.return_value = "~/ringrift/ai-service/data/games"
    with (
        patch("app.config.cluster_config.get_cluster_nodes", return_value={node: config}),
        patch.object(daemon, "_list_remote_databases", new=AsyncMock(return_value=dict.fromkeys(names, version))),
        patch.object(daemon, "_rsync_pull", new=fake_pull),
    ):
        return asyncio.run(daemon._pull_from_node(node, base_dir=tmp_path))


def test_finished_games_are_merged_and_the_copy_is_deleted(daemon, tmp_path, games, make_db):
    """Needs real tables: they have a trigger that refuses a finished game before its moves."""
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})

    assert _pull(daemon, tmp_path, lambda p: make_db(p, {"old": 8, "new": 9})) == 1

    assert _move_counts(canonical) == {"old": 8, "new": 9}
    assert _all_files(games / "pulled") == set()
    with closing(sqlite3.connect(canonical)) as conn:
        starts = conn.execute("SELECT COUNT(*) FROM game_initial_state").fetchone()[0]
        triggers = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
    assert starts == 2
    assert "enforce_moves_on_insert" in triggers


@pytest.mark.parametrize("in_canonical", [6, 0])
def test_copy_with_more_moves_than_canonical_is_kept(daemon, tmp_path, games, make_db, in_canonical):
    canonical = make_db(games / "canonical_hex8_2p.db", {"game": 6})
    with closing(sqlite3.connect(canonical)) as conn, conn:
        conn.execute("DELETE FROM game_moves WHERE move_number >= ?", (in_canonical,))

    _pull(daemon, tmp_path, lambda p: make_db(p, {"game": 9}))

    assert _move_counts(canonical) == {"game": in_canonical}
    assert _move_counts(games / "pulled" / "node-a" / DB) == {"game": 9}


def test_unfinished_game_is_kept_out_until_it_is_finished(daemon, tmp_path, games, make_db):
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})

    _pull(daemon, tmp_path, lambda p: make_db(p, {"done": 7, "running": -6}))
    assert _move_counts(canonical) == {"old": 8, "done": 7}
    assert _all_files(games / "pulled") == {f"node-a/{DB}"}

    # Its games of today must arrive although a copy from yesterday was kept
    _pull(daemon, tmp_path, lambda p: make_db(p, {"done": 7, "running": 10, "next": 8}))
    assert _move_counts(canonical) == {"old": 8, "done": 7, "running": 10, "next": 8}


def test_first_pull_with_an_unfinished_game_does_not_keep_it_out(daemon, tmp_path, games, make_db):
    canonical = games / "canonical_hex8_2p.db"

    assert _pull(daemon, tmp_path, lambda p: make_db(p, {"running": -6})) == 0
    assert not canonical.exists()

    assert _pull(daemon, tmp_path, lambda p: make_db(p, {"running": -7, "done": 8})) == 1
    assert _move_counts(canonical) == {"done": 8}

    assert _pull(daemon, tmp_path, lambda p: make_db(p, {"running": 9, "done": 8})) == 1
    assert _move_counts(canonical) == {"running": 9, "done": 8}


@pytest.mark.parametrize("has_canonical", [True, False])
def test_damaged_copy_is_not_merged_in_part(games, make_db, has_canonical):
    """An index that hides a move. A pull of more than 100 MB only gets a check that misses it."""
    canonical = games / "canonical_hex8_2p.db"
    if has_canonical:
        make_db(canonical, {"old": 8})
    pulled = make_db(games / "pulled" / DB, {"a": 8})
    _hide_last_moves(pulled)

    merged, problem = pulled_databases.merge_pulled(pulled, canonical)

    assert merged == 0
    assert "damaged" in problem
    assert canonical.exists() == has_canonical
    if has_canonical:
        assert _move_counts(canonical) == {"old": 8}


def test_kept_copies_of_one_node_do_not_grow(daemon, tmp_path, games, make_db):
    make_db(games / "canonical_hex8_2p.db", {"old": 8})

    for moves in (-5, -6, -6, -7):
        _pull(daemon, tmp_path, lambda p, moves=moves: make_db(p, {"running": moves}))

    assert _all_files(games / "pulled") == {f"node-a/{DB}"}
    assert _move_counts(games / "pulled" / "node-a" / DB) == {"running": 7}


def test_nodes_with_the_same_file_name_do_not_replace_each_other(daemon, tmp_path, games, make_db):
    make_db(games / "canonical_hex8_2p.db", {"old": 8})

    _pull(daemon, tmp_path, lambda p: make_db(p, {"a": -6}), node="node-a")
    _pull(daemon, tmp_path, lambda p: make_db(p, {"b": -6}), node="node-b")

    assert _move_counts(games / "pulled" / "node-a" / DB) == {"a": 6}
    assert _move_counts(games / "pulled" / "node-b" / DB) == {"b": 6}


@pytest.mark.parametrize("later", [{"other": -6}, {"game": -5}])
def test_kept_copy_stays_when_the_node_lost_games(daemon, tmp_path, games, make_db, later):
    make_db(games / "canonical_hex8_2p.db", {"old": 8})

    _pull(daemon, tmp_path, lambda p: make_db(p, {"game": -8}))
    for _ in range(3):
        _pull(daemon, tmp_path, lambda p: make_db(p, later))

    copies = pulled_databases.kept_databases(games / "pulled" / "node-a")
    assert [_move_counts(c) for c in copies] == [{"game": 8}, {k: -v for k, v in later.items()}] or [
        _move_counts(c) for c in copies
    ] == [{k: -v for k, v in later.items()}, {"game": 8}]


def test_kept_copy_is_merged_later_even_if_its_node_is_gone(daemon, tmp_path, games, make_db):
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})
    with patch.object(pulled_databases, "_copy_new_games", side_effect=sqlite3.OperationalError("database is locked")):
        _pull(daemon, tmp_path, lambda p: make_db(p, {"new": 8}))
    assert _all_files(games / "pulled") == {f"node-a/{DB}"}

    with patch("app.config.cluster_config.get_cluster_nodes", return_value={}):
        assert asyncio.run(daemon._pull_from_node("node-a", base_dir=tmp_path)) == 1

    assert _move_counts(canonical) == {"old": 8, "new": 8}
    assert _all_files(games / "pulled") == set()


def test_unchanged_kept_copy_is_tried_a_limited_number_of_times(daemon, tmp_path, games, make_db):
    make_db(games / "canonical_hex8_2p.db", {"old": 8})
    make_db(games / "pulled" / "node-a" / DB, {"running": -6})

    with (
        patch("app.config.cluster_config.get_cluster_nodes", return_value={}),
        patch.object(daemon, "_merge_into_canonical", wraps=daemon._merge_into_canonical) as merge,
    ):
        for _ in range(MAX_KEPT_MERGE_ATTEMPTS + 3):
            asyncio.run(daemon._pull_from_node("node-a", base_dir=tmp_path))

    assert merge.call_count == MAX_KEPT_MERGE_ATTEMPTS
    assert _all_files(games / "pulled") == {f"node-a/{DB}"}


def test_third_older_copy_from_incoming_stops_the_next_download(daemon, tmp_path, games, make_db):
    node_dir = games / "pulled" / "node-a"
    for suffix in ("20261224_000001", "20261224_000002"):
        make_db(node_dir / f"older-{suffix}" / DB, {"running": -6})
    make_db(node_dir / "incoming" / DB, {"left": -6})
    download = MagicMock()

    _pull(daemon, tmp_path, download)

    download.assert_not_called()
    assert not (node_dir / "incoming" / DB).exists()
    assert len(list(node_dir.glob(f"older-*/{DB}"))) == pulled_databases.MAX_SET_ASIDE


def test_file_of_an_interrupted_pull_is_set_aside(daemon, tmp_path, games, make_db):
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})
    make_db(games / "pulled" / "node-a" / "incoming" / DB, {"earlier": 8})

    _pull(daemon, tmp_path, lambda p: make_db(p, {"now": 8}))
    assert _move_counts(canonical) == {"old": 8, "now": 8}
    assert [_move_counts(c) for c in pulled_databases.kept_databases(games / "pulled" / "node-a")] == [{"earlier": 8}]

    _pull(daemon, tmp_path, lambda p: make_db(p, {"now": 8}))
    assert _move_counts(canonical) == {"old": 8, "now": 8, "earlier": 8}
    assert _all_files(games / "pulled") == set()


def test_stopped_pulls_are_named_by_sender(daemon, tmp_path, games, make_db):
    """Two senders use the same file name. One pull is only stopped by what an interrupted one left."""
    node_dir = games / "pulled" / "node-a"
    names = [f"synced/rented-{number}/{DB}" for number in (1, 2)]
    for name, folders in zip(names, (("older-1", "older-2", "older-3"), ("older-1", "older-2", "incoming")), strict=True):
        for folder in folders:
            make_db((node_dir / name).parent / folder / DB, {"running": -6})
    download = MagicMock()

    for _ in range(2):
        _pull(daemon, tmp_path, download, names=names)
        stopped = daemon.stopped_pulls()
        assert set(stopped) == {f"node-a/{name}" for name in names}
        assert all("3 older copies" in reason and "no finished game" in reason for reason in stopped.values())
    download.assert_not_called()

    _pull(daemon, tmp_path, download, names=names[1:])  # The node has deleted the first
    assert set(daemon.stopped_pulls()) == {f"node-a/{names[1]}"}


def test_an_unchanged_file_is_not_named_as_stopped_for_longer_than_it_is(daemon, tmp_path, games, make_db):
    node_dir = games / "pulled" / "node-a"
    remote = make_db(tmp_path / "remote" / DB, {"a": 8}).read_bytes()
    version = f"{len(remote)} 1 0 0"

    def download(path):
        path.write_bytes(remote)
        return path

    assert _pull(daemon, tmp_path, download, version=version) == 1
    # An interrupted pull left the last copy that is allowed
    for folder in ("older-1", "older-2", "incoming"):
        make_db(node_dir / folder / DB, {"running": -6})
    download_again = MagicMock()
    _pull(daemon, tmp_path, download_again, version=version)
    assert set(daemon.stopped_pulls()) == {f"node-a/{DB}"}

    for folder in node_dir.glob("older-*"):  # Somebody has looked at them
        folder.rename(tmp_path / folder.name)
    _pull(daemon, tmp_path, download_again, version=version)
    assert daemon.stopped_pulls() == {}
    download_again.assert_not_called()


@pytest.mark.parametrize("has_canonical", [True, False])
@pytest.mark.parametrize("fault", ["damaged", "incomplete"])
def test_interrupted_download_is_checked_before_it_is_merged(
    daemon, tmp_path, games, make_db, has_canonical, fault
):
    canonical = games / "canonical_hex8_2p.db"
    if has_canonical:
        make_db(canonical, {"old": 8})
    left = make_db(games / "pulled" / "node-a" / "older-20261224_000000" / DB, {"earlier": 8})
    if fault == "damaged":  # Its first pages are whole, as after a download that stopped
        with left.open("r+b") as file:
            file.truncate(left.stat().st_size // 2)
        daemon._validate_database_completeness = lambda path: (True, "OK")
    else:
        daemon._validate_database_completeness = lambda path: (False, "1 incomplete games")
    before = left.read_bytes()

    with patch("app.config.cluster_config.get_cluster_nodes", return_value={}):
        assert asyncio.run(daemon._pull_from_node("node-a", base_dir=tmp_path)) == 0

    assert left.read_bytes() == before
    assert canonical.exists() == has_canonical
    if has_canonical:
        assert _move_counts(canonical) == {"old": 8}


def test_part_of_a_failed_download_does_not_stay(daemon, tmp_path, games, make_db):
    make_db(games / "pulled" / "node-a" / DB, {"running": -6})
    make_db(games / "canonical_hex8_2p.db", {"old": 8})

    def fail(path):
        path.write_bytes(b"half a file")

    for _ in range(3):
        _pull(daemon, tmp_path, fail)

    assert _all_files(games / "pulled") == {f"node-a/{DB}"}


def test_games_that_a_rented_node_sent_to_another_node_are_merged(daemon, tmp_path, games, make_db):
    """The rented node may be gone, so the copy on that other node can be the only one."""
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})
    sent = {f"synced/rented-1/{DB}": {"first": 8, "unfinished": -5}, f"synced/rented-2/{DB}": {"second": 9, "other": -6}}

    def pull():
        remote = {DB: {"own": 6}} | sent

        async def fake_pull(host, user, key, remote_path, name, local_dir, source_node=None):
            assert source_node == "node-a"
            return make_db(local_dir / name, remote[f"{remote_path}/{name}".removeprefix("/games/")])

        config = MagicMock(best_ip="192.0.2.10", ssh_user="tester", ssh_key="/nonexistent/key")
        config.get_storage_path.return_value = "/games"
        with (
            patch("app.config.cluster_config.get_cluster_nodes", return_value={"node-a": config}),
            patch.object(daemon, "_get_remote_games_path", return_value="/games"),
            patch.object(daemon, "_list_remote_databases", new=AsyncMock(return_value=dict.fromkeys(remote))),
            patch.object(daemon, "_rsync_pull", new=fake_pull),
        ):
            return asyncio.run(daemon._pull_from_node("node-a", base_dir=tmp_path))

    assert pull() == 3
    assert _move_counts(canonical) == {"old": 8, "own": 6, "first": 8, "second": 9}
    # Each sender's copy stays apart, as only that one has its unfinished game
    assert _all_files(games / "pulled") == {f"node-a/{path}" for path in sent}

    sent[f"synced/rented-1/{DB}"] = {"first": 8, "unfinished": 7}
    assert pull() == 1
    assert _move_counts(canonical)["unfinished"] == 7


@pytest.mark.parametrize("sent_folder", ["/drive/games", "~/other/data/games", "/home/tester/ringrift/ai-service/data/games"])
def test_games_are_pulled_from_the_folder_that_they_are_sent_to(daemon, tmp_path, games, make_db, sent_folder):
    """The config may name another folder than the one where the node saves its own games."""
    own_folder = "~/ringrift/ai-service/data/games"
    sent = f"synced/rented-1/{DB}"
    folders = {own_folder: {DB: "1 1 0 0"}, sent_folder: {DB: "2 2 0 0", sent: "3 3 0 0"}}
    same_folder = sent_folder.startswith("/home")  # Only another name of it
    if same_folder:
        folders = dict.fromkeys(folders, {DB: "1 1 0 0", sent: "3 3 0 0"})
    pulled = []

    async def fake_list(host, user, key, folder):
        return folders[folder]

    async def fake_pull(host, user, key, remote_path, name, local_dir, source_node=None):
        pulled.append(f"{remote_path}/{name}")
        return make_db(local_dir / name, {f"game{len(pulled)}": 8})

    config = MagicMock(best_ip="192.0.2.10", ssh_user="tester", ssh_key="/nonexistent/key", ringrift_path="~/other")
    config.get_storage_path.return_value = sent_folder
    with (
        patch("app.config.cluster_config.get_cluster_nodes", return_value={"node-a": config}),
        patch.object(daemon, "_list_remote_databases", new=fake_list),
        patch.object(daemon, "_rsync_pull", new=fake_pull),
    ):
        asyncio.run(daemon._pull_from_node("node-a", base_dir=tmp_path))

    expected = [f"{own_folder}/{DB}", f"{own_folder if same_folder else sent_folder}/{sent}"]
    if sent_folder.startswith("~/other"):  # Its code folder, so its own games may be there
        expected.insert(1, f"{sent_folder}/{DB}")
    assert pulled == expected


@pytest.mark.parametrize("name", [DB, f"synced/rented-1/{DB}"])
def test_files_of_one_name_in_two_folders_do_not_stop_each_other(daemon, tmp_path, games, make_db, name):
    """Each has a game that is still played, so neither copy can go."""
    own_folder, sent_folder = "~/ringrift/ai-service/data/games", "~/other/data/games"
    remote = {own_folder: {"own": -6}, sent_folder: {"sent": -6}}
    pulled = []

    async def fake_pull(host, user, key, remote_path, file_name, local_dir, source_node=None):
        folder = remote_path.removesuffix("/synced/rented-1")
        pulled.append(folder)
        return make_db(local_dir / file_name, remote[folder])

    config = MagicMock(best_ip="192.0.2.10", ssh_user="tester", ssh_key="/nonexistent/key", ringrift_path="~/other")
    config.get_storage_path.return_value = sent_folder

    def pull():
        with (
            patch("app.config.cluster_config.get_cluster_nodes", return_value={"node-a": config}),
            patch.object(daemon, "_list_remote_databases", new=AsyncMock(return_value={name: None})),
            patch.object(daemon, "_rsync_pull", new=fake_pull),
        ):
            asyncio.run(daemon._pull_from_node("node-a", base_dir=tmp_path))

    node_dir = games / "pulled" / "node-a"
    rounds = pulled_databases.MAX_SET_ASIDE + 2
    for _ in range(rounds):
        pull()
        assert _all_files(node_dir) == {name, f"sent/{name}"}
    assert pulled == [own_folder, sent_folder] * rounds
    assert _move_counts(node_dir / name) == {"own": 6}
    assert _move_counts(node_dir / "sent" / name) == {"sent": 6}

    # What stops one of them doesn't stop the other
    older = [make_db((node_dir / "sent" / name).parent / f"older-{n}" / DB, {f"lost{n}": -6}) for n in range(3)]
    pulled.clear()
    pull()
    assert pulled == [own_folder]
    assert set(daemon.stopped_pulls()) == {f"node-a/sent/{name}"}
    for path in older:  # Somebody has looked at them
        path.parent.rename(tmp_path / path.parent.name)
    pull()
    assert daemon.stopped_pulls() == {}

    # Games that finish this late still arrive
    canonical = games / "canonical_hex8_2p.db"
    remote[own_folder] = {"own": 8, "later": 8}
    pull()
    assert _move_counts(canonical) == {"own": 8, "later": 8}
    assert _all_files(node_dir) == {name, f"sent/{name}"}  # The earlier copy stays until it is replaced

    # The other game is finished in the kept copy, but the node is gone
    (node_dir / "sent" / name).unlink()
    make_db(node_dir / "sent" / name, {"sent": 8})
    with patch("app.config.cluster_config.get_cluster_nodes", return_value={}):
        assert asyncio.run(daemon._pull_from_node("node-a", base_dir=tmp_path)) == 1
    assert _move_counts(canonical) == {"own": 8, "later": 8, "sent": 8}
    assert _all_files(node_dir) == {name}


def test_a_link_that_arrives_is_not_followed(daemon, tmp_path, games, make_db):
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})
    own = make_db(tmp_path / "own.db", {"own": 8})
    before = own.read_bytes()

    def download(path):
        path.symlink_to(own)
        return path

    assert _pull(daemon, tmp_path, download) == 0
    assert own.read_bytes() == before
    assert _move_counts(canonical) == {"old": 8}
    assert _all_files(games / "pulled") == set()


@pytest.mark.parametrize("place", ["", "older-1", "incoming"])
def test_a_link_that_was_left_is_not_followed(daemon, tmp_path, games, make_db, place):
    """As if a program had been killed right after the link arrived."""
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})
    own = make_db(tmp_path / "own.db", {"own": 8})
    before = own.read_bytes()
    link = games / "pulled" / "node-a" / place / DB
    link.parent.mkdir(parents=True)
    link.symlink_to(own)

    _pull(daemon, tmp_path, lambda path: make_db(path, {"new": 8}))
    assert own.read_bytes() == before
    # Somebody has to look at one that stands in the way
    assert _move_counts(canonical) == ({"old": 8, "new": 8} if place else {"old": 8})
    assert set(daemon.stopped_pulls()) == (set() if place else {f"node-a/{DB}"})
    assert link.is_symlink() == (place != "incoming")


def test_copy_of_a_sender_is_merged_later_even_if_the_node_is_gone(daemon, tmp_path, games, make_db):
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})
    make_db(games / "pulled" / "node-a" / "synced" / "rented-1" / DB, {"new": 8})
    with patch("app.config.cluster_config.get_cluster_nodes", return_value={}):
        assert asyncio.run(daemon._pull_from_node("node-a", base_dir=tmp_path)) == 1
    assert _move_counts(canonical) == {"old": 8, "new": 8}
    assert _all_files(games / "pulled") == set()


@pytest.mark.parametrize(
    "path",
    ["synced/../x.db", "synced/a b/x.db", "synced/x.db", "incoming/x.db", "other/a/x.db", "synced/a/b/x.db", "/x.db"],
)
def test_other_folders_are_refused(daemon, tmp_path, games, path):
    download = MagicMock()
    assert _pull(daemon, tmp_path, download, names=(path,)) == 0
    download.assert_not_called()
    assert not (games / "pulled").exists()


@pytest.mark.parametrize("node", ["../node", "a/b", ""])
def test_unsafe_node_name_is_refused(daemon, tmp_path, games, node):
    assert _pull(daemon, tmp_path, lambda p: pytest.fail("pulled"), node=node) == 0
    assert _all_files(tmp_path) == set()


def _put_change_only_in_wal(path: Path, source: str) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        with conn:
            conn.execute("UPDATE games SET source = ?", (source,))
        wal = path.with_name(path.name + "-wal")
        saved = path.read_bytes(), wal.read_bytes()
    path.write_bytes(saved[0])
    wal.write_bytes(saved[1])


def test_first_pull_makes_a_canonical_with_the_games_in_its_wal(games, make_db):
    pulled = make_db(games / "pulled" / DB, {"first": 8})
    _put_change_only_in_wal(pulled, "only in the wal")

    canonical = games / "canonical_hex8_2p.db"
    assert pulled_databases.merge_pulled(pulled, canonical) == (1, None)

    assert _move_counts(canonical) == {"first": 8}
    with closing(sqlite3.connect(canonical)) as conn:
        assert conn.execute("SELECT source FROM games").fetchall() == [("only in the wal",)]


def test_old_wal_of_a_missing_canonical_is_not_mixed_in(games, make_db):
    pulled = make_db(games / "pulled" / DB, {"first": 8})
    old_wal = games / "canonical_hex8_2p.db-wal"
    old_wal.write_bytes(b"games of another database")

    merged, problem = pulled_databases.merge_pulled(pulled, games / "canonical_hex8_2p.db")

    assert merged == 0
    assert "canonical_hex8_2p.db-wal" in problem
    assert old_wal.read_bytes() == b"games of another database"
    assert _move_counts(pulled) == {"first": 8}


def test_wal_of_an_empty_canonical_is_not_deleted(games, make_db):
    pulled = make_db(games / "pulled" / DB, {"first": 8})
    canonical = games / "canonical_hex8_2p.db"
    canonical.touch()
    wal = canonical.with_name(canonical.name + "-wal")
    wal.write_bytes(b"games that were never moved into the database")

    merged, problem = pulled_databases.merge_pulled(pulled, canonical)

    assert merged == 0
    assert wal.name in problem
    assert wal.read_bytes() == b"games that were never moved into the database"
    assert _move_counts(pulled) == {"first": 8}


def test_failed_merge_leaves_canonical_with_its_trigger(games, make_db):
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})
    pulled = make_db(games / "pulled" / DB, {"new": 8})

    with (
        patch.object(pulled_databases, "copy_game_data", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        pulled_databases.merge_pulled(pulled, canonical)

    assert _move_counts(canonical) == {"old": 8}
    with closing(sqlite3.connect(canonical)) as conn:
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'enforce_moves_on_insert'").fetchone()


def test_error_in_one_game_leaves_only_that_game_out(games, make_db):
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})
    pulled = make_db(games / "pulled" / DB, {"bad": 8, "good": 9})
    copy_game_data = pulled_databases.copy_game_data

    def fail_after_copying(source, target, game_id):
        copy_game_data(source, target, game_id)
        if game_id == "bad":
            raise ValueError("a move that can't be read")

    with patch.object(pulled_databases, "copy_game_data", side_effect=fail_after_copying):
        merged, problem = pulled_databases.merge_pulled(pulled, canonical)

    assert merged == 1
    assert "bad" in problem
    assert _move_counts(canonical) == {"old": 8, "good": 9}


@pytest.mark.parametrize("fault", ["unreadable", "no moves"])
def test_game_that_never_merges_does_not_add_a_copy_at_every_pull(daemon, tmp_path, games, make_db, fault):
    make_db(games / "canonical_hex8_2p.db", {"old": 8})

    def download(path, count):
        make_db(path, {"bad": 8, **{f"game{i}": 8 for i in range(count)}})
        with closing(sqlite3.connect(path)) as conn, conn:
            if fault == "unreadable":
                conn.execute("UPDATE game_moves SET move_json = '{' WHERE game_id = 'bad' AND move_number = 3")
            else:
                conn.execute("DELETE FROM game_moves WHERE game_id = 'bad'")
        return path

    for count in (1, 2, 3):
        assert _pull(daemon, tmp_path, lambda p, count=count: download(p, count)) == 1

    assert {f for f in _all_files(games / "pulled") if f.endswith(".db")} == {f"node-a/{DB}"}


def test_damaged_canonical_gets_no_games_and_the_copy_stays(daemon, tmp_path, games, make_db):
    canonical = games / "canonical_hex8_2p.db"
    make_db(canonical, {"old": 8})
    _free_used_pages(canonical)
    before = canonical.read_bytes()
    for _ in range(3):
        assert _pull(daemon, tmp_path, lambda p: make_db(p, {"new": 8})) == 0
    assert canonical.read_bytes() == before
    assert _move_counts(canonical) == {"old": 8}
    assert _count_copies(games) == 1

    canonical.unlink()  # As if somebody had put a sound one there
    make_db(canonical, {"old": 8})
    assert _pull(daemon, tmp_path, lambda p: make_db(p, {"new": 8})) == 1
    assert _move_counts(canonical) == {"old": 8, "new": 8}


def _count_copies(games):
    return len([f for f in _all_files(games / "pulled") if f.endswith(".db")])


def test_copies_of_a_damaged_database_stop_growing(daemon, tmp_path, games, make_db):
    """Of more than 100 MB, so that the check of a pull doesn't see the damage."""

    def download(path):
        make_db(path, {"a": 8})
        _hide_last_moves(path)
        return path

    healthy = SqliteIntegrityResult(True, [], IntegrityStatus.HEALTHY)

    def check(path, **kwargs):  # Only a kept copy gets the complete check
        return healthy if path.parent.name == "incoming" else check_sqlite_integrity(path)

    copies = []
    for _ in range(6):
        with patch("app.coordination.sync_integrity.check_sqlite_integrity", side_effect=check):
            _pull(daemon, tmp_path, download)
        copies.append(_count_copies(games))

    assert copies == [1, 2, 3, 4, 4, 4]  # The kept one, and MAX_SET_ASIDE older ones

    # Other names and nodes go on
    assert _pull(daemon, tmp_path, lambda p: make_db(p, {"b": 8}), names=("other_hex8_2p.db",)) == 1
    assert _pull(daemon, tmp_path, lambda p: make_db(p, {"c": 8}), node="node-b") == 1


@pytest.mark.parametrize("table", ["game_moves", "game_initial_state", "game_state_snapshots", "game_players"])
def test_rows_without_their_game_are_kept_once(daemon, tmp_path, games, make_db, table):
    def download(path, changed=False):
        make_db(path, {"a": 8, "lost": 8})
        with closing(sqlite3.connect(path)) as conn, conn:
            for other in {"games", "game_moves", "game_initial_state", "game_state_snapshots", "game_players"} - {table}:
                conn.execute(f"DELETE FROM {other} WHERE game_id = 'lost'")
            if changed:
                conn.execute(f"DELETE FROM {table} WHERE game_id = 'lost'")
            # Canonical never gets a choice, so this copy is always kept
            conn.execute("INSERT INTO game_choices VALUES ('a', 1, 'x', 1, '[]', '{}', NULL)")
        return path

    for _ in range(4):
        _pull(daemon, tmp_path, download)
    assert _count_copies(games) == 1

    _pull(daemon, tmp_path, lambda p: download(p, changed=True))
    assert _count_copies(games) == 2  # The rows are only in the older copy now


def test_copy_that_could_not_be_checked_is_kept_and_merged_later(daemon, tmp_path, games, make_db):
    canonical = make_db(games / "canonical_hex8_2p.db", {"old": 8})
    not_checked = SqliteIntegrityResult(False, ["timeout"], IntegrityStatus.NOT_CHECKED)
    with patch("app.coordination.sync_integrity.check_sqlite_integrity", return_value=not_checked):
        assert _pull(daemon, tmp_path, lambda p: make_db(p, {"new": 8})) == 0

    assert _move_counts(games / "pulled" / "node-a" / DB) == {"new": 8}
    assert _move_counts(canonical) == {"old": 8}

    with patch("app.config.cluster_config.get_cluster_nodes", return_value={}):
        assert asyncio.run(daemon._pull_from_node("node-a", base_dir=tmp_path)) == 1
    assert _move_counts(canonical) == {"old": 8, "new": 8}


def test_database_open_elsewhere_keeps_its_side_files(games, make_db):
    pulled = make_db(games / "pulled" / DB, {"new": 8})
    with closing(sqlite3.connect(pulled)) as other:
        other.execute("SELECT COUNT(*) FROM games").fetchall()
        before = sorted(pulled.parent.iterdir())
        assert len(before) == 3  # With -wal and -shm

        with pytest.raises(pulled_databases.PulledDatabaseError):
            pulled_databases.fold_wal_in(pulled)

        assert sorted(pulled.parent.iterdir()) == before
    pulled_databases.fold_wal_in(pulled)
    assert pulled_databases._find_unsaved(pulled) is None
    assert pulled.read_bytes()[18:20] == b"\x01\x01"  # No longer in WAL mode


def test_kept_copy_takes_the_games_in_its_wal_along(games, make_db):
    fresh = make_db(games / "pulled" / "node-a" / "incoming" / DB, {"new": 8})
    _put_change_only_in_wal(fresh, "only in the wal")

    kept = pulled_databases.keep_pulled(fresh, fresh.parent.parent)

    assert not fresh.exists()
    assert pulled_databases._find_unsaved(fresh) is None
    with closing(sqlite3.connect(kept)) as conn:
        assert conn.execute("SELECT source FROM games").fetchall() == [("only in the wal",)]


def test_wal_of_another_database_is_neither_deleted_nor_brought_in(games, make_db):
    pulled = make_db(games / "pulled" / DB, {"new": 8})
    pulled_databases.fold_wal_in(pulled)  # No longer in WAL mode
    wal = pulled.with_name(pulled.name + "-wal")
    for content in (pulled.read_bytes(), b""):
        pulled.write_bytes(content)
        wal.write_bytes(b"games of another database")

        with pytest.raises(pulled_databases.PulledDatabaseError):
            pulled_databases.fold_wal_in(pulled)

        assert (pulled.read_bytes(), wal.read_bytes()) == (content, b"games of another database")


def test_missing_database_is_not_made_anew(games):
    with pytest.raises(pulled_databases.PulledDatabaseError):
        pulled_databases.fold_wal_in(games / DB)
    assert not (games / DB).exists()


@pytest.mark.parametrize("blocked_by", ["-journal", "-wal without its database"])
def test_name_that_cannot_be_kept_is_not_pulled_again(daemon, tmp_path, games, make_db, blocked_by):
    kept = games / "pulled" / "node-a" / DB
    if blocked_by == "-journal":
        make_db(kept, {"earlier": 8})
        kept.with_name(kept.name + "-journal").write_bytes(b"journal")
    else:
        kept.parent.mkdir(parents=True)
        kept.with_name(kept.name + "-wal").write_bytes(b"games")
    before = {f: (games / f).read_bytes() for f in _all_files(games)}
    download = MagicMock()

    for _ in range(3):
        _pull(daemon, tmp_path, download)

    download.assert_not_called()
    after = {f: (games / f).read_bytes() for f in _all_files(games) if "canonical" not in f}
    assert after.keys() == before.keys()
    assert all(after[f] == before[f] for f in before if not f.endswith(DB))


def test_set_aside_moves_all_files_or_none(games, make_db):
    kept = make_db(games / "pulled" / "node-a" / DB, {"earlier": 8})
    _put_change_only_in_wal(kept, "only in the wal")
    before = {p.name: p.read_bytes() for p in kept.parent.iterdir()}
    rename = Path.rename

    def fail_for_the_database(self, target):
        if self == kept:
            raise OSError("disk error")
        return rename(self, target)

    with patch.object(Path, "rename", fail_for_the_database), pytest.raises(OSError, match="disk error"):
        pulled_databases.set_aside(kept, kept.parent)

    assert {p.name: p.is_file() and p.read_bytes() for p in kept.parent.iterdir()} == before


def test_empty_kept_copy_keeps_its_wal(daemon, tmp_path, games):
    kept = games / "pulled" / "node-a" / DB
    kept.parent.mkdir(parents=True)
    kept.touch()
    wal = kept.with_name(kept.name + "-wal")
    wal.write_bytes(b"games")
    with patch("app.config.cluster_config.get_cluster_nodes", return_value={}):
        asyncio.run(daemon._pull_from_node("node-a", base_dir=tmp_path))
    assert wal.read_bytes() == b"games"


@pytest.fixture
def ours_among_pulled(games, make_db):
    for folder in ("node-a", "node-a/incoming", "node-a/older-20261224_000000"):
        make_db(games / "pulled" / folder / DB, {"b": 8})
    return make_db(games / "synced" / "pulled" / DB, {"a": 8})  # Only the one right below data/games is skipped


def test_consolidation_skips_pulled_copies(games, ours_among_pulled):
    from app.coordination.data_consolidation_daemon import ConsolidationConfig, DataConsolidationDaemon

    daemon = DataConsolidationDaemon(ConsolidationConfig(data_dir=games, canonical_dir=games))
    assert daemon._find_source_databases("hex8", 2) == [ours_among_pulled.resolve()]


def test_orphan_check_does_not_write_to_pulled_copies(games, ours_among_pulled):
    from app.coordination.integrity_check_daemon import IntegrityCheckConfig, IntegrityCheckDaemon

    daemon = IntegrityCheckDaemon(IntegrityCheckConfig(data_dir=str(games)))
    assert daemon._find_databases() == [ours_among_pulled]


def test_maintenance_does_not_register_pulled_copies(tmp_path, ours_among_pulled):
    from app.coordination.maintenance_daemon import MaintenanceConfig, MaintenanceDaemon

    daemon = MaintenanceDaemon(config=MaintenanceConfig(orphan_auto_cleanup=False))
    daemon._ai_service_dir = tmp_path
    daemon._recover_orphan_databases = AsyncMock(return_value=0)
    with patch("app.distributed.cluster_manifest.get_cluster_manifest", return_value=MagicMock()) as manifest:
        manifest.return_value.get_all_db_paths.return_value = []
        asyncio.run(daemon._detect_orphan_files())
    assert daemon._recover_orphan_databases.await_args.args[1] == [ours_among_pulled]


def test_sync_does_not_offer_pulled_copies_to_other_nodes(tmp_path, ours_among_pulled):
    planner = SyncPlanner(
        node_id="test-node",
        data_directory=tmp_path / "data",
        get_peers=dict,
        get_self_info=MagicMock,
        peers_lock=threading.Lock(),
        is_leader=lambda: True,
    )
    files = planner.collect_local_manifest(use_cache=False).files
    assert [tmp_path / "data" / file.path for file in files] == [ours_among_pulled]
