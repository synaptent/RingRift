"""Backups must never lose a game that only the older backup has."""

from __future__ import annotations

import asyncio
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from app.coordination import backup_databases, owc_push_daemon, owc_sync_manager
from app.coordination.backup_databases import SECOND_FOLDER, DatabaseBackups
from app.coordination.owc_push_daemon import OWCPushConfig, OWCPushDaemon
from app.coordination.owc_sync_manager import OWCSyncConfig, OWCSyncManager
from app.coordination.pulled_databases import PulledDatabaseError
from app.utils.remote_database import push_database

# Runs the command here, with its last argument as the shell would see it
FAKE_SSH = """#!/bin/sh
while [ "$1" != node ]; do shift; done
shift
exec /bin/sh -c "$*"
"""


@pytest.fixture
def ssh(tmp_path, monkeypatch):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "ssh").write_text(FAKE_SSH)
    (tools / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    return "ssh -o BatchMode=yes"


def make(path: Path, *game_ids: str, keep_open: bool = False) -> sqlite3.Connection | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE IF NOT EXISTS games (game_id TEXT PRIMARY KEY, game_status TEXT, completed_at TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS game_moves (game_id TEXT, move_number INT, move_json TEXT)")
    for game_id in game_ids:
        conn.execute("INSERT INTO games VALUES (?, 'completed', 'now')", (game_id,))
        conn.execute("INSERT INTO game_moves VALUES (?, 1, '{}')", (game_id,))
    conn.commit()
    if keep_open:
        return conn
    conn.close()
    return None


def games(path: Path) -> set[str]:
    # A backup must be complete without a -wal file. Comparing an older one can leave a -shm, which holds no games
    assert not [side for side in path.parent.glob(f"{path.name}-*") if side.stat().st_size and side.suffix != ".db-shm"]
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        return {row[0] for row in conn.execute("SELECT game_id FROM games")}


def leftovers(folder: Path) -> list[Path]:
    return [path for path in folder.rglob(".*") if not path.name.endswith("-lock")]


def push(backups: DatabaseBackups, source: Path, backup: Path, host: str | None, ssh: str) -> int | None:
    return asyncio.run(backups.push(source, str(backup), host, ssh, 60))


@pytest.mark.parametrize("host", [None, "node"])
def test_push_takes_the_games_of_the_wal_file(tmp_path, ssh, host):
    source, backup, backups = tmp_path / "games" / "a.db", tmp_path / "drive" / "a.db", DatabaseBackups()
    with closing(make(source, "one", keep_open=True)) as running:
        assert source.with_name("a.db-wal").stat().st_size
        assert push(backups, source, backup, host, ssh)
        assert games(backup) == {"one"}
        assert push(backups, source, backup, host, ssh) == 0  # Nothing new

        running.execute("INSERT INTO games VALUES ('two', 'completed', 'now')")
        running.commit()  # Changes only the -wal file
        assert push(backups, source, backup, host, ssh)
    assert games(backup) == {"one", "two"}
    assert not leftovers(tmp_path / "drive") + leftovers(tmp_path / "games")


@pytest.mark.parametrize("host", [None, "node"])
def test_push_keeps_both_if_the_source_has_lost_games(tmp_path, ssh, host, caplog):
    source, backup = tmp_path / "games" / "a.db", tmp_path / "drive" / "a.db"
    make(backup, "old", "one")
    make(source, "one", "new")
    second = backup.parent / SECOND_FOLDER / "a.db"

    assert push(DatabaseBackups(), source, backup, host, ssh)
    assert games(backup) == {"old", "one"}
    assert games(second) == {"one", "new"}
    assert "Somebody has to compare them" in caplog.text

    # A third version that lacks games of both changes nothing, and is tried again
    source.unlink()
    make(source, "third")
    backups = DatabaseBackups()
    assert push(backups, source, backup, host, ssh) is None
    assert push(backups, source, backup, host, ssh) is None
    assert games(backup) == {"old", "one"}
    assert games(second) == {"one", "new"}
    assert not leftovers(tmp_path / "drive") + leftovers(tmp_path / "games")


@pytest.mark.parametrize("host", [None, "node"])
@pytest.mark.parametrize("damage", ["source", "backup"])
def test_push_with_a_damaged_database(tmp_path, ssh, host, damage):
    source, backup = tmp_path / "games" / "a.db", tmp_path / "drive" / "a.db"
    make(source, *map(str, range(500)))
    make(backup, "one")
    damaged = source if damage == "source" else backup
    content = damaged.read_bytes()
    damaged.write_bytes(content[:100] + b"\xff" * (len(content) - 100))
    before = backup.read_bytes()

    result = push(DatabaseBackups(), source, backup, host, ssh)
    assert backup.read_bytes() == before
    second = backup.parent / SECOND_FOLDER / "a.db"
    if damage == "source":
        assert result is None and not second.exists()
    else:  # It can't be compared, so somebody has to look
        assert result and len(games(second)) == 500


def pull(backups: DatabaseBackups, node: Path, folder: Path, ssh: str) -> tuple[int, int]:
    return asyncio.run(backups.pull("node", str(node), folder, ssh, 0, 60))


def test_pull_takes_whole_databases_and_skips_unchanged_ones(tmp_path, ssh):
    node, folder, backups = tmp_path / "games", tmp_path / "drive" / "node", DatabaseBackups()
    make(node / "synced" / "rented" / "b.db", "sent")
    (node / "empty.db").touch()
    (node / "bad name.db").write_bytes(b"x")
    with closing(make(node / "a.db", "one", keep_open=True)) as running:
        assert pull(backups, node, folder, ssh) == (2, 1)  # Only the unsafe name fails
        assert games(folder / "a.db") == {"one"}
        assert games(folder / "synced" / "rented" / "b.db") == {"sent"}
        assert pull(backups, node, folder, ssh) == (0, 1)

        running.execute("INSERT INTO games VALUES ('two', 'completed', 'now')")
        running.commit()
        assert pull(backups, node, folder, ssh) == (1, 1)
        assert (node / "a.db-wal").stat().st_size  # Nothing changes on the node
    assert games(folder / "a.db") == {"one", "two"}
    assert not (folder / "empty.db").exists()
    assert not leftovers(folder)


def test_pull_refuses_a_folder_that_needs_quotes(tmp_path, ssh, caplog):
    """Newer versions of rsync quote it themselves, older ones don't."""
    node, folder = tmp_path / "node games", tmp_path / "drive" / "node"
    make(node / "a.db", "one")
    assert pull(DatabaseBackups(), node, folder, ssh) == (0, 1)
    assert "can't be given to every rsync" in caplog.text
    assert not list(folder.rglob("*"))


def test_pull_keeps_both_if_a_node_starts_anew(tmp_path, ssh):
    node, folder = tmp_path / "games", tmp_path / "drive" / "node"
    # As the older version left it: with games that are only in the -wal file
    with closing(make(tmp_path / "x" / "a.db", "one", "two", keep_open=True)):
        folder.mkdir(parents=True)
        for suffix in ("", "-wal"):
            (folder / f"a.db{suffix}").write_bytes((tmp_path / "x" / f"a.db{suffix}").read_bytes())
    make(node / "a.db", "three")

    assert pull(DatabaseBackups(), node, folder, ssh) == (1, 0)
    with closing(sqlite3.connect(folder / "a.db")) as conn:
        assert {row[0] for row in conn.execute("SELECT game_id FROM games")} == {"one", "two"}
    assert games(folder / SECOND_FOLDER / "a.db") == {"three"}


def test_pull_refuses_an_index_with_wrong_content(tmp_path, ssh):
    """As if the database and its -wal were from two moments. A quick_check doesn't notice this."""
    node, folder = tmp_path / "games", tmp_path / "drive" / "node"
    make(folder / "a.db", "one")
    make(node / "a.db", "one", "two")
    with closing(sqlite3.connect(node / "a.db")) as conn:
        conn.execute("CREATE INDEX by_game ON game_moves (game_id)")
        conn.commit()
        page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = 'by_game'").fetchone()[0]
        size = conn.execute("PRAGMA page_size").fetchone()[0]
    content = (node / "a.db").read_bytes()
    index = content[(page - 1) * size : page * size]
    assert index.count(b"two") == 1
    (node / "a.db").write_bytes(content.replace(index, index.replace(b"two", b"six")))
    with closing(sqlite3.connect(node / "a.db")) as conn:
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok"

    assert pull(DatabaseBackups(), node, folder, ssh) == (0, 1)
    assert games(folder / "a.db") == {"one"}
    assert not (folder / SECOND_FOLDER).exists()
    assert not leftovers(folder)


@pytest.mark.parametrize("links", ["one", "two"])
def test_pull_of_a_linked_database_takes_the_games_of_its_wal_file(tmp_path, ssh, links):
    """SQLite keeps the -wal file beside the database, not beside a link. The same path often exists on both
    computers. Here it is the same file, and must stay as it is."""
    node, folder, backups = tmp_path / "games", tmp_path / "drive" / "node", DatabaseBackups()
    own = tmp_path / "own" / "real.db"
    make(own, "one")
    node.mkdir()
    if links == "one":
        (node / "a.db").symlink_to(own)
    else:
        (tmp_path / "own" / "newest.db").symlink_to("real.db")
        (node / "a.db").symlink_to("../own/newest.db")
    with closing(make(own, "two", keep_open=True)) as running:
        before = {path.name: path.read_bytes() for path in own.parent.glob("real.db*") if path.suffix != ".db-shm"}
        assert before["real.db-wal"]
        assert pull(backups, node, folder, ssh) == (1, 0)
        assert not (folder / "a.db").is_symlink()
        assert games(folder / "a.db") == {"one", "two"}
        assert {name: (own.parent / name).read_bytes() for name in before} == before
        assert pull(backups, node, folder, ssh) == (0, 0)

        running.execute("INSERT INTO games VALUES ('three', 'completed', 'now')")
        running.commit()  # Changes only the -wal file
        assert pull(backups, node, folder, ssh) == (1, 0)
        assert games(folder / "a.db") == {"one", "two", "three"}
    assert not leftovers(folder)


@pytest.mark.parametrize("target, reason", [
    ("a.db", "link to a link"),  # To itself
    ("missing.db", "can't be brought in"),
    ("../other folder/b.db", "can't be given to every rsync"),
    ("b*.db", "isn't safe"),
])
def test_pull_reports_a_link_that_it_cannot_follow(tmp_path, ssh, target, reason):
    node, folder = tmp_path / "games", tmp_path / "drive" / "node"
    make(tmp_path / "other folder" / "b.db", "one")
    make(node / "b*.db", "one")
    (node / "a.db").symlink_to(target)

    with pytest.raises((OSError, PulledDatabaseError), match=reason):
        asyncio.run(DatabaseBackups._pull_one("node", str(node), "a.db", folder / "a.db", ssh, 0, 60))
    assert not [path for path in folder.rglob("*") if path.is_file()]
    assert not leftovers(folder)


@pytest.mark.parametrize("suffix", ["", "-wal"])
def test_pull_refuses_a_link(tmp_path, ssh, monkeypatch, suffix):
    node, folder, own = tmp_path / "games", tmp_path / "drive" / "node", tmp_path / "own.db"
    make(node / "a.db", "one")
    make(own, "two")
    before = own.read_bytes()

    async def fake_rsync(command, _timeout):
        incoming = Path(command[-1])
        make(incoming / "a.db", "one")
        (incoming / f"a.db{suffix}").unlink(missing_ok=True)
        (incoming / f"a.db{suffix}").symlink_to(own)
        return 0, b"", b""

    monkeypatch.setattr(backup_databases, "_run_command", fake_rsync)
    assert pull(DatabaseBackups(), node, folder, ssh) == (0, 1)
    assert own.read_bytes() == before
    assert not (folder / "a.db").exists()
    assert not leftovers(folder)


def test_a_linked_database_is_sent_as_a_file(tmp_path, ssh):
    own, link, target = tmp_path / "own" / "a.db", tmp_path / "a.db", tmp_path / "node" / "a.db"
    make(own, "one")
    with closing(sqlite3.connect(own)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")  # As before every transfer
    link.symlink_to(own)
    assert asyncio.run(push_database(link, "node", str(target), ssh, ["-az"], 60))[0] == 0
    assert not target.is_symlink()
    assert games(target) == {"one"}


def test_pull_reports_a_node_that_is_not_there(tmp_path, ssh):
    assert pull(DatabaseBackups(), tmp_path / "missing", tmp_path / "drive", ssh) == (0, 1)


@pytest.mark.parametrize(
    ("module", "manager", "config", "variable"),
    [
        (owc_sync_manager, OWCSyncManager, OWCSyncConfig, "RINGRIFT_OWC_SYNC_ENABLED"),
        (owc_push_daemon, OWCPushDaemon, OWCPushConfig, "RINGRIFT_OWC_PUSH_ENABLED"),
    ],
)
def test_backup_programs_are_off_by_default(monkeypatch, module, manager, config, variable):
    monkeypatch.setattr(module, "_is_running_on_owc_host", lambda _host: True)
    monkeypatch.delenv(variable, raising=False)
    off = manager(config())
    assert not off.config.enabled
    assert not off._get_event_subscriptions()
    monkeypatch.setenv(variable, "true")
    assert manager(config())._get_event_subscriptions()


@pytest.mark.parametrize(
    ("module", "manager", "config"),
    [(owc_sync_manager, OWCSyncManager, OWCSyncConfig), (owc_push_daemon, OWCPushDaemon, OWCPushConfig)],
)
def test_backup_programs_use_the_check(tmp_path, monkeypatch, module, manager, config):
    monkeypatch.setattr(module, "_is_running_on_owc_host", lambda _host: True)
    source, backup = tmp_path / "canonical_a.db", tmp_path / "drive" / "games" / "canonical_a.db"
    make(backup, "old")
    make(source, "new")
    assert asyncio.run(manager(config(owc_base_path=str(tmp_path / "drive")))._push_if_modified(source, "games/canonical_a.db"))
    assert games(backup) == {"old"}
    assert games(backup.parent / SECOND_FOLDER / "canonical_a.db") == {"new"}
