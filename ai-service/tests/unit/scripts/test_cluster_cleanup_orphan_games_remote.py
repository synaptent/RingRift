"""The cluster, S3 and the OWC drive can only be previewed. No real host is contacted."""

import asyncio
import os
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import types
from contextlib import closing
from pathlib import Path

import pytest

from scripts import cluster_cleanup_orphan_games as cleanup


def make_db(path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            """
            CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER,
                total_moves INTEGER, created_at TEXT, game_status TEXT);
            CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_json TEXT);
            INSERT INTO games VALUES ('orphan','hex8',2,6,'now','completed'), ('live','hex8',2,1,'now','completed');
            INSERT INTO game_moves VALUES ('live', 0, '{}');
            """
        )
    return path.read_bytes()


@pytest.fixture
def scratch(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "local copies"
    path.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(path))
    return path


@pytest.mark.parametrize("location", ["cluster", "s3", "owc", "all", None])
def test_games_cannot_be_removed_elsewhere(monkeypatch, capsys, location):
    for name in ("cleanup_local", "cleanup_cluster", "cleanup_s3", "cleanup_owc"):
        monkeypatch.setattr(cleanup, name, lambda *_: pytest.fail("started"))
    monkeypatch.setattr(sys, "argv", ["cleanup", "--execute", *(["--location", location] if location else [])])
    with pytest.raises(SystemExit) as error:
        asyncio.run(cleanup.main())
    assert error.value.code == 2
    assert "--location local" in capsys.readouterr().err


def test_direct_calls_refuse_too(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: pytest.fail("contacted a host"))
    for call in (cleanup.cleanup_s3, cleanup.cleanup_owc, lambda **k: asyncio.run(cleanup.cleanup_cluster(**k))):
        with pytest.raises(ValueError, match="only on the computer"):
            call(dry_run=False)


def test_a_node_is_asked_for_a_preview_only(monkeypatch):
    commands = []

    def run(command, **_):
        commands.append(command[-1])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    node = {"id": "example", "ssh_host": "example.invalid", "ssh_port": 22, "ssh_user": "user", "path": "/example"}
    stats = asyncio.run(cleanup.cleanup_cluster_node(node))
    assert stats.databases_processed == 1 and stats.dry_run
    assert commands == ["cd /example && python scripts/cleanup_games_without_moves.py --dry-run"]


@pytest.fixture
def drive(tmp_path, scratch, monkeypatch):
    """Run the commands meant for the remote computer in a local folder."""
    root = tmp_path / "drive; $HOME"
    real_run = subprocess.run
    drive = types.SimpleNamespace(root=root, downloads=[], change=lambda copy: 0)

    def run(command, **kwargs):
        assert command[0] == "ssh" and command[-2] == f"armand@{cleanup.OWC_HOST}"
        remote = command[-1]
        assert str(root) in shlex.split(remote)[-1] or remote.startswith("find ")
        assert remote.startswith(("find ", "python3 -c ", "cat ")) and ">" not in remote.replace("2>/dev/null", "")
        result = real_run(["/bin/sh", "-c", remote], **kwargs)
        if remote.startswith("cat "):
            drive.downloads.append(remote)
            result.returncode = drive.change(kwargs["stdout"])
        return result

    monkeypatch.setattr(cleanup, "OWC_PATH", str(root))
    monkeypatch.setattr(subprocess, "run", run)
    return drive


def test_owc_preview_counts_without_changing_the_drive(drive, scratch):
    db = drive.root / "sub dir" / "game 'one'; $(bad) $USER.db"
    original = make_db(db)
    stats = cleanup.cleanup_owc()
    assert (stats.errors, stats.databases_processed) == ([], 1)
    assert (stats.orphans_found, stats.orphans_removed, stats.games_preserved) == (1, 0, 1)
    assert db.read_bytes() == original and list(db.parent.iterdir()) == [db]
    assert not list(scratch.iterdir())


def test_owc_preview_of_a_closed_database_in_wal_mode(drive, scratch):
    db = drive.root / "archive.db"
    make_db(db)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    for suffix in ("-wal", "-shm"):
        Path(f"{db}{suffix}").unlink(missing_ok=True)
    stats = cleanup.cleanup_owc()
    assert (stats.errors, stats.orphans_found) == ([], 1)
    assert list(drive.root.iterdir()) == [db] and not list(scratch.iterdir())


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_owc_reports_newer_games_it_cannot_see(drive, suffix):
    db = drive.root / "archive.db"
    make_db(db)
    Path(f"{db}{suffix}").write_bytes(b"newer games")
    stats = cleanup.cleanup_owc()
    assert len(stats.errors) == 1 and not stats.databases_processed and not drive.downloads


@pytest.mark.parametrize("fault", ["failed", "short"])
def test_owc_does_not_count_an_incomplete_copy(drive, scratch, fault):
    make_db(drive.root / "archive.db")

    def change(copy):
        if fault == "short":
            os.truncate(copy.fileno(), 4096)
        return int(fault == "failed")

    drive.change = change
    stats = cleanup.cleanup_owc()
    assert len(stats.errors) == 1 and not stats.databases_processed and not stats.orphans_found
    assert drive.downloads and not list(scratch.iterdir())


@pytest.mark.parametrize("short", [False, True])
def test_s3_preview_only_lists_and_downloads(tmp_path, scratch, monkeypatch, short):
    body = make_db(tmp_path / "seed.db")
    key = f"{cleanup.S3_PREFIX}sample.db"

    class Client:
        """Any other request, such as an upload, is an error."""

        def list_objects_v2(self, **_):
            return {"Contents": [{"Key": key, "Size": len(body)}]}

        def download_file(self, _bucket, name, target):
            assert name == key
            Path(target).write_bytes(body[:4096] if short else body)

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda _: Client()))
    stats = cleanup.cleanup_s3()
    assert len(stats.errors) == short
    assert (stats.databases_processed, stats.orphans_found) == ((0, 0) if short else (1, 1))
    assert not list(scratch.iterdir())
