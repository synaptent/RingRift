"""Regression tests proving disk_monitor.py keeps all game and quarantined files."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import disk_monitor
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def stay_in_the_test_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The script has fixed paths such as /tmp. Without this, a mistake here deletes real files."""
    only_inside(tmp_path, monkeypatch)
    monkeypatch.setattr(disk_monitor, "TEMP_DIR", str(tmp_path / "no_tmp"))
    monkeypatch.setattr(disk_monitor, "SYSTEM_LOG_DIR", str(tmp_path / "no_var_log"))


def _age(path: Path, days: float = 10.0) -> None:
    old_time = time.time() - (days * 86400)
    os.utime(path, (old_time, old_time))


def _make_game_db(db_path: Path, game_ids: list[str], *, wal_mode: bool = False) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    if wal_mode:
        conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
    conn.executemany("INSERT INTO games (game_id) VALUES (?)", [(gid,) for gid in game_ids])
    conn.commit()
    if wal_mode:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    if wal_mode:
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()


def _read_game_ids(db_path: Path) -> list[str]:
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro&immutable=1", uri=True)
    try:
        rows = conn.execute("SELECT game_id FROM games ORDER BY game_id").fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()


def test_cleanup_temp_files_keeps_game_files_and_deletes_temp_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Temp cleanup keeps *.db, *.jsonl, and selfplay_* while deleting old *.log and pytest-* entries."""
    fake_tmp = tmp_path / "fake_tmp"
    fake_tmp.mkdir()
    monkeypatch.setattr(disk_monitor, "TEMP_DIR", str(fake_tmp))

    db_file = fake_tmp / "scratch_games.db"
    jsonl_file = fake_tmp / "scratch_games.jsonl"
    selfplay_file = fake_tmp / "selfplay_batch.jsonl"
    selfplay_dir = fake_tmp / "selfplay_run"
    selfplay_dir.mkdir()
    selfplay_nested = selfplay_dir / "games.db"

    db_file.write_bytes(b"sqlite-temp-db")
    jsonl_file.write_bytes(b'{"game_id": "t1"}\n')
    selfplay_file.write_bytes(b'{"game_id": "t2"}\n')
    selfplay_nested.write_bytes(b"nested-selfplay-db")
    _age(selfplay_dir, days=3)

    log_file = fake_tmp / "worker.log"
    log_file.write_bytes(b"temp-log-line\n")
    pytest_dir = fake_tmp / "pytest-old"
    pytest_dir.mkdir()
    (pytest_dir / "cache.txt").write_text("cached")
    for path in (db_file, jsonl_file, selfplay_file, log_file, pytest_dir / "cache.txt", pytest_dir):
        _age(path, days=3)

    results = disk_monitor.cleanup_temp_files(dry_run=False)

    # Non-game temp artifacts are still deleted
    assert not log_file.exists()
    assert not pytest_dir.exists()

    # Game files and selfplay_* outputs remain untouched with original bytes
    assert db_file.read_bytes() == b"sqlite-temp-db"
    assert jsonl_file.read_bytes() == b'{"game_id": "t1"}\n'
    assert selfplay_file.read_bytes() == b'{"game_id": "t2"}\n'
    assert selfplay_nested.read_bytes() == b"nested-selfplay-db"
    assert all(
        not r.deleted
        for r in results
        if any(name in r.path for name in ("scratch_games.db", "scratch_games.jsonl", "selfplay_"))
    )


def test_cleanup_temp_files_keeps_files_in_use_links_and_files_of_other_users(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tmp = tmp_path / "fake_tmp"
    elsewhere = tmp_path / "elsewhere"
    busy_dir = fake_tmp / "pytest-busy"
    for folder in (fake_tmp, elsewhere, busy_dir):
        folder.mkdir()
    monkeypatch.setattr(disk_monitor, "TEMP_DIR", str(fake_tmp))

    fresh_log = fake_tmp / "server.log"
    fresh_in_old_dir = busy_dir / "output.txt"
    linked_log = elsewhere / "linked.log"
    other_program = fake_tmp / "claude" / "output.log"
    other_program.parent.mkdir()
    kept = (fresh_log, fresh_in_old_dir, linked_log, other_program)
    for path in kept:
        path.write_text("keep")
    for path in (busy_dir, linked_log, other_program):
        _age(path, days=3)
    (fake_tmp / "linked.log").symlink_to(linked_log)
    os.utime(fake_tmp / "linked.log", (0, 0), follow_symlinks=False)

    assert disk_monitor.cleanup_temp_files() == []

    old_log = fake_tmp / "old.log"
    old_log.write_text("done")
    _age(old_log, days=3)
    owner = old_log.stat().st_uid
    with monkeypatch.context() as other_user:
        other_user.setattr(disk_monitor.os, "getuid", lambda: owner + 1)
        assert disk_monitor.cleanup_temp_files() == []

    assert [result.path for result in disk_monitor.cleanup_temp_files()] == [str(old_log)]
    assert not old_log.exists()
    assert (fake_tmp / "linked.log").is_symlink()
    assert [path.read_text() for path in kept] == ["keep"] * len(kept)


def test_cleanup_old_logs_keeps_jsonl_and_quarantine_deletes_plain_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Log cleanup deletes old *.log files but keeps *.jsonl, game-named logs, and quarantine."""
    monkeypatch.setattr(disk_monitor, "SYSTEM_LOG_DIR", str(tmp_path / "no_var_log"))
    logs_dir = tmp_path / "ai-service" / "logs"
    selfplay_logs = logs_dir / "selfplay"
    quarantine_logs = logs_dir / "quarantine"
    selfplay_logs.mkdir(parents=True)
    quarantine_logs.mkdir(parents=True)

    kept = {
        selfplay_logs / "batch.jsonl": b'{"game_id": "g1"}\n',
        selfplay_logs / "batch.jsonl.gz": b"gz-game-data",
        logs_dir / "soak.log.jsonl": b'{"game_id": "g2"}\n',
        logs_dir / "games.jsonl.log": b'{"game_id": "g3"}\n',
        logs_dir / "games.db.log": b"db-beside-log",
        quarantine_logs / "quarantined.log": b"quarantined-log-content",
    }
    for path, content in kept.items():
        path.write_bytes(content)
        _age(path, days=10)

    plain_log = logs_dir / "worker.log"
    plain_log.write_bytes(b"ordinary log line\n")
    _age(plain_log, days=10)

    results = disk_monitor.cleanup_old_logs(str(tmp_path), max_age_days=3, dry_run=False)

    assert not plain_log.exists()
    assert any(r.path == str(plain_log) and r.deleted for r in results)
    for path, expected in kept.items():
        assert path.exists(), f"Game/quarantined file was deleted: {path}"
        assert path.read_bytes() == expected


def test_cleanup_venv_cache_still_deletes_pycache(tmp_path: Path) -> None:
    """Non-game __pycache__ cleanup remains unchanged."""
    cache_dir = tmp_path / "ai-service" / "app" / "__pycache__"
    cache_dir.mkdir(parents=True)
    pyc_file = cache_dir / "sample.cpython-311.pyc"
    pyc_file.write_bytes(b"bytecode")

    results = disk_monitor.cleanup_venv_cache(str(tmp_path), dry_run=False)

    assert not cache_dir.exists()
    assert any(r.path == str(cache_dir) and r.deleted for r in results)


def test_cleanup_venv_cache_does_not_follow_links(tmp_path: Path) -> None:
    repository = tmp_path / "ringrift"
    repository.mkdir()
    other_cache = tmp_path / "other_project" / "__pycache__"
    other_cache.mkdir(parents=True)
    (other_cache / "module.pyc").write_bytes(b"bytecode")
    (repository / "linked_project").symlink_to(other_cache.parent)
    (repository / "__pycache__").symlink_to(other_cache)

    assert disk_monitor.cleanup_venv_cache(str(repository)) == []

    assert (other_cache / "module.pyc").read_bytes() == b"bytecode"


@pytest.mark.parametrize(("above_default", "exit_code"), [(-1, 0), (1, 1)])
def test_main_without_a_threshold_uses_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, above_default: int, exit_code: int
) -> None:
    percent = disk_monitor.DISK_WARNING + above_default
    monkeypatch.setattr("sys.argv", ["disk_monitor.py", "--ringrift-path", str(tmp_path)])
    monkeypatch.setattr(disk_monitor, "get_disk_usage", lambda path: (percent, 100, float(percent)))

    with pytest.raises(SystemExit) as exit_info:
        disk_monitor.main()

    assert exit_info.value.code == exit_code


@pytest.mark.parametrize("force_flag", [False, True])
def test_run_cleanup_aggressive_and_force_keep_all_game_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    force_flag: bool,
) -> None:
    """Test both memory_disk_manager invocations: --aggressive and --aggressive --force."""
    fake_tmp = tmp_path / "fake_tmp"
    fake_tmp.mkdir()
    monkeypatch.setattr(disk_monitor, "TEMP_DIR", str(fake_tmp))
    monkeypatch.setattr(disk_monitor, "SYSTEM_LOG_DIR", str(tmp_path / "no_var_log"))

    # Set up game files across every directory disk_monitor inspects
    logs_dir = tmp_path / "ai-service" / "logs"
    selfplay_dir = tmp_path / "ai-service" / "data" / "selfplay"
    games_dir = tmp_path / "ai-service" / "data" / "games"
    synced_host = games_dir / "synced" / "node-1"
    synced_bundle = games_dir / "synced_20250101"
    dep_dir = tmp_path / "ai-service" / "data" / "deprecated_v1"
    pycache_dir = tmp_path / "ai-service" / "app" / "__pycache__"
    for d in (logs_dir, selfplay_dir, games_dir, synced_host, synced_bundle, dep_dir, pycache_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Game files that MUST survive intact
    tmp_jsonl = fake_tmp / "live.jsonl"
    log_jsonl = logs_dir / "selfplay_stream.jsonl"
    sp_jsonl = selfplay_dir / "games.jsonl"
    sp_db = selfplay_dir / "games.db"
    big_db = games_dir / "selfplay.db"
    big_wal = games_dir / "selfplay.db-wal"
    synced_db = synced_host / "dup.db"
    bundle_db = synced_bundle / "old.db"
    dep_jsonl = dep_dir / "archived.jsonl"
    old_location_db = tmp_path / "data" / "legacy.db"
    tmp_copy = fake_tmp / "pytest-of-someone" / "games.db.tmp"
    for path in (old_location_db, tmp_copy):
        path.parent.mkdir()
        path.write_bytes(b"recorded games")

    tmp_jsonl.write_bytes(b'{"game_id": "tmp1"}\n')
    log_jsonl.write_bytes(b'{"game_id": "log1"}\n')
    sp_jsonl.write_bytes(b'{"game_id": "sp1"}\n')
    _make_game_db(sp_db, ["sp-db-1"])
    _make_game_db(big_db, ["g1", "g2"])
    big_wal.write_bytes(b"active-wal")
    _make_game_db(synced_db, ["g1", "g2"])
    _make_game_db(bundle_db, ["b1"])
    dep_jsonl.write_bytes(b'{"game_id": "dep1"}\n')

    for p in (log_jsonl, sp_jsonl, sp_db, synced_bundle, dep_dir, tmp_copy, tmp_copy.parent):
        _age(p, days=20)

    # Non-game files that SHOULD still be deleted
    tmp_log = fake_tmp / "ephemeral.log"
    old_log = logs_dir / "old_daemon.log"
    pyc = pycache_dir / "mod.cpython-311.pyc"
    tmp_log.write_bytes(b"temp log")
    old_log.write_bytes(b"daemon log")
    pyc.write_bytes(b"pyc")
    _age(tmp_log, days=2)
    _age(old_log, days=10)

    # Simulate a very full disk (96% used, 1.0 GB free)
    total = 25 * 1024**3
    used = 24 * 1024**3
    with patch.object(disk_monitor, "get_disk_usage", return_value=(used, total, 96.0)):
        summary = disk_monitor.run_cleanup(
            ringrift_path=str(tmp_path),
            threshold=70,
            force=force_flag,
            dry_run=False,
            aggressive=True,
        )

    assert summary["cleaned"] is True
    assert summary["files_cleaned"] == 3
    # Non-game cleanup still happened
    assert not tmp_log.exists()
    assert not old_log.exists()
    assert not pycache_dir.exists()

    # Every single game file survived with exact contents
    assert tmp_jsonl.read_bytes() == b'{"game_id": "tmp1"}\n'
    assert log_jsonl.read_bytes() == b'{"game_id": "log1"}\n'
    assert sp_jsonl.read_bytes() == b'{"game_id": "sp1"}\n'
    assert _read_game_ids(sp_db) == ["sp-db-1"]
    assert big_db.exists()
    assert big_wal.read_bytes() == b"active-wal"
    assert _read_game_ids(synced_db) == ["g1", "g2"]
    assert _read_game_ids(bundle_db) == ["b1"]
    assert dep_jsonl.read_bytes() == b'{"game_id": "dep1"}\n'
    assert old_location_db.read_bytes() == b"recorded games"
    assert tmp_copy.read_bytes() == b"recorded games"

    out = capsys.readouterr().out
    assert "Game data, left in place: " in out
    for path in (big_db, synced_host.parent, synced_bundle, sp_jsonl, sp_db, dep_dir, old_location_db.parent):
        assert f"  {path}\n" in out


def test_report_game_data_lists_the_largest_first(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    disk_monitor.report_game_data(str(tmp_path))
    assert capsys.readouterr().out == ""

    games_dir = tmp_path / "ai-service" / "data" / "games"
    (games_dir / "synced" / "node-1").mkdir(parents=True)
    (games_dir / "small.db").write_bytes(b"x" * 1024)
    (games_dir / "synced" / "node-1" / "big.db").write_bytes(b"x" * 3072)
    (games_dir / "tiny.db").write_bytes(b"x")

    disk_monitor.report_game_data(str(tmp_path), limit=2)

    assert capsys.readouterr().out.splitlines() == [
        "Game data, left in place: 4.0KB",
        f"  3.0KB  {games_dir / 'synced'}",
        f"  1.0KB  {games_dir / 'small.db'}",
        "  and 1 smaller entries",
    ]

    disk_monitor.report_game_data(str(tmp_path), max_seconds=-1)

    assert capsys.readouterr().out.startswith("Game data, left in place: at least 0")


def test_report_game_data_survives_a_folder_that_vanishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    games_dir = tmp_path / "ai-service" / "data" / "games"
    (games_dir / "node" / "vanishing").mkdir(parents=True)
    (games_dir / "node" / "kept.db").write_bytes(b"x" * 1024)
    real_scandir = os.scandir

    def scandir(path="."):
        if os.fspath(path).endswith("vanishing"):
            raise FileNotFoundError(path)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)

    disk_monitor.report_game_data(str(tmp_path))

    assert capsys.readouterr().out.startswith("Game data, left in place: 1.0KB\n")


@pytest.mark.parametrize("extra_args", [["--aggressive"], ["--aggressive", "--force"]])
def test_main_cli_memory_disk_manager_flags_keep_game_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
) -> None:
    """CLI flags used by MemoryDiskManager (--aggressive, --force) keep all game files."""
    fake_tmp = tmp_path / "fake_tmp"
    fake_tmp.mkdir()
    monkeypatch.setattr(disk_monitor, "TEMP_DIR", str(fake_tmp))
    monkeypatch.setattr(disk_monitor, "SYSTEM_LOG_DIR", str(tmp_path / "no_var_log"))

    selfplay_dir = tmp_path / "ai-service" / "data" / "selfplay"
    logs_dir = tmp_path / "ai-service" / "logs"
    selfplay_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)

    sp_jsonl = selfplay_dir / "only_copy.jsonl"
    log_jsonl = logs_dir / "stream.jsonl"
    plain_log = logs_dir / "old.log"
    sp_jsonl.write_bytes(b'{"game_id": "cli-sp"}\n')
    log_jsonl.write_bytes(b'{"game_id": "cli-log"}\n')
    plain_log.write_bytes(b"deletable log\n")
    for p in (sp_jsonl, log_jsonl, plain_log):
        _age(p, days=10)

    argv = [
        "disk_monitor.py",
        "--threshold",
        "70",
        "--ringrift-path",
        str(tmp_path),
        *extra_args,
    ]
    monkeypatch.setattr("sys.argv", argv)

    total = 25 * 1024**3
    used = 24 * 1024**3
    with (
        patch.object(disk_monitor, "get_disk_usage", return_value=(used, total, 96.0)),
        pytest.raises(SystemExit) as exc_info,
    ):
        disk_monitor.main()

    # Still above threshold after non-game cleanup -> exits 1 with warning
    assert exc_info.value.code == 1
    assert not plain_log.exists()
    assert sp_jsonl.read_bytes() == b'{"game_id": "cli-sp"}\n'
    assert log_jsonl.read_bytes() == b'{"game_id": "cli-log"}\n'
