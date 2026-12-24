"""Regression tests proving disk_monitor.py keeps all game and quarantined files."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import disk_monitor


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
    """Temp cleanup keeps *.db, *.jsonl, and selfplay_* while deleting *.log/pytest/claude."""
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
    _age(pytest_dir, days=3)
    claude_dir = fake_tmp / "claude"
    claude_dir.mkdir()
    claude_file = claude_dir / "note.tmp"
    claude_file.write_text("ephemeral")

    results = disk_monitor.cleanup_temp_files(dry_run=False)

    # Non-game temp artifacts are still deleted
    assert not log_file.exists()
    assert not pytest_dir.exists()
    assert not claude_file.exists()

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


def test_cleanup_old_logs_keeps_jsonl_and_quarantine_deletes_plain_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Log cleanup deletes old *.log files but keeps *.jsonl, game-named logs, and quarantine."""
    monkeypatch.setattr(disk_monitor, "SYSTEM_LOG_DIR", str(tmp_path / "no_var_log"), raising=False)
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


def test_cleanup_selfplay_data_reports_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Selfplay cleanup reports old *.jsonl/*.jsonl.gz/*.db without deleting them."""
    selfplay_dir = tmp_path / "ai-service" / "data" / "selfplay"
    selfplay_dir.mkdir(parents=True)

    old_jsonl = selfplay_dir / "old_games.jsonl"
    old_db = selfplay_dir / "old_games.db"
    old_jsonl.write_bytes(b'{"game_id": "sp1"}\n' * 100)
    old_db.write_bytes(b"SQLite format 3\x00selfplay-db")
    _age(old_jsonl, days=15)
    _age(old_db, days=15)

    results = disk_monitor.cleanup_selfplay_data(
        str(tmp_path), max_age_days=7, keep_min_gb=0.0, dry_run=False
    )

    assert old_jsonl.read_bytes() == b'{"game_id": "sp1"}\n' * 100
    assert old_db.read_bytes() == b"SQLite format 3\x00selfplay-db"
    assert len(results) >= 2
    assert all(not r.deleted for r in results)
    out = capsys.readouterr().out.lower()
    assert "0 games" not in out
    assert "empty" not in out


def test_cleanup_large_noncanonical_game_dbs_reports_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Large non-canonical DB cleanup reports sizes and keeps DB plus -wal/-shm intact."""
    games_dir = tmp_path / "ai-service" / "data" / "games"
    games_dir.mkdir(parents=True)

    db_path = games_dir / "selfplay.db"
    wal_path = games_dir / "selfplay.db-wal"
    shm_path = games_dir / "selfplay.db-shm"
    payload = b"SQLite format 3\x00" + (b"x" * (2 * 1024 * 1024))
    db_path.write_bytes(payload)
    wal_path.write_bytes(b"wal-payload")
    shm_path.write_bytes(b"shm-payload")

    results = disk_monitor.cleanup_large_noncanonical_game_dbs(
        str(tmp_path), dry_run=False, min_size_mb=1
    )

    assert db_path.read_bytes() == payload
    assert wal_path.read_bytes() == b"wal-payload"
    assert shm_path.read_bytes() == b"shm-payload"
    assert len(results) == 1
    assert results[0].deleted is False
    assert results[0].size_bytes == len(payload) + len(b"wal-payload") + len(b"shm-payload")
    out = capsys.readouterr().out.lower()
    assert "0 games" not in out
    assert "empty" not in out


def test_deduplicate_synced_databases_reports_only_and_never_claims_unread_zero_games(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Synced DB dedup never deletes DBs, avoids sidecar mutation, and never claims 0 games when unread."""
    games_dir = tmp_path / "ai-service" / "data" / "games"
    synced_host = games_dir / "synced" / "node-a"
    synced_host.mkdir(parents=True)

    # Case 1: valid selfplay.db and overlapping synced DB (closed WAL DBs must not get -wal/-shm)
    selfplay_db = games_dir / "selfplay.db"
    dup_db = synced_host / "dup.db"
    _make_game_db(selfplay_db, ["g1", "g2", "g3"], wal_mode=True)
    _make_game_db(dup_db, ["g1", "g2", "g3"], wal_mode=True)

    assert not (games_dir / "selfplay.db-wal").exists()
    assert not (games_dir / "selfplay.db-shm").exists()
    assert not (synced_host / "dup.db-wal").exists()
    assert not (synced_host / "dup.db-shm").exists()

    results = disk_monitor.deduplicate_synced_databases(str(tmp_path), dry_run=False)

    assert dup_db.exists()
    assert _read_game_ids(dup_db) == ["g1", "g2", "g3"]
    assert _read_game_ids(selfplay_db) == ["g1", "g2", "g3"]
    assert not (games_dir / "selfplay.db-wal").exists()
    assert not (games_dir / "selfplay.db-shm").exists()
    assert not (synced_host / "dup.db-wal").exists()
    assert not (synced_host / "dup.db-shm").exists()
    assert len(results) == 1
    assert results[0].deleted is False
    _ = capsys.readouterr()

    # Case 2: selfplay.db has an active -wal sidecar (unread) -> must NOT print "0 games" or "empty"
    wal_sidecar = games_dir / "selfplay.db-wal"
    wal_sidecar.write_bytes(b"active-wal-bytes")
    results_unread = disk_monitor.deduplicate_synced_databases(str(tmp_path), dry_run=False)
    out_unread = capsys.readouterr().out.lower()

    assert dup_db.exists()
    assert wal_sidecar.read_bytes() == b"active-wal-bytes"
    assert all(not r.deleted for r in results_unread)
    assert "0 games" not in out_unread
    assert "empty" not in out_unread

    # Case 3: corrupt (unreadable) selfplay.db -> must NOT print "0 games" or "empty"
    wal_sidecar.unlink()
    selfplay_db.write_bytes(b"not-a-sqlite-file")
    results_corrupt = disk_monitor.deduplicate_synced_databases(str(tmp_path), dry_run=False)
    out_corrupt = capsys.readouterr().out.lower()

    assert selfplay_db.read_bytes() == b"not-a-sqlite-file"
    assert dup_db.exists()
    assert all(not r.deleted for r in results_corrupt)
    assert "0 games" not in out_corrupt
    assert "empty" not in out_corrupt


def test_cleanup_old_synced_game_bundles_keeps_small_synced_dirs_and_bundles(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Synced bundle cleanup keeps small <1MB synced/<host> dirs and synced_* dirs."""
    games_dir = tmp_path / "ai-service" / "data" / "games"
    host_dir = games_dir / "synced" / "small-host"
    host_dir.mkdir(parents=True)

    unique_db = host_dir / "unique_small.db"
    unique_jsonl = host_dir / "unique_small.jsonl"
    _make_game_db(unique_db, ["only-copy-1", "only-copy-2"])
    unique_jsonl.write_bytes(b'{"game_id": "only-copy-jsonl"}\n')

    bundle_old = games_dir / "synced_20250101"
    bundle_new = games_dir / "synced_20250102"
    bundle_old.mkdir(parents=True)
    bundle_new.mkdir(parents=True)
    old_bundle_db = bundle_old / "archived.db"
    new_bundle_db = bundle_new / "recent.db"
    _make_game_db(old_bundle_db, ["old-b1"])
    _make_game_db(new_bundle_db, ["new-b1"])
    _age(bundle_old, days=30)

    results = disk_monitor.cleanup_old_synced_game_bundles(
        str(tmp_path), keep_latest=1, dry_run=False
    )

    assert unique_db.exists()
    assert _read_game_ids(unique_db) == ["only-copy-1", "only-copy-2"]
    assert unique_jsonl.read_bytes() == b'{"game_id": "only-copy-jsonl"}\n'
    assert old_bundle_db.exists()
    assert _read_game_ids(old_bundle_db) == ["old-b1"]
    assert new_bundle_db.exists()
    assert all(not r.deleted for r in results)
    assert all("empty" not in r.reason.lower() for r in results)
    out = capsys.readouterr().out.lower()
    assert "0 games" not in out
    assert "empty" not in out


def test_cleanup_deprecated_data_reports_only_and_keeps_game_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Deprecated data cleanup reports directories and never rmtrees game files inside them."""
    dep_dir = tmp_path / "ai-service" / "data" / "deprecated_2025"
    old_sp_dir = tmp_path / "ai-service" / "data" / "selfplay_old_v1"
    legacy_root_data = tmp_path / "data"
    for d in (dep_dir, old_sp_dir, legacy_root_data):
        d.mkdir(parents=True)

    dep_db = dep_dir / "old.db"
    sp_jsonl = old_sp_dir / "games.jsonl"
    legacy_db = legacy_root_data / "legacy.db"
    dep_db.write_bytes(b"deprecated-db-bytes")
    sp_jsonl.write_bytes(b'{"game_id": "legacy-jsonl"}\n')
    legacy_db.write_bytes(b"legacy-root-db")

    results = disk_monitor.cleanup_deprecated_data(str(tmp_path), dry_run=False)

    assert dep_db.read_bytes() == b"deprecated-db-bytes"
    assert sp_jsonl.read_bytes() == b'{"game_id": "legacy-jsonl"}\n'
    assert legacy_db.read_bytes() == b"legacy-root-db"
    assert len(results) == 3
    assert all(not r.deleted for r in results)
    out = capsys.readouterr().out.lower()
    assert "0 games" not in out
    assert "empty" not in out


def test_cleanup_venv_cache_still_deletes_pycache(tmp_path: Path) -> None:
    """Non-game __pycache__ cleanup remains unchanged."""
    cache_dir = tmp_path / "ai-service" / "app" / "__pycache__"
    cache_dir.mkdir(parents=True)
    pyc_file = cache_dir / "sample.cpython-311.pyc"
    pyc_file.write_bytes(b"bytecode")

    results = disk_monitor.cleanup_venv_cache(str(tmp_path), dry_run=False)

    assert not cache_dir.exists()
    assert any(r.path == str(cache_dir) and r.deleted for r in results)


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

    tmp_jsonl.write_bytes(b'{"game_id": "tmp1"}\n')
    log_jsonl.write_bytes(b'{"game_id": "log1"}\n')
    sp_jsonl.write_bytes(b'{"game_id": "sp1"}\n')
    _make_game_db(sp_db, ["sp-db-1"])
    _make_game_db(big_db, ["g1", "g2"])
    big_wal.write_bytes(b"active-wal")
    _make_game_db(synced_db, ["g1", "g2"])
    _make_game_db(bundle_db, ["b1"])
    dep_jsonl.write_bytes(b'{"game_id": "dep1"}\n')

    for p in (log_jsonl, sp_jsonl, sp_db, synced_bundle):
        _age(p, days=20)

    # Non-game files that SHOULD still be deleted
    tmp_log = fake_tmp / "ephemeral.log"
    old_log = logs_dir / "old_daemon.log"
    pyc = pycache_dir / "mod.cpython-311.pyc"
    tmp_log.write_bytes(b"temp log")
    old_log.write_bytes(b"daemon log")
    pyc.write_bytes(b"pyc")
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

    out = capsys.readouterr().out.lower()
    assert "0 games" not in out
    assert "empty" not in out


@pytest.mark.parametrize("extra_args", [["--aggressive"], ["--aggressive", "--force"]])
def test_main_cli_memory_disk_manager_flags_keep_game_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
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
    out = capsys.readouterr().out.lower()
    assert "0 games" not in out
    assert "empty" not in out
