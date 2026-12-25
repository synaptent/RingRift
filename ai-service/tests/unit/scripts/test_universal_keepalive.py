"""Tests verifying universal_keepalive.py never deletes fallback DBs or game logs."""

from __future__ import annotations

import builtins
import importlib.util
import logging
import os
import sys
import time
from pathlib import Path

import pytest

from app.utils.game_files import may_hold_games as app_may_hold_games
from scripts import universal_keepalive
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def _make_keepalive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> universal_keepalive.UniversalKeepalive:
    ai_root = tmp_path / "ai-service"
    (ai_root / "logs").mkdir(parents=True, exist_ok=True)
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    state_file = tmp_dir / "ringrift_escalation_state.json"

    monkeypatch.setattr(universal_keepalive, "detect_node_type", lambda: universal_keepalive.NodeType.LINUX)
    monkeypatch.setattr(universal_keepalive, "get_ai_service_root", lambda: ai_root)
    monkeypatch.setattr(universal_keepalive, "ESCALATION_STATE_FILE", state_file)
    monkeypatch.setattr(universal_keepalive, "KEEPALIVE_TMP_DIR", tmp_dir)
    monkeypatch.setattr(universal_keepalive.signal, "signal", lambda *_args, **_kwargs: None)

    keepalive = universal_keepalive.UniversalKeepalive("test-node")
    keepalive.escalation_manager.state_file = state_file

    # Assert redirects are in force before any cleanup code runs.
    assert keepalive.ai_service_root == ai_root
    assert keepalive.tmp_dir == tmp_dir
    assert keepalive.escalation_manager.state_file == state_file
    assert tmp_path in keepalive.tmp_dir.parents
    assert tmp_path in keepalive.ai_service_root.parents
    return keepalive


def _set_age_days(path: Path, days: float) -> None:
    mtime = time.time() - days * 86400
    os.utime(path, (mtime, mtime), follow_symlinks=False)


def test_cleanup_disk_keeps_fallback_dbs_and_logs_folder_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """cleanup_disk must leave data/selfplay/fallback untouched and log its total size."""
    keepalive = _make_keepalive(tmp_path, monkeypatch)
    fallback_dir = keepalive.ai_service_root / "data" / "selfplay" / "fallback"
    nested_dir = fallback_dir / "nested"
    nested_dir.mkdir(parents=True)

    db_file = fallback_dir / "games.db"
    wal_file = fallback_dir / "games.db-wal"
    shm_file = fallback_dir / "games.db-shm"
    nested_db = nested_dir / "more.db"

    db_payload = b"x" * (1024 * 1024)
    wal_payload = b"w" * (512 * 1024)
    shm_payload = b"s" * 1024
    nested_payload = b"n" * (512 * 1024)

    db_file.write_bytes(db_payload)
    wal_file.write_bytes(wal_payload)
    shm_file.write_bytes(shm_payload)
    nested_db.write_bytes(nested_payload)

    with caplog.at_level(logging.INFO, logger=universal_keepalive.logger.name):
        freed = keepalive.cleanup_disk()

    assert freed is False
    assert db_file.read_bytes() == db_payload
    assert wal_file.read_bytes() == wal_payload
    assert shm_file.read_bytes() == shm_payload
    assert nested_db.read_bytes() == nested_payload

    fallback_logs = [
        rec.message for rec in caplog.records if "Fallback selfplay folder" in rec.message
    ]
    assert len(fallback_logs) == 1
    assert "2.0 MB" in fallback_logs[0]
    assert "left intact" in fallback_logs[0]


def test_cleanup_disk_spares_game_logs_and_symlinks_to_game_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Old non-game logs and old keepalive temp files go; game-named logs and symlinks stay."""
    keepalive = _make_keepalive(tmp_path, monkeypatch)
    logs_dir = keepalive.ai_service_root / "logs"
    games_dir = keepalive.ai_service_root / "data" / "games"
    quarantine_dir = keepalive.ai_service_root / "data" / "quarantine"
    games_dir.mkdir(parents=True)
    quarantine_dir.mkdir(parents=True)

    # Regular logs
    old_plain_log = logs_dir / "worker.log"
    old_plain_log.write_text("old log content")
    _set_age_days(old_plain_log, 45)

    recent_log = logs_dir / "recent.log"
    recent_log.write_text("recent log content")

    # Game-named logs (all >30 days old, must be spared)
    spared_logs = [
        logs_dir / "export.jsonl.log",
        logs_dir / "sync.db.log",
        logs_dir / "check.sqlite.log",
        logs_dir / "gauntlet.bak.log",
    ]
    for path in spared_logs:
        path.write_text("do not delete")
        _set_age_days(path, 60)

    # Symlinks whose own names look ordinary, but whose targets hold games or sit in quarantine
    real_db = games_dir / "canonical_hex8_2p.db"
    real_db.write_bytes(b"sqlite-data")
    _set_age_days(real_db, 60)
    db_link = logs_dir / "ordinary_link.log"
    db_link.symlink_to(real_db)

    quarantined_log = quarantine_dir / "held.log"
    quarantined_log.write_text("quarantined")
    _set_age_days(quarantined_log, 60)
    quarantine_link = logs_dir / "q_link.log"
    quarantine_link.symlink_to(quarantined_log)

    # Keepalive temp files inside redirected tmp_dir
    old_tmp = keepalive.tmp_dir / "keepalive_1000"
    old_tmp.write_text("alive")
    _set_age_days(old_tmp, 3)

    recent_tmp = keepalive.tmp_dir / "keepalive_2000"
    recent_tmp.write_text("alive")

    game_named_tmp = keepalive.tmp_dir / "keepalive_backup.db"
    game_named_tmp.write_bytes(b"keep me")
    _set_age_days(game_named_tmp, 3)

    freed = keepalive.cleanup_disk()

    assert freed is True
    assert not old_plain_log.exists()
    assert recent_log.exists()
    for path in spared_logs:
        assert path.exists(), f"Game-named log {path.name} was deleted"
    assert db_link.is_symlink() and real_db.exists()
    assert quarantine_link.is_symlink() and quarantined_log.exists()
    assert not old_tmp.exists()
    assert recent_tmp.exists()
    assert game_named_tmp.exists()


def test_cleanup_disk_cooldown_prevents_repeated_cleanup_and_restart_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A persistently full disk must not restart services or run cleanup on every 30s cycle."""
    keepalive = _make_keepalive(tmp_path, monkeypatch)
    fallback_dir = keepalive.ai_service_root / "data" / "selfplay" / "fallback"
    fallback_dir.mkdir(parents=True)
    (fallback_dir / "games.db").write_bytes(b"precious")

    clock = [1000.0]
    monkeypatch.setattr(universal_keepalive.time, "monotonic", lambda: clock[0])

    # Run two cycles of keepalive.run() 30 seconds apart with disk_critical active.
    monkeypatch.setattr(
        keepalive,
        "run_health_check",
        lambda: {
            "p2p_running": True,
            "p2p_healthy": True,
            "tailscale_ok": True,
            "network_ok": True,
        },
    )
    monkeypatch.setattr(
        keepalive,
        "check_predictive_health",
        lambda: [
            universal_keepalive.PredictiveHealthIssue(
                issue_type="disk_critical",
                severity="error",
                value=95.0,
                threshold=70.0,
                message="Disk usage critical: 95.0% (threshold: 70%)",
            )
        ],
    )
    monkeypatch.setattr(universal_keepalive, "send_notification", lambda *_a, **_kw: False)

    def fail_if_restarted(*_args, **_kwargs):
        raise AssertionError("Full disk must not trigger service/process restarts")

    monkeypatch.setattr(keepalive, "execute_recovery", fail_if_restarted)
    monkeypatch.setattr(keepalive, "start_p2p", fail_if_restarted)
    monkeypatch.setattr(keepalive, "restart_p2p_service", fail_if_restarted)
    monkeypatch.setattr(keepalive, "restart_tailscale", fail_if_restarted)

    cycles = 0

    def fake_sleep(seconds: float) -> None:
        nonlocal cycles
        cycles += 1
        clock[0] += seconds
        if cycles >= 2:
            keepalive.running = False

    monkeypatch.setattr(universal_keepalive.time, "sleep", fake_sleep)

    with caplog.at_level(logging.INFO, logger=universal_keepalive.logger.name):
        keepalive.run()

    cleanup_starts = [
        rec.message for rec in caplog.records if "Attempting disk cleanup..." in rec.message
    ]
    assert cycles == 2
    assert len(cleanup_starts) == 1, "Second cycle within cooldown must skip disk cleanup"
    assert (fallback_dir / "games.db").exists()

    # Once the cooldown expires, cleanup runs again.
    clock[0] += keepalive.disk_cleanup_cooldown_seconds + 1.0
    with caplog.at_level(logging.INFO, logger=universal_keepalive.logger.name):
        assert keepalive.cleanup_disk() is False

    cleanup_starts_after = [
        rec.message for rec in caplog.records if "Attempting disk cleanup..." in rec.message
    ]
    assert len(cleanup_starts_after) == 2


def test_standalone_import_without_app_package_spares_same_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """universal_keepalive.py must still import when app is unavailable and match app's helper."""
    real_import = builtins.__import__

    def block_app_import(name: str, *args, **kwargs):
        if name == "app" or name.startswith("app."):
            raise ImportError("simulated standalone environment without app package")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_app_import)

    script_path = Path(universal_keepalive.__file__)
    spec = importlib.util.spec_from_file_location("universal_keepalive_standalone", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)

    sample_paths = [
        Path("logs/worker.log"),
        Path("logs/games.db.log"),
        Path("logs/run.jsonl.log"),
        Path("logs/data.sqlite.log"),
        Path("logs/gauntlet.2026-03-06.bak.log"),
        Path("logs/quarantine/note.log"),
        Path("data/QUARANTINE_OLD/worker.log"),
    ]
    for sample in sample_paths:
        assert module.may_hold_games(sample) == app_may_hold_games(sample)

    # The setting for provider actions is read the same way too
    for value in ("", "0", "false", "off", "1", "true", "TRUE", " true ", "yes", "on"):
        monkeypatch.setenv("RINGRIFT_PROVIDER_ACTIONS_ENABLED", value)
        assert module.provider_actions_enabled() is universal_keepalive.provider_actions_enabled()
    monkeypatch.delenv("RINGRIFT_PROVIDER_ACTIONS_ENABLED")
    assert module.provider_actions_enabled() is False


@pytest.mark.parametrize("value, sends", [(None, False), ("false", False), ("true", True)])
def test_the_sign_of_life_asks_the_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, value, sends
) -> None:
    keepalive = _make_keepalive(tmp_path, monkeypatch)
    keepalive.node_type = universal_keepalive.NodeType.VAST
    if value is None:
        monkeypatch.delenv("RINGRIFT_PROVIDER_ACTIONS_ENABLED", raising=False)
    else:
        monkeypatch.setenv("RINGRIFT_PROVIDER_ACTIONS_ENABLED", value)
    written = []
    monkeypatch.setattr(universal_keepalive.Path, "write_text", lambda path, _text: written.append(path.name))
    monkeypatch.setattr(universal_keepalive.Path, "glob", lambda _path, _pattern: [])

    with caplog.at_level(logging.INFO):
        keepalive.vast_send_keepalive()
        keepalive.vast_send_keepalive()

    assert len(written) == (2 if sends else 0)
    assert all(name.startswith("keepalive_") for name in written)
    assert caplog.text.count("may end this computer as idle") == (0 if sends else 1)
