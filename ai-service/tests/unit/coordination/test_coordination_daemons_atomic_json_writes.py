"""Regression tests for atomic JSON state writes in coordination daemons.

Verifies that mid-write failures preserve pre-existing state files untouched
and leave zero temporary files across:
1. daemon_manager_lifecycle.DaemonManagerLifecycleMixin._save_restart_counts()
2. database_sync_manager.DatabaseSyncManager._save_db_state()
3. nnue_training_daemon.NNUETrainingDaemon._save_state()
4. reanalysis_daemon.ReanalysisDaemon._save_state()
5. selfplay_upload_daemon.SelfplayUploadDaemon._save_state()
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.coordination import (
    daemon_manager_lifecycle,
    database_sync_manager,
    nnue_training_daemon,
    reanalysis_daemon,
    selfplay_upload_daemon,
)

_REAL_JSON_DUMP = json.dump


def _failing_json_dump(*_args: Any, **_kwargs: Any) -> None:
    fp = _args[1] if len(_args) > 1 else _kwargs.get("fp")
    if fp is not None:
        fp.write('{"partial": ')
    raise OSError("simulated disk full mid-write")


def test_daemon_manager_lifecycle_save_restart_counts_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "daemon_restart_counts.json"
    original = '{"timestamp": 1.0, "counts": {"sync": 2}}'
    state_file.write_text(original, encoding="utf-8")
    monkeypatch.setattr(daemon_manager_lifecycle, "RESTART_STATE_FILE", state_file)

    mixin = daemon_manager_lifecycle.DaemonManagerLifecycleMixin.__new__(
        daemon_manager_lifecycle.DaemonManagerLifecycleMixin
    )
    mixin._daemons = {}
    mixin._persisted_restart_counts = {"sync": 3}
    mixin._restart_timestamps = {}
    mixin._permanently_failed = {}

    monkeypatch.setattr(daemon_manager_lifecycle.json, "dump", _failing_json_dump)
    mixin._save_restart_counts()
    assert state_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [state_file]

    monkeypatch.setattr(daemon_manager_lifecycle.json, "dump", _REAL_JSON_DUMP)
    mixin._save_restart_counts()
    assert json.loads(state_file.read_text(encoding="utf-8"))["counts"] == {"sync": 3}
    assert list(tmp_path.iterdir()) == [state_file]


def test_database_sync_manager_save_db_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "db_sync_state.json"
    original = '{"total_syncs": 7}'
    state_file.write_text(original, encoding="utf-8")

    class _DummyDbSync(database_sync_manager.DatabaseSyncManager):
        async def _do_sync(self, node: str) -> bool:
            return True

        def _get_nodes(self) -> list[str]:
            return []

        async def _merge_databases(self, remote_db_path: Path) -> bool:
            return True

        def _get_remote_db_path(self) -> str:
            return ""

        def _get_remote_count_query(self) -> str:
            return "SELECT 0"

        def _update_local_stats(self) -> None:
            return None

    mgr = _DummyDbSync.__new__(_DummyDbSync)
    mgr.state_path = state_file
    mgr.db_type = "elo"
    mgr._db_state = database_sync_manager.DatabaseSyncState()

    monkeypatch.setattr(database_sync_manager.json, "dump", _failing_json_dump)
    mgr._save_db_state()
    assert state_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [state_file]

    monkeypatch.setattr(database_sync_manager.json, "dump", _REAL_JSON_DUMP)
    mgr._save_db_state()
    assert isinstance(json.loads(state_file.read_text(encoding="utf-8")), dict)
    assert list(tmp_path.iterdir()) == [state_file]


def test_nnue_training_daemon_save_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "nnue_state.json"
    original = '{"total_runs": 4}'
    state_file.write_text(original, encoding="utf-8")

    daemon = nnue_training_daemon.NNUETrainingDaemon.__new__(
        nnue_training_daemon.NNUETrainingDaemon
    )
    daemon._state_path = state_file
    daemon._state = nnue_training_daemon.NNUETrainingState()

    monkeypatch.setattr(json, "dump", _failing_json_dump)
    daemon._save_state()
    assert state_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [state_file]

    monkeypatch.setattr(json, "dump", _REAL_JSON_DUMP)
    daemon._save_state()
    assert isinstance(json.loads(state_file.read_text(encoding="utf-8")), dict)
    assert list(tmp_path.iterdir()) == [state_file]


def test_reanalysis_daemon_save_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "reanalysis_state.json"
    original = '{"total_reanalyses": 5}'
    state_file.write_text(original, encoding="utf-8")

    daemon = reanalysis_daemon.ReanalysisDaemon.__new__(
        reanalysis_daemon.ReanalysisDaemon
    )
    daemon.config = SimpleNamespace(state_path=state_file)
    daemon._config_states = {}
    daemon._total_reanalyses = 6
    daemon._successful_reanalyses = 5
    daemon._failed_reanalyses = 1

    monkeypatch.setattr(reanalysis_daemon.json, "dump", _failing_json_dump)
    daemon._save_state()
    assert state_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [state_file]

    monkeypatch.setattr(reanalysis_daemon.json, "dump", _REAL_JSON_DUMP)
    daemon._save_state()
    assert json.loads(state_file.read_text(encoding="utf-8"))["total_reanalyses"] == 6
    assert list(tmp_path.iterdir()) == [state_file]


@pytest.mark.asyncio
async def test_selfplay_upload_daemon_save_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "upload_state.json"
    original = '{"saved_at": 1.0, "stats": {"total_uploads_attempted": 9}}'
    state_file.write_text(original, encoding="utf-8")

    daemon = selfplay_upload_daemon.SelfplayUploadDaemon.__new__(
        selfplay_upload_daemon.SelfplayUploadDaemon
    )
    daemon._state_path = state_file
    daemon._uploaded_files = set()
    daemon._retry_queue = []
    daemon._stats = selfplay_upload_daemon.UploadStats(total_uploads_attempted=10)

    monkeypatch.setattr(json, "dump", _failing_json_dump)
    await daemon._save_state()
    assert state_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [state_file]

    monkeypatch.setattr(json, "dump", _REAL_JSON_DUMP)
    await daemon._save_state()
    loaded = json.loads(state_file.read_text(encoding="utf-8"))
    assert loaded["stats"]["total_uploads_attempted"] == 10
    assert list(tmp_path.iterdir()) == [state_file]
