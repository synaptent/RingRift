"""Regression tests for atomic JSON state, manifest, and WAL writes in app/coordination.

Verifies that mid-write failures during JSON serialization/writing preserve
existing files untouched and leave no temporary files across:
1. safeguards.Safeguards.activate_emergency()
2. training_data_manifest.TrainingDataManifest.save_cache()
3. transaction_isolation.TransactionIsolation.begin_transaction() & _append_wal()
4. selfplay_engine_bandit.SelfplayEngineBandit._save_state()
5. sync_base.BaseSyncDaemon._save_state()
6. transport_base.TransportBase._save_state()
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.coordination import (
    safeguards,
    selfplay_engine_bandit,
    sync_base,
    training_data_manifest,
    transaction_isolation,
    transport_base,
)

_REAL_JSON_DUMP = json.dump


def _failing_json_dump(*_args: Any, **_kwargs: Any) -> None:
    fp = _args[1] if len(_args) > 1 else _kwargs.get("fp")
    if fp is not None:
        fp.write('{"partial": ')
    raise OSError("simulated disk full mid-write")


def test_safeguards_activate_emergency_uses_atomic_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "emergency_halt"
    original = '{"activated_at": "2026-01-01T00:00:00", "reason": "previous"}'
    target.write_text(original, encoding="utf-8")

    sg = safeguards.Safeguards(
        safeguards.SafeguardConfig(emergency_file=str(target))
    )

    def _fail_write_text(self: Path, *_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("direct Path.write_text is not atomic")

    monkeypatch.setattr(Path, "write_text", _fail_write_text)
    monkeypatch.setattr(safeguards.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        sg.activate_emergency()

    assert target.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [target]

    # Positive control: valid write succeeds atomically
    monkeypatch.setattr(safeguards.json, "dump", _REAL_JSON_DUMP)
    sg.activate_emergency()
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded["reason"] == "safeguards_triggered"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.asyncio
async def test_training_data_manifest_save_cache_preserves_existing_on_midwrite_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_path = tmp_path / "manifest_cache.json"
    original = '{"last_refresh": null, "entries": {"existing": []}}'
    cache_path.write_text(original, encoding="utf-8")
    monkeypatch.setattr(training_data_manifest, "MANIFEST_CACHE_PATH", cache_path)

    manifest = training_data_manifest.TrainingDataManifest.__new__(
        training_data_manifest.TrainingDataManifest
    )
    manifest.last_refresh = None
    manifest.entries = {}

    monkeypatch.setattr(training_data_manifest.json, "dump", _failing_json_dump)
    await manifest.save_cache()

    assert cache_path.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [cache_path]

    monkeypatch.setattr(training_data_manifest.json, "dump", _REAL_JSON_DUMP)
    await manifest.save_cache()
    assert json.loads(cache_path.read_text(encoding="utf-8"))["entries"] == {}
    assert list(tmp_path.iterdir()) == [cache_path]


def test_transaction_isolation_wal_writes_preserve_existing_on_midwrite_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso = transaction_isolation.TransactionIsolation(
        db_path=tmp_path / "txn.db",
        backup_dir=tmp_path / "backups",
        wal_dir=tmp_path / "wal",
    )
    try:
        txn_id = iso.begin_transaction("host-1", "host-2", "games")
        wal_path = iso.wal_dir / f"txn_{txn_id}.wal"
        before_wal = wal_path.read_text(encoding="utf-8")

        monkeypatch.setattr(transaction_isolation.json, "dump", _failing_json_dump)
        with pytest.raises(OSError, match="simulated disk full"):
            iso._append_to_wal(txn_id, {"op": "add", "path": "x.db"})

        assert wal_path.read_text(encoding="utf-8") == before_wal
        assert list(iso.wal_dir.iterdir()) == [wal_path]

        monkeypatch.setattr(transaction_isolation.json, "dump", _REAL_JSON_DUMP)
        iso._append_to_wal(txn_id, {"op": "add", "path": "x.db"})
        loaded = json.loads(wal_path.read_text(encoding="utf-8"))
        assert len(loaded["operations"]) == 1
        assert list(iso.wal_dir.iterdir()) == [wal_path]
    finally:
        iso._get_conn().close()


def test_selfplay_engine_bandit_save_state_preserves_existing_on_midwrite_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_path = tmp_path / "bandit_state.json"
    original = '{"stats": {"hex8_2p": {}}, "updated_at": 1.0}'
    state_path.write_text(original, encoding="utf-8")

    bandit = selfplay_engine_bandit.SelfplayEngineBandit(state_path=state_path)
    monkeypatch.setattr(selfplay_engine_bandit.json, "dump", _failing_json_dump)
    bandit._save_state()

    assert state_path.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [state_path]

    monkeypatch.setattr(selfplay_engine_bandit.json, "dump", _REAL_JSON_DUMP)
    bandit._save_state()
    assert "stats" in json.loads(state_path.read_text(encoding="utf-8"))
    assert list(tmp_path.iterdir()) == [state_path]


def test_sync_base_save_state_preserves_existing_on_midwrite_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_path = tmp_path / "sync_state.json"
    original = '{"total_syncs": 5}'
    state_path.write_text(original, encoding="utf-8")

    class _DummySync(sync_base.SyncManagerBase):
        async def _do_sync(self, node: str) -> bool:
            return True

        def _get_nodes(self) -> list[str]:
            return []

    daemon = _DummySync.__new__(_DummySync)
    daemon.state_path = state_path
    daemon._state = sync_base.BaseSyncProgress()

    monkeypatch.setattr(sync_base.json, "dump", _failing_json_dump)
    daemon._save_state()

    assert state_path.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [state_path]

    monkeypatch.setattr(sync_base.json, "dump", _REAL_JSON_DUMP)
    daemon._save_state()
    assert isinstance(json.loads(state_path.read_text(encoding="utf-8")), dict)
    assert list(tmp_path.iterdir()) == [state_path]


def test_transport_base_save_state_preserves_existing_on_midwrite_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_path = tmp_path / "transport_state.json"
    original = '{"ok": true}'
    state_path.write_text(original, encoding="utf-8")

    class _DummyTransport(transport_base.TransportBase):
        async def transfer(self, *args: Any, **kwargs: Any) -> Any:
            return None

    transport = _DummyTransport.__new__(_DummyTransport)
    transport._state_path = state_path
    transport._name = "test_transport"

    monkeypatch.setattr(transport_base.json, "dump", _failing_json_dump)
    assert transport._save_state({"ok": False}) is False

    assert state_path.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [state_path]

    monkeypatch.setattr(transport_base.json, "dump", _REAL_JSON_DUMP)
    assert transport._save_state({"ok": False}) is True
    assert json.loads(state_path.read_text(encoding="utf-8")) == {"ok": False}
    assert list(tmp_path.iterdir()) == [state_path]
