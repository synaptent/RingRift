"""Regression tests for atomic JSON/report writes in alert_router, memory, and work_queue.

Verifies that mid-write failures preserve pre-existing files untouched and
leave zero temporary files across:
1. app.monitoring.alert_router.AlertRouter._save_state()
2. app.distributed.memory.write_memory_report() (json and text formats)
3. scripts.p2p.handlers.work_queue.WorkQueueHandlersMixin._write_training_marker()
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.distributed import memory
from app.monitoring import alert_router
from scripts.p2p.handlers import work_queue

_REAL_JSON_DUMP = json.dump


def _failing_json_dump(*_args: Any, **_kwargs: Any) -> None:
    fp = _args[1] if len(_args) > 1 else _kwargs.get("fp")
    if fp is not None:
        fp.write('{"partial": ')
    raise OSError("simulated disk full mid-write")


def test_alert_router_save_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "alert_state.json"
    original = '{"states": {}, "hourly_count": 3, "hour_start": 1.0}'
    state_file.write_text(original, encoding="utf-8")
    monkeypatch.setattr(alert_router, "STATE_FILE", state_file)

    router = alert_router.AlertRouter.__new__(alert_router.AlertRouter)
    router._states = {}
    router._hourly_count = 4
    router._hour_start = 2.0

    monkeypatch.setattr(alert_router.json, "dump", _failing_json_dump)
    router._save_state()
    assert state_file.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [state_file]

    monkeypatch.setattr(alert_router.json, "dump", _REAL_JSON_DUMP)
    router._save_state()
    loaded = json.loads(state_file.read_text(encoding="utf-8"))
    assert loaded["hourly_count"] == 4
    assert list(tmp_path.iterdir()) == [state_file]


def test_write_memory_report_json_and_text_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    json_out = tmp_path / "mem_report.json"
    original_json = '{"generated_at": "old", "profiles": [], "summary": {}}'
    json_out.write_text(original_json, encoding="utf-8")

    monkeypatch.setattr(json, "dump", _failing_json_dump)
    with pytest.raises(OSError, match="simulated disk full"):
        memory.write_memory_report([], str(json_out), format="json")
    assert json_out.read_text(encoding="utf-8") == original_json
    assert list(tmp_path.iterdir()) == [json_out]

    monkeypatch.setattr(json, "dump", _REAL_JSON_DUMP)
    memory.write_memory_report([], str(json_out), format="json")
    loaded = json.loads(json_out.read_text(encoding="utf-8"))
    assert loaded["summary"]["total_profiles"] == 0
    assert list(tmp_path.iterdir()) == [json_out]

    text_out = tmp_path / "mem_report.txt"
    memory.write_memory_report([], str(text_out), format="text")
    assert "Total profiles: 0" in text_out.read_text(encoding="utf-8")
    assert sorted(tmp_path.iterdir()) == sorted([json_out, text_out])


def test_work_queue_write_training_marker_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {"work_id": "w-123", "config_key": "hex8_2p", "model": "m.pth"}
    marker_path = tmp_path / work_queue.WorkQueueHandlersMixin._training_marker_name(
        "hex8_2p", "w-123"
    )
    original = '{"work_id": "w-123", "previous": true}'
    marker_path.write_text(original, encoding="utf-8")

    def _fail_write_text(self: Path, *_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("direct Path.write_text is not atomic")

    monkeypatch.setattr(Path, "write_text", _fail_write_text)
    monkeypatch.setattr(json, "dump", _failing_json_dump)
    with pytest.raises(OSError, match="simulated disk full"):
        work_queue.WorkQueueHandlersMixin._write_training_marker(
            tmp_path, "hex8_2p", payload
        )
    assert marker_path.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [marker_path]

    monkeypatch.setattr(json, "dump", _REAL_JSON_DUMP)
    written = work_queue.WorkQueueHandlersMixin._write_training_marker(
        tmp_path, "hex8_2p", payload
    )
    assert written == marker_path
    assert json.loads(marker_path.read_text(encoding="utf-8")) == payload
    assert list(tmp_path.iterdir()) == [marker_path]
