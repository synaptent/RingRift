"""Regression tests for non-blocking filesystem scanning in GET /online-learning/shadow_models."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from app.routes import online_learning


@pytest.mark.asyncio
async def test_list_shadow_models_offloads_filesystem_scan_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /online-learning/shadow_models must not block the event loop during iterdir/stat."""
    shadow_dir = tmp_path / "shadow"
    shadow_dir.mkdir()
    model_file = shadow_dir / "hex8_2p_online.pth"
    model_file.write_bytes(b"weights")

    loop_thread_id = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()
    observed: dict[str, object] = {}

    real_iterdir = Path.iterdir

    def slow_iterdir(self: Path):
        if self == shadow_dir:
            observed["thread_id"] = threading.get_ident()
            entered.set()
            observed["unblocked_by_event_loop"] = release.wait(timeout=0.3)
        return real_iterdir(self)

    monkeypatch.setattr(online_learning, "SHADOW_MODEL_DIR", shadow_dir)
    monkeypatch.setattr(Path, "iterdir", slow_iterdir)

    async def unblock_from_event_loop() -> None:
        while not entered.is_set():
            await asyncio.sleep(0.005)
        release.set()

    unblocker = asyncio.create_task(unblock_from_event_loop())
    try:
        payload = await online_learning.list_shadow_models()
    finally:
        await unblocker

    assert observed.get("unblocked_by_event_loop") is True
    assert observed.get("thread_id") != loop_thread_id
    assert payload["count"] == 1
    assert payload["models"][0]["name"] == "hex8_2p_online.pth"
