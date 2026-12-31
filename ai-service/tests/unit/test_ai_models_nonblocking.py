"""Regressions verifying GET /ai/models and GET /ai/model_freshness do not block the event loop."""

from __future__ import annotations

import asyncio
import hashlib
import threading
from pathlib import Path

import pytest

from app import main as app_main


def _run_with_event_loop_unblocker(
    coro_factory,
    entered: threading.Event,
    release: threading.Event,
) -> tuple[dict[str, object], int]:
    async def _driver() -> tuple[dict[str, object], int]:
        loop_thread_id = threading.get_ident()
        task = asyncio.create_task(coro_factory())

        async def _unblock() -> None:
            for _ in range(200):
                if entered.is_set():
                    release.set()
                    return
                await asyncio.sleep(0.002)

        unblocker = asyncio.create_task(_unblock())
        try:
            result = await task
        finally:
            release.set()
            await unblocker
        return result, loop_thread_id

    return asyncio.run(_driver())


def test_get_model_versions_offloads_filesystem_scan_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """GET /ai/models must offload disk stat/read/hash work off the asyncio event loop."""
    fake_main_file = tmp_path / "app" / "main.py"
    nnue_dir = tmp_path / "models" / "nnue"
    nn_dir = tmp_path / "models" / "neural_net"
    nnue_dir.mkdir(parents=True, exist_ok=True)
    nn_dir.mkdir(parents=True, exist_ok=True)
    nnue_file = nnue_dir / "nnue_hex8_2p.pt"
    nn_file = nn_dir / "nn_square8_2p.pt"
    nnue_bytes = b"nnue-weights"
    nn_bytes = b"nn-weights"
    nnue_file.write_bytes(nnue_bytes)
    nn_file.write_bytes(nn_bytes)

    monkeypatch.setattr(app_main, "__file__", str(fake_main_file))

    entered = threading.Event()
    release = threading.Event()
    observed: dict[str, object] = {}
    orig_stat = Path.stat

    def slow_stat(self: Path, *args, **kwargs):
        if self in (nnue_file, nn_file) and "thread_id" not in observed:
            observed["thread_id"] = threading.get_ident()
            entered.set()
            observed["unblocked_by_event_loop"] = release.wait(timeout=0.15)
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", slow_stat)

    result, loop_thread_id = _run_with_event_loop_unblocker(
        app_main.get_model_versions,
        entered,
        release,
    )

    assert observed["unblocked_by_event_loop"] is True
    assert observed["thread_id"] != loop_thread_id
    models = result["models"]
    assert models["nnue_hex8_2p"]["hash"] == hashlib.sha256(nnue_bytes).hexdigest()[:12]
    assert models["nn_square8_2p"]["hash"] == hashlib.sha256(nn_bytes).hexdigest()[:12]


def test_ai_model_freshness_offloads_filesystem_scan_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """GET /ai/model_freshness must offload canonical model stat checks off the event loop."""
    fake_main_file = tmp_path / "app" / "main.py"
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    hex8_file = models_dir / "canonical_hex8_2p.pth"
    hex8_file.write_bytes(b"canonical-weights")

    monkeypatch.setattr(app_main, "__file__", str(fake_main_file))

    entered = threading.Event()
    release = threading.Event()
    observed: dict[str, object] = {}
    orig_stat = Path.stat

    def slow_stat(self: Path, *args, **kwargs):
        if self == hex8_file and "thread_id" not in observed:
            observed["thread_id"] = threading.get_ident()
            entered.set()
            observed["unblocked_by_event_loop"] = release.wait(timeout=0.15)
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", slow_stat)

    result, loop_thread_id = _run_with_event_loop_unblocker(
        lambda: app_main.ai_model_freshness(stale_threshold_hours=72.0),
        entered,
        release,
    )

    assert observed["unblocked_by_event_loop"] is True
    assert observed["thread_id"] != loop_thread_id
    assert result["total_configs"] == 12
    assert result["models"]["hex8_2p"]["stale"] is False
    assert result["models"]["square8_2p"] == {"error": "not_found"}
    assert result["stale_count"] == 11
