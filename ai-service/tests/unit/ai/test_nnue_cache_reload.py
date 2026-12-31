"""Regression tests for NNUE cache safety and /ai/reload_models integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.ai import nnue
from app.models import BoardType


def test_clear_nnue_cache_does_not_move_active_model_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clearing _NNUE_CACHE must not call model.cpu() on models still held by active searches."""
    cache: dict = {}
    monkeypatch.setattr(nnue, "_NNUE_CACHE", cache)
    active_model = MagicMock()
    cache[("square8", 2, None, "cuda")] = active_model

    nnue.clear_nnue_cache()

    assert len(cache) == 0
    active_model.cpu.assert_not_called()


def test_reload_models_endpoint_clears_nnue_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /ai/reload_models must clear _NNUE_CACHE without moving active models to CPU."""
    cache: dict = {}
    monkeypatch.setattr(nnue, "_NNUE_CACHE", cache)
    active_model = MagicMock()
    cache[("square8", 2, "default", "cpu")] = active_model

    monkeypatch.setattr(app_main, "ADMIN_API_KEY", "test-reload-key")
    client = TestClient(app_main.app)

    response = client.post(
        "/ai/reload_models",
        headers={"X-Admin-Key": "test-reload-key"},
    )

    assert response.status_code == 200
    assert len(cache) == 0
    active_model.cpu.assert_not_called()


def test_load_nnue_model_evicts_cached_entry_when_checkpoint_revoked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Revoking or deleting a checkpoint must evict its stale entry from _NNUE_CACHE."""
    cache: dict = {}
    monkeypatch.setattr(nnue, "_NNUE_CACHE", cache)

    ckpt = tmp_path / "nnue_square8_2p.pt"
    ckpt.write_bytes(b"dummy-weights")
    Path(f"{ckpt}.sha256").write_text("0" * 64 + "  nnue_square8_2p.pt\n", encoding="utf-8")

    monkeypatch.setattr(nnue, "get_nnue_model_path", lambda *_a, **_kw: ckpt)

    key = (BoardType.SQUARE8.value, 2, "revoked", "cpu")
    stale = MagicMock()
    stale.loaded_checkpoint_path = str(ckpt)
    stale.loaded_checkpoint_sha256 = "old-digest"
    cache[key] = stale

    loaded = nnue.load_nnue_model(
        BoardType.SQUARE8,
        num_players=2,
        model_id="revoked",
        device="cpu",
        allow_fresh=False,
    )

    assert loaded is None
    assert key not in cache
