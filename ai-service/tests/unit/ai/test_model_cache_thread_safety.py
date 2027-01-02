"""Thread-safety regressions for NeuralNetAI's shared _MODEL_CACHE access."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import torch.nn as nn

from app.ai import (
    _neural_net_legacy as legacy_nn,
    model_cache,
)
from app.models import AIConfig, BoardType


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(2, 1)


def _make_stub_ai(checkpoint_path: Path) -> legacy_nn.NeuralNetAI:
    ai = object.__new__(legacy_nn.NeuralNetAI)
    ai.config = AIConfig(
        difficulty=6,
        use_neural_net=True,
        nn_model_id=str(checkpoint_path),
        allow_fresh_weights=False,
    )
    ai.device = "cpu"
    ai.architecture_type = "v2"
    ai.model = None
    ai._initialized_board_type = None
    ai._hex_encoder = None
    ai.history_length = 3
    ai.feature_version = 1
    ai._network_feature_version = None
    ai._fp16_failed = False
    ai.loaded_checkpoint_path = None
    ai.loaded_checkpoint_sha256 = None
    ai.loaded_checkpoint_signature = None
    ai._base_dir = str(checkpoint_path.parent)
    ai._resolve_model_path = lambda _bt, _np=None: str(checkpoint_path)  # type: ignore[method-assign]
    ai._infer_model_version_from_checkpoint = lambda _p=None: None  # type: ignore[method-assign]
    return ai


@pytest.fixture
def isolated_model_cache():
    ref = model_cache.get_cache_ref()
    saved = dict(ref)
    model_cache.clear_model_cache()
    yield ref
    model_cache.clear_model_cache()
    ref.update(saved)


def test_cache_hit_does_not_resurrect_entry_after_clear_model_cache(
    monkeypatch,
    tmp_path,
    isolated_model_cache,
) -> None:
    """A concurrent /ai/reload_models clear must not be undone by a cache-hit timestamp update."""
    ckpt = tmp_path / "canonical_square8_2p.pth"
    ckpt.write_bytes(b"synthetic-checkpoint-bytes")
    digest = "a" * 64
    model = _DummyModel()
    cache_key = ("v2", "cpu", str(ckpt), digest, BoardType.SQUARE8.value)
    isolated_model_cache[cache_key] = (model, 100.0, 100.0)

    monkeypatch.setattr(legacy_nn, "_runtime_digest", lambda _path: digest)

    ai = _make_stub_ai(ckpt)
    orig_record = ai._record_loaded_checkpoint

    def record_while_reloading(path: str, sha: str | None) -> None:
        # Simulate POST /ai/reload_models clearing the cache concurrently.
        model_cache.clear_model_cache()
        orig_record(path, sha)

    monkeypatch.setattr(ai, "_record_loaded_checkpoint", record_while_reloading)

    ai._ensure_model_initialized(BoardType.SQUARE8, num_players=2)

    assert ai.model is model
    assert model_cache.get_cached_model_count() == 0


def test_neural_net_cache_hit_respects_model_cache_lock(
    monkeypatch,
    tmp_path,
    isolated_model_cache,
) -> None:
    """NeuralNetAI cache lookup must synchronize on _MODEL_CACHE_LOCK."""
    ckpt = tmp_path / "canonical_square8_2p.pth"
    ckpt.write_bytes(b"synthetic-checkpoint-bytes")
    digest = "b" * 64
    model = _DummyModel()
    cache_key = ("v2", "cpu", str(ckpt), digest, BoardType.SQUARE8.value)
    isolated_model_cache[cache_key] = (model, 100.0, 100.0)

    monkeypatch.setattr(legacy_nn, "_runtime_digest", lambda _path: digest)
    monkeypatch.setattr(legacy_nn, "_runtime_feature_version", lambda _p, _d: 1)

    ai = _make_stub_ai(ckpt)
    lock_acquired = threading.Event()
    release_lock = threading.Event()
    init_done = threading.Event()
    errors: list[Exception] = []

    def hold_lock() -> None:
        with model_cache._MODEL_CACHE_LOCK:
            lock_acquired.set()
            release_lock.wait(timeout=5.0)

    def run_init() -> None:
        try:
            ai._ensure_model_initialized(BoardType.SQUARE8, num_players=2)
        except Exception as exc:  # noqa: BLE001 - captured for test assertion
            errors.append(exc)
        finally:
            init_done.set()

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert lock_acquired.wait(timeout=2.0)
    try:
        worker = threading.Thread(target=run_init)
        worker.start()
        # While another thread holds _MODEL_CACHE_LOCK (e.g. evict_stale_models / clear_model_cache),
        # _ensure_model_initialized must block instead of reading/mutating _MODEL_CACHE unlocked.
        completed_while_locked = init_done.wait(timeout=0.15)
        release_lock.set()
        worker.join(timeout=5.0)
    finally:
        release_lock.set()
        holder.join(timeout=5.0)

    assert not errors
    assert not completed_while_locked
    assert ai.model is model
    assert isolated_model_cache[cache_key][2] > 100.0


def test_put_and_get_cached_model_helpers_preserve_created_at_and_refresh_lru(
    isolated_model_cache,
) -> None:
    model = _DummyModel()
    key = ("v2", "cpu", "/synthetic/model.pth", "c" * 64, "square8")

    assert model_cache.get_cached_model(key) is None
    assert model_cache.put_cached_model(key, model) == 1
    created_at, first_access = isolated_model_cache[key][1], isolated_model_cache[key][2]

    time.sleep(0.01)
    assert model_cache.get_cached_model(key) is model
    assert isolated_model_cache[key][1] == created_at
    assert isolated_model_cache[key][2] >= first_access


def test_put_cached_model_enforces_max_size_and_keeps_inserted_entry(
    monkeypatch: pytest.MonkeyPatch,
    isolated_model_cache,
) -> None:
    """put_cached_model must enforce MODEL_CACHE_MAX_SIZE even for callers like V5-heavy."""
    monkeypatch.setattr(model_cache, "MODEL_CACHE_MAX_SIZE", 2)
    monkeypatch.setattr(model_cache.time, "time", lambda: 1000.0)

    k1 = ("v5-heavy", "cpu", "/m1.pth", "1" * 64, "hex8")
    k2 = ("v5-heavy", "cpu", "/m2.pth", "2" * 64, "hex8")
    k3 = ("v5-heavy", "cpu", "/m3.pth", "3" * 64, "hex8")

    assert model_cache.put_cached_model(k1, _DummyModel()) == 1
    assert model_cache.put_cached_model(k2, _DummyModel()) == 2
    size_after = model_cache.put_cached_model(k3, _DummyModel())

    assert size_after == 2
    assert model_cache.get_cached_model_count() == 2
    assert k3 in isolated_model_cache


def test_set_tournament_mode_shrink_evicts_excess_models(
    monkeypatch: pytest.MonkeyPatch,
    isolated_model_cache,
) -> None:
    """Shrinking MODEL_CACHE_MAX_SIZE via set_tournament_mode must evict excess cached models."""
    saved_max = model_cache.MODEL_CACHE_MAX_SIZE
    try:
        model_cache.set_tournament_mode(True, max_models=4)
        for idx in range(4):
            key = ("v2", "cpu", f"/m{idx}.pth", str(idx) * 64, "square8")
            model_cache.put_cached_model(key, _DummyModel())
        assert model_cache.get_cached_model_count() == 4

        model_cache.set_tournament_mode(True, max_models=2)
        assert model_cache.get_cached_model_count() == 2
    finally:
        monkeypatch.setattr(model_cache, "MODEL_CACHE_MAX_SIZE", saved_max)


def test_set_tournament_mode_rejects_bool_max_models() -> None:
    """Boolean max_models must be rejected instead of silently setting cap to 1."""
    with pytest.raises(ValueError, match="max_models"):
        model_cache.set_tournament_mode(True, max_models=True)
