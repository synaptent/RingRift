"""Evicting a cached network must not move it off its device.

Cached AI instances in running games keep using the network after it
leaves the cache. evict_stale_models and clear_model_cache used to call
.cpu() on it, so on MPS/CUDA the next evaluation failed ("expected on
mps") and the game fell back to the heuristic.
"""

import time

import pytest
import torch.nn as nn

from app.ai import model_cache


class _Tracked(nn.Linear):
    def __init__(self):
        super().__init__(2, 1)
        self.moved = False

    def cpu(self):  # noqa: D102 - records the call
        self.moved = True
        return super().cpu()


@pytest.fixture
def cache(monkeypatch):
    ref = model_cache.get_cache_ref()
    saved = dict(ref)
    ref.clear()
    monkeypatch.setattr(model_cache, "MODEL_CACHE_MAX_SIZE", 3)
    yield ref
    ref.clear()
    ref.update(saved)


def _fill(cache, n, last_access):
    models = []
    for i in range(n):
        m = _Tracked()
        cache[("arch", "mps", f"m{i}", None, "sq8")] = (m, last_access, last_access + i)
        models.append(m)
    return models


def test_lru_eviction_leaves_models_on_their_device(cache):
    models = _fill(cache, 5, time.time())
    assert model_cache.evict_stale_models() == 2
    assert len(cache) == 3
    assert not any(m.moved for m in models)


def test_ttl_eviction_leaves_models_on_their_device(cache):
    models = _fill(cache, 2, time.time() - model_cache.MODEL_CACHE_TTL_SECONDS - 60)
    assert model_cache.evict_stale_models() == 2
    assert not any(m.moved for m in models)


def test_clear_leaves_models_on_their_device(cache):
    models = _fill(cache, 2, time.time())
    model_cache.clear_model_cache()
    assert len(cache) == 0
    assert not any(m.moved for m in models)
