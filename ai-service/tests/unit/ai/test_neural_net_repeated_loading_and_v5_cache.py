"""Regression tests for NeuralNetAI repeated checkpoint loading and V5-heavy model caching."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from app.ai import (
    _neural_net_legacy as legacy_nn,
    model_cache,
)
from app.ai.neural_net import NeuralNetAI, v5_heavy
from app.ai.neural_net.square_architectures import RingRiftCNN_v2
from app.models import AIConfig, BoardType
from app.training.model_versioning import save_model_checkpoint
from app.utils import torch_utils


class _MiniV5Heavy(nn.Module):
    """Minimal module matching the state-dict/attribute contract of HexNeuralNet_v5_Heavy."""

    def __init__(self, in_channels: int = 64, num_players: int = 2, num_heuristics: int = 21) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 4, kernel_size=1)
        self.value_fc3 = nn.Linear(4, num_players)
        self.heuristic_encoder = nn.Module()
        self.heuristic_encoder.encoder = nn.Sequential(nn.Linear(num_heuristics, 4))


@pytest.fixture
def isolated_model_cache():
    ref = model_cache.get_cache_ref()
    saved = dict(ref)
    model_cache.clear_model_cache()
    legacy_nn._runtime_feature_version.cache_clear()
    if hasattr(legacy_nn, "_cached_inferred_model_version"):
        legacy_nn._cached_inferred_model_version.cache_clear()
    try:
        yield ref
    finally:
        model_cache.clear_model_cache()
        ref.update(saved)


def test_warm_v2_neural_net_init_does_not_reload_checkpoint_from_disk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_model_cache,
) -> None:
    """Warm _MODEL_CACHE hits (e.g. repeated /ai/review or new /ai/move games) must not call torch.load."""
    net = RingRiftCNN_v2(
        board_size=8,
        in_channels=14,
        global_features=20,
        history_length=3,
        num_players=2,
        num_res_blocks=1,
        num_filters=8,
    )
    ckpt = tmp_path / "canonical_square8_2p.pth"
    save_model_checkpoint(net, str(ckpt))

    cfg = AIConfig(difficulty=8, num_players=2, nn_model_id=str(ckpt), allow_fresh_weights=False)
    first = NeuralNetAI(1, cfg, board_type=BoardType.SQUARE8, num_players=2)
    assert first.model is not None

    load_calls: list[str] = []
    real_torch_load = torch.load
    real_safe_load = torch_utils.safe_load_checkpoint

    def _spy_torch_load(path, *args, **kwargs):
        load_calls.append(f"torch.load:{path}")
        return real_torch_load(path, *args, **kwargs)

    def _spy_safe_load(path, *args, **kwargs):
        load_calls.append(f"safe_load:{path}")
        return real_safe_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_torch_load)
    monkeypatch.setattr(torch_utils, "safe_load_checkpoint", _spy_safe_load)
    monkeypatch.setattr(legacy_nn, "safe_load_checkpoint", _spy_safe_load)

    second = NeuralNetAI(1, cfg, board_type=BoardType.SQUARE8, num_players=2)

    assert load_calls == [], f"Warm cache hit unexpectedly reloaded checkpoint from disk: {load_calls}"
    assert second.model is first.model
    assert second.loaded_checkpoint_sha256 == first.loaded_checkpoint_sha256
    assert second.loaded_checkpoint_path == first.loaded_checkpoint_path


def test_infer_model_version_invalidates_when_checkpoint_content_changes(
    tmp_path: Path,
    isolated_model_cache,
) -> None:
    """Content-addressed architecture inference must detect when a file is replaced with a new model."""
    ckpt = tmp_path / "alias.pth"
    torch.save({"_versioning_metadata": {"model_class": "RingRiftCNN_v2"}}, ckpt)

    nn_ai = NeuralNetAI.__new__(NeuralNetAI)
    nn_ai.config = AIConfig(difficulty=8, nn_model_id=str(ckpt))
    nn_ai._base_dir = str(tmp_path)

    assert nn_ai._infer_model_version_from_checkpoint(str(ckpt)) is None

    # Replace checkpoint bytes at the same path with a v5-heavy checkpoint.
    torch.save({"_versioning_metadata": {"model_class": "HexNeuralNet_v5_Heavy"}}, ckpt)
    assert nn_ai._infer_model_version_from_checkpoint(str(ckpt)) == "v5-heavy"


def test_v5_heavy_model_caches_in_model_cache_and_loads_once_on_cold_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_model_cache,
) -> None:
    """V5-heavy init must load once on cold start, share _MODEL_CACHE on warm init, and clear on reload."""
    proto = _MiniV5Heavy(in_channels=64, num_players=2, num_heuristics=21)
    ckpt = tmp_path / "canonical_hex8_2p.pth"
    torch.save(
        {
            "model_state_dict": proto.state_dict(),
            "_versioning_metadata": {
                "model_class": "HexNeuralNet_v5_Heavy",
                "config": {"num_players": 2, "feature_version": 4},
                "training_info": {"per_player_value_heads": True},
            },
        },
        ckpt,
    )

    monkeypatch.setattr(
        v5_heavy,
        "create_v5_heavy_model",
        lambda **kw: _MiniV5Heavy(
            in_channels=kw["in_channels"],
            num_players=kw["num_players"],
            num_heuristics=kw["num_heuristics"],
        ),
    )

    safe_loads: list[str] = []
    real_safe_load = torch_utils.safe_load_checkpoint

    def _spy_safe_load(path, *args, **kwargs):
        safe_loads.append(str(path))
        return real_safe_load(path, *args, **kwargs)

    monkeypatch.setattr(torch_utils, "safe_load_checkpoint", _spy_safe_load)
    monkeypatch.setattr(legacy_nn, "safe_load_checkpoint", _spy_safe_load)

    cfg = AIConfig(
        difficulty=8,
        num_players=2,
        nn_model_id=str(ckpt),
        nn_model_version="v5-heavy",
        allow_fresh_weights=False,
    )
    first = NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)
    assert len(safe_loads) == 1, f"Expected 1 cold load for v5-heavy, got {len(safe_loads)}"
    assert first.feature_version == 4
    assert first.per_player_value_heads_trained is True
    assert first._hex_encoder is not None
    assert model_cache.get_cached_model_count() == 1

    # Second init (without nn_model_version, mirroring live /ai/move and /ai/review) must hit cache
    # with zero safe_load_checkpoint calls and share the exact model instance.
    safe_loads.clear()
    auto_cfg = AIConfig(difficulty=8, num_players=2, nn_model_id=str(ckpt), allow_fresh_weights=False)
    second = NeuralNetAI(1, auto_cfg, board_type=BoardType.HEX8, num_players=2)
    third = NeuralNetAI(1, auto_cfg, board_type=BoardType.HEX8, num_players=2)

    assert safe_loads == [], f"Warm v5-heavy init unexpectedly reloaded checkpoint: {safe_loads}"
    assert second.model is first.model
    assert third.model is first.model
    assert second.loaded_checkpoint_sha256 == first.loaded_checkpoint_sha256
    assert second.feature_version == 4
    assert second.per_player_value_heads_trained is True
    assert second._hex_encoder is not None

    # /ai/reload_models clears _MODEL_CACHE, forcing a fresh reload next time.
    model_cache.clear_model_cache()
    assert model_cache.get_cached_model_count() == 0
    fourth = NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)
    assert len(safe_loads) == 1
    assert fourth.model is not first.model
