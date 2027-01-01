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
from app.ai.mcts_tree import _move_key
from app.ai.neural_net import NeuralNetAI, v5_heavy
from app.ai.neural_net.square_architectures import RingRiftCNN_v2
from app.ai.policy_only_ai import PolicyOnlyAI
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state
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


def _make_small_v2_checkpoint(path: Path, seed: int) -> None:
    torch.manual_seed(seed)
    net = RingRiftCNN_v2(
        board_size=8,
        in_channels=14,
        global_features=20,
        history_length=3,
        num_players=2,
        num_res_blocks=1,
        num_filters=8,
    )
    save_model_checkpoint(net, str(path))


def _make_small_v5_heavy_factory(orig_factory):
    def _small_factory(**kw):
        kw.setdefault("num_filters", 16)
        kw.setdefault("num_se_blocks", 1)
        kw.setdefault("num_attention_blocks", 1)
        kw.setdefault("se_reduction", 4)
        kw.setdefault("num_attention_heads", 2)
        return orig_factory(**kw)

    return _small_factory


def _make_small_v5_heavy_checkpoint(path: Path, seed: int) -> None:
    torch.manual_seed(seed)
    net = v5_heavy.create_v5_heavy_model(
        board_type="hex8",
        num_players=2,
        in_channels=64,
        num_heuristics=21,
        num_filters=16,
        num_se_blocks=1,
        num_attention_blocks=1,
        se_reduction=4,
        num_attention_heads=2,
        dropout=0.0,
    )
    torch.save(
        {
            "model_state_dict": net.state_dict(),
            "_versioning_metadata": {
                "model_class": "HexNeuralNet_v5_Heavy",
                "config": {"num_players": 2, "feature_version": 2},
                "training_info": {"per_player_value_heads": False},
            },
        },
        path,
    )


@pytest.mark.parametrize("kind", ["v2", "v5-heavy"])
def test_shared_cached_network_stays_unchanged_across_players(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_model_cache,
    kind: str,
) -> None:
    """Two players sharing a cached network must not mutate weights, buffers, eval mode, or each other."""
    if kind == "v2":
        board = BoardType.SQUARE8
        ckpt = tmp_path / "canonical_square8_2p.pth"
        _make_small_v2_checkpoint(ckpt, seed=11)
    else:
        board = BoardType.HEX8
        ckpt = tmp_path / "canonical_hex8_2p.pth"
        _make_small_v5_heavy_checkpoint(ckpt, seed=11)
        monkeypatch.setattr(
            v5_heavy,
            "create_v5_heavy_model",
            _make_small_v5_heavy_factory(v5_heavy.create_v5_heavy_model),
        )

    cfg = AIConfig(difficulty=8, num_players=2, nn_model_id=str(ckpt), allow_fresh_weights=False)
    p1 = NeuralNetAI(1, cfg, board_type=board, num_players=2)
    p2 = NeuralNetAI(2, cfg, board_type=board, num_players=2)

    assert p1.model is p2.model
    assert p1.model.training is False
    before = {name: tensor.detach().clone() for name, tensor in p1.model.state_dict().items()}

    state = create_initial_state(board_type=board, num_players=2)
    v1, pol1 = p1.evaluate_batch([state])
    v2, pol2 = p2.evaluate_batch([state])

    assert len(v1) == 1 and len(v2) == 1
    assert pol1.shape == pol2.shape
    assert p1.model is p2.model
    assert p1.model.training is False
    after = p1.model.state_dict()
    assert set(after.keys()) == set(before.keys())
    for name, orig_tensor in before.items():
        assert torch.equal(after[name], orig_tensor), f"Shared parameter/buffer {name} mutated"
    assert p1.player_number == 1 and p2.player_number == 2


@pytest.mark.parametrize("kind", ["v2", "v5-heavy"])
def test_replaced_checkpoint_at_same_path_reloads_new_weights(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_model_cache,
    kind: str,
) -> None:
    """Overwriting a checkpoint under the same filename must invalidate caches and load the new weights."""
    if kind == "v2":
        board = BoardType.SQUARE8
        ckpt = tmp_path / "canonical_square8_2p.pth"
        _make_small_v2_checkpoint(ckpt, seed=101)
    else:
        board = BoardType.HEX8
        ckpt = tmp_path / "canonical_hex8_2p.pth"
        _make_small_v5_heavy_checkpoint(ckpt, seed=101)
        monkeypatch.setattr(
            v5_heavy,
            "create_v5_heavy_model",
            _make_small_v5_heavy_factory(v5_heavy.create_v5_heavy_model),
        )

    cfg = AIConfig(difficulty=8, num_players=2, nn_model_id=str(ckpt), allow_fresh_weights=False)
    before_ai = NeuralNetAI(1, cfg, board_type=board, num_players=2)
    before_conv1 = before_ai.model.conv1.weight.detach().clone()

    # Overwrite the exact same file path with different weights.
    if kind == "v2":
        _make_small_v2_checkpoint(ckpt, seed=202)
    else:
        _make_small_v5_heavy_checkpoint(ckpt, seed=202)

    after_ai = NeuralNetAI(1, cfg, board_type=board, num_players=2)
    after_conv1 = after_ai.model.conv1.weight.detach().clone()

    assert after_ai.model is not before_ai.model
    assert after_ai.loaded_checkpoint_sha256 != before_ai.loaded_checkpoint_sha256
    assert not torch.equal(before_conv1, after_conv1)


@pytest.mark.parametrize("kind", ["v2", "v5-heavy"])
def test_cached_and_cold_players_pick_identical_moves_for_same_seed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_model_cache,
    kind: str,
) -> None:
    """Warm cache hits must produce the exact same move as a cold load for the same RNG seed."""
    if kind == "v2":
        board = BoardType.SQUARE8
        ckpt = tmp_path / "canonical_square8_2p.pth"
        _make_small_v2_checkpoint(ckpt, seed=303)
    else:
        board = BoardType.HEX8
        ckpt = tmp_path / "canonical_hex8_2p.pth"
        _make_small_v5_heavy_checkpoint(ckpt, seed=303)
        monkeypatch.setattr(
            v5_heavy,
            "create_v5_heavy_model",
            _make_small_v5_heavy_factory(v5_heavy.create_v5_heavy_model),
        )

    state = create_initial_state(board_type=board, num_players=2)
    cfg = AIConfig(
        difficulty=8,
        randomness=0.2,
        rngSeed=12345,
        num_players=2,
        use_neural_net=True,
        nn_model_id=str(ckpt),
        allow_fresh_weights=False,
    )

    # Cold player populates _MODEL_CACHE.
    cold_ai = PolicyOnlyAI(1, cfg, board_type=board)
    cold_vals, cold_pol = cold_ai.neural_net.evaluate_batch([state])
    cold_move = cold_ai.select_move(state)
    assert cold_move is not None

    # Warm player must hit _MODEL_CACHE with zero disk loads and choose the exact same move.
    warm_loads: list[str] = []
    real_torch_load = torch.load
    real_safe_load = torch_utils.safe_load_checkpoint
    monkeypatch.setattr(
        torch, "load", lambda p, *a, **kw: (warm_loads.append(str(p)), real_torch_load(p, *a, **kw))[1]
    )
    monkeypatch.setattr(
        torch_utils,
        "safe_load_checkpoint",
        lambda p, *a, **kw: (warm_loads.append(str(p)), real_safe_load(p, *a, **kw))[1],
    )
    monkeypatch.setattr(
        legacy_nn,
        "safe_load_checkpoint",
        lambda p, *a, **kw: (warm_loads.append(str(p)), real_safe_load(p, *a, **kw))[1],
    )

    warm_ai = PolicyOnlyAI(1, cfg, board_type=board)
    warm_vals, warm_pol = warm_ai.neural_net.evaluate_batch([state])
    warm_move = warm_ai.select_move(state)

    assert warm_move is not None
    assert warm_loads == [], f"Warm PolicyOnlyAI unexpectedly reloaded checkpoint: {warm_loads}"
    assert warm_ai.neural_net.model is cold_ai.neural_net.model
    assert warm_vals == cold_vals
    assert (warm_pol == cold_pol).all()
    assert _move_key(warm_move) == _move_key(cold_move)


def test_transient_read_error_not_cached_for_version_inference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_model_cache,
) -> None:
    """A transient torch.load error during version inference must not poison the cache."""
    ckpt = tmp_path / "canonical_hex8_2p.pth"
    _make_small_v5_heavy_checkpoint(ckpt, seed=404)
    monkeypatch.setattr(
        v5_heavy,
        "create_v5_heavy_model",
        _make_small_v5_heavy_factory(v5_heavy.create_v5_heavy_model),
    )

    cfg = AIConfig(
        difficulty=8,
        randomness=0.0,
        rngSeed=7,
        num_players=2,
        use_neural_net=True,
        nn_model_id=str(ckpt),
        allow_fresh_weights=False,
    )

    # First read fails with a transient OS error; subsequent reads succeed.
    real_torch_load = torch.load
    attempts = {"count": 0}

    def flaky_torch_load(path, *args, **kwargs):
        if Path(str(path)).resolve() == ckpt.resolve():
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise OSError("simulated transient disk error")
        return real_torch_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", flaky_torch_load)

    probe = NeuralNetAI.__new__(NeuralNetAI)
    probe.config = cfg
    probe._base_dir = str(tmp_path)

    # First read fails -> best-effort returns None, must NOT cache that failure.
    assert probe._infer_model_version_from_checkpoint(str(ckpt)) is None
    assert attempts["count"] == 1

    # Second read succeeds -> recovers "v5-heavy" and loads the real model.
    assert probe._infer_model_version_from_checkpoint(str(ckpt)) == "v5-heavy"
    assert attempts["count"] == 2

    # Real NeuralNetAI now loads cleanly as HexNeuralNet_v5_Heavy without extra inference reads.
    ai = NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)
    assert ai.model is not None
    assert type(ai.model).__name__ == "HexNeuralNet_v5_Heavy"
    # 1 failed inference + 1 recovered inference + 1 weight load via safe_load_checkpoint
    assert attempts["count"] == 3

    # Subsequent warm player reuses both the version cache and _MODEL_CACHE with 0 disk loads.
    warm_ai = NeuralNetAI(2, cfg, board_type=BoardType.HEX8, num_players=2)
    assert warm_ai.model is ai.model
    assert attempts["count"] == 3

