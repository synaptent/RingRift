"""Regression tests for NeuralNetAI V3/V4 model caching and single-read checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from app.ai import (
    _neural_net_legacy as legacy_nn,
    model_cache,
)
from app.ai.mcts_tree import _move_key
from app.ai.neural_net import NeuralNetAI, hex_architectures
from app.ai.policy_only_ai import PolicyOnlyAI
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state
from app.utils import torch_utils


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


@pytest.fixture
def small_v3_v4_architectures(monkeypatch: pytest.MonkeyPatch):
    """Use compact real HexNeuralNet_v3/v3_Flat/v4 backbones so tests run real forward passes quickly."""
    orig_v3 = hex_architectures.HexNeuralNet_v3
    orig_v3_flat = hex_architectures.HexNeuralNet_v3_Flat
    orig_v4 = hex_architectures.HexNeuralNet_v4

    def _make_v3(*args, **kwargs):
        kwargs.setdefault("num_res_blocks", 1)
        kwargs.setdefault("num_filters", 16)
        return orig_v3(*args, **kwargs)

    def _make_v3_flat(*args, **kwargs):
        kwargs.setdefault("num_res_blocks", 1)
        kwargs.setdefault("num_filters", 16)
        return orig_v3_flat(*args, **kwargs)

    def _make_v4(*args, **kwargs):
        kwargs.setdefault("num_res_blocks", 1)
        kwargs.setdefault("num_filters", 16)
        return orig_v4(*args, **kwargs)

    monkeypatch.setattr(hex_architectures, "HexNeuralNet_v3", _make_v3)
    monkeypatch.setattr(hex_architectures, "HexNeuralNet_v3_Flat", _make_v3_flat)
    monkeypatch.setattr(hex_architectures, "HexNeuralNet_v4", _make_v4)
    return _make_v3, _make_v3_flat, _make_v4


def _save_v3_checkpoint(
    path: Path,
    factory,
    *,
    flat: bool,
    bias_value: float = 0.25,
    feature_version: int = 2,
) -> Path:
    torch.manual_seed(0)
    if flat:
        model = factory(in_channels=64, board_size=9, num_players=2, hex_radius=4)
    else:
        model = factory(in_channels=64, board_size=9, num_players=2, hex_radius=4, max_distance=8)
    state = model.state_dict()
    for key in state:
        if key.endswith("bias") and state[key].is_floating_point():
            state[key] = state[key].clone().fill_(bias_value)
            break
    torch.save(
        {
            "model_state_dict": state,
            "_versioning_metadata": {
                "model_class": "HexNeuralNet_v3_Flat" if flat else "HexNeuralNet_v3",
                "config": {"num_players": 2, "feature_version": feature_version},
                "training_info": {"per_player_value_heads": True},
            },
        },
        path,
    )
    return path


def _save_v4_checkpoint(
    path: Path,
    factory,
    *,
    bias_value: float = 0.25,
    feature_version: int = 2,
) -> Path:
    torch.manual_seed(0)
    model = factory(in_channels=64, board_size=9, num_players=2, hex_radius=4, max_distance=8)
    state = model.state_dict()
    for key in state:
        if key.endswith("bias") and state[key].is_floating_point():
            state[key] = state[key].clone().fill_(bias_value)
            break
    torch.save(
        {
            "model_state_dict": state,
            "_versioning_metadata": {
                "model_class": "HexNeuralNet_v4",
                "config": {"num_players": 2, "feature_version": feature_version},
                "training_info": {"per_player_value_heads": True},
            },
        },
        path,
    )
    return path


@pytest.mark.parametrize("flat", [False, True], ids=["v3_spatial", "v3_flat"])
def test_v3_models_cache_in_model_cache_and_clear_on_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_model_cache,
    small_v3_v4_architectures,
    flat: bool,
) -> None:
    make_v3, make_v3_flat, _ = small_v3_v4_architectures
    ckpt = _save_v3_checkpoint(
        tmp_path / f"hex8_v3_{'flat' if flat else 'spatial'}.pth",
        make_v3_flat if flat else make_v3,
        flat=flat,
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
        nn_model_version="v3",
        allow_fresh_weights=False,
    )
    first = NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)
    assert len(safe_loads) == 1
    assert model_cache.get_cached_model_count() == 1
    assert first.per_player_value_heads_trained is True

    second = NeuralNetAI(2, cfg, board_type=BoardType.HEX8, num_players=2)
    assert len(safe_loads) == 1, f"Warm V3 init reloaded from disk: {safe_loads}"
    assert second.model is first.model
    assert second.loaded_checkpoint_sha256 == first.loaded_checkpoint_sha256
    assert second.loaded_checkpoint_path == first.loaded_checkpoint_path
    assert second.per_player_value_heads_trained is True
    assert second._hex_encoder is not None

    state = create_initial_state(BoardType.HEX8, 2)
    v1, p1 = first.evaluate_batch([state])
    v2, p2 = second.evaluate_batch([state])
    assert np.allclose(v1, v2)
    assert np.allclose(p1, p2)

    model_cache.clear_model_cache()
    assert model_cache.get_cached_model_count() == 0
    third = NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)
    assert len(safe_loads) == 2
    assert third.model is not first.model


def test_v4_model_loads_once_on_cold_start_and_shares_model_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_model_cache,
    small_v3_v4_architectures,
) -> None:
    _, _, make_v4 = small_v3_v4_architectures
    ckpt = _save_v4_checkpoint(tmp_path / "hex8_v4.pth", make_v4)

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
        nn_model_version="v4",
        allow_fresh_weights=False,
    )
    first = NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)
    # V4 previously called _inspect_runtime_checkpoint_contract AND safe_load_checkpoint (2 loads).
    assert len(safe_loads) == 1, f"Cold V4 init loaded checkpoint {len(safe_loads)} times"
    assert model_cache.get_cached_model_count() == 1
    assert first.per_player_value_heads_trained is True

    second = NeuralNetAI(2, cfg, board_type=BoardType.HEX8, num_players=2)
    assert len(safe_loads) == 1, f"Warm V4 init reloaded from disk: {safe_loads}"
    assert second.model is first.model
    assert second.loaded_checkpoint_sha256 == first.loaded_checkpoint_sha256
    assert second.loaded_checkpoint_path == first.loaded_checkpoint_path
    assert second.per_player_value_heads_trained is True

    state = create_initial_state(BoardType.HEX8, 2)
    v1, p1 = first.evaluate_batch([state])
    v2, p2 = second.evaluate_batch([state])
    assert np.allclose(v1, v2)
    assert np.allclose(p1, p2)

    model_cache.clear_model_cache()
    third = NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)
    assert len(safe_loads) == 2
    assert third.model is not first.model


@pytest.mark.parametrize("version", ["v3", "v4"])
def test_v3_and_v4_same_path_replacement_reloads_fresh_weights(
    tmp_path: Path,
    isolated_model_cache,
    small_v3_v4_architectures,
    version: str,
) -> None:
    _, make_v3_flat, make_v4 = small_v3_v4_architectures
    ckpt = tmp_path / f"replaced_{version}.pth"
    if version == "v3":
        _save_v3_checkpoint(ckpt, make_v3_flat, flat=True, bias_value=0.1)
    else:
        _save_v4_checkpoint(ckpt, make_v4, bias_value=0.1)

    cfg = AIConfig(
        difficulty=8,
        num_players=2,
        nn_model_id=str(ckpt),
        nn_model_version=version,
        allow_fresh_weights=False,
    )
    first = NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)
    first_sha = first.loaded_checkpoint_sha256

    if version == "v3":
        _save_v3_checkpoint(ckpt, make_v3_flat, flat=True, bias_value=-0.9)
    else:
        _save_v4_checkpoint(ckpt, make_v4, bias_value=-0.9)

    second = NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)
    assert second.model is not first.model
    assert second.loaded_checkpoint_sha256 != first_sha


@pytest.mark.parametrize("version", ["v3", "v4"])
def test_v3_and_v4_missing_checkpoint_fails_before_allocating_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_model_cache,
    version: str,
) -> None:
    constructed: list[str] = []

    def _forbid(*args, **kwargs):
        constructed.append(version)
        raise AssertionError("model should not be allocated when checkpoint is missing")

    monkeypatch.setattr(hex_architectures, "HexNeuralNet_v3", _forbid)
    monkeypatch.setattr(hex_architectures, "HexNeuralNet_v3_Flat", _forbid)
    monkeypatch.setattr(hex_architectures, "HexNeuralNet_v4", _forbid)

    cfg = AIConfig(
        difficulty=8,
        num_players=2,
        nn_model_id=str(tmp_path / f"missing_{version}.pth"),
        nn_model_version=version,
        allow_fresh_weights=False,
    )
    with pytest.raises(FileNotFoundError):
        NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)
    assert constructed == []


@pytest.mark.parametrize("version", ["v3", "v4"])
def test_v3_and_v4_shared_cached_network_unchanged_and_identical_moves(
    tmp_path: Path,
    isolated_model_cache,
    small_v3_v4_architectures,
    version: str,
) -> None:
    _, make_v3_flat, make_v4 = small_v3_v4_architectures
    ckpt = tmp_path / f"parity_{version}.pth"
    if version == "v3":
        _save_v3_checkpoint(ckpt, make_v3_flat, flat=True)
    else:
        _save_v4_checkpoint(ckpt, make_v4)

    cfg = AIConfig(
        difficulty=8,
        num_players=2,
        rng_seed=17,
        policy_temperature=0.01,
        nn_model_id=str(ckpt),
        nn_model_version=version,
        allow_fresh_weights=False,
    )
    state = create_initial_state(BoardType.HEX8, 2)

    cold = PolicyOnlyAI(1, cfg, board_type=BoardType.HEX8)
    assert cold.neural_net is not None and cold.neural_net.model is not None
    before_params = {k: v.detach().clone() for k, v in cold.neural_net.model.state_dict().items()}
    cold_move = cold.select_move(state)

    warm = PolicyOnlyAI(1, cfg, board_type=BoardType.HEX8)
    assert warm.neural_net is not None and warm.neural_net.model is cold.neural_net.model
    warm_move = warm.select_move(state)

    assert cold_move is not None and warm_move is not None
    assert _move_key(cold_move) == _move_key(warm_move)
    assert not warm.neural_net.model.training
    for key, orig in before_params.items():
        assert torch.equal(warm.neural_net.model.state_dict()[key], orig)


@pytest.mark.parametrize("version", ["v3", "v4"])
@pytest.mark.parametrize("modes", [("blank", "copies"), ("copies", "blank"), (None, None)])
def test_same_weights_preserve_each_search_input(
    tmp_path, isolated_model_cache, small_v3_v4_architectures, version, modes
):
    from collections import deque
    from concurrent.futures import Future

    from app.ai.async_nn_eval import _EvalRequest, _GlobalNNMicroBatcher

    _, flat, v4 = small_v3_v4_architectures
    path = tmp_path / f"hex8_{version}.pth"
    if version == "v3":
        _save_v3_checkpoint(path, flat, flat=True)
    else:
        _save_v4_checkpoint(path, v4)

    def network(mode):
        cfg = AIConfig(difficulty=8, num_players=2, nn_model_id=str(path),
                       nn_model_version=version, network_history=mode, allow_fresh_weights=False)
        return NeuralNetAI(1, cfg, board_type=BoardType.HEX8, num_players=2)

    a, b = map(network, modes)
    assert a.model is b.model
    state = create_initial_state(BoardType.HEX8, 2)
    seen = []
    def capture(module, inputs):
        seen.extend(frame.clone() for frame in inputs[0])
    handle = a.model.register_forward_pre_hook(capture)
    try:
        a.evaluate_batch([state])
        values, policy = b.evaluate_batch([state])
        requests = [_EvalRequest(net, [state], Future()) for net in (a, b)]
        # Hold both submissions before draining, with no queue timing assumptions.
        worker = object.__new__(_GlobalNNMicroBatcher)
        worker._max_batch_states = 256
        pending = deque(requests)
        worker._process_one_group(pending)
        batches = 1
        if pending:
            worker._process_one_group(pending)
            batches += 1
        assert not pending
        requests[0].future.result(timeout=1)
        actual, probs = requests[1].future.result(timeout=1)
        print(version, modes, "batches", batches, "input mismatches",
              int((seen[1] != seen[3]).sum()), "value delta", abs(values[0]-actual[0]),
              "max policy delta", float(np.max(np.abs(policy-probs))))
        assert torch.equal(seen[0], seen[2])
        assert torch.equal(seen[1], seen[3])
        assert np.allclose(actual, values, atol=1e-6)
        assert np.allclose(probs, policy, atol=1e-6)
        if modes == (None, None):
            assert batches == 1
    finally:
        handle.remove()
