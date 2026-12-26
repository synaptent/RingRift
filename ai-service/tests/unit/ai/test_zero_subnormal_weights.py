"""Weights too small to matter become zero when a network is loaded for play."""

import torch
from torch import nn

from app.ai.feature_versions import load_network_weights, zero_subnormal_weights

SMALLEST_NORMAL = torch.finfo(torch.float32).tiny


def _network() -> nn.Module:
    return nn.Sequential(nn.Conv2d(2, 3, 3), nn.BatchNorm2d(3), nn.Flatten(), nn.Linear(3, 2))


def _weights_with_tiny_numbers() -> dict[str, torch.Tensor]:
    weights = {name: value.clone() for name, value in _network().state_dict().items()}
    weights["0.weight"][1] = 1e-40
    weights["0.weight"][2, 0, 0, 0] = -1e-42
    weights["1.running_mean"][0] = 1e-39
    return weights


def test_loading_sets_only_subnormal_weights_to_zero():
    weights = _weights_with_tiny_numbers()
    weights["0.weight"][0, 0, 0, 0] = SMALLEST_NORMAL
    weights["0.weight"][0, 0, 0, 1] = -SMALLEST_NORMAL
    before = {name: value.clone() for name, value in weights.items()}
    network = _network()

    result = load_network_weights(network, weights)

    assert not result.missing_keys and not result.unexpected_keys
    for name, loaded in network.state_dict().items():
        expected = before[name].clone()
        if expected.is_floating_point():
            expected[expected.abs() < SMALLEST_NORMAL] = 0.0
        assert torch.equal(loaded, expected), name
    assert not network.state_dict()["0.weight"][1].any()
    assert network.state_dict()["1.running_mean"][0] == 0
    # The weights that were read from the file stay as they were
    assert all(torch.equal(weights[name], before[name]) for name in weights)


def test_the_answers_of_the_network_stay_the_same():
    weights = _weights_with_tiny_numbers()
    original, loaded = _network(), _network()
    original.load_state_dict(weights)
    load_network_weights(loaded, weights)
    original.eval()
    loaded.eval()
    position = torch.randn(4, 2, 3, 3)

    with torch.no_grad():
        assert torch.allclose(original(position), loaded(position), rtol=0, atol=1e-30)


def test_count_and_ordinary_networks():
    network = _network()
    before = {name: value.clone() for name, value in network.state_dict().items()}
    assert zero_subnormal_weights(network) == 0
    assert all(torch.equal(value, before[name]) for name, value in network.state_dict().items())

    network.load_state_dict(_weights_with_tiny_numbers())
    assert zero_subnormal_weights(network) == 18 + 1 + 1
    assert zero_subnormal_weights(network) == 0
