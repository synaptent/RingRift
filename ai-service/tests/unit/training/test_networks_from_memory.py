"""Networks that are evaluated from memory during training get the inputs they were trained with."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import app.ai.policy_only_ai as policy_only_ai
from app.ai.neural_net import HexNeuralNet_v2, HexNeuralNet_v3, HexNeuralNet_v3_Flat, NeuralNetAI, RingRiftCNN_v2
from app.models import AIConfig, BoardType, GamePhase
from app.training.encoding import get_encoder_for_board_type
from app.training.game_gauntlet import _recorded_feature_version, create_neural_ai
from app.training.initial_state import create_initial_state

SMALL = {"num_res_blocks": 1, "num_filters": 16, "num_players": 2}
HEX_NETWORKS = {
    "v2": (HexNeuralNet_v2, {"policy_size": 4500}, BoardType.HEX8, "v2"),
    "v3": (HexNeuralNet_v3, {}, BoardType.HEX8, "v3"),
    "v3 flat": (HexNeuralNet_v3_Flat, {"policy_size": 4500}, BoardType.HEX8, "v3"),
    "v3 on the large board": (HexNeuralNet_v3, {}, BoardType.HEXAGONAL, "v3"),
}


@pytest.fixture(autouse=True)
def on_the_processor(monkeypatch):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")


def hex_network(kind, version):
    network_class, options, board, encoder = HEX_NETWORKS[kind]
    network = network_class(board_size=9 if board == BoardType.HEX8 else 25, **SMALL, **options)
    if version is not None:
        network.feature_version = version  # As training does
    return network, board, encoder


def square_network(version):
    network = RingRiftCNN_v2(board_size=8, **SMALL)
    if version is not None:
        network.feature_version = version
    return network


def positions(board):
    """A placement and a forced elimination: here the versions give different hex inputs."""
    start = create_initial_state(board, num_players=2)
    return [start, start.model_copy(update={"current_phase": GamePhase.FORCED_ELIMINATION})]


def inputs(encode, board):
    return np.concatenate([part.ravel() for state in positions(board) for part in encode(state)])


@pytest.mark.parametrize("version", [1, 2, 3])
@pytest.mark.parametrize("kind", HEX_NETWORKS)
def test_a_hex_network_gets_the_inputs_of_its_version(kind, version):
    network, board, encoder = hex_network(kind, version)
    ai = create_neural_ai(1, board, model_getter=lambda: network, num_players=2)
    expected = {
        v: inputs(get_encoder_for_board_type(board, encoder, v).encode_state, board) for v in (1, 2, 3)}

    np.testing.assert_array_equal(inputs(ai.neural_net._extract_features, board), expected[version])
    assert not np.array_equal(expected[1], expected[2])


@pytest.mark.parametrize("kind", HEX_NETWORKS)
def test_a_hex_network_chooses_the_moves_itself(kind):
    """Its inputs used to fail, and then every move got the same score."""
    network, board, _ = hex_network(kind, 2)
    ai = create_neural_ai(1, board, model_getter=lambda: network, num_players=2)
    state = create_initial_state(board, num_players=2)
    with patch.object(policy_only_ai, "record_fallback") as fallback:
        scores = ai._get_policy_scores(state, ai.get_valid_moves(state))
    fallback.assert_not_called()
    assert np.ptp(scores) > 0


def test_a_hex_network_without_a_version_is_refused():
    network, board, _ = hex_network("v3", None)
    with pytest.raises(RuntimeError, match="needs its feature version"):
        create_neural_ai(1, board, model_getter=lambda: network, num_players=2)


@pytest.mark.parametrize("version", [None, 1, 2])
def test_square_networks_get_the_same_inputs_as_before(version):
    network, board = square_network(version), BoardType.SQUARE8
    ai = create_neural_ai(1, board, model_getter=lambda: network, num_players=2)
    before = NeuralNetAI(1, AIConfig(difficulty=8, nn_state_dict=network.state_dict()), board_type=board)

    assert ai.neural_net.feature_version == (version or 1)
    np.testing.assert_array_equal(
        inputs(ai.neural_net._extract_features, board), inputs(before._extract_features, board))


def test_where_the_version_is_read():
    network = square_network(2)
    weights = network.state_dict()
    assert _recorded_feature_version(network) == 2
    assert _recorded_feature_version(SimpleNamespace(module=network)) == 2  # Training on several graphics cards
    assert _recorded_feature_version({"state_dict": weights, "feature_version": 2}) == 2
    assert _recorded_feature_version(
        {"model_state_dict": weights, "_versioning_metadata": {"config": {"feature_version": 1}}}) == 1
    assert _recorded_feature_version(weights) is None
