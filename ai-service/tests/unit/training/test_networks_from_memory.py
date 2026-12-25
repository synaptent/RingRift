"""Networks rated from memory during training get their own inputs, and no rating when they can't answer."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import app.ai.policy_only_ai as policy_only_ai
import app.training.background_eval as background_eval
import app.training.game_gauntlet as game_gauntlet
from app.ai.inference_evidence import record_fallback
from app.ai.neural_net import (
    HexNeuralNet_v2,
    HexNeuralNet_v3,
    HexNeuralNet_v3_Flat,
    HexNeuralNet_v4,
    NeuralNetAI,
    RingRiftCNN_v2,
)
from app.ai.neural_net.v5_heavy import HexNeuralNet_v5_Heavy, RingRiftCNN_v5_Heavy
from app.models import AIConfig, BoardType, GamePhase
from app.training.encoding import get_encoder_for_board_type
from app.training.game_gauntlet import (
    BaselineOpponent,
    NetworkCouldNotAnswerError,
    _recorded_feature_version,
    create_baseline_ai,
    create_neural_ai,
    play_single_game,
    run_baseline_gauntlet,
)
from app.training.initial_state import create_initial_state

SMALL = {"num_res_blocks": 1, "num_filters": 16}
PLAYERS = [2, 3, 4]
HEX_NETWORKS = {
    "v2": (HexNeuralNet_v2, {"policy_size": 4500}, BoardType.HEX8, "v2"),
    "v3": (HexNeuralNet_v3, {}, BoardType.HEX8, "v3"),
    "v3 flat": (HexNeuralNet_v3_Flat, {"policy_size": 4500}, BoardType.HEX8, "v3"),
    "v3 on the large board": (HexNeuralNet_v3, {}, BoardType.HEXAGONAL, "v3"),
}


@pytest.fixture(autouse=True)
def on_the_processor(monkeypatch):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")


def hex_network(kind, version, players=2):
    network_class, options, board, encoder = HEX_NETWORKS[kind]
    size = 9 if board == BoardType.HEX8 else 25
    network = network_class(board_size=size, num_players=players, **SMALL, **options)
    if version is not None:
        network.feature_version = version  # As training does
    return network, board, encoder


def square_network(version):
    network = RingRiftCNN_v2(board_size=8, num_players=2, **SMALL)
    if version is not None:
        network.feature_version = version
    return network


def positions(board, players=2):
    """A placement and a forced elimination: here the versions give different hex inputs."""
    start = create_initial_state(board, num_players=players)
    return [start, start.model_copy(update={"current_phase": GamePhase.FORCED_ELIMINATION})]


def inputs(encode, board, players=2):
    return np.concatenate([part.ravel() for state in positions(board, players) for part in encode(state)])


@pytest.mark.parametrize("players", PLAYERS)
@pytest.mark.parametrize("version", [1, 2, 3])
@pytest.mark.parametrize("kind", HEX_NETWORKS)
def test_a_hex_network_gets_the_inputs_of_its_version(kind, version, players):
    network, board, encoder = hex_network(kind, version, players)
    ai = create_neural_ai(1, board, model_getter=lambda: network, num_players=players)
    expected = {
        v: inputs(get_encoder_for_board_type(board, encoder, v).encode_state, board, players) for v in (1, 2, 3)}

    np.testing.assert_array_equal(inputs(ai.neural_net._extract_features, board, players), expected[version])
    assert not np.array_equal(expected[1], expected[2])


@pytest.mark.parametrize("players", PLAYERS)
@pytest.mark.parametrize("kind", HEX_NETWORKS)
def test_a_hex_network_chooses_the_moves_itself(kind, players):
    """Its inputs used to fail, and then every move got the same score."""
    network, board, _ = hex_network(kind, 2, players)
    ai = create_neural_ai(1, board, model_getter=lambda: network, num_players=players)
    state = create_initial_state(board, num_players=players)
    with patch.object(policy_only_ai, "record_fallback") as fallback:
        scores = ai._get_policy_scores(state, ai.get_valid_moves(state))
    fallback.assert_not_called()
    assert np.ptp(scores) > 0


def test_a_hex_network_without_a_version_is_refused():
    network, board, _ = hex_network("v3", None)
    with pytest.raises(RuntimeError, match="needs its feature version"):
        create_neural_ai(1, board, model_getter=lambda: network, num_players=2)


V5_SMALL = {"num_filters": 16, "num_se_blocks": 1, "num_attention_blocks": 1, "num_players": 2}


@pytest.mark.parametrize(("kind", "board", "make"), [
    ("v4 hex", BoardType.HEX8, lambda: HexNeuralNet_v4(board_size=9, hex_radius=4, num_players=2, **SMALL)),
    ("v5-heavy", BoardType.HEX8, lambda: HexNeuralNet_v5_Heavy(board_size=9, **V5_SMALL)),
    ("v5-heavy", BoardType.SQUARE8, lambda: RingRiftCNN_v5_Heavy(board_size=8, **V5_SMALL)),
])
def test_a_kind_that_cannot_be_loaded_is_refused_by_name(kind, board, make):
    network = make()
    network.feature_version = 2
    with pytest.raises(RuntimeError, match=f"{kind} network can't be loaded from memory"):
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


@pytest.fixture
def broken_network(monkeypatch):
    """A network that loads, but can't score a position."""
    network, board, _ = hex_network("v3", 2)

    def fail(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(NeuralNetAI, "evaluate_batch", fail)
    return network, board


@pytest.mark.parametrize("games_at_once", [1, 2])
@pytest.mark.parametrize("players", PLAYERS)
def test_no_game_counts_when_the_network_fails(broken_network, players, games_at_once):
    network, board = broken_network
    with patch("app.training.elo_recording.record_gauntlet_match") as recorded, pytest.raises(
        NetworkCouldNotAnswerError, match="choosing a move"
    ):
        run_baseline_gauntlet(
            model_getter=lambda: network, board_type=board, opponents=[BaselineOpponent.RANDOM],
            games_per_opponent=2, num_players=players, parallel_games=games_at_once, store_results=False,
            save_games_for_training=False, network_must_answer=True)
    recorded.assert_not_called()


def play_four_moves(network, board, opponent, **options):
    candidate = create_neural_ai(1, board, model_getter=lambda: network, num_players=2)
    with patch.object(game_gauntlet, "effective_move_cap", return_value=4):  # It never cuts a game short
        return play_single_game(candidate, opponent, board, **options)


def test_elsewhere_the_player_still_falls_back(broken_network):
    network, board = broken_network
    opponent = create_baseline_ai(BaselineOpponent.RANDOM, 2, board)
    assert play_four_moves(network, board, opponent).move_count == 4


def test_only_the_rated_network_must_answer():
    network, board, _ = hex_network("v3", 2)
    opponent = create_baseline_ai(BaselineOpponent.RANDOM, 2, board)
    choose = opponent.select_move

    def choose_without_a_network(state):
        record_fallback()
        return choose(state)

    opponent.select_move = choose_without_a_network
    assert play_four_moves(network, board, opponent, network_must_answer=True).move_count == 4


def without_a_version():
    return hex_network("v3", None)[0], "needs its feature version"


def with_broken_weights():
    network, _, _ = hex_network("v3", 2)
    network.conv1.weight.data[0] = float("nan")
    return network, "not finite"


@pytest.mark.parametrize("make", [without_a_version, with_broken_weights])
def test_the_check_during_training_gives_no_rating(make, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(background_eval, "HAS_GAME_DISCOVERY", False)
    network, reason = make()
    config = background_eval.EvalConfig(games_per_eval=2, checkpoint_dir=str(tmp_path))
    check = background_eval.BackgroundEvaluator(lambda: network, config, BoardType.HEX8, use_real_games=True)

    with pytest.raises(RuntimeError, match=f"No rating at step 1000.*{reason}"):
        check._run_evaluation(1000)
    assert check.last_eval_step == 1000  # The next try is at the next evaluation
    assert check.get_elo_history() == []
