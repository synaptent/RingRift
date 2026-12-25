"""All games of a check during training play the same weights: a copy made when the check is due."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import app.training.background_eval as background_eval
from app.models import BoardType
from app.training.game_gauntlet import GauntletResult, _recorded_feature_version


@pytest.fixture
def network():
    network = torch.nn.BatchNorm1d(1)  # Weights, and running values that a training step changes too
    network.feature_version = 2
    return network


@pytest.fixture
def check(network, tmp_path, monkeypatch):
    monkeypatch.setattr(background_eval, "HAS_GAME_DISCOVERY", False)
    config = background_eval.EvalConfig(
        eval_interval_steps=1000, games_per_eval=2, checkpoint_dir=str(tmp_path), auto_checkpoint=False)
    return background_eval.BackgroundEvaluator(lambda: network, config, BoardType.SQUARE8, use_real_games=True)


def train(network, value):
    with torch.no_grad():
        for part in network.state_dict().values():
            part.fill_(value)


def games(seen, during=lambda: None):
    """Stands in for the games: notes the weights at the start of two of them."""
    def play(model_getter, **_):
        for _ in range(2):
            rated = model_getter()
            seen.append(rated["state_dict"]["weight"].item())
            assert {part.item() for part in rated["state_dict"].values()} == {seen[-1]}
            assert _recorded_feature_version(rated) == 2
            during()
        return GauntletResult(
            total_games=2, win_rate=0.5, estimated_elo=1600.0, opponent_results={"random": {"win_rate": 0.5}})
    return patch("app.training.game_gauntlet.run_baseline_gauntlet", play)


@pytest.mark.parametrize("wrapped", [False, True])
def test_training_goes_on_and_the_games_keep_their_weights(check, network, wrapped):
    if wrapped:  # Training on several graphics cards
        check.model_getter = lambda: SimpleNamespace(module=network, state_dict=network.state_dict)
    seen = []
    train(network, 1)
    check.update_step(1000)
    train(network, 2)
    check.update_step(1001)

    def train_on():
        train(network, 3)
        check.update_step(2500)

    with games(seen, train_on):
        assert check._run_evaluation(1001).step == 1000  # The rating belongs to the weights of step 1000
    assert seen == [1, 1]

    check.update_step(2501)
    train(network, 4)
    with games(seen):
        assert check._run_evaluation(2502).step == 2501
    assert seen == [1, 1, 3, 3]


def test_a_check_asked_for_directly_gets_a_copy_too(check, network):
    seen = []
    train(network, 1)
    with games(seen, lambda: train(network, 2)):
        assert check._run_evaluation(700).step == 700
    assert seen == [1, 1]


def test_no_copy_before_a_check_is_due(check, network):
    with patch.object(background_eval, "_fixed_copy") as copied:
        check.update_step(999)
        copied.assert_not_called()
        for step in (1000, 1001, 1002):
            check.update_step(step)
        copied.assert_called_once()


def test_the_loop_waits_for_the_copy(check):
    check.current_step = 5000
    check._running = True

    def stop(_):
        check._running = False

    with patch.object(check, "_run_evaluation") as rate, patch.object(background_eval.time, "sleep", stop):
        check._eval_loop()
    rate.assert_not_called()


@pytest.mark.parametrize("step", [500, 1000])  # Copied by the check itself, or by the training
def test_a_failed_copy_costs_the_rating_and_not_the_training(check, step):
    def fail():
        raise MemoryError("no room for the copy")

    check.model_getter = fail
    check.update_step(step)
    with pytest.raises(RuntimeError, match=f"No rating at step {step}.*no room for the copy"):
        check._run_evaluation(step)
    assert check.get_current_elo() is None
    assert check.last_eval_step == step


@pytest.mark.parametrize("where", ["networks/new.pth", {"path": "networks/new.pth"}])
def test_a_network_in_a_file_stays_there(where):
    assert background_eval._fixed_copy(where) == where
