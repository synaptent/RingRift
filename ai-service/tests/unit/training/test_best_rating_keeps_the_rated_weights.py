"""When a rating improves, the weights that played for it are kept as the best, not what training made of them since."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

import app.training.background_eval as background_eval
from app.models import BoardType
from app.training.game_gauntlet import GauntletResult
from app.training.integrated_enhancements import IntegratedEnhancementsConfig, IntegratedTrainingManager
from app.training.post_epoch_handler import PostEpochHandler
from app.training.validation_scheduling import EarlyStopping


def train(network, value):
    with torch.no_grad():
        for part in network.state_dict().values():
            part.fill_(value)


def values(weights):
    return {part.item() for part in weights.values()}


@pytest.fixture
def network():
    network = torch.nn.BatchNorm1d(1)
    train(network, 0)
    return network


@pytest.fixture
def check(network, tmp_path, monkeypatch):
    monkeypatch.setattr(background_eval, "HAS_GAME_DISCOVERY", False)
    config = background_eval.EvalConfig(
        eval_interval_steps=1000, games_per_eval=2, checkpoint_dir=str(tmp_path), auto_checkpoint=False)
    return background_eval.BackgroundEvaluator(lambda: network, config, BoardType.SQUARE8, use_real_games=True)


def rate(check, step, elo):
    result = GauntletResult(
        total_games=2, win_rate=0.5, estimated_elo=elo, opponent_results={"random": {"win_rate": 0.5}})
    check.update_step(step)
    with patch("app.training.game_gauntlet.run_baseline_gauntlet", return_value=result):
        check._process_result(check._run_evaluation(step))


def test_the_rated_weights_come_back(check, network):
    stopper = EarlyStopping(patience=5, min_epochs=0, emit_events=False)

    def epoch_ends(loss, epoch):
        elo, weights = check.get_rating()
        stopper.should_stop(val_loss=loss, current_elo=elo, model=network, epoch=epoch, rated_weights=weights)

    train(network, 1)
    epoch_ends(1.0, 0)
    assert values(stopper.best_state) == {1}  # The best loss. The start value 1500 is no rating
    assert stopper.best_elo == float("-inf")

    train(network, 2)
    rate(check, 1000, 1300.0)
    train(network, 3)
    epoch_ends(1.0, 1)
    assert values(stopper.best_state) == {2}
    assert stopper.best_epoch == 1

    rate(check, 2000, 1200.0)
    train(network, 4)
    epoch_ends(1.0, 2)
    stopper.restore_best_weights(network)
    assert values(network.state_dict()) == {2}


def test_both_better_keeps_the_rated_weights(network):
    stopper = EarlyStopping(emit_events=False)
    stopper.should_stop(val_loss=1.0, current_elo=1500.0, model=network, rated_weights={"weight": torch.ones(1)})
    assert values(stopper.best_state) == {1}


def test_a_better_loss_alone_keeps_the_current_weights(network):
    stopper = EarlyStopping(emit_events=False)
    for loss, value in ((1.0, 1), (0.5, 2)):
        train(network, value)
        stopper.should_stop(
            val_loss=loss, current_elo=1500.0, model=network, rated_weights={"weight": torch.full((1,), 7.0)})
    assert values(stopper.best_state) == {2}


def test_a_better_rating_without_its_weights_keeps_nothing(network):
    stopper = EarlyStopping(emit_events=False)
    stopper.should_stop(val_loss=1.0, current_elo=1500.0, model=network, epoch=0)
    train(network, 5)
    stopper.should_stop(val_loss=1.0, current_elo=1600.0, model=network, epoch=1)
    assert values(stopper.best_state) == {0}
    assert stopper.best_epoch == 0
    assert stopper.best_elo == 1600.0


def test_rating_and_weights_belong_together(check, network):
    assert check.get_rating() == (None, None)
    train(network, 1)
    rate(check, 1000, 1600.0)
    train(network, 2)
    elo, weights = check.get_rating()
    assert (elo, values(weights)) == (1600.0, {1})
    assert check.eval_results[0].weights is None  # Or every copy of a training would stay in memory

    with patch("app.training.game_gauntlet.run_baseline_gauntlet", side_effect=KeyError), pytest.raises(RuntimeError):
        check._run_evaluation(2000)
    assert check.get_rating() == (None, None)


def test_chance_results_have_no_weights(check):
    check.use_real_games = False
    check._process_result(check._run_evaluation(1000))
    elo, weights = check.get_rating()
    assert elo is not None
    assert weights is None


def test_the_manager_passes_both_on(check):
    manager = IntegratedTrainingManager(IntegratedEnhancementsConfig())
    assert manager.get_rating() == (None, None)
    manager._background_evaluator = check
    rate(check, 1000, 1600.0)
    assert manager.get_rating() == check.get_rating()


def test_the_end_of_an_epoch_passes_both_on():
    context, weights = MagicMock(), {"weight": torch.ones(1)}
    context.enhancements_manager.should_early_stop.return_value = False
    context.enhancements_manager.get_baseline_gating_status.return_value = (True, [], 0)
    context.enhancements_manager.get_rating.return_value = (1600.0, weights)
    context.early_stopper.should_stop.return_value = False
    PostEpochHandler()._check_early_stopping(context, MagicMock(epoch=3, avg_val_loss=1.0))
    passed_on = context.early_stopper.should_stop.call_args.kwargs
    assert (passed_on["current_elo"], passed_on["rated_weights"]) == (1600.0, weights)
