"""A check during training that fails, runs out of time or finishes no game gives no rating."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import patch

import pytest

import app.training.background_eval as background_eval
from app.models import BoardType
from app.training.game_gauntlet import GauntletResult
from app.training.lifecycle_integration import BackgroundEvalService
from app.training.validation_scheduling import EarlyStopping

GAUNTLET = "app.training.game_gauntlet.run_baseline_gauntlet"


def rated(elo):
    return GauntletResult(
        total_games=2, win_rate=0.5, estimated_elo=elo, opponent_results={"random": {"win_rate": 0.5}})


@pytest.fixture
def check(tmp_path, monkeypatch):
    monkeypatch.setattr(background_eval, "HAS_GAME_DISCOVERY", False)
    config = background_eval.EvalConfig(
        games_per_eval=2, checkpoint_dir=str(tmp_path), auto_checkpoint=False, eval_timeout_seconds=0.2)
    return background_eval.BackgroundEvaluator(dict, config, BoardType.SQUARE8, use_real_games=True)


def run(check, step, gauntlet):
    with patch(GAUNTLET, gauntlet):
        check._process_result(check._run_evaluation(step))


def fails(**_):
    raise KeyError("a fault in the games")


def plays_no_game(**_):
    return GauntletResult(passed=False, failure_reason="No games completed successfully")


def takes_too_long(**_):
    threading.Event().wait(1)


@pytest.mark.parametrize(("gauntlet", "reason"), [
    (fails, "a fault in the games"),
    (plays_no_game, "No games completed successfully"),
    (takes_too_long, "timed out"),
])
def test_no_rating(check, gauntlet, reason):
    run(check, 1000, lambda **_: rated(1700.0))
    with pytest.raises(RuntimeError, match=f"No rating at step 2000.*{reason}.*the loss alone decides"):
        run(check, 2000, gauntlet)

    assert check.get_current_elo() is None  # Not the old rating either
    assert check.should_early_stop() is False
    assert check.get_elo_history() == [(1000, 1700.0)]
    assert check.best_elo == 1700.0
    assert check.last_eval_step == 2000  # The next try is at the next check


def test_the_next_good_check_rates_again(check):
    run(check, 1000, lambda **_: rated(1700.0))
    with pytest.raises(RuntimeError):
        run(check, 2000, fails)
    run(check, 3000, lambda **_: rated(1600.0))
    assert check.get_current_elo() == 1600.0
    assert check.should_early_stop() is True  # 100 below the best real rating


def test_the_training_loop_only_notes_the_failure(check, caplog):
    check.update_step(1000)
    check._running = True

    def stop(_):
        check._running = False

    with patch(GAUNTLET, fails), patch.object(background_eval.time, "sleep", stop):
        check._eval_loop()
    assert check.get_health_status()["total_failures"] == 1
    assert "No rating at step 1000" in caplog.text


def test_the_health_check_says_that_there_is_no_rating(check):
    service = BackgroundEvalService(dict)
    service._evaluator = check
    check._running = True
    run(check, 1000, lambda **_: rated(1700.0))
    assert "Elo: 1700" in asyncio.run(service.check_health()).message

    with pytest.raises(RuntimeError):
        run(check, 2000, fails)
    status = asyncio.run(service.check_health())
    assert "no Elo rating" in status.message
    assert status.details["current_elo"] is None


def test_without_a_rating_the_loss_alone_stops_training():
    stopper = EarlyStopping(patience=2, elo_patience=50, min_epochs=0)
    assert [stopper.should_stop(val_loss=1.0, current_elo=None, epoch=e) for e in range(3)] == [False, False, True]
    assert stopper.best_elo == float("-inf")


def test_the_result_names_its_player_count(check):
    with patch(GAUNTLET, return_value=rated(1700.0)) as gauntlet:
        assert check._run_evaluation(1000).num_players == 2
    assert gauntlet.call_args.kwargs["num_players"] == 2
