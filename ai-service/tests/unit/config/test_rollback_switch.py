"""Programs outside RollbackManager return to an older network only with RINGRIFT_AUTO_ROLLBACK."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.rollback_switch import ROLLBACK_SWITCH, may_roll_back_automatically
from app.config.training_autostart import AUTOSTART_VARIABLE
from app.integration.model_lifecycle import ModelLifecycleManager
from app.training.promotion_controller import RollbackEvent, RollbackMonitor
from scripts import model_promotion_manager, run_improvement_loop
from scripts.p2p.handlers.recovery import RecoveryHandlersMixin
from scripts.p2p.managers.analytics_cache_manager import AnalyticsCacheManager, RollbackResult
from scripts.p2p.mixins import training_pipeline_mixin
from scripts.p2p.types import NodeRole


@pytest.fixture(params=[None, "true"], ids=["not set", "on"])
def switch(request, monkeypatch):
    """Whether the switch is on."""
    monkeypatch.delenv(ROLLBACK_SWITCH, raising=False)
    if request.param:
        monkeypatch.setenv(ROLLBACK_SWITCH, request.param)
    return request.param is not None


@pytest.mark.parametrize(
    ("value", "on"),
    [("", False), ("0", False), ("false", False), ("off", False), ("maybe", False)]
    + [(value, True) for value in ("1", "true", "TRUE", "yes", "on", " true ")],
)
def test_only_a_clear_yes_switches_it_on(monkeypatch, value, on):
    monkeypatch.setenv(ROLLBACK_SWITCH, value)
    assert may_roll_back_automatically() is on


def test_the_check_of_the_promotion_manager(switch, capsys):
    candidate = SimpleNamespace(current_model="model_v2", previous_model="model_v1", elo_drop=80.0)
    with (
        patch.object(
            model_promotion_manager,
            "check_for_elo_regression",
            side_effect=lambda board, players: candidate if (board, players) == ("square8", 2) else None,
        ),
        patch.object(model_promotion_manager, "perform_rollback", return_value=True) as perform,
    ):
        done = model_promotion_manager.check_and_rollback_all(verbose=False)

    assert perform.called is switch
    assert done == ([candidate] if switch else [])
    assert ("Proposed for square8_2p: model_v2 -> model_v1" in capsys.readouterr().out) is not switch


def test_the_improvement_loop(switch, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_improvement_loop, "AI_SERVICE_ROOT", tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    (models / "square8_2p_best.pth").write_text("new")
    (models / "square8_2p_prev_best.pth").write_text("old")

    assert run_improvement_loop.rollback_model({"board": "square8", "players": 2}) is switch

    assert (models / "square8_2p_best.pth").read_text() == ("old" if switch else "new")
    assert ("proposed, not done" in capsys.readouterr().out) is not switch


def test_the_model_lifecycle(switch, caplog):
    lifecycle = SimpleNamespace(
        _get_evaluation_result=AsyncMock(),
        promotion_gate=SimpleNamespace(check_rollback=lambda current, previous: (True, "Elo fell")),
        execute_rollback=AsyncMock(),
    )

    assert asyncio.run(ModelLifecycleManager.check_rollback(lifecycle, "b", 2, "a", 1)) is switch

    assert lifecycle.execute_rollback.called is switch
    assert ("Rollback of b:v2 to a:v1 proposed" in caplog.text) is not switch


@pytest.mark.parametrize("by_a_person", [False, True])
def test_the_rollback_monitor(switch, by_a_person):
    controller = MagicMock()
    event = RollbackEvent(
        triggered_at="2026-01-01T00:00:00",
        current_model_id="model_v2",
        rollback_model_id="model_v1",
        reason="made up",
        auto_triggered=not by_a_person,
    )

    RollbackMonitor(promotion_controller=controller).execute_rollback(event)

    assert controller.execute_promotion.called is (switch or by_a_person)


@pytest.fixture
def cluster():
    """The rollback part of the cluster program, with one network that should go back."""
    manager = AnalyticsCacheManager()
    manager.check_rollback_conditions = AsyncMock(
        return_value={"candidates": [{"config": "square8_2p", "reasons": ["Overfitting detected"]}]}
    )
    manager.execute_rollback = AsyncMock(return_value=RollbackResult(success=True, config="square8_2p"))
    return manager


def test_the_cluster_program(switch, cluster):
    asyncio.run(cluster.auto_rollback_check())

    assert cluster.execute_rollback.called is switch


@pytest.mark.parametrize("training", [False, True])
def test_the_improvement_cycles_of_the_cluster_program(switch, training, monkeypatch):
    """The switch for training starts and the one for rollbacks don't depend on each other."""
    monkeypatch.setenv(AUTOSTART_VARIABLE, str(training))
    # The mixin loads this name from a module that imports the mixin itself, so it is missing here
    monkeypatch.setattr(training_pipeline_mixin, "NodeRole", NodeRole, raising=False)
    node = MagicMock(
        role=NodeRole.LEADER,
        last_improvement_cycle_check=0.0,
        improvement_cycle_check_interval=0.0,
        diversity_metrics={"rollbacks": 0},
    )
    cycles = node.improvement_cycle_manager
    cycles.check_cmaes_needed.return_value = []
    cycles.check_rollback_needed.return_value = (True, "made up")
    cycles.state.cycles = {
        "square8_2p": SimpleNamespace(
            pending_training=False, pending_evaluation=False, board_type="square8", num_players=2
        )
    }

    asyncio.run(training_pipeline_mixin.TrainingPipelineMixin._check_improvement_cycles(node))

    assert cycles.execute_rollback.called is switch
    assert node.diversity_metrics["rollbacks"] == int(switch)
    assert cycles.check_cmaes_needed.called is training


def test_a_request_needs_no_switch_and_leaves_it_alone(cluster, monkeypatch):
    monkeypatch.delenv(ROLLBACK_SWITCH, raising=False)
    seen = []

    async def check(**kwargs):
        seen.append(may_roll_back_automatically())
        return [result.config for result in await cluster.auto_rollback_check(**kwargs)]

    answer = asyncio.run(
        RecoveryHandlersMixin.handle_rollback_auto(SimpleNamespace(_auto_rollback_check=check), None)
    )

    assert json.loads(answer.text) == {"executed_rollbacks": ["square8_2p"], "count": 1}
    assert seen == [False]
