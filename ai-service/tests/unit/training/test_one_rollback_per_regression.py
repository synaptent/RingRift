"""An automatic rollback needs a recent event that names the version in production."""

import asyncio
import inspect
import logging
import sqlite3
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.rollback_switch import ROLLBACK_SWITCH
from app.training import post_epoch_handler, rollback_manager
from app.training.model_registry import ModelMetrics, ModelRegistry, ModelStage
from app.training.regression_detector import RegressionDetector, RegressionEvent, RegressionSeverity
from app.training.rollback_manager import (
    AutoRollbackHandler,
    QualityRollbackWatcher,
    RollbackManager,
    event_details,
)
from app.training.training_epoch_reporting import handle_epoch_reporting_and_feedback
from app.training.unified_orchestrator import UnifiedTrainingOrchestrator

MODEL = "hex8_2p"


def _promote(registry, folder, elo):
    path = folder / f"{elo}.pth"
    path.write_bytes(str(elo).encode())
    _, version = registry.register_model(MODEL, path, metrics=ModelMetrics(elo=elo), model_id=MODEL)
    registry.promote(MODEL, version, ModelStage.STAGING)
    registry.promote(MODEL, version, ModelStage.PRODUCTION)
    return version


@pytest.fixture
def registry(tmp_path):
    """Three versions of a made-up model; version 3 is the bad one in production."""
    registry = ModelRegistry(tmp_path / "registry")
    for elo in (1500.0, 1600.0, 1400.0):
        _promote(registry, tmp_path, elo)
    return registry


@pytest.fixture
def program(registry, tmp_path, monkeypatch):
    """Each call stands for one more program with its own manager and the same history file."""
    monkeypatch.setattr(rollback_manager, "ROLLBACK_HISTORY_PATH", tmp_path / "history.json")
    return lambda: RollbackManager(registry)


@pytest.fixture(autouse=True)
def no_events():
    with patch("app.coordination.event_emission_helpers.safe_emit_event"):
        yield


@pytest.fixture(autouse=True)
def rollback_switch_on(monkeypatch):
    monkeypatch.setenv(ROLLBACK_SWITCH, "true")


@pytest.fixture
def switch_off(rollback_switch_on, monkeypatch):
    monkeypatch.delenv(ROLLBACK_SWITCH)


def _in_production(registry):
    return [m["version"] for m in registry.list_models(stage=ModelStage.PRODUCTION)]


def _event(**changes):
    """A payload that suits every receiver. None leaves a field out."""
    payload = {
        "model_id": MODEL,
        "config_key": MODEL,
        "severity": "severe",
        "elo_drop": 200.0,
        "quality_score": 0.1,
        "version": 3,
        "timestamp": time.time(),
        **changes,
    }
    return {key: value for key, value in payload.items() if value is not None}


def _automatic(manager, **changes):
    return manager.rollback_model(MODEL, triggered_by="auto", **event_details(_event(**changes)))


# --- Every way to an automatic rollback ---


def _detector(manager, payload, severity=RegressionSeverity.CRITICAL):
    AutoRollbackHandler(manager, require_approval_for_severe=False).on_regression(
        RegressionEvent(
            model_id=MODEL,
            severity=severity,
            timestamp=payload.get("timestamp"),
            current_elo=1400.0,
            baseline_elo=1600.0,
            elo_drop=200.0,
            version=payload.get("version"),
        )
    )


def _detector_severe(manager, payload):
    _detector(manager, payload, RegressionSeverity.SEVERE)


def _detector_moderate(manager, payload):
    _detector(manager, payload, RegressionSeverity.MODERATE)


def _regression_event(manager, payload):
    handler = AutoRollbackHandler(manager, require_approval_for_severe=False)
    # The time of delivery is new even if the event is old
    event = SimpleNamespace(
        event_type=SimpleNamespace(value="regression_critical"), payload=payload, timestamp=time.time()
    )
    with patch.object(handler, "_emit_regression_recovery_selfplay"):
        handler._on_regression_event(event)


def _low_quality(manager, payload):
    watcher = QualityRollbackWatcher(manager, sustained_minutes=0.0)
    watcher._low_quality_start[MODEL] = 0.0
    with patch.object(watcher, "_emit_rollback_event"):
        watcher._on_low_quality(SimpleNamespace(payload=payload))


def _health_manager(manager, payload):
    from app.coordination.unified_health_manager import UnifiedHealthManager

    receiver = SimpleNamespace(
        _generate_error_id=lambda: "1", _record_error=lambda error: None, _rollback_manager=manager
    )
    with patch("app.coordination.event_router.publish", new_callable=AsyncMock):
        asyncio.run(UnifiedHealthManager._on_regression_critical(receiver, SimpleNamespace(payload=payload)))


def _lifecycle(manager, payload, receive):
    from app.coordination.model_lifecycle_coordinator import ModelLifecycleCoordinator

    coordinator = ModelLifecycleCoordinator()
    coordinator._production_model_id = MODEL
    with (
        patch("app.training.model_registry.get_model_registry", return_value=manager.registry),
        patch("app.training.improvement_optimizer.record_regression"),
        patch("app.coordination.event_router.publish", new_callable=AsyncMock),
    ):
        asyncio.run(getattr(coordinator, receive)(SimpleNamespace(payload=payload)))


def _lifecycle_regression(manager, payload):
    _lifecycle(manager, payload, "_on_regression_detected")


def _lifecycle_corrupted(manager, payload):
    _lifecycle(manager, payload, "_on_model_corrupted")


def _training(manager, payload, receive):
    from app.coordination.training_coordinator import TrainingCoordinator

    folder = manager.history_path.parent
    with (
        patch.object(TrainingCoordinator, "_get_db_path", return_value=folder / "training.db"),
        patch.object(TrainingCoordinator, "_get_node_ip", return_value="127.0.0.1"),
    ):
        coordinator = TrainingCoordinator(use_nfs=False)
    try:
        with (
            patch.object(coordinator, "_emit_via_router"),
            patch("app.training.rollback_manager.get_rollback_manager", return_value=manager),
        ):
            getattr(coordinator, receive)(SimpleNamespace(payload=payload))
    finally:
        coordinator.close()


def _training_regression(manager, payload):
    _training(manager, payload, "_on_regression_detected")


def _training_critical(manager, payload):
    _training(manager, payload, "_on_regression_critical")


def _training_rollback_needed(manager, payload):
    _training(manager, payload, "_on_training_rollback_needed")


ROUTES = [
    _detector,
    _detector_severe,
    _detector_moderate,
    _regression_event,
    _low_quality,
    _health_manager,
    _lifecycle_regression,
    _lifecycle_corrupted,
    _training_regression,
    _training_critical,
    _training_rollback_needed,
]
every_route = pytest.mark.parametrize("route", ROUTES, ids=lambda route: route.__name__.strip("_"))


@every_route
def test_every_route_rolls_back_the_named_version_once(registry, program, route):
    payload = _event()
    route(program(), payload)
    assert _in_production(registry) == [2]

    route(program(), payload)
    assert _in_production(registry) == [2]
    assert len(program().get_rollback_history()) == 1


@every_route
@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"version": None}, "does not name the version"),
        ({"version": 2}, "is about v2, but v3 is in production"),
        ({"timestamp": None}, "has no time of its own"),
        ({"timestamp": 1.0}, "hours old"),
    ],
    ids=["no version", "other version", "no time", "old"],
)
def test_every_route_leaves_production_alone(registry, program, caplog, route, changes, reason):
    with caplog.at_level(logging.WARNING, logger=rollback_manager.logger.name):
        route(program(), _event(**changes))

    assert _in_production(registry) == [3]
    assert reason in caplog.text


@every_route
def test_no_route_rolls_back_while_the_switch_is_off(registry, program, caplog, switch_off, route):
    with caplog.at_level(logging.WARNING, logger=rollback_manager.logger.name):
        route(program(), _event())

    assert _in_production(registry) == [3]
    assert program().get_rollback_history() == []
    assert f"{ROLLBACK_SWITCH} is off" in caplog.text or "Manual approval required" in caplog.text


# --- The guard itself ---


def test_same_moment_rolls_back_once(tmp_path, program):
    event = _event()
    start = threading.Barrier(4)
    results = []

    def receive():
        manager = RollbackManager(ModelRegistry(tmp_path / "registry"))
        start.wait()
        results.append(_automatic(manager, **event))

    threads = [threading.Thread(target=receive) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(r["success"] for r in results) == [False, False, False, True]
    assert _in_production(program().registry) == [2]


def test_an_event_from_before_the_promotion_does_nothing(registry, program):
    result = _automatic(program(), timestamp=time.time() - 60)

    assert result["skipped"]
    assert _in_production(registry) == [3]


def test_an_unclear_event_leaves_a_version_promoted_since(tmp_path, registry, program):
    new = _promote(registry, tmp_path, 1700.0)

    assert _automatic(program(), version=None, timestamp=None)["skipped"]
    assert _in_production(registry) == [new]


def test_a_later_event_about_the_restored_version_counts(registry, program):
    _automatic(program())

    result = _automatic(program(), version=2)

    assert result["success"]
    assert result["from_version"] == 2


def test_a_person_can_always_roll_back(registry, program, switch_off):
    assert program().rollback_model(MODEL)["success"]
    assert _in_production(registry) == [2]

    assert program().rollback_model(MODEL, to_version=1)["success"]
    assert _in_production(registry) == [1]


# --- Rollbacks that wait for a person's approval ---


def _propose_after_regression(handler, version=None):
    handler.on_regression(
        RegressionEvent(
            model_id=MODEL,
            severity=RegressionSeverity.SEVERE,
            timestamp=time.time(),
            current_elo=1400.0,
            baseline_elo=1600.0,
            elo_drop=200.0,
            version=version,
        )
    )


def _propose_after_elo_drop(handler):
    handler._on_elo_significant_change(SimpleNamespace(payload={"model_id": MODEL, "elo_delta": -80.0}))


@pytest.fixture(params=[_propose_after_regression, _propose_after_elo_drop])
def propose(request):
    return request.param


def _approve_in_the_orchestrator(handler):
    return UnifiedTrainingOrchestrator.approve_rollback(SimpleNamespace(_rollback_handler=handler), MODEL)


@pytest.mark.parametrize(
    "approve", [lambda handler: handler.approve_pending_rollback(MODEL), _approve_in_the_orchestrator]
)
def test_an_approved_rollback_is_carried_out(registry, program, propose, approve):
    handler = AutoRollbackHandler(program())
    propose(handler)
    assert handler.get_pending_rollbacks()[MODEL]["version"] == 3
    assert _in_production(registry) == [3]  # Nothing happens before the approval

    assert approve(handler)["success"]
    assert _in_production(registry) == [2]
    assert handler.get_pending_rollbacks() == {}


@pytest.mark.parametrize("severity", ["CRITICAL", "SEVERE", "MODERATE"])
def test_while_the_switch_is_off_a_person_gets_the_proposal(registry, program, switch_off, severity):
    manager = program()
    handler = AutoRollbackHandler(manager, require_approval_for_severe=False)
    handler.on_regression(
        RegressionEvent(
            model_id=MODEL,
            severity=RegressionSeverity[severity],
            timestamp=time.time(),
            current_elo=1400.0,
            baseline_elo=1600.0,
            elo_drop=200.0,
            version=3,
        )
    )
    assert handler.get_pending_rollbacks()[MODEL]["version"] == 3
    assert _in_production(registry) == [3]

    assert handler.approve_pending_rollback(MODEL)["success"]
    assert _in_production(registry) == [2]


def test_an_approval_leaves_a_version_promoted_since(tmp_path, registry, program, propose, caplog):
    handler = AutoRollbackHandler(program())
    propose(handler)
    new = _promote(registry, tmp_path, 1700.0)

    result = handler.approve_pending_rollback(MODEL)

    assert not result["success"]
    assert "proposed for v3" in result["error"] and f"v{new} is in production" in result["error"]
    assert result["error"] in caplog.text
    assert _in_production(registry) == [new]
    assert handler.get_pending_rollbacks() == {}


def test_a_proposal_keeps_the_version_the_event_names(tmp_path, registry, program):
    handler = AutoRollbackHandler(program())
    _propose_after_regression(handler, version=3)
    new = _promote(registry, tmp_path, 1700.0)

    assert "proposed for v3" in handler.approve_pending_rollback(MODEL)["error"]
    assert _in_production(registry) == [new]


@pytest.mark.parametrize(
    "version, text", [(3, "(v3)"), (None, "(no version named; in production: 3)")]
)
def test_a_proposal_says_whether_the_event_named_the_version(program, caplog, version, text):
    handler = AutoRollbackHandler(program())
    _propose_after_regression(handler, version=version)

    assert text in caplog.text
    assert handler.get_pending_rollbacks()[MODEL]["version_named"] is (version is not None)


def test_a_late_event_leaves_the_valid_proposal(registry, program, caplog):
    handler = AutoRollbackHandler(program())
    _propose_after_regression(handler, version=3)
    _propose_after_regression(handler, version=2)

    assert "about v2, but v3 is in production" in caplog.text
    assert handler.get_pending_rollbacks()[MODEL]["version"] == 3
    assert handler.approve_pending_rollback(MODEL)["success"]


def test_an_unreadable_registry_keeps_the_proposal(registry, program, propose, monkeypatch, caplog):
    first, second = AutoRollbackHandler(program()), AutoRollbackHandler(program())
    propose(first)
    with monkeypatch.context() as patched:
        locked = sqlite3.OperationalError("database is locked")
        patched.setattr(registry, "list_models", lambda *a, **k: (_ for _ in ()).throw(locked))
        propose(first)
        propose(second)

    assert "database is locked" in caplog.text
    assert first.get_pending_rollbacks()[MODEL]["version"] == 3
    waiting = second.get_pending_rollbacks()[MODEL]
    assert waiting["version"] is None
    assert "database is locked" in waiting["version_unknown_because"]
    answer = second.approve_pending_rollback(MODEL)["error"]
    assert "unknown version" in answer and "database is locked" in answer
    assert _in_production(registry) == [3]
    assert first.approve_pending_rollback(MODEL)["success"]


def _report_from_the_epoch_report(detector, monkeypatch):
    """The end of an epoch in train.py. Returns whether training got the regression back."""
    given = dict.fromkeys(inspect.signature(handle_epoch_reporting_and_feedback).parameters)
    given.update(
        epoch=60,
        avg_train_loss=1.0,
        avg_val_loss=1.06,
        avg_policy_accuracy=0.5,
        best_val_loss=1.0,
        optimizer=SimpleNamespace(param_groups=[{"lr": 0.001}]),
        config=SimpleNamespace(board_type=SimpleNamespace(value="hex8")),
        num_players=2,
        is_main=True,
        epoch_losses=[],
        loss_monitor=MagicMock(),
        has_regression_detector=True,
        get_regression_detector=lambda **_: detector,
        regression_severity=RegressionSeverity,
    )
    return handle_epoch_reporting_and_feedback(**given).skip_checkpoint_on_regression


def _report_from_the_epoch_handler(detector, monkeypatch):
    """The end of an epoch in the training loop with PostEpochHandler."""
    monkeypatch.setattr(post_epoch_handler, "HAS_REGRESSION_DETECTOR", True)
    monkeypatch.setattr(post_epoch_handler, "get_regression_detector", lambda **_: detector)
    context = SimpleNamespace(
        is_main_process=True,
        config=SimpleNamespace(board_type=SimpleNamespace(value="hex8")),
        resolved=SimpleNamespace(num_players=2),
    )
    metrics = SimpleNamespace(epoch=60, avg_val_loss=1.06)
    return post_epoch_handler.PostEpochHandler()._check_regression(context, metrics)


@pytest.mark.parametrize("report", [_report_from_the_epoch_report, _report_from_the_epoch_handler])
def test_training_goes_on_if_the_registry_cannot_be_read(registry, program, monkeypatch, report):
    handler = AutoRollbackHandler(program())
    detector = RegressionDetector()
    detector.set_baseline(model_id=MODEL, elo=-1000.0)
    detector.add_listener(handler)
    locked = sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(registry, "list_models", MagicMock(side_effect=locked))

    assert report(detector, monkeypatch)  # No exception, and training still learns of the regression

    waiting = handler.get_pending_rollbacks()[MODEL]
    assert waiting["event"]["severity"] == "severe"
    assert "database is locked" in waiting["version_unknown_because"]


def test_an_approval_keeps_a_newer_proposal(registry, program, monkeypatch):
    manager = program()
    handler = AutoRollbackHandler(manager)
    _propose_after_regression(handler)
    newer = {"version": 4, "reason": "newer"}
    roll_back = manager.rollback_model

    def and_a_newer_proposal(**kwargs):
        result = roll_back(**kwargs)
        handler._pending_rollbacks[MODEL] = newer
        return result

    monkeypatch.setattr(manager, "rollback_model", and_a_newer_proposal)

    assert handler.approve_pending_rollback(MODEL)["success"]
    assert handler.get_pending_rollbacks() == {MODEL: newer}


def test_an_approval_without_a_known_version_does_nothing(registry, program):
    handler = AutoRollbackHandler(program())
    handler._pending_rollbacks[MODEL] = {"reason": "made up"}

    assert "unknown version" in handler.approve_pending_rollback(MODEL)["error"]
    assert _in_production(registry) == [3]


def test_a_proposal_for_an_older_version_makes_room(tmp_path, registry, program):
    handler = AutoRollbackHandler(program())
    _propose_after_elo_drop(handler)
    new = _promote(registry, tmp_path, 1700.0)
    _propose_after_elo_drop(handler)

    assert handler.get_pending_rollbacks()[MODEL]["version"] == new
    assert handler.approve_pending_rollback(MODEL)["success"]


def test_failed_rollback_does_not_count(registry, program, monkeypatch):
    event = _event()
    with monkeypatch.context() as patched:
        patched.setattr(registry, "promote", lambda *a, **k: (_ for _ in ()).throw(ValueError("no")))
        assert not _automatic(program(), **event)["success"]

    assert _automatic(program(), **event)["success"]


def test_event_details():
    now = datetime.now().astimezone()
    assert event_details({"version": "3", "timestamp": now.isoformat()}) == {
        "regressed_version": 3,
        "detected_at": now.timestamp(),
    }
    nothing = {"regressed_version": None, "detected_at": None}
    no_zone = {"timestamp": datetime.now().isoformat()}
    for payload in ({}, None, {"version": "best", "timestamp": "yesterday"}, no_zone):
        assert event_details(payload) == nothing
