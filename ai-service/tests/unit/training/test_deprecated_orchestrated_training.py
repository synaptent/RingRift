"""Focused coverage for the private TrainingOrchestrator compatibility module."""

from __future__ import annotations

import asyncio
import importlib
import pickle
import subprocess
import sys
import threading
import warnings
from pathlib import Path
from unittest.mock import Mock, create_autospec

import pytest

from tests.fixtures.module_state import preserve_modules


def _load_deprecated_orchestrator_module():
    """Import or reload the module so its deprecation warning is observable."""

    module_name = "app.training._deprecated_orchestrated_training"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        module = importlib.reload(importlib.import_module(module_name))

    warning_text = [str(warning.message) for warning in caught if issubclass(warning.category, DeprecationWarning)]
    assert any("orchestrated_training.py is deprecated" in text for text in warning_text)
    return module


def test_deprecated_training_orchestrator_surface_resolves() -> None:
    with preserve_modules("app.training._deprecated_orchestrated_training"):
        module = _load_deprecated_orchestrator_module()

        assert module.TrainingOrchestrator.__name__ == "TrainingOrchestrator"
        assert module.TrainingOrchestratorConfig.__name__ == "TrainingOrchestratorConfig"
        assert module.TrainingOrchestratorState.__name__ == "TrainingOrchestratorState"
        assert module.get_training_orchestrator().__class__ is module.TrainingOrchestrator


@pytest.mark.parametrize("first", ["archive", "app"])
def test_import_paths_share_one_orchestrator_in_either_order(first):
    # Start clean and without site packages. Reading an archived configuration
    # must not need the training stack or initialize it as an import side effect.
    code = """
import importlib, sys, warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", DeprecationWarning)
    if sys.argv[1] == "app":
        import app.training
    old = importlib.import_module("archive.deprecated_training.orchestrated_training")
    if sys.argv[1] == "archive":
        assert "app.training" not in sys.modules
    assert any("orchestrated_training.py is deprecated" in str(w.message) for w in caught)
    import app.training as public
    from app.training import _deprecated_orchestrated_training as impl

first = old.get_training_orchestrator(old.TrainingOrchestratorConfig(max_checkpoints=2))
first.record_step(257)
assert public.get_training_orchestrator().state.current_step == 257
assert first is public.get_training_orchestrator() is impl.get_training_orchestrator()
for name in ("TrainingOrchestrator", "TrainingOrchestratorConfig", "TrainingOrchestratorState"):
    assert getattr(old, name) is getattr(impl, name) is getattr(public, name)
impl.reset_training_orchestrator()
assert old.get_training_orchestrator() is not first
old.reset_training_orchestrator()
assert public.get_training_orchestrator().state.current_step == 0
"""
    subprocess.run(
        [sys.executable, "-S", "-c", code, first],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize("use_data", [True, False])
def test_configures_current_managers_without_starting_training(tmp_path, monkeypatch, use_data):
    from app.training import TrainingOrchestrator, TrainingOrchestratorConfig, data_coordinator

    data = Mock()
    monkeypatch.setattr(data_coordinator, "get_data_coordinator", data)
    monkeypatch.setattr("app.coordination.training_coordinator.get_training_coordinator", Mock())
    monkeypatch.setattr("app.training.elo_service.get_elo_service", Mock())
    config = TrainingOrchestratorConfig(
        checkpoint_dir=str(tmp_path),
        checkpoint_interval_steps=17,
        max_checkpoints=4,
        enable_rollback=False,
        enable_curriculum=False,
        enable_promotion=False,
        use_data_coordinator=use_data,
    )
    manager = TrainingOrchestrator(config)
    assert asyncio.run(manager.initialize())
    assert manager._checkpoint_manager.checkpoint_dir == tmp_path
    assert manager._checkpoint_manager.config.max_checkpoints == 4
    assert manager._checkpoint_manager.config.checkpoint_interval_steps == 17
    assert ("data_coordinator" in manager.state.managers_loaded) == use_data
    assert data.call_count == int(use_data)
    assert not manager.state.training_active
    asyncio.run(manager.shutdown())


def test_restart_reuses_subscribed_managers(tmp_path, monkeypatch):
    from app.training import TrainingOrchestrator, TrainingOrchestratorConfig

    wire, promotion = Mock(), Mock()
    monkeypatch.setattr("app.training.model_registry.get_model_registry", Mock())
    monkeypatch.setattr("app.training.rollback_manager.RollbackManager", Mock())
    monkeypatch.setattr("app.training.rollback_manager.wire_regression_to_rollback", wire)
    monkeypatch.setattr("app.training.promotion_controller.PromotionController", promotion)
    monkeypatch.setattr("app.coordination.training_coordinator.get_training_coordinator", Mock())
    monkeypatch.setattr("app.training.elo_service.get_elo_service", Mock())
    manager = TrainingOrchestrator(
        TrainingOrchestratorConfig(checkpoint_dir=str(tmp_path), enable_curriculum=False, use_data_coordinator=False)
    )
    for _ in range(2):
        assert asyncio.run(manager.initialize())
        assert "rollback_manager" in manager.state.managers_loaded
        assert "promotion_controller" in manager.state.managers_loaded
        asyncio.run(manager.shutdown())
    wire.assert_called_once()
    promotion.assert_called_once()
    assert manager._rollback_manager is wire.return_value.rollback_manager


@pytest.mark.asyncio
async def test_long_session_reports_progress_only_for_the_owned_job():
    from app.training import TrainingOrchestrator

    manager = TrainingOrchestrator()
    manager.state.initialized = True
    coordinator = manager._training_coordinator = Mock()
    coordinator.start_training.return_value = "long-job"
    with pytest.raises(RuntimeError, match="lost"):
        async with manager.training_context(board_type="hex8", num_players=2):
            manager.record_epoch(7)
            await manager.report_progress()
            coordinator.update_progress.assert_called_once_with("long-job", epochs_completed=7)
            coordinator.update_progress.return_value = False
            await manager.report_progress()
    coordinator.complete_training.assert_called_once_with("long-job", status="failed")
    with pytest.raises(RuntimeError, match="active"):
        await manager.report_progress()
    assert coordinator.update_progress.call_count == 2


def test_checkpoint_calls_use_the_recorded_progress_and_return_paths(tmp_path):
    from app.training import TrainingOrchestrator
    from app.training.checkpoint_unified import UnifiedCheckpointManager

    manager = TrainingOrchestrator()
    # Keep the real call signature. No weights, torch writes or checkpoint events.
    checkpoints = create_autospec(UnifiedCheckpointManager, instance=True)
    manager._checkpoint_manager = checkpoints
    path = str(tmp_path / "fake.pt")
    checkpoints.save_checkpoint.return_value.file_path = path
    checkpoints.get_latest_checkpoint.return_value = checkpoints.save_checkpoint.return_value
    manager.record_step(257)
    manager.record_epoch(8)
    assert manager.save_checkpoint(model_state={}) == path
    progress = checkpoints.save_checkpoint.call_args.kwargs["progress"]
    assert (progress.epoch, progress.global_step) == (8, 257)
    assert manager.get_latest_checkpoint() == path
    manager.record_step(300)
    for error in (OSError("write failed"), pickle.PicklingError("cannot serialize")):
        checkpoints.save_checkpoint.side_effect = error
        assert manager.save_checkpoint(model_state={}) is None
        assert manager.state.last_checkpoint_step == 257


@pytest.mark.asyncio
async def test_legacy_session_releases_only_its_own_slot():
    from app.training import TrainingOrchestrator

    manager = TrainingOrchestrator()
    manager.state.initialized = True
    coordinator = Mock()
    manager._training_coordinator = coordinator
    coordinator.start_training.return_value = None
    with pytest.raises(RuntimeError, match="slot"):
        async with manager.training_context(board_type="hex8", num_players=3):
            pytest.fail("A refused slot must not run the session")
    coordinator.complete_training.assert_not_called()
    coordinator.start_training.return_value = "job-a"
    with pytest.raises(ValueError, match="synthetic"):
        async with manager.training_context(board_type="hex8", num_players=3):
            assert manager.state.training_active
            raise ValueError("synthetic")
    coordinator.start_training.assert_called_with("hex8", 3)
    coordinator.complete_training.assert_called_once_with("job-a", status="failed")
    assert not manager.state.training_active
    coordinator.start_training.return_value = "job-b"
    async with manager.training_context(board_type="square8", num_players=2):
        assert manager.state.training_active
    coordinator.complete_training.assert_called_with("job-b", status="completed")
    assert not manager.state.training_active


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_session_owns_the_slot_request_before_it_returns(cancel):
    from app.training import TrainingOrchestrator

    manager = TrainingOrchestrator()
    manager.state.initialized = True
    coordinator = manager._training_coordinator = Mock()
    loop = asyncio.get_running_loop()
    requested, reply = asyncio.Event(), threading.Event()

    def reserve(board, players):
        if board == "hex8":
            loop.call_soon_threadsafe(requested.set)
            assert reply.wait(5)
        return board

    coordinator.start_training.side_effect = reserve

    async def enter(board):
        async with manager.training_context(board_type=board, num_players=2):
            assert manager.state.training_active

    task = asyncio.create_task(enter("hex8"))
    try:
        await asyncio.wait_for(requested.wait(), timeout=5)
        if cancel:
            task.cancel()
        else:
            with pytest.raises(RuntimeError, match="already"):
                await enter("square8")
    finally:
        reply.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
    coordinator.complete_training.assert_called_once_with("hex8", status="failed" if cancel else "completed")
    assert not manager.state.training_active
    await enter("square8")


@pytest.mark.asyncio
async def test_release_error_does_not_hide_the_session_failure(caplog):
    from app.training import TrainingOrchestrator

    manager = TrainingOrchestrator()
    manager.state.initialized = True
    coordinator = manager._training_coordinator = Mock()
    coordinator.start_training.return_value = "job-c"
    coordinator.complete_training.side_effect = RuntimeError("offline")
    with pytest.raises(ValueError, match="body"):
        async with manager.training_context(board_type="square8", num_players=2):
            raise ValueError("body")
    assert "job-c" in caplog.text
    assert not manager.state.training_active


@pytest.mark.parametrize("teardown", [True, False])
def test_late_reservation_is_released_on_loop_shutdown_or_repeated_cancellation(teardown):
    from app.training import TrainingOrchestrator

    manager = TrainingOrchestrator()
    manager.state.initialized = True
    coordinator = manager._training_coordinator = Mock()
    reply = threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        requested = asyncio.Event()

        def reserve(board, players):
            loop.call_soon_threadsafe(requested.set)
            assert reply.wait(5)
            return "late-job"

        coordinator.start_training.side_effect = reserve

        async def enter():
            async with manager.training_context(board_type="square8", num_players=2):
                pytest.fail("Cancelled context must never start training")

        task = asyncio.create_task(enter())
        await asyncio.wait_for(requested.wait(), timeout=5)
        if teardown:
            # Make the worker reply only once asyncio.run cancels outstanding tasks.
            async def unblock_on_shutdown():
                try:
                    await asyncio.Future()
                finally:
                    reply.set()

            unblock = asyncio.create_task(unblock_on_shutdown())
            await asyncio.sleep(0)
            assert not unblock.done()
            return
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        reply.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    coordinator.complete_training.assert_called_once_with("late-job", status="failed")
    assert not manager.state.training_active
