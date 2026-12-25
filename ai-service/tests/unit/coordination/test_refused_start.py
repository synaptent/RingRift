"""The AI service goes on if the programs for its node role can't be started."""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from app import main
from app.coordination.daemon_lifecycle import DependencyValidationError

REFUSAL = "auto_sync depends on data_pipeline, but data_pipeline is not in the startup list"


@pytest.mark.parametrize("refused", [True, False])
def test_waiting_events_are_let_go_and_the_missing_program_is_named(refused, monkeypatch, caplog):
    monkeypatch.setenv("RINGRIFT_NODE_ROLE", "coordinator")
    monkeypatch.delenv("RINGRIFT_START_DAEMONS", raising=False)
    monkeypatch.setattr(main, "_should_run_coordination_daemons", lambda: True)
    for resource in ("HAS_EVENT_HELPERS", "HAS_COORDINATOR_REGISTRY", "HAS_MODEL_CACHE", "HAS_DB_UTILS"):
        monkeypatch.setattr(main, resource, False)
    manager = MagicMock(start=AsyncMock(), shutdown=AsyncMock(), start_all=AsyncMock(return_value={}))
    if refused:
        manager.start_all.side_effect = DependencyValidationError(REFUSAL)
    monkeypatch.setattr(main, "get_daemon_manager", lambda: manager)
    monkeypatch.setattr(
        "app.coordination.feedback_loop_controller.get_feedback_loop_controller",
        lambda: MagicMock(start=AsyncMock()),
    )
    steps = []
    for step in ("hold_waiting_events", "stop_holding_waiting_events"):
        monkeypatch.setattr(
            f"app.coordination.event_queue_reading.{step}", lambda program, step=step: steps.append(step)
        )

    async def run():
        async with main.lifespan(main.app):
            pass

    with caplog.at_level(logging.INFO):
        asyncio.run(run())

    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR and "[Startup]" in r.getMessage()]
    if refused:
        assert steps == ["hold_waiting_events", "stop_holding_waiting_events"]
        assert len(errors) == 1 and REFUSAL in errors[0]
    else:
        assert steps == ["hold_waiting_events"]  # start_all() releases them itself
        assert errors == []
    manager.start.assert_awaited_once_with(main.DaemonType.EVENT_ROUTER)
    manager.start_all.assert_awaited_once()
