"""Selfplay work executor - delegates to JobManager for GPU game simulation.

Extracted from P2POrchestrator._execute_claimed_work (Feb 2026).
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from app.config.selfplay_autostart import AUTOSTART_VARIABLE, may_autostart_selfplay
from app.core.async_context import safe_create_task
from scripts.p2p.selfplay_pauses import pause_key, selfplay_pauses

if TYPE_CHECKING:
    from scripts.p2p.managers.job_manager import JobManager
    from scripts.p2p.managers.selfplay_scheduler import SelfplayScheduler

logger = logging.getLogger("p2p_orchestrator")

# How long to watch a new job. Up to five are started one after the other in one
# round of the worker's loop, which is cut off after 300 seconds.
START_WATCH_SECONDS = 20.0


async def execute_selfplay_work(
    work_item: dict[str, Any],
    config: dict[str, Any],
    job_manager: "JobManager",
    selfplay_scheduler: "SelfplayScheduler",
) -> bool:
    """Execute a selfplay work item via JobManager.

    Args:
        work_item: Full work item dict.
        config: Work config sub-dict (board_type, num_players, etc.).
        job_manager: JobManager for spawning selfplay jobs.
        selfplay_scheduler: SelfplayScheduler for tracking diversity.

    Returns:
        False if self-play may not start by itself, if the job is paused on this node,
        or if it failed within its first seconds.
        Otherwise True: the job goes on in the background.
    """
    work_id = work_item.get("work_id", "")

    # Prevent coordinator from spawning selfplay
    from scripts.p2p.managers.work_discovery_manager import _is_selfplay_enabled_for_node
    if not _is_selfplay_enabled_for_node():
        logger.info(f"Skipping selfplay work {work_id}: selfplay_enabled=false for this node")
        return True  # "handled" (just skipped)

    # Such jobs aren't claimed at all; this stops one that arrives another way
    if not may_autostart_selfplay("The work queue"):
        work_item["error"] = f"selfplay_not_started: {AUTOSTART_VARIABLE} is off"
        return False

    board_type = config.get("board_type", "square8")
    num_players = config.get("num_players", 2)
    num_games = config.get("num_games", 500)
    engine_mode = config.get("engine_mode", "mixed")
    engine_extra_args = config.get("engine_extra_args")
    selfplay_model_version = config.get("model_version", "v2")

    key = pause_key(board_type, num_players, engine_mode)
    if selfplay_pauses.remaining(key) > 0:
        work_item["error"] = f"selfplay_paused: {key} keeps failing on this node"
        return False

    # Delegate to JobManager, which goes on after the first seconds
    task = safe_create_task(
        job_manager.run_gpu_selfplay_job(
            job_id=f"pull-{work_id}",
            board_type=board_type,
            num_players=num_players,
            num_games=num_games,
            engine_mode=engine_mode,
            engine_extra_args=engine_extra_args,
            model_version=selfplay_model_version,
        ),
        name=f"selfplay-{work_id}",
        error_callback=lambda t: logger.error(
            f"Selfplay {work_id} failed: {t.exception()}"
        ),
    )

    # Track diversity metrics for monitoring
    selfplay_scheduler.track_diversity({
        "board_type": board_type,
        "num_players": num_players,
        "engine_mode": engine_mode,
    })

    done, _ = await asyncio.wait({task}, timeout=START_WATCH_SECONDS)
    if done and (task.cancelled() or task.exception() or task.result() is False):
        work_item["error"] = f"selfplay_failed_at_start: {key}"
        return False
    return True
