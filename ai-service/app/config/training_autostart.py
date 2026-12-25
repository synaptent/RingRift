"""One setting for every place that starts training, evaluation or tournaments without being asked."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from typing import TypeVar

logger = logging.getLogger(__name__)

AUTOSTART_VARIABLE = "RINGRIFT_TRAINING_AUTOSTART"

# Background programs (names of DaemonType) that train, prepare training data with a network,
# play evaluation games or ask for one of these.
TRAINING_PROGRAMS = frozenset({
    "TRAINING_TRIGGER",
    "NNUE_TRAINING",
    "CASCADE_TRAINING",
    "CONTINUOUS_TRAINING_LOOP",
    "DISTILLATION",
    "EVALUATION",
    "TOURNAMENT_DAEMON",
    "UNEVALUATED_MODEL_SCANNER",
    "STALE_EVALUATION",
    "BACKLOG_EVALUATION",
    "COMPREHENSIVE_MODEL_SCAN",
    "CANONICAL_MODEL_WATCHDOG",
    "ONLINE_MERGE",
    "AUTO_PROMOTION",
    # Recalculates old training data with a newly promoted network
    "REANALYSIS",
    # Plays nothing itself, but cannot start without EVALUATION and AUTO_PROMOTION
    "MODEL_DISTRIBUTION",
})

_Program = TypeVar("_Program")

_reported: set[str] = set()


def may_autostart_training(route: str) -> bool:
    """Whether training, evaluation and tournaments may start by themselves.

    Off unless RINGRIFT_TRAINING_AUTOSTART is true. Whatever creates such a job on its own
    asks here first. Requests by hand (`POST /training/start`) don't, and neither do the
    workers, so a job that somebody put into the queue still runs.

    Args:
        route: The place that asks, for the log. It is named there once per process.
    """
    if os.environ.get(AUTOSTART_VARIABLE, "").strip().lower() in ("1", "true", "yes"):
        return True
    if route not in _reported:
        _reported.add(route)
        logger.info(
            f"{route} starts no training, evaluation or tournament: {AUTOSTART_VARIABLE} is off. "
            f"Set {AUTOSTART_VARIABLE}=true to switch it on"
        )
    return False


def allow_training_in_this_process(command: str) -> None:
    """Switch the setting on for a command that somebody started to train or evaluate.

    Such a command does part of its work through the data pipeline, which asks the setting.
    It holds for this process and the ones it starts, and for nothing else on the computer.
    """
    os.environ[AUTOSTART_VARIABLE] = "true"
    logger.info(f"{command} was started by hand to train or evaluate: {AUTOSTART_VARIABLE}=true for this run only")


def without_training_programs(programs: Iterable[_Program], route: str) -> list[_Program]:
    """The programs (DaemonType) that may start by themselves, in the same order."""
    programs = list(programs)
    allowed = [program for program in programs if program.name not in TRAINING_PROGRAMS]
    if len(allowed) == len(programs) or may_autostart_training(route):
        return programs
    return allowed
