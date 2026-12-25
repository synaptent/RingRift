"""One setting for every place that starts self-play without being asked."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

AUTOSTART_VARIABLE = "RINGRIFT_SELFPLAY_AUTOSTART"

_reported: set[str] = set()


def may_autostart_selfplay(route: str) -> bool:
    """Whether self-play may start by itself. Off unless RINGRIFT_SELFPLAY_AUTOSTART is true.

    Every loop, daemon and queue worker that starts self-play on its own asks here first.
    Requests by hand (`POST /selfplay/start`, `POST /start_job`) don't.

    Args:
        route: The place that asks, for the log. It is named there once per process.
    """
    if os.environ.get(AUTOSTART_VARIABLE, "").strip().lower() in ("1", "true", "yes"):
        return True
    if route not in _reported:
        _reported.add(route)
        logger.info(f"{route} starts no self-play: {AUTOSTART_VARIABLE} is off")
    return False
