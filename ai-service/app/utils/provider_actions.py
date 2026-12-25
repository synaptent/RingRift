"""One setting for programs that rent, restart or replace computers at a cloud provider.

These actions cost money or delete a computer's disk, so no program takes them
by itself unless somebody switched the setting on.
"""

from __future__ import annotations

import logging

from app.utils.env_config import get_bool

PROVIDER_ACTIONS_SETTING = "RINGRIFT_PROVIDER_ACTIONS_ENABLED"


def provider_actions_enabled() -> bool:
    """Whether programs may rent, restart or replace rented computers by themselves."""
    return get_bool(PROVIDER_ACTIONS_SETTING, default=False)


def log_provider_actions_off(logger: logging.Logger, program: str, what: str) -> None:
    """Say at the start of a program what it leaves out, and how to switch it on."""
    logger.info(f"[{program}] Off: {what}. Set {PROVIDER_ACTIONS_SETTING}=true to switch it on.")
