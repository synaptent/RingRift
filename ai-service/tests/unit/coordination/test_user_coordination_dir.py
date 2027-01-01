"""Tests for the shared get_user_coordination_dir helper."""

from __future__ import annotations

import os
from pathlib import Path

from app.coordination import (
    cross_process_events,
    orchestrator_registry,
    queue_monitor,
    sync_mutex,
)
from app.utils.paths import get_user_coordination_dir


def test_coordination_modules_share_get_user_coordination_dir() -> None:
    """All four coordination modules reuse the single shared path helper."""
    for module in (
        cross_process_events,
        orchestrator_registry,
        queue_monitor,
        sync_mutex,
    ):
        assert module._get_user_coordination_dir is get_user_coordination_dir


def test_env_override_takes_precedence(monkeypatch) -> None:
    monkeypatch.setenv("RINGRIFT_COORDINATION_DIR", "/custom/coord/path")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    assert get_user_coordination_dir() == Path("/custom/coord/path")


def test_xdg_runtime_dir_used_when_no_override(monkeypatch) -> None:
    monkeypatch.delenv("RINGRIFT_COORDINATION_DIR", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    assert get_user_coordination_dir() == Path("/run/user/1000/ringrift_coordination")


def test_tmp_fallback_for_non_root_uid(monkeypatch) -> None:
    monkeypatch.delenv("RINGRIFT_COORDINATION_DIR", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(os, "getuid", lambda: 1001, raising=False)
    assert get_user_coordination_dir() == Path("/tmp/ringrift_coordination_1001")


def test_tmp_fallback_for_root_and_missing_getuid(monkeypatch) -> None:
    monkeypatch.delenv("RINGRIFT_COORDINATION_DIR", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)

    monkeypatch.setattr(os, "getuid", lambda: 0, raising=False)
    assert get_user_coordination_dir() == Path("/tmp/ringrift_coordination")

    monkeypatch.delattr(os, "getuid", raising=False)
    assert get_user_coordination_dir() == Path("/tmp/ringrift_coordination")
