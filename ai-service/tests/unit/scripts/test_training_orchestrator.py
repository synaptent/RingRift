"""Recorder-only tests verifying training_orchestrator.py never deletes WAL/SHM or DB files."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import training_orchestrator
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


@pytest.mark.asyncio
async def test_cleanup_node_never_deletes_wal_shm_or_game_databases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cleanup_node must not send remote commands that delete data/games/*.db-wal or *.db-shm."""
    orchestrator = training_orchestrator.TrainingOrchestrator()
    recorded_cmds: list[tuple[str, str, str | None]] = []

    async def fake_run_ssh(
        target: str, cmd: str, key: str | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        recorded_cmds.append((target, cmd, key))
        if cmd.startswith("df -BG"):
            return 0, "75G"
        return 0, ""

    monkeypatch.setattr(orchestrator, "_run_ssh", fake_run_ssh)

    node = training_orchestrator.NodeStatus(
        name="nebius-h100-3",
        ssh_target="ubuntu@89.169.110.128",
        free_gb=25.0,
        total_gb=500.0,
        usage_percent=95.0,
        can_train=False,
        can_receive=False,
        training_active=False,
        selfplay_active=True,
        npz_count=5,
        db_count=3,
    )

    freed = await orchestrator.cleanup_node(node, target_free_gb=60.0)

    assert freed == 50.0
    assert recorded_cmds, "Expected SSH commands to be recorded"

    cmds = [cmd for _, cmd, _ in recorded_cmds]
    assert any("logs" in cmd and "-mtime +3 -delete" in cmd for cmd in cmds)
    assert any("~/.cache/pip" in cmd for cmd in cmds)

    for cmd in cmds:
        assert "data/games" not in cmd
        assert ".db" not in cmd
        assert "-wal" not in cmd
        assert "-shm" not in cmd
        assert "-journal" not in cmd


def test_cleanup_priority_order_excludes_database_patterns() -> None:
    """CLEANUP_PRIORITY_ORDER must not list .db, -wal, or -shm patterns."""
    for pattern in training_orchestrator.CLEANUP_PRIORITY_ORDER:
        assert ".db" not in pattern
        assert "-wal" not in pattern
        assert "-shm" not in pattern
