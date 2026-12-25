"""Recorder-only tests verifying dynamic_space_manager.py never deletes game databases."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.utils.game_files import _GAME_FILE_PARTS
from scripts import dynamic_space_manager
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


@pytest.mark.asyncio
async def test_cleanup_node_data_never_deletes_game_databases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cleanup_node_data must not send remote commands that inspect or delete data/games/*.db."""
    recorded_cmds: list[tuple[str, str]] = []

    def fake_run_ssh(host: str, cmd: str, timeout: int = 60) -> tuple[int, str]:
        recorded_cmds.append((host, cmd))
        if cmd.startswith("df -BG"):
            return 0, "/dev/vda1 500G 290G 210G 58%"
        if cmd.startswith("du -sG"):
            return 0, "42G"
        return 0, "Done"

    monkeypatch.setattr(dynamic_space_manager, "run_ssh", fake_run_ssh)

    node = dynamic_space_manager.TrainingNode(
        name="test-node",
        ssh_target="ubuntu@192.0.2.10",
        data_path="~/ringrift/ai-service",
    )
    status = dynamic_space_manager.DiskStatus(
        node_name=node.name,
        total_gb=500.0,
        used_gb=310.0,
        free_gb=190.0,
        usage_percent=62.0,
        needs_cleanup=True,
        games_dir_size_gb=42.0,
    )

    freed_gb = await dynamic_space_manager.cleanup_node_data(node, status)

    assert freed_gb == 20
    assert recorded_cmds, "Expected SSH commands to be recorded"

    cmds = [cmd for _, cmd in recorded_cmds]
    # Still cleans logs, old checkpoints, and caches, then refreshes disk status.
    assert any("models/*/" in cmd and "*.pth" in cmd for cmd in cmds)
    assert any("~/.cache/pip" in cmd for cmd in cmds)

    # Old logs go, but not those whose name says that they may hold games.
    log_cmd = next(cmd for cmd in cmds if cmd.startswith("find "))
    cmds.remove(log_cmd)
    assert "/logs -name '*.log' -mtime +7 " in log_cmd
    for part in _GAME_FILE_PARTS:
        assert f"! -iname '*{part}*'" in log_cmd
    assert "! -ipath '*quarantine*'" in log_cmd

    # Never probes sqlite3 or removes any database / WAL / SHM files.
    for cmd in cmds:
        assert "sqlite3" not in cmd
        assert ".db" not in cmd
        assert "-wal" not in cmd
        assert "-shm" not in cmd
        if "data/games" in cmd:
            assert cmd.startswith("du -sG "), f"Unexpected command touching data/games: {cmd}"


def test_docstrings_do_not_promise_deleting_databases() -> None:
    """Docstrings must not claim cleanup_node_data deletes or archives databases."""
    module_doc = (dynamic_space_manager.__doc__ or "").lower()
    fn_doc = (dynamic_space_manager.cleanup_node_data.__doc__ or "").lower()

    assert "delete empty databases" not in fn_doc
    assert "archive low-quality databases" not in fn_doc
    assert "low-quality or old data" not in module_doc
