"""Regression tests for ConfigSyncDaemon exec quoting, staging, and YAML validation."""

from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.coordination import config_sync_daemon
from app.coordination.config_sync_daemon import ConfigSyncDaemon


@pytest.mark.asyncio
async def test_pull_and_push_use_exec_without_shell_or_protect_args_and_handle_spaces(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_dir = tmp_path / "dir with spaces"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "distributed_hosts.yaml"
    cfg_path.write_text("hosts:\n  node-1:\n    ssh_host: 192.0.2.1\n", encoding="utf-8")

    hosts = SimpleNamespace(
        hosts_raw={"node-1": {"ssh_host": "192.0.2.1", "ssh_user": "ubuntu"}}
    )
    monkeypatch.setattr(config_sync_daemon, "load_cluster_config", lambda *_a, **_kw: hosts)
    monkeypatch.setattr(config_sync_daemon, "clear_cluster_config_cache", lambda: None)

    shell_mock = AsyncMock(side_effect=AssertionError("create_subprocess_shell must not be called"))
    monkeypatch.setattr(asyncio, "create_subprocess_shell", shell_mock)

    recorded_cmds: list[tuple[tuple[str, ...], dict]] = []

    async def fake_exec(*cmd: str, **kwargs):
        recorded_cmds.append((cmd, kwargs))
        # On pull, write valid YAML to the local destination argument (last arg).
        if cmd[-1].startswith(str(cfg_dir)):
            Path(cmd[-1]).write_text(
                "hosts:\n  node-1:\n    ssh_host: 192.0.2.2\n", encoding="utf-8"
            )
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    daemon = ConfigSyncDaemon(config_path=str(cfg_path))
    monkeypatch.setattr(daemon, "_get_current_version", lambda: None)

    assert await daemon._pull_config("node-1") is True
    assert await daemon._push_config_to_node("node-1") is True

    shell_mock.assert_not_called()
    assert len(recorded_cmds) == 2

    pull_cmd, pull_kwargs = recorded_cmds[0]
    assert pull_cmd[:3] == ("rsync", "-az", "--checksum")
    assert "-s" not in pull_cmd and "--protect-args" not in pull_cmd
    assert pull_cmd[3] == "ubuntu@192.0.2.1:ringrift/ai-service/config/distributed_hosts.yaml"
    assert pull_cmd[4].startswith(str(cfg_dir))
    assert pull_cmd[4] != str(cfg_path), "Pull must stage into a sibling temp path, not live config"
    assert pull_kwargs.get("start_new_session") is True

    push_cmd, push_kwargs = recorded_cmds[1]
    assert push_cmd == (
        "rsync",
        "-az",
        "--checksum",
        str(cfg_path),
        "ubuntu@192.0.2.1:ringrift/ai-service/config/distributed_hosts.yaml",
    )
    assert "-s" not in push_cmd and "--protect-args" not in push_cmd
    assert push_kwargs.get("start_new_session") is True


@pytest.mark.asyncio
async def test_pull_config_rejects_corrupt_or_empty_yaml_and_preserves_live_config_and_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "distributed_hosts.yaml"
    original_yaml = "hosts:\n  node-1:\n    ssh_host: 192.0.2.1\n"
    cfg_path.write_text(original_yaml, encoding="utf-8")
    os.chmod(cfg_path, 0o640)

    hosts = SimpleNamespace(
        hosts_raw={"node-1": {"ssh_host": "192.0.2.1", "ssh_user": "ubuntu"}}
    )
    monkeypatch.setattr(config_sync_daemon, "load_cluster_config", lambda *_a, **_kw: hosts)
    clear_cache = MagicMock()
    monkeypatch.setattr(config_sync_daemon, "clear_cluster_config_cache", clear_cache)

    daemon = ConfigSyncDaemon(config_path=str(cfg_path))
    monkeypatch.setattr(daemon, "_get_current_version", lambda: None)
    monkeypatch.setattr(
        asyncio,
        "create_subprocess_shell",
        AsyncMock(side_effect=AssertionError("create_subprocess_shell must not be called")),
    )

    for bad_content in ("", "hosts: [unclosed", "- just-a-list\n", "plain-string\n"):
        async def fake_bad_exec(*cmd: str, _content: str = bad_content, **_kwargs):
            Path(cmd[-1]).write_text(_content, encoding="utf-8")
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_bad_exec)
        assert await daemon._pull_config("node-1") is False
        assert cfg_path.read_text(encoding="utf-8") == original_yaml
        assert [p.name for p in tmp_path.iterdir()] == ["distributed_hosts.yaml"]

    clear_cache.assert_not_called()

    # Valid YAML replaces atomically, preserves mode 0o640, clears cache, leaves no staging dirs.
    valid_yaml = "hosts:\n  node-1:\n    ssh_host: 192.0.2.9\n"

    async def fake_good_exec(*cmd: str, **_kwargs):
        Path(cmd[-1]).write_text(valid_yaml, encoding="utf-8")
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_good_exec)
    assert await daemon._pull_config("node-1") is True
    assert cfg_path.read_text(encoding="utf-8") == valid_yaml
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o640
    clear_cache.assert_called_once()
    assert [p.name for p in tmp_path.iterdir()] == ["distributed_hosts.yaml"]
