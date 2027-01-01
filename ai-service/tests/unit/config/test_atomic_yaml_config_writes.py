"""Regression tests for atomic YAML config writes in cluster_config and unified_node_health_daemon.

Verifies that mid-write failures during YAML serialization/writing preserve
pre-existing cluster config files untouched and leave zero temporary files across:
1. app.config.cluster_config.add_or_update_node()
2. app.config.cluster_config.remove_node()
3. app.coordination.unified_node_health_daemon.UnifiedNodeHealthDaemon._sync_hosts_config()
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from app.config import cluster_config
from app.coordination import unified_node_health_daemon

_REAL_SAFE_DUMP = yaml.safe_dump
_REAL_DUMP = yaml.dump


def _failing_yaml_dump(*_args: Any, **_kwargs: Any) -> None:
    stream = _args[1] if len(_args) > 1 else _kwargs.get("stream")
    if stream is not None:
        stream.write("hosts:\n  partial: ")
    raise OSError("simulated disk full mid-write")


def test_cluster_config_add_or_update_node_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "hosts.yaml"
    original = "hosts:\n  node-a:\n    ssh_host: 192.0.2.10\n"
    cfg.write_text(original, encoding="utf-8")

    monkeypatch.setattr(yaml, "safe_dump", _failing_yaml_dump)
    assert (
        cluster_config.add_or_update_node(
            "node-b", {"ssh_host": "192.0.2.11"}, config_path=cfg
        )
        is False
    )
    assert cfg.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [cfg]

    monkeypatch.setattr(yaml, "safe_dump", _REAL_SAFE_DUMP)
    assert (
        cluster_config.add_or_update_node(
            "node-b", {"ssh_host": "192.0.2.11"}, config_path=cfg
        )
        is True
    )
    loaded = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert loaded["hosts"]["node-b"]["ssh_host"] == "192.0.2.11"
    assert list(tmp_path.iterdir()) == [cfg]


def test_cluster_config_remove_node_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "hosts.yaml"
    original = (
        "hosts:\n"
        "  node-a:\n"
        "    ssh_host: 192.0.2.10\n"
        "  node-b:\n"
        "    ssh_host: 192.0.2.11\n"
    )
    cfg.write_text(original, encoding="utf-8")

    monkeypatch.setattr(yaml, "safe_dump", _failing_yaml_dump)
    assert cluster_config.remove_node("node-b", config_path=cfg) is False
    assert cfg.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [cfg]

    monkeypatch.setattr(yaml, "safe_dump", _REAL_SAFE_DUMP)
    assert cluster_config.remove_node("node-b", config_path=cfg) is True
    loaded = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert "node-b" not in loaded["hosts"]
    assert "node-a" in loaded["hosts"]
    assert list(tmp_path.iterdir()) == [cfg]


@pytest.mark.asyncio
async def test_unified_node_health_daemon_sync_hosts_config_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "hosts.yaml"
    original = "hosts:\n  node-a:\n    tailscale_ip: 192.0.2.10\n"
    cfg.write_text(original, encoding="utf-8")

    fake_health = SimpleNamespace(
        state=SimpleNamespace(value="healthy"),
        consecutive_failures=0,
        instance=SimpleNamespace(tailscale_ip="192.0.2.20"),
    )
    daemon = unified_node_health_daemon.UnifiedNodeHealthDaemon.__new__(
        unified_node_health_daemon.UnifiedNodeHealthDaemon
    )
    daemon._daemon_config = SimpleNamespace(hosts_config_path=str(cfg))
    daemon.health_orchestrator = SimpleNamespace(
        get_node_health=lambda _host_id: fake_health
    )

    monkeypatch.setattr(unified_node_health_daemon.yaml, "dump", _failing_yaml_dump)
    await daemon._sync_hosts_config()
    assert cfg.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [cfg]

    monkeypatch.setattr(unified_node_health_daemon.yaml, "dump", _REAL_DUMP)
    await daemon._sync_hosts_config()
    loaded = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert loaded["hosts"]["node-a"]["tailscale_ip"] == "192.0.2.20"
    assert list(tmp_path.iterdir()) == [cfg]
