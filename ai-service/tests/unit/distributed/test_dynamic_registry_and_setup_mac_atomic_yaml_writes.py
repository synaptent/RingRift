"""Regression tests for atomic YAML config writes in dynamic_registry and setup_mac_coordinators."""

from __future__ import annotations

import builtins
import os
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from app.distributed import dynamic_registry, hosts
from scripts import setup_mac_coordinators

_REAL_OPEN = builtins.open
_REAL_PATH_OPEN = Path.open


class _PartialFailStream:
    """Wrap a writable stream so the first write writes partial bytes then fails."""

    def __init__(self, inner: Any, message: str = "simulated disk full") -> None:
        self._inner = inner
        self._message = message

    def write(self, data: str) -> int:
        if data:
            self._inner.write(data[: min(len(data), 10)])
            self._inner.flush()
        raise OSError(self._message)

    def __enter__(self) -> _PartialFailStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return self._inner.__exit__(exc_type, exc, tb)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _patch_mid_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    target_dir: Path,
    *,
    fail_on_write_index: int = 1,
) -> None:
    """Fail the Nth text write open inside target_dir (direct or .atomic-* staged)."""
    resolved_dir = target_dir.resolve()
    write_opens = {"count": 0}

    def _is_target_write(path_obj: Path, mode: str) -> bool:
        if "w" not in mode or "b" in mode:
            return False
        resolved = path_obj.resolve()
        if resolved.parent == resolved_dir:
            return True
        return (
            resolved.parent.parent == resolved_dir
            and resolved.parent.name.startswith(".atomic-")
        )

    def _maybe_wrap(handle: Any, path_obj: Path, mode: str) -> Any:
        if isinstance(handle, _PartialFailStream):
            return handle
        if _is_target_write(path_obj, mode):
            write_opens["count"] += 1
            if write_opens["count"] == fail_on_write_index:
                return _PartialFailStream(handle)
        return handle

    def _patched_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = _REAL_OPEN(file, mode, *args, **kwargs)
        if isinstance(file, (str, os.PathLike)):
            return _maybe_wrap(handle, Path(file), mode)
        return handle

    def _patched_path_open(
        self: Path, mode: str = "r", *args: Any, **kwargs: Any
    ) -> Any:
        handle = _REAL_PATH_OPEN(self, mode, *args, **kwargs)
        return _maybe_wrap(handle, self, mode)

    monkeypatch.setattr(builtins, "open", _patched_open)
    monkeypatch.setattr(Path, "open", _patched_path_open)


def _leftover_staging_entries(directory: Path) -> list[str]:
    return [p.name for p in directory.iterdir() if p.name.startswith(".atomic-")]


def test_dynamic_registry_update_yaml_config_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "distributed_hosts.yaml"
    original_cfg = {
        "hosts": {
            "host-1": {
                "ssh_host": "192.0.2.10",
                "ssh_port": 22,
            }
        }
    }
    cfg_path.write_text(
        yaml.safe_dump(original_cfg, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )

    registry = dynamic_registry.DynamicHostRegistry.__new__(
        dynamic_registry.DynamicHostRegistry
    )
    registry._lock = threading.RLock()
    registry._nodes = {
        "host-1": dynamic_registry.DynamicNodeInfo(
            node_id="host-1",
            static_host="192.0.2.10",
            static_port=22,
            dynamic_host="192.0.2.20",
            dynamic_port=2222,
        )
    }

    monkeypatch.setattr(hosts, "get_ai_service_dir", lambda: tmp_path)
    monkeypatch.setattr(hosts, "CONFIG_FILE_PATH", "config/distributed_hosts.yaml")

    # 2nd text write in cfg_dir is config_path (1st is backup_path).
    _patch_mid_write_failure(monkeypatch, cfg_dir, fail_on_write_index=2)
    ok = registry.update_yaml_config()
    assert ok is False
    assert yaml.safe_load(cfg_path.read_text(encoding="utf-8")) == original_cfg
    assert _leftover_staging_entries(cfg_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(hosts, "get_ai_service_dir", lambda: tmp_path)
    monkeypatch.setattr(hosts, "CONFIG_FILE_PATH", "config/distributed_hosts.yaml")
    ok = registry.update_yaml_config()
    assert ok is True
    updated = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert updated["hosts"]["host-1"]["ssh_host"] == "192.0.2.20"
    assert updated["hosts"]["host-1"]["ssh_port"] == 2222
    assert _leftover_staging_entries(cfg_dir) == []


def test_setup_mac_coordinators_update_hosts_config_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "distributed_hosts.yaml"
    original_cfg = {
        "hosts": {
            "existing-node": {
                "ssh_host": "192.0.2.1",
                "role": "coordinator",
            }
        },
        "p2p_voters": ["existing-node"],
    }
    cfg_path.write_text(
        yaml.safe_dump(original_cfg, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )

    node = setup_mac_coordinators.MacNode(
        name="host-2",
        ip="192.0.2.22",
        ssh_user="testuser",
        accessible=True,
        chip="arm64",
    )

    monkeypatch.setattr(setup_mac_coordinators, "CONFIG_PATH", cfg_path)
    _patch_mid_write_failure(monkeypatch, cfg_dir, fail_on_write_index=1)
    ok = setup_mac_coordinators.update_hosts_config([node], dry_run=False)
    assert ok is False
    assert yaml.safe_load(cfg_path.read_text(encoding="utf-8")) == original_cfg
    assert _leftover_staging_entries(cfg_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(setup_mac_coordinators, "CONFIG_PATH", cfg_path)
    ok = setup_mac_coordinators.update_hosts_config([node], dry_run=False)
    assert ok is True
    updated = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert "host-2" in updated["hosts"]
    assert updated["hosts"]["host-2"]["ssh_host"] == "192.0.2.22"
    assert "host-2" in updated["p2p_voters"]
    assert _leftover_staging_entries(cfg_dir) == []
