"""Regression tests ensuring watchdog Popen log handles are closed in the parent."""

from __future__ import annotations

import builtins
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"


def _load_script_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _install_tracked_open(monkeypatch, tmp_path: Path, redirected_targets: dict[str, Path]):
    real_open = builtins.open
    opened: list[tuple[str, object]] = []

    def tracking_open(file, mode="r", *args, **kwargs):
        key = str(file)
        target = redirected_targets.get(key, file)
        handle = real_open(target, mode, *args, **kwargs)
        if key in redirected_targets or str(target).startswith(str(tmp_path)):
            opened.append((key, handle))
        return handle

    monkeypatch.setattr(builtins, "open", tracking_open)
    return opened


@pytest.mark.parametrize("fail_popen", [False, True])
def test_cluster_watchdog_closes_log_handles_on_spawn_and_error(
    monkeypatch, tmp_path: Path, fail_popen: bool
):
    mod = _load_script_module("test_cluster_watchdog_mod", "cluster_watchdog.py")
    watchdog = mod.ClusterWatchdog(tmp_path)
    watchdog.logs_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(watchdog, "run_command", lambda *a, **kw: (True, "192.0.2.10"))
    monkeypatch.setattr(mod.time, "sleep", lambda *_a, **_kw: None)

    def fake_popen(*_a, **_kw):
        if fail_popen:
            raise OSError("spawn failed")
        return SimpleNamespace(pid=4242)

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    opened = _install_tracked_open(monkeypatch, tmp_path, {})

    p2p_ok = watchdog.start_p2p()
    master_ok = watchdog.start_master_loop()

    assert p2p_ok is (not fail_popen)
    assert master_ok is (not fail_popen)
    assert len(opened) == 2
    assert all(handle.closed for _, handle in opened)


@pytest.mark.parametrize("fail_popen", [False, True])
def test_master_loop_watchdog_closes_stdout_and_stderr_handles(
    monkeypatch, tmp_path: Path, fail_popen: bool
):
    mod = _load_script_module("test_master_loop_watchdog_mod", "master_loop_watchdog.py")
    monkeypatch.setattr(mod, "AI_SERVICE_ROOT", tmp_path)
    monkeypatch.setattr(mod, "build_master_loop_command", lambda: ["python3", "master_loop.py"])
    monkeypatch.setattr(mod.time, "sleep", lambda *_a, **_kw: None)

    def fake_popen(*_a, **_kw):
        if fail_popen:
            raise OSError("spawn failed")
        return SimpleNamespace(pid=5151, poll=lambda: None, returncode=None)

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    opened = _install_tracked_open(monkeypatch, tmp_path, {})

    watchdog = mod.MasterLoopWatchdog.__new__(mod.MasterLoopWatchdog)
    ok = watchdog._start_master_loop()

    assert ok is (not fail_popen)
    assert len(opened) == 2
    assert all(handle.closed for _, handle in opened)


def test_master_loop_watchdog_closes_stdout_when_stderr_open_fails(
    monkeypatch, tmp_path: Path
):
    mod = _load_script_module("test_master_loop_watchdog_err_mod", "master_loop_watchdog.py")
    monkeypatch.setattr(mod, "AI_SERVICE_ROOT", tmp_path)
    monkeypatch.setattr(mod, "build_master_loop_command", lambda: ["python3", "master_loop.py"])

    real_open = builtins.open
    opened: list[object] = []

    def fail_second_open(file, mode="r", *args, **kwargs):
        if str(file).endswith("master_loop.error.log"):
            raise OSError("cannot open error log")
        handle = real_open(file, mode, *args, **kwargs)
        if str(file).endswith("master_loop.log"):
            opened.append(handle)
        return handle

    monkeypatch.setattr(builtins, "open", fail_second_open)

    watchdog = mod.MasterLoopWatchdog.__new__(mod.MasterLoopWatchdog)
    assert watchdog._start_master_loop() is False
    assert len(opened) == 1
    assert opened[0].closed


@pytest.mark.parametrize("fail_popen", [False, True])
def test_monitor_cluster_10h_closes_restart_log_handle(
    monkeypatch, tmp_path: Path, fail_popen: bool
):
    mod = _load_script_module("test_monitor_cluster_10h_mod", "monitor_cluster_10h.py")
    monkeypatch.setattr(mod, "LOG_FILE", tmp_path / "monitor_cluster_10h.log")
    monkeypatch.setattr(mod.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(mod.time, "sleep", lambda *_a, **_kw: None)

    def fake_popen(*_a, **_kw):
        if fail_popen:
            raise OSError("spawn failed")
        return SimpleNamespace(pid=6161)

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    redirected = {"/tmp/p2p_restart.log": tmp_path / "p2p_restart.log"}
    opened = _install_tracked_open(monkeypatch, tmp_path, redirected)

    ok = mod.restart_local_p2p()

    restart_handles = [handle for key, handle in opened if key == "/tmp/p2p_restart.log"]
    assert ok is (not fail_popen)
    assert len(restart_handles) == 1
    assert restart_handles[0].closed


@pytest.mark.parametrize("fail_popen", [False, True])
def test_p2p_watchdog_closes_log_handle(
    monkeypatch, tmp_path: Path, fail_popen: bool
):
    mod = _load_script_module("test_p2p_watchdog_mod", "p2p_watchdog.py")
    script_path = tmp_path / "ai-service" / "scripts" / "p2p_orchestrator.py"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text("# stub\n", encoding="utf-8")

    def fake_popen(*_a, **_kw):
        if fail_popen:
            raise OSError("spawn failed")
        return SimpleNamespace(pid=7171)

    monkeypatch.setattr(mod, "is_systemd_service_available", lambda: False)
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    redirected = {"/tmp/p2p.log": tmp_path / "p2p.log"}
    opened = _install_tracked_open(monkeypatch, tmp_path, redirected)

    ok = mod.start_p2p("node-1", 8770, ["192.0.2.20:8770"], str(tmp_path))

    p2p_handles = [handle for key, handle in opened if key == "/tmp/p2p.log"]
    assert ok is (not fail_popen)
    assert len(p2p_handles) == 1
    assert p2p_handles[0].closed
