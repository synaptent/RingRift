"""Focused parity, security, and edge-case tests for app.distributed.hosts."""

from __future__ import annotations

import shlex
import subprocess
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.distributed import hosts as hosts_mod
from app.distributed.hosts import (
    BOARD_MEMORY_REQUIREMENTS,
    HostConfig,
    HostMemoryInfo,
    SSHExecutor,
    get_eligible_hosts_for_board,
    get_host_status,
    load_remote_hosts,
)


def _make_executor(host: HostConfig) -> SSHExecutor:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return SSHExecutor(host)


def test_load_remote_hosts_handles_empty_yaml_and_null_entries(tmp_path: Path):
    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("")
    assert load_remote_hosts(str(empty_yaml)) == {}

    null_hosts_yaml = tmp_path / "null_hosts.yaml"
    null_hosts_yaml.write_text("hosts:\n")
    assert load_remote_hosts(str(null_hosts_yaml)) == {}

    null_entry_yaml = tmp_path / "null_entry.yaml"
    null_entry_yaml.write_text("hosts:\n  worker-a:\n  worker-b:\n    ssh_host: 10.0.0.5\n")
    loaded = load_remote_hosts(str(null_entry_yaml))
    assert "worker-a" in loaded
    assert loaded["worker-a"].ssh_host == "worker-a"
    assert loaded["worker-b"].ssh_host == "10.0.0.5"


def test_load_remote_hosts_explicit_config_does_not_pollute_global_cache(tmp_path: Path):
    hosts_mod._HOST_CONFIG_CACHE.clear()
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text("hosts:\n  ephemeral-node:\n    ssh_host: 10.1.2.3\n")
    try:
        loaded = load_remote_hosts(str(custom_yaml))
        assert "ephemeral-node" in loaded
        assert "ephemeral-node" not in hosts_mod._HOST_CONFIG_CACHE
    finally:
        hosts_mod._HOST_CONFIG_CACHE.clear()


def test_ssh_executor_timeout_with_bytes_stderr_does_not_crash():
    host = HostConfig(name="h1", ssh_host="10.0.0.2", tailscale_ip="100.64.0.2")
    executor = _make_executor(host)

    # subprocess.TimeoutExpired stores bytes for stdout/stderr even when text=True!
    timeout_exc = subprocess.TimeoutExpired(
        cmd=["ssh"],
        timeout=5,
        output=b"partial stdout",
        stderr=b"Connection timed out",
    )
    ok_proc = subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout="ok\n", stderr="")

    with patch("subprocess.run", side_effect=[timeout_exc, ok_proc]):
        res = executor.run("echo ok", timeout=5)

    assert res.returncode == 0
    assert res.stdout == "ok\n"


def test_ssh_executor_timeout_on_all_targets_returns_str_stdout_stderr():
    host = HostConfig(name="h1", ssh_host="10.0.0.2")
    executor = _make_executor(host)

    timeout_exc = subprocess.TimeoutExpired(
        cmd=["ssh"],
        timeout=5,
        output=b"raw out",
        stderr=b"raw err",
    )
    with patch("subprocess.run", side_effect=timeout_exc):
        res = executor.run("echo ok", timeout=5)
        res_async = executor.run_async("echo ok", "/tmp/log.txt")
        res_scp = executor.scp_from("/r/f", "/l/f", timeout=5)

    for r in (res, res_async, res_scp):
        assert r.returncode == 255
        assert isinstance(r.stdout, str)
        assert isinstance(r.stderr, str)


def test_get_process_memory_uses_shlex_quote_preventing_shell_injection():
    host = HostConfig(name="h1", ssh_host="10.0.0.2")
    executor = _make_executor(host)
    malicious_pattern = "python'; rm -rf / #"
    captured: list[str] = []

    def fake_run(cmd, timeout=10):
        captured.append(cmd)
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="256\n", stderr="")

    with patch.object(executor, "run", side_effect=fake_run):
        mem = executor.get_process_memory(malicious_pattern)

    assert mem == 256
    assert shlex.quote(malicious_pattern) in captured[0]


def test_run_async_quotes_log_file_path():
    host = HostConfig(name="h1", ssh_host="10.0.0.2")
    executor = _make_executor(host)
    captured_cmds: list[list[str]] = []

    def fake_subproc(cmd, **kwargs):
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    with patch("subprocess.run", side_effect=fake_subproc):
        executor.run_async("python train.py", "/tmp/my logs/run'1.log")

    remote_cmd = captured_cmds[0][-1]
    assert shlex.quote("/tmp/my logs/run'1.log") in remote_cmd


def test_board_memory_requirements_includes_hex8_and_case_insensitive_lookup():
    assert "hex8" in BOARD_MEMORY_REQUIREMENTS
    hosts_mod._HOST_MEMORY_CACHE.clear()
    try:
        hosts_mod._HOST_MEMORY_CACHE["small"] = HostMemoryInfo(total_gb=16, available_gb=12)
        hosts_mod._HOST_MEMORY_CACHE["big"] = HostMemoryInfo(total_gb=64, available_gb=48)
        # Uppercase "HEXAGONAL" previously fell back to 8GB default and included 16GB "small"!
        eligible = get_eligible_hosts_for_board("HEXAGONAL", ["small", "big"])
        assert eligible == ["big"]
    finally:
        hosts_mod._HOST_MEMORY_CACHE.clear()


def test_host_config_http_worker_url_brackets_ipv6_and_cloudflare_no_double_user():
    h_v6 = HostConfig(name="v6", ssh_host="2001:db8::1", worker_port=8765)
    assert h_v6.http_worker_url == "http://[2001:db8::1]:8765"

    h_cf = HostConfig(
        name="cf",
        ssh_host="10.0.0.1",
        ssh_user="ubuntu",
        cloudflare_tunnel="ubuntu@tunnel.example.com",
    )
    assert h_cf.cloudflare_ssh_target == "ubuntu@tunnel.example.com"


def test_get_host_status_handles_explicit_null_status():
    host = HostConfig(name="h1", ssh_host="10.0.0.1", properties={"status": None})
    assert get_host_status(host) == "ready"
    assert hosts_mod.is_host_ready(host) is True


def test_build_ssh_cmd_handles_invalid_connect_timeout_env(monkeypatch):
    host = HostConfig(name="h1", ssh_host="10.0.0.1")
    executor = _make_executor(host)

    monkeypatch.setenv("RINGRIFT_SSH_CONNECT_TIMEOUT", "not-a-number")
    cmd = executor._build_ssh_cmd("10.0.0.1")
    assert "ConnectTimeout=30" in cmd

    monkeypatch.setenv("RINGRIFT_SSH_CONNECT_TIMEOUT", "-5")
    cmd2 = executor._build_ssh_cmd("10.0.0.1")
    assert "ConnectTimeout=30" in cmd2


def test_build_cloudflare_proxy_command_quotes_tokens():
    host = HostConfig(
        name="cf",
        ssh_host="10.0.0.1",
        cloudflare_tunnel="node.example.com",
        cloudflare_service_token_id="id with space",
        cloudflare_service_token_secret="sec;ret",
    )
    executor = _make_executor(host)
    proxy_cmd = executor._build_cloudflare_proxy_command()
    parsed = shlex.split(proxy_cmd)
    assert parsed[parsed.index("--service-token-id") + 1] == "id with space"
    assert parsed[parsed.index("--service-token-secret") + 1] == "sec;ret"


def test_get_remote_memory_gb_clamps_available_and_handles_bad_output():
    host = HostConfig(name="h1", ssh_host="10.0.0.2", memory_gb=32)
    with patch(
        "subprocess.run",
        return_value=SimpleNamespace(returncode=0, stdout="999\n", stderr=""),
    ):
        total_gb, avail_gb = hosts_mod.get_remote_memory_gb(host)
    assert total_gb == 32
    assert 0 <= avail_gb <= total_gb

    with patch(
        "subprocess.run",
        return_value=SimpleNamespace(returncode=0, stdout="not-an-int\n", stderr=""),
    ):
        total_gb2, avail_gb2 = hosts_mod.get_remote_memory_gb(host)
    assert total_gb2 == 32
    assert avail_gb2 == 16
