from __future__ import annotations

import shlex
import subprocess
import warnings
from unittest.mock import patch

from app.distributed.hosts import (
    HostConfig,
    SSHExecutor,
)


def _make_executor(host: HostConfig) -> SSHExecutor:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return SSHExecutor(host)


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


def test_explicit_workdir_preserves_home_and_quotes_path():
    executor = _make_executor(HostConfig(name="h1", ssh_host="10.0.0.2"))
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "", "")) as run:
        executor.run("true", cwd="~/work folder")
        assert "cd ~/'work folder' " in run.call_args.args[0][-1]
        executor.run_async("true", "~/log file", cwd="/tmp/work folder")
        line = run.call_args.args[0][-1]
        assert "cd '/tmp/work folder' " in line
        assert "> ~/'log file' " in line
