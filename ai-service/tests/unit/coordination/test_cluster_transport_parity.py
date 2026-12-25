"""Regression & parity tests for app.coordination.cluster_transport.

Covers SSH shlex quoting, subprocess reaping on timeout/cancellation,
Tailscale-to-hostname HTTP failover, IPv6 URL bracketing & scheme,
HTTP path-traversal rejection, full circuit-breaker reset, non-destructive
health summary on HALF_OPEN, null/malformed YAML resilience, returned-result
corruption tracking, direction/JSON/endpoint normalization, binary stderr
decoding, and thread-safe singleton initialization.
"""

from __future__ import annotations

import asyncio
import base64
import shlex
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import app.coordination.cluster_transport as ct_mod
from app.coordination.circuit_breaker_base import CircuitState
from app.coordination.cluster_transport import (
    ClusterTransport,
    NodeConfig,
    TransportResult,
    is_node_nat_blocked,
)


class _LiveProc:
    """Subprocess double simulating a live child (returncode=None) with kill/wait tracking."""

    def __init__(
        self,
        *,
        returncode: int | None = None,
        communicate_side_effect: BaseException | None = None,
        communicate_result: tuple[bytes, bytes] = (b"", b""),
        wait_side_effect: BaseException | None = None,
    ) -> None:
        self.returncode = returncode
        self._communicate_side_effect = communicate_side_effect
        self._communicate_result = communicate_result
        self._wait_side_effect = wait_side_effect
        self.killed = False
        self.wait_calls = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        self.wait_calls += 1
        if self._wait_side_effect is not None and not self.killed:
            raise self._wait_side_effect
        return self.returncode if self.returncode is not None else 0

    async def communicate(self, *_args, **_kwargs) -> tuple[bytes, bytes]:
        if self._communicate_side_effect is not None:
            raise self._communicate_side_effect
        return self._communicate_result


@pytest.mark.asyncio
async def test_base64_push_and_pull_use_shlex_quote_preventing_shell_injection(
    tmp_path: Path,
) -> None:
    """Single quotes and shell metacharacters in remote_path must be safely shlex-quoted."""
    local_file = tmp_path / "payload.bin"
    local_file.write_bytes(b"hello")
    evil_path = "ai-service/data/foo'; touch /tmp/pwned; echo 'bar.db"
    node = NodeConfig(hostname="node-1")
    transport = ClusterTransport()

    push_proc = _LiveProc(returncode=0, communicate_result=(b"", b""))
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=push_proc) as mock_exec:
        res = await transport._base64_push(local_file, evil_path, node)
        assert res.success is True
        remote_cmd = mock_exec.call_args[0][-1]
        assert shlex.quote(evil_path) in remote_cmd
        assert f"'{evil_path}'" not in remote_cmd

    pull_proc = _LiveProc(returncode=0, communicate_result=(base64.b64encode(b"ok"), b""))
    out_file = tmp_path / "out.bin"
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=pull_proc) as mock_exec:
        res2 = await transport._base64_pull(out_file, evil_path, node)
        assert res2.success is True
        remote_cmd2 = mock_exec.call_args[0][-1]
        assert shlex.quote(evil_path) in remote_cmd2
        assert f"'{evil_path}'" not in remote_cmd2


@pytest.mark.asyncio
async def test_subprocesses_are_killed_and_reaped_on_timeout_and_cancellation(
    tmp_path: Path,
) -> None:
    """Timed-out or cancelled ssh/rsync subprocesses must be killed and awaited."""
    local_file = tmp_path / "data.bin"
    local_file.write_bytes(b"abc")
    node = NodeConfig(hostname="node-1")
    transport = ClusterTransport(connect_timeout=1, operation_timeout=1)

    # 1. _rsync_transfer TimeoutError
    p_rsync = _LiveProc(returncode=None, communicate_side_effect=asyncio.TimeoutError())
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=p_rsync):
        r = await transport._rsync_transfer(local_file, "node-1:/tmp/a", "push")
        assert r.success is False
        assert p_rsync.killed is True
        assert p_rsync.wait_calls >= 1

    # 2. _base64_push CancelledError
    p_b64 = _LiveProc(returncode=None, communicate_side_effect=asyncio.CancelledError())
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=p_b64):
        with pytest.raises(asyncio.CancelledError):
            await transport._base64_push(local_file, "ai-service/data/x.bin", node)
        assert p_b64.killed is True

    # 3. _base64_pull TimeoutError
    p_pull = _LiveProc(returncode=None, communicate_side_effect=asyncio.TimeoutError())
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=p_pull):
        r_pull = await transport._base64_pull(tmp_path / "out.bin", "ai-service/data/x.bin", node)
        assert r_pull.success is False
        assert p_pull.killed is True

    # 4. check_node_reachable SSH TimeoutError
    p_ssh = _LiveProc(returncode=None, wait_side_effect=asyncio.TimeoutError())
    with (
        patch.object(transport, "http_request", new_callable=AsyncMock, return_value=TransportResult(success=False, error="down")),
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=p_ssh),
    ):
        ok = await transport.check_node_reachable(node)
        assert ok is False
        assert p_ssh.killed is True


@pytest.mark.asyncio
async def test_http_request_with_failover_falls_back_to_hostname_not_tailscale_twice() -> None:
    """When Tailscale IP fails, fallback must clear tailscale_ip and target node.hostname."""
    transport = ClusterTransport()
    node = NodeConfig(
        hostname="public.example.com",
        tailscale_ip="100.64.0.99",
        http_port=8770,
        http_scheme="https",
    )
    called_base_urls: list[str] = []

    async def fake_http_request(target_node: NodeConfig, endpoint: str, method: str = "GET", **_kwargs) -> TransportResult:
        called_base_urls.append(target_node.http_base_url)
        if len(called_base_urls) == 1:
            return TransportResult(success=False, error="tailscale down")
        return TransportResult(success=True, data={"ok": True})

    with patch.object(transport, "http_request", side_effect=fake_http_request):
        res = await transport.http_request_with_failover(node, "/health")

    assert res.success is True
    assert res.transport_used == "http_hostname"
    assert called_base_urls == [
        "https://100.64.0.99:8770",
        "https://public.example.com:8770",
    ]


@pytest.mark.asyncio
async def test_ipv6_url_bracketing_and_http_scheme_respected(tmp_path: Path) -> None:
    """IPv6 literals must be bracketed in http_base_url and HTTP push/pull URLs, honoring http_scheme."""
    node = NodeConfig(hostname="fd7a:115c::1", http_port=8770, p2p_port=8770, http_scheme="https")
    assert node.http_base_url == "https://[fd7a:115c::1]:8770"

    local_file = tmp_path / "m.pth"
    local_file.write_bytes(b"weights")
    transport = ClusterTransport()

    posted_urls: list[str] = []

    class _Resp:
        status = 200
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return None
        async def text(self): return "ok"

    class _Sess:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return None
        def post(self, url, **_kw):
            posted_urls.append(url)
            return _Resp()

    with patch("aiohttp.ClientSession", return_value=_Sess()):
        res = await transport._http_push(local_file, "ai-service/models/m.pth", node)
    assert res.success is True
    assert posted_urls == ["https://[fd7a:115c::1]:8770/files/upload"]


@pytest.mark.asyncio
async def test_http_push_and_pull_reject_path_traversal(tmp_path: Path) -> None:
    """Path traversal segments (..) in remote_path must be rejected before any HTTP call."""
    local_file = tmp_path / "a.bin"
    local_file.write_bytes(b"x")
    node = NodeConfig(hostname="node-1")
    transport = ClusterTransport()

    with patch("aiohttp.ClientSession", side_effect=AssertionError("Should not connect on traversal")):
        r_push = await transport._http_push(local_file, "ai-service/models/../../etc/passwd", node)
        assert r_push.success is False
        assert "traversal" in (r_push.error or "").lower() or "invalid" in (r_push.error or "").lower()

        r_pull = await transport._transfer_via_http(tmp_path / "out.bin", "ai-service/data/../../etc/shadow", node, "pull")
        assert r_pull.success is False
        assert "traversal" in (r_pull.error or "").lower() or "invalid" in (r_pull.error or "").lower()


def test_reset_circuit_breakers_also_resets_per_transport_breakers() -> None:
    """reset_circuit_breakers must clear both node-level and per-transport circuit breakers."""
    transport = ClusterTransport()
    for _ in range(5):
        transport.record_transport_failure("host-1", "ssh")
    assert transport.can_attempt_transport("host-1", "ssh") is False

    transport.reset_circuit_breakers()
    assert transport.can_attempt_transport("host-1", "ssh") is True


def test_get_health_summary_does_not_consume_half_open_probe_slot() -> None:
    """Inspecting get_health_summary must not increment half_open_calls and block real execution."""
    transport = ClusterTransport()
    # Open node-level circuit, then age past recovery timeout into HALF_OPEN
    for _ in range(transport._circuit_breaker.config.failure_threshold):
        transport.record_failure("host-ho")
    transport._circuit_breaker._circuits["host-ho"].opened_at = time.time() - 10000.0
    assert transport._circuit_breaker.get_state("host-ho") == CircuitState.HALF_OPEN

    summary = transport.get_health_summary()
    assert summary["host-ho"]["state"] == "half_open"
    assert summary["host-ho"]["can_attempt"] is True
    # Actual probe slot must STILL be available!
    assert transport.can_attempt("host-ho") is True


def test_yaml_helpers_handle_empty_null_and_malformed_yaml(tmp_path: Path) -> None:
    """NodeConfig.from_hostname and is_node_nat_blocked must tolerate empty/null/invalid YAML."""
    fake_cfg_dir = tmp_path / "config"
    fake_cfg_dir.mkdir()
    yaml_file = fake_cfg_dir / "distributed_hosts.yaml"

    fake_module_file = tmp_path / "app" / "coordination" / "cluster_transport.py"
    fake_module_file.parent.mkdir(parents=True)
    fake_module_file.write_text("")

    with patch.object(ct_mod, "__file__", str(fake_module_file)):
        # 1. Empty YAML -> yaml.safe_load returns None
        yaml_file.write_text("")
        cfg = NodeConfig.from_hostname("h1")
        assert cfg.hostname == "h1" and cfg.nat_blocked is False
        assert is_node_nat_blocked("h1") is False

        # 2. Null p2p_nodes / null node entry
        yaml_file.write_text("p2p_nodes:\n  h1: null\n")
        cfg2 = NodeConfig.from_hostname("h1")
        assert cfg2.hostname == "h1" and cfg2.nat_blocked is False
        assert is_node_nat_blocked("h1") is False

        # 3. Malformed YAML syntax (yaml.YAMLError)
        yaml_file.write_text("p2p_nodes: [unterminated\n")
        cfg3 = NodeConfig.from_hostname("h1")
        assert cfg3.hostname == "h1"
        assert is_node_nat_blocked("h1") is False


@pytest.mark.asyncio
async def test_corruption_tracking_records_returned_transport_failure_errors(
    tmp_path: Path,
) -> None:
    """Returning TransportResult(success=False, error='Connection reset by peer') must record corruption."""
    transport = ClusterTransport()
    node = NodeConfig(hostname="flaky-node", tailscale_ip="100.64.0.5")
    recorded: list[tuple[str, str, str]] = []

    with (
        patch.object(ct_mod, "HAS_CORRUPTION_TRACKING", True),
        patch.object(ct_mod, "is_node_corruption_prone", return_value=False),
        patch.object(ct_mod, "record_transport_corruption", side_effect=lambda h, t, e: recorded.append((h, t, e))),
        patch.object(
            transport,
            "_transfer_via_tailscale",
            new_callable=AsyncMock,
            return_value=TransportResult(success=False, error="rsync: Connection reset by peer"),
        ),
        patch.object(
            transport,
            "_transfer_via_ssh",
            new_callable=AsyncMock,
            return_value=TransportResult(success=True, bytes_transferred=10),
        ),
    ):
        res = await transport.transfer_file(tmp_path / "f.npz", "data/f.npz", node, direction="push")

    assert res.success is True
    assert len(recorded) == 1
    assert recorded[0][0] == "flaky-node"
    assert recorded[0][1] == "tailscale"


@pytest.mark.asyncio
async def test_direction_validation_and_http_request_empty_json_and_slash_normalization(
    tmp_path: Path,
) -> None:
    """Invalid direction must fail cleanly; http_request must normalize slash & preserve json_data={}."""
    transport = ClusterTransport()
    node = NodeConfig(hostname="node-1", http_port=8770)

    bad_dir = await transport.transfer_file(tmp_path / "a.bin", "data/a.bin", node, direction="upload")
    assert bad_dir.success is False
    assert "direction" in (bad_dir.error or "").lower()

    captured: list[tuple[tuple, dict]] = []

    class _Resp:
        status = 200
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return None
        async def json(self): return {"ok": True}

    class _Sess:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return None
        def request(self, *args, **kwargs):
            captured.append((args, kwargs))
            return _Resp()

    with patch("aiohttp.ClientSession", return_value=_Sess()):
        res = await transport.http_request(node, "api/status", method="POST", json_data={})

    assert res.success is True
    assert captured[0][0][1] == "http://node-1:8770/api/status"
    assert captured[0][1].get("json") == {}


@pytest.mark.asyncio
async def test_binary_stderr_decoded_with_replace_without_unicode_error(
    tmp_path: Path,
) -> None:
    """Non-UTF-8 stderr bytes from rsync/ssh must decode cleanly with replacement characters."""
    local_file = tmp_path / "f.bin"
    local_file.write_bytes(b"data")
    node = NodeConfig(hostname="node-1")
    transport = ClusterTransport()

    bad_stderr = b"\xff\xfe ssh binary error \x80"
    p1 = _LiveProc(returncode=1, communicate_result=(b"", bad_stderr))
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=p1):
        r1 = await transport._rsync_transfer(local_file, "node-1:/tmp/f", "push")
        assert r1.success is False
        assert "ssh binary error" in (r1.error or "")

    p2 = _LiveProc(returncode=1, communicate_result=(b"", bad_stderr))
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=p2):
        r2 = await transport._base64_push(local_file, "ai-service/data/f.bin", node)
        assert r2.success is False
        assert "ssh binary error" in (r2.error or "")


@pytest.mark.asyncio
async def test_missing_tailscale_ip_does_not_poison_tailscale_breaker_and_singleton_lock_exists(
    tmp_path: Path,
) -> None:
    """Nodes without tailscale_ip must not trip tailscale circuit breaker; singleton must use a lock."""
    assert hasattr(ct_mod, "_transport_singleton_lock")
    transport = ClusterTransport()
    node = NodeConfig(hostname="no-ts-host", tailscale_ip=None)

    with patch.object(
        transport,
        "_transfer_via_ssh",
        new_callable=AsyncMock,
        return_value=TransportResult(success=True, bytes_transferred=5),
    ):
        for _ in range(4):
            res = await transport.transfer_file(tmp_path / "a.bin", "data/a.bin", node, direction="push")
            assert res.success is True

    # Tailscale breaker should remain clean/closed (not tripped by unconfigured tailscale_ip)
    assert transport.can_attempt_transport("no-ts-host", "tailscale") is True
