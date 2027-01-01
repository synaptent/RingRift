"""Regression tests for HybridTransport download atomicity, Content-Length checks, and reaping."""

from __future__ import annotations

import asyncio
import gzip
import os
import stat
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web

from app.distributed.aria2_transport import DOWNLOADS_SWITCH
from app.distributed.hybrid_transport import HybridTransport


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _make_http_session_mock(
    chunks: list[bytes | BaseException],
    *,
    headers: dict[str, str] | None = None,
    content_length: int | None = None,
    status: int = 200,
):
    async def _iter_chunked(_size: int):
        for item in chunks:
            if isinstance(item, BaseException):
                raise item
            yield item

    mock_content = MagicMock()
    mock_content.iter_chunked = MagicMock(side_effect=_iter_chunked)

    mock_response = MagicMock()
    mock_response.status = status
    mock_response.headers = {} if headers is None else headers
    mock_response.content_length = content_length
    mock_response.content = mock_content
    mock_response.__aenter__ = AsyncMock(return_value=mock_response)
    mock_response.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get = MagicMock(return_value=mock_response)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    return mock_session


@pytest.mark.asyncio
async def test_try_aria2_reaps_subprocess_and_cleans_temp_on_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(DOWNLOADS_SWITCH, "1")
    tmp_dir = tmp_path / "sys_tmp"
    tmp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_dir))

    target = tmp_path / "model.pth"
    target.write_bytes(b"live-model")

    started: list[asyncio.subprocess.Process] = []
    real_exec = asyncio.create_subprocess_exec
    real_wait_for = asyncio.wait_for

    async def fake_exec(*_cmd, **kwargs):
        proc = await real_exec("sleep", "60", **kwargs)
        started.append(proc)
        return proc

    async def short_wait_for(awaitable, timeout):
        return await real_wait_for(awaitable, 0.05 if timeout and timeout >= 5 else timeout)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "wait_for", short_wait_for)

    transport = HybridTransport()
    try:
        success, path = await transport._try_aria2(
            "node-1", ["http://192.0.2.1:8766/model.pth"], str(target)
        )
        assert (success, path) == (False, None)
        assert len(started) == 1
        assert not _is_running(started[0].pid), "Timed-out aria2c process was leaked"
        assert target.read_bytes() == b"live-model"
        assert list(tmp_dir.iterdir()) == [], f"Leaked temp files: {list(tmp_dir.iterdir())}"
    finally:
        for proc in started:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()


@pytest.mark.asyncio
async def test_try_aria2_reaps_subprocess_and_cleans_temp_on_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(DOWNLOADS_SWITCH, "1")
    tmp_dir = tmp_path / "sys_tmp"
    tmp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_dir))

    target = tmp_path / "model.pth"
    target.write_bytes(b"live-model")

    started: list[asyncio.subprocess.Process] = []
    started_event = asyncio.Event()
    real_exec = asyncio.create_subprocess_exec

    async def fake_exec(*_cmd, **kwargs):
        proc = await real_exec("sleep", "60", **kwargs)
        started.append(proc)
        started_event.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    transport = HybridTransport()
    task = asyncio.create_task(
        transport._try_aria2("node-1", ["http://192.0.2.1:8766/model.pth"], str(target))
    )
    try:
        await asyncio.wait_for(started_event.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(started) == 1
        assert not _is_running(started[0].pid), "Cancelled aria2c process was leaked"
        assert target.read_bytes() == b"live-model"
        assert list(tmp_dir.iterdir()) == [], f"Leaked temp files: {list(tmp_dir.iterdir())}"
    finally:
        for proc in started:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()


@pytest.mark.asyncio
async def test_try_aria2_cleans_input_temp_file_on_file_not_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(DOWNLOADS_SWITCH, "1")
    tmp_dir = tmp_path / "sys_tmp"
    tmp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_dir))

    target = tmp_path / "model.pth"
    monkeypatch.setattr(
        asyncio,
        "create_subprocess_exec",
        AsyncMock(side_effect=FileNotFoundError("aria2c not installed")),
    )

    transport = HybridTransport()
    success, path = await transport._try_aria2(
        "node-1", ["http://192.0.2.1:8766/model.pth"], str(target)
    )
    assert (success, path) == (False, None)
    assert list(tmp_dir.iterdir()) == [], f"Leaked temp files: {list(tmp_dir.iterdir())}"


@pytest.mark.asyncio
async def test_try_aria2_stages_atomically_and_preserves_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(DOWNLOADS_SWITCH, "1")
    target = tmp_path / "model.pth"
    target.write_bytes(b"good-model")
    os.chmod(target, 0o640)

    def _make_fake_aria2(payload: bytes, returncode: int, write_control: bool = False):
        async def _fake_exec(*cmd, **_kwargs):
            out_dir = Path(cmd[cmd.index("--dir") + 1])
            out_name = cmd[cmd.index("--out") + 1]
            out_path = out_dir / out_name
            out_path.write_bytes(payload)
            if write_control:
                (out_dir / f"{out_name}.aria2").write_bytes(b"ctrl")
            proc = MagicMock()
            proc.returncode = returncode
            proc.communicate = AsyncMock(return_value=(b"", b"partial failure"))
            return proc

        return _fake_exec

    transport = HybridTransport()

    # Failure must never truncate or overwrite the live target or leave control files behind.
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", _make_fake_aria2(b"corrupt", 1, write_control=True)
    )
    success, path = await transport._try_aria2(
        "node-1", ["http://192.0.2.1:8766/model.pth"], str(target)
    )
    assert (success, path) == (False, None)
    assert target.read_bytes() == b"good-model"
    assert [p.name for p in tmp_path.iterdir()] == ["model.pth"]

    # Success replaces atomically and preserves existing mode without leaving staging dirs.
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _make_fake_aria2(b"new-model", 0))
    success, path = await transport._try_aria2(
        "node-1", ["http://192.0.2.1:8766/model.pth"], str(target)
    )
    assert (success, path) == (True, str(target))
    assert target.read_bytes() == b"new-model"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert [p.name for p in tmp_path.iterdir()] == ["model.pth"]


@pytest.mark.asyncio
async def test_download_file_http_fallback_preserves_live_target_on_stream_error_and_cancel(
    tmp_path: Path,
) -> None:
    target = tmp_path / "checkpoint.pth"
    target.write_bytes(b"good-checkpoint")
    os.chmod(target, 0o640)

    transport = HybridTransport()

    # Mid-stream error must leave live target intact and leave no temp files.
    err_session = _make_http_session_mock([b"partial-", ConnectionError("drop")])
    with patch("aiohttp.ClientSession", return_value=err_session):
        success, path = await transport.download_file(
            "node-1", ["http://192.0.2.1:8766/checkpoint.pth"], str(target)
        )
    assert (success, path) == (False, None)
    assert target.read_bytes() == b"good-checkpoint"
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint.pth"]

    # Mid-stream cancellation must propagate CancelledError and preserve live target.
    cancel_session = _make_http_session_mock([b"partial-", asyncio.CancelledError()])
    with (
        patch("aiohttp.ClientSession", return_value=cancel_session),
        pytest.raises(asyncio.CancelledError),
    ):
        await transport.download_file(
            "node-1", ["http://192.0.2.1:8766/checkpoint.pth"], str(target)
        )
    assert target.read_bytes() == b"good-checkpoint"
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint.pth"]


@pytest.mark.asyncio
async def test_download_file_http_fallback_verifies_content_length_and_preserves_mode(
    tmp_path: Path,
) -> None:
    target = tmp_path / "checkpoint.pth"
    target.write_bytes(b"good-checkpoint")
    os.chmod(target, 0o640)

    transport = HybridTransport()

    # Early EOF (10 of 100 bytes) must fail without overwriting target.
    eof_session = _make_http_session_mock(
        [b"0123456789"], headers={"Content-Length": "100"}, content_length=100
    )
    with patch("aiohttp.ClientSession", return_value=eof_session):
        success, path = await transport.download_file(
            "node-1", ["http://192.0.2.1:8766/checkpoint.pth"], str(target)
        )
    assert (success, path) == (False, None)
    assert target.read_bytes() == b"good-checkpoint"
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint.pth"]

    # Malformed and negative Content-Length must fail cleanly without overwriting target.
    for bad_header in ("not-a-number", "-5"):
        bad_session = _make_http_session_mock([b"data"], headers={"Content-Length": bad_header})
        with patch("aiohttp.ClientSession", return_value=bad_session):
            success, path = await transport.download_file(
                "node-1", ["http://192.0.2.1:8766/checkpoint.pth"], str(target)
            )
        assert (success, path) == (False, None)
        assert target.read_bytes() == b"good-checkpoint"

    # Matching Content-Length succeeds atomically and preserves existing mode.
    ok_session = _make_http_session_mock(
        [b"new-", b"bytes"], headers={"Content-Length": "9"}, content_length=9
    )
    with patch("aiohttp.ClientSession", return_value=ok_session):
        success, path = await transport.download_file(
            "node-1", ["http://192.0.2.1:8766/checkpoint.pth"], str(target)
        )
    assert (success, path) == (True, str(target))
    assert target.read_bytes() == b"new-bytes"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint.pth"]

    # Omitted Content-Length (e.g. chunked transfer) still succeeds.
    chunked_session = _make_http_session_mock([b"streamed-ok"], headers={}, content_length=None)
    with patch("aiohttp.ClientSession", return_value=chunked_session):
        success, path = await transport.download_file(
            "node-1", ["http://192.0.2.1:8766/checkpoint.pth"], str(target)
        )
    assert (success, path) == (True, str(target))
    assert target.read_bytes() == b"streamed-ok"


@pytest.mark.asyncio
async def test_download_file_http_fallback_requests_identity_and_accepts_gzip_reply(
    tmp_path: Path,
) -> None:
    payload = b"A" * 100_000
    compressed = gzip.compress(payload)
    assert len(compressed) < 1000

    seen_accept_encoding: list[str | None] = []

    async def handle_gzip(request: web.Request) -> web.Response:
        seen_accept_encoding.append(request.headers.get("Accept-Encoding"))
        return web.Response(
            body=compressed,
            headers={
                "Content-Encoding": "gzip",
                "Content-Length": str(len(compressed)),
            },
        )

    app = web.Application()
    app.router.add_get("/model.pth", handle_gzip)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = site._server.sockets[0].getsockname()[1]
        target = tmp_path / "model.pth"
        transport = HybridTransport()
        success, path = await transport.download_file(
            "node-1", [f"http://127.0.0.1:{port}/model.pth"], str(target)
        )
    finally:
        await runner.cleanup()

    assert seen_accept_encoding == ["identity"]
    assert (success, path) == (True, str(target))
    assert target.read_bytes() == payload
    assert [p.name for p in tmp_path.iterdir()] == ["model.pth"]
