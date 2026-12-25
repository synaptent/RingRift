"""Parity and correctness regression tests for app.distributed.aria2_transport."""

from __future__ import annotations

import asyncio
import hashlib
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.distributed.aria2_transport import (
    Aria2Config,
    Aria2Transport,
    FileInfo,
    NodeInventory,
    SyncResult,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _directory(cmd: tuple[str, ...]) -> Path:
    """Where this aria2c command stores its downloads."""
    return Path(next(part for part in cmd if part.startswith("--dir=")).removeprefix("--dir="))


def _make_hanging_process() -> MagicMock:
    """Create a mock asyncio subprocess whose communicate() hangs until killed."""
    proc = MagicMock()
    proc.returncode = None

    async def hanging_communicate(**_kwargs):
        await asyncio.sleep(10)
        return b"", b""

    def do_kill():
        proc.returncode = -9

    proc.communicate = AsyncMock(side_effect=hanging_communicate)
    proc.kill = MagicMock(side_effect=do_kill)
    proc.wait = AsyncMock(return_value=-9)
    return proc


@pytest.mark.asyncio
async def test_download_file_kills_and_reaps_subprocess_on_timeout(tmp_path) -> None:
    """download_file must kill and reap aria2c subprocess on timeout to avoid zombie leaks."""
    transport = Aria2Transport(Aria2Config(enabled=True, timeout=0.02))  # type: ignore[arg-type]
    proc = _make_hanging_process()

    with (
        patch.object(transport, "is_available", return_value=True),
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)),
    ):
        ok, size, err = await transport.download_file(
            sources=["http://node1:8766/games/a.db"],
            output_dir=tmp_path,
            filename="a.db",
        )

    assert ok is False
    assert size == 0
    assert "timeout" in err.lower()
    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_download_batch_kills_and_reaps_subprocess_on_timeout(tmp_path) -> None:
    """download_batch must kill and reap aria2c subprocess on timeout."""
    transport = Aria2Transport(Aria2Config(enabled=True, timeout=0.02))  # type: ignore[arg-type]
    proc = _make_hanging_process()

    with (
        patch.object(transport, "is_available", return_value=True),
        patch("app.distributed.aria2_transport.STOP_GRACE", 0),
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)),
    ):
        result = await transport.download_batch(
            file_sources={"a.db": ["http://node1:8766/games/a.db"]},
            output_dir=tmp_path,
            category=None,
        )

    assert result.success is False
    assert any("timeout" in e.lower() for e in result.errors)
    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_download_batch_formats_mirrors_tab_separated_and_blocks_injection(tmp_path) -> None:
    """aria2c --input-file requires tab-separated mirror URLs on one line, and must reject
    path traversal filenames and newline/control-char URL injection.
    """
    transport = Aria2Transport(Aria2Config(enabled=True, timeout=10))
    captured_input_contents: list[str] = []

    async def fake_exec(*cmd, **kwargs):
        assert "--input-file=-" in cmd
        # Write the legitimate file so batch reports success for it
        (_directory(cmd) / "good.db").write_bytes(b"ok")
        proc = MagicMock()
        proc.returncode = 0

        async def communicate(input):
            captured_input_contents.append(input.decode())
            return b"", b""

        proc.communicate = communicate
        return proc

    with (
        patch.object(transport, "is_available", return_value=True),
        patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
    ):
        result = await transport.download_batch(
            file_sources={
                "good.db": [
                    "http://node1:8766/games/good.db",
                    "http://node2:8766/games/good.db",
                ],
                "../../escape.db": ["http://node1:8766/games/escape.db"],
                "inject.db": ["http://node1:8766/a.db\n  on-download-complete=/bin/sh"],
            },
            output_dir=tmp_path,
            category=None,
            expected_sizes={"good.db": 2},
        )

    assert len(captured_input_contents) == 1
    content = captured_input_contents[0]
    # Mirrors for good.db MUST be tab-separated on a single line
    assert "http://node1:8766/games/good.db\thttp://node2:8766/games/good.db\n  out=good.db\n" in content
    # Traversal and newline-injected entries must be rejected, never written to input file
    assert "escape.db" not in content
    assert "on-download-complete" not in content
    assert result.files_synced == 1
    assert result.files_failed == 2


@pytest.mark.asyncio
async def test_download_batch_rejects_incomplete_aria2_control_file(tmp_path) -> None:
    """A file accompanied by a .aria2 control file is an incomplete partial download and must
    NOT be counted as synced.
    """
    transport = Aria2Transport(Aria2Config(enabled=True, timeout=10))

    async def fake_exec(*cmd, **kwargs):
        (_directory(cmd) / "partial.db").write_bytes(b"partial")
        (_directory(cmd) / "partial.db.aria2").write_bytes(b"control")
        proc = MagicMock()
        proc.returncode = 1
        proc.communicate = AsyncMock(return_value=(b"", b"incomplete"))
        return proc

    with (
        patch.object(transport, "is_available", return_value=True),
        patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
    ):
        result = await transport.download_batch(
            file_sources={"partial.db": ["http://node1:8766/games/partial.db"]},
            output_dir=tmp_path,
            category=None,
            expected_sizes={"partial.db": len(b"partial")},
        )

    assert result.success is False
    assert result.files_synced == 0
    assert result.files_failed == 1


@pytest.mark.asyncio
async def test_download_file_extracts_name_without_query_string_and_blocks_traversal(tmp_path) -> None:
    """download_file must strip URL query strings when inferring filename and reject traversal filenames."""
    transport = Aria2Transport(Aria2Config(enabled=True, timeout=10))

    with patch.object(transport, "is_available", return_value=True):
        ok, _, err = await transport.download_file(
            sources=["http://node1:8766/games/a.db"],
            output_dir=tmp_path,
            filename="../evil.db",
        )
    assert ok is False
    assert "invalid" in err.lower() or "traversal" in err.lower()

    async def fake_exec(*cmd, **kwargs):
        (_directory(cmd) / "model.pth").write_bytes(b"weights")
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    with (
        patch.object(transport, "is_available", return_value=True),
        patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
    ):
        ok, size, err = await transport.download_file(
            sources=["http://node1:8766/models/model.pth?token=secret123"],
            output_dir=tmp_path,
        )

    assert ok is True, f"Expected success for URL with query string, got error: {err}"
    assert size == 7


@pytest.mark.asyncio
async def test_download_file_decodes_non_utf8_stderr_safely(tmp_path) -> None:
    """download_file must decode arbitrary non-UTF-8 bytes in aria2c stderr without crashing."""
    transport = Aria2Transport(Aria2Config(enabled=True, timeout=10))
    proc = MagicMock()
    proc.returncode = 1
    proc.communicate = AsyncMock(return_value=(b"", b"\xff\xfe bad bytes"))

    with (
        patch.object(transport, "is_available", return_value=True),
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)),
    ):
        ok, _, err = await transport.download_file(
            sources=["http://node1:8766/games/a.db"],
            output_dir=tmp_path,
            filename="a.db",
        )

    assert ok is False
    assert "bad bytes" in err


@pytest.mark.asyncio
async def test_download_with_range_respects_resume_false_and_deletes_corrupt_file(tmp_path) -> None:
    """download_with_range must:
    1) Pass --continue=false and --allow-overwrite=true when resume=False
    2) Delete the corrupted file on checksum mismatch so subsequent runs don't reuse it.
    """
    transport = Aria2Transport(Aria2Config(enabled=True, timeout=10))
    out_path = tmp_path / "model.pth"
    out_path.write_bytes(b"stale-partial")
    captured_cmds: list[tuple[str, ...]] = []

    async def fake_exec(*cmd, **kwargs):
        captured_cmds.append(cmd)
        out_path.write_bytes(b"corrupted-payload")
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    expected = _sha256_bytes(b"valid-payload")

    with (
        patch.object(transport, "is_available", return_value=True),
        patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
    ):
        ok, _, err = await transport.download_with_range(
            url="http://node1:8766/models/model.pth",
            output_path=out_path,
            expected_checksum=expected,
            resume=False,
        )

    assert ok is False
    assert "checksum" in err.lower()
    assert not out_path.exists(), "Corrupted file must be deleted on checksum mismatch"
    assert "--continue=false" in captured_cmds[0]
    assert "--allow-overwrite=true" in captured_cmds[0]


@pytest.mark.asyncio
async def test_sync_games_and_models_pass_expected_checksums_and_keep_our_model(tmp_path) -> None:
    """sync_games/sync_models must forward inventory checksums to download_batch, and sync_models
    must keep a model of ours that differs from the source, and say so.
    """
    transport = Aria2Transport(Aria2Config(enabled=True))
    now = time.time()

    # Pre-create a local model that differs from the source's
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    local_model = models_dir / "best.pth"
    local_model.write_bytes(b"short")

    inv = NodeInventory(
        url="http://node1:8766",
        reachable=True,
        files={
            "games/g1.db": FileInfo(
                name="g1.db",
                path="games/g1.db",
                size_bytes=100,
                mtime=now,
                category="games",
                checksum="deadbeef" * 8,
                sources=["http://node1:8766/games/g1.db"],
            ),
            "models/best.pth": FileInfo(
                name="best.pth",
                path="models/best.pth",
                size_bytes=9999,
                mtime=now - 3600,  # Older mtime, but different size!
                category="models",
                checksum="cafebabe" * 8,
                sources=["http://node1:8766/models/best.pth"],
            ),
            "models/new.pth": FileInfo(
                name="new.pth",
                path="models/new.pth",
                size_bytes=5,
                mtime=now,
                category="models",
                checksum="0badf00d" * 8,
                sources=["http://node1:8766/models/new.pth"],
            ),
        },
    )

    mock_batch = AsyncMock(side_effect=lambda *_a, **_k: SyncResult(success=True))
    with (
        patch.object(transport, "is_available", return_value=True),
        patch.object(transport, "discover_sources", new=AsyncMock(return_value=([inv], {}))),
        patch.object(transport, "download_batch", mock_batch),
    ):
        await transport.sync_games(["http://node1:8766"], tmp_path)
        models = await transport.sync_models(["http://node1:8766"], tmp_path)

    assert mock_batch.await_count == 2
    games_call = mock_batch.await_args_list[0]
    models_call = mock_batch.await_args_list[1]
    assert games_call.kwargs.get("expected_checksums") == {"g1.db": "deadbeef" * 8}
    assert models_call.kwargs.get("expected_checksums") == {"new.pth": "0badf00d" * 8}
    assert games_call.kwargs.get("expected_sizes") == {"g1.db": 100}
    assert models_call.kwargs.get("expected_sizes") == {"new.pth": 5}
    assert local_model.read_bytes() == b"short"
    assert models.success
    assert ["best.pth" in error for error in models.errors] == [True]


def test_parse_inventory_rejects_traversal_and_malformed_entries() -> None:
    """_parse_inventory must reject path traversal entries and handle malformed payloads safely."""
    transport = Aria2Transport()
    data = {
        "hostname": "node1",
        "files": {
            "../../etc/passwd": {"name": "../../etc/passwd", "size_bytes": 100, "mtime": 1.0, "category": "games"},
            "games/ok.db": {"name": "ok.db", "size_bytes": 512, "mtime": 100.0, "category": "games"},
            "games/bad_entry.db": None,
        },
    }
    inv = transport._parse_inventory("http://node1:8766", data)

    assert "games/ok.db" in inv.files
    assert not any("passwd" in k for k in inv.files)
    assert "games/bad_entry.db" not in inv.files


@pytest.mark.asyncio
async def test_discover_sources_enforces_parallel_concurrency_limit() -> None:
    """discover_sources(parallel=2) must bound concurrent fetch_inventory calls via semaphore."""
    transport = Aria2Transport()
    active = 0
    max_active = 0

    async def slow_fetch(url: str, timeout: int = 10):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.03)
        active -= 1
        return NodeInventory(url=url, reachable=True)

    urls = [f"http://node{i}:8766" for i in range(6)]
    with patch.object(transport, "fetch_inventory", side_effect=slow_fetch):
        inventories, _ = await transport.discover_sources(urls, parallel=2)

    assert len(inventories) == 6
    assert max_active <= 2, f"Expected max 2 concurrent fetches, observed {max_active}"


@pytest.mark.asyncio
async def test_get_session_recreates_closed_session_and_ipv6_host_extraction() -> None:
    """_get_session must recreate a session that was closed externally, and fetch_inventory
    must parse IPv6 hosts cleanly without breaking on '['.
    """
    transport = Aria2Transport()
    closed_session = MagicMock()
    closed_session.closed = True
    transport._session = closed_session

    new_session = MagicMock()
    new_session.closed = False
    with patch("aiohttp.ClientSession", return_value=new_session):
        sess = await transport._get_session()

    assert sess is new_session

    # IPv6 host parsing for circuit breaker
    breaker = MagicMock()
    breaker.can_execute.return_value = False
    with (
        patch("app.distributed.aria2_transport.HAS_CIRCUIT_BREAKER", True),
        patch("app.distributed.aria2_transport.get_operation_breaker", return_value=breaker),
    ):
        res = await transport.fetch_inventory("http://[::1]:8766")

    assert res is None
    breaker.can_execute.assert_called_once_with("::1")


@pytest.mark.asyncio
async def test_check_range_support_accept_ranges_case_insensitive() -> None:
    """check_range_support must accept case-insensitive Accept-Ranges: Bytes header."""
    transport = Aria2Transport()
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.headers = {"Accept-Ranges": "Bytes"}

    mock_session = MagicMock()
    mock_session.head = MagicMock(
        return_value=AsyncMock(__aenter__=AsyncMock(return_value=mock_resp), __aexit__=AsyncMock(return_value=False))
    )

    with patch.object(transport, "_get_session", new=AsyncMock(return_value=mock_session)):
        assert await transport.check_range_support("http://node1:8766/model.pth") is True


def test_build_aria2_command_subminute_seed_time_rounds_up() -> None:
    """Sub-minute positive seed_time (e.g. 30s) must round up to --seed-time=1, not 0 (which disables seeding)."""
    transport = Aria2Transport(Aria2Config(enable_bittorrent=True, seed_time=30))
    cmd = transport._build_aria2_command(Path("/tmp/out"), urls=["http://node1:8766/a.db"])
    assert "--seed-time=1" in cmd


@pytest.mark.asyncio
async def test_smart_resume_removes_oversized_corrupt_file_before_range_resume(tmp_path) -> None:
    """If existing file is >= expected_size but fails checksum, download_with_smart_resume must
    unlink it and perform a clean download instead of issuing an invalid Range past EOF.
    """
    transport = Aria2Transport(Aria2Config(enabled=True))
    out_path = tmp_path / "model.pth"
    out_path.write_bytes(b"oversized-corrupted-data")
    expected_bytes = b"valid-data"
    expected_sha = _sha256_bytes(expected_bytes)

    mock_range = AsyncMock(return_value=(False, 0, "416 Range Not Satisfiable"))
    mock_download = AsyncMock(return_value=(True, len(expected_bytes), ""))

    with (
        patch.object(transport, "is_available", return_value=True),
        patch.object(transport, "check_range_support", new=AsyncMock(return_value=True)),
        patch.object(transport, "download_with_range", mock_range),
        patch.object(transport, "download_file", mock_download),
    ):
        ok, size, _ = await transport.download_with_smart_resume(
            sources=["http://node1:8766/models/model.pth"],
            output_path=out_path,
            expected_size=len(expected_bytes),
            expected_checksum=expected_sha,
        )

    assert ok is True
    assert size == len(expected_bytes)
    mock_range.assert_not_awaited()
    mock_download.assert_awaited_once()
