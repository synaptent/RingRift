"""Tests verifying P2PSyncClient names temporary database downloads *.db.tmp."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from app.distributed import p2p_sync_client
from app.utils.game_files import may_hold_games
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


class _FakeContent:
    def __init__(self, chunks: list[bytes], on_chunk: Any) -> None:
        self._chunks = chunks
        self._on_chunk = on_chunk

    async def iter_chunked(self, _chunk_size: int):
        for chunk in self._chunks:
            self._on_chunk()
            yield chunk


class _FakeResponse:
    def __init__(self, chunks: list[bytes], headers: dict[str, str], on_chunk: Any) -> None:
        self.status = 200
        self.headers = headers
        self.content = _FakeContent(chunks, on_chunk)

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


class _FakeSession:
    def __init__(self, response: _FakeResponse) -> None:
        self._response = response

    def get(self, *args: Any, **kwargs: Any) -> _FakeResponse:
        return self._response


@pytest.mark.asyncio
async def test_download_file_uses_db_tmp_suffix_recognized_by_may_hold_games(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Downloading games.db stages to games.db.tmp (not games.tmp) so may_hold_games() recognizes it."""
    monkeypatch.setattr(p2p_sync_client, "HAS_CIRCUIT_BREAKER", False)
    made = tmp_path / "made.db"
    with closing(sqlite3.connect(made)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT)")
    payload = made.read_bytes()
    made.unlink()
    checksum = hashlib.sha256(payload).hexdigest()
    local_path = tmp_path / "games.db"

    seen_during_download: list[list[str]] = []

    def record_dir_state() -> None:
        seen_during_download.append(sorted(p.name for p in tmp_path.iterdir()))

    resp = _FakeResponse([payload[:16], payload[16:]], {"X-Checksum": checksum}, record_dir_state)
    client = p2p_sync_client.P2PSyncClient()
    monkeypatch.setattr(client, "_get_session", lambda: _async_return(_FakeSession(resp)))

    ok, nbytes, got_checksum = await client._download_file("127.0.0.1", 8770, "data/games/games.db", local_path)

    assert ok is True
    assert nbytes == len(payload)
    assert got_checksum == checksum
    assert seen_during_download == [["games.db.tmp"], ["games.db.tmp"]]
    assert may_hold_games(tmp_path / "games.db.tmp") is True
    assert local_path.read_bytes() == payload
    assert not (tmp_path / "games.tmp").exists()
    assert not (tmp_path / "games.db.tmp").exists()


async def _async_return(value: Any) -> Any:
    return value


@pytest.mark.asyncio
async def test_unreachable_peer_is_an_ordinary_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A lost connection used to escape as NameError, past the caller's fallbacks."""
    import aiohttp

    class _DeadSession:
        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise aiohttp.ClientConnectionError("no route")

        post = get

    client = p2p_sync_client.P2PSyncClient()

    async def dead_session() -> _DeadSession:
        return _DeadSession()

    monkeypatch.setattr(client, "_get_session", dead_session)
    monkeypatch.setattr(p2p_sync_client, "HAS_CIRCUIT_BREAKER", False)

    assert await client.list_peer_files("peer", 1) == []
    assert await client._download_file("peer", 1, "data/games/a.db", tmp_path / "a.db") == (False, 0, "")
    assert not list(tmp_path.iterdir())
