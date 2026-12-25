"""A transfer that fails must leave the file that was there before alone."""

from __future__ import annotations

import base64
import hashlib
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.sync_integrity import IntegrityStatus, SqliteIntegrityResult
from app.distributed import resilient_transfer, sync_utils
from app.distributed.resilient_transfer import ResilientTransfer, TransferRequest
from tests.fixtures.only_inside import only_inside

TRANSPORTS = ["bittorrent", "aria2", "rsync_verified", "base64", "chunked"]
MORE_THAN_ONE_CHUNK = 6 * 1024 * 1024


@pytest.fixture(autouse=True)
def _sandbox_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(sync_utils, "QUARANTINE_DIR", tmp_path / "quarantine")
    monkeypatch.setattr(resilient_transfer, "MAX_RETRIES", 1)


@pytest.fixture
def target(tmp_path: Path) -> Path:
    return tmp_path / "games" / "x.db"


def make_db(path: Path, *game_ids: str, filler: int = 0) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, total_moves INTEGER)")
        conn.executemany("INSERT INTO games VALUES (?, 10)", [(game_id,) for game_id in game_ids])
        conn.execute("CREATE TABLE filler AS SELECT randomblob(?)", (filler,))
        conn.commit()
    return path.read_bytes()


def contents(folder: Path) -> list[bytes]:
    return [path.read_bytes() for path in folder.rglob("*") if path.is_file()]


async def receive(transport: str, sent: bytes, target: Path, expected: bytes | None = None):
    """Run transfer() with one transport, for which only the program that it starts is replaced."""

    def run(command, **_kwargs):
        if command[0] == "rsync":
            Path(command[-1]).write_bytes(sent)
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
        start, count = 0, len(sent)
        if chunk := re.search(r"skip=(\d+) count=(\d+)", command[-1]):
            start, count = map(int, chunk.groups())
        return SimpleNamespace(returncode=0, stdout=base64.b64encode(sent[start : start + count]), stderr=b"")

    async def download_torrent(output_dir, **_kwargs):
        (Path(output_dir) / target.name).write_bytes(sent)
        return True

    async def download_file(output_path, **_kwargs):
        Path(output_path).write_bytes(sent)
        return True

    host = SimpleNamespace(
        name="node", ip="192.0.2.10", ssh_host="192.0.2.10", ssh_user="user", ssh_key=None, ssh_port=22,
        ssh_target="user@192.0.2.10",
    )
    transfer = ResilientTransfer()
    downloads = MagicMock(download_torrent=download_torrent, download_file=download_file)
    with (
        patch.object(transfer, "_get_host_config", new=AsyncMock(return_value=host)),
        patch.object(transfer, "_get_aria2_transport", new=AsyncMock(return_value=downloads)),
        patch.object(transfer, "_get_torrent_info", new=AsyncMock(return_value={"torrent_path": "x.torrent"})),
        patch("subprocess.run", side_effect=run),
    ):
        return await transfer.transfer(
            TransferRequest(
                source_node="node",
                source_path="/remote/x.db",
                target_path=target,
                expected_checksum=hashlib.sha256(expected or sent).hexdigest(),
                expected_size=len(sent),
                file_type="db",
            ),
            transports=[transport],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_wrong_copy_goes_to_quarantine_and_not_the_old_database(tmp_path, target, transport):
    before = make_db(target, "old")
    wrong = b"x" * MORE_THAN_ONE_CHUNK

    result = await receive(transport, wrong, target, expected=b"a database")

    assert not result.success
    assert contents(target.parent) == [before]
    assert contents(tmp_path / "quarantine") == [wrong]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("old", [(), ("1",)])
async def test_copy_with_all_games_is_put_in_place(tmp_path, target, transport, old):
    if old:
        make_db(target, *old)
    sent = make_db(tmp_path / "source.db", "1", "2", filler=MORE_THAN_ONE_CHUNK)

    result = await receive(transport, sent, target)

    assert result.success, result.error
    assert result.verification_passed
    assert contents(target.parent) == [sent]


@pytest.mark.asyncio
async def test_copy_with_fewer_games_is_refused(tmp_path, target):
    before = make_db(target, "1", "2")
    sent = make_db(tmp_path / "source.db", "1")

    result = await receive("aria2", sent, target)

    assert not result.success
    assert "1 target games missing" in result.error
    assert contents(target.parent) == [before]


@pytest.mark.asyncio
@pytest.mark.parametrize("has_old", [True, False])
@pytest.mark.parametrize("status", [IntegrityStatus.NOT_CHECKED, IntegrityStatus.DAMAGED])
async def test_only_a_damaged_copy_goes_to_quarantine(tmp_path, target, status, has_old):
    before = [make_db(target, "1")] if has_old else []
    sent = make_db(tmp_path / "source.db", "1", "2")
    not_checked = status == IntegrityStatus.NOT_CHECKED

    with patch(
        "app.coordination.sync_integrity.check_sqlite_integrity",
        return_value=SqliteIntegrityResult(False, ["reason"], status),
    ):
        result = await receive("aria2", sent, target)

    assert not result.success
    assert not result.verification_passed
    assert result.not_checked is not_checked
    assert "reason" in result.error
    # The checksum was right, so it is only not known if the database was good at its source
    assert contents(target.parent) == (before or ([sent] if not_checked else []))
    assert contents(tmp_path / "quarantine") == ([] if not_checked else [sent])
