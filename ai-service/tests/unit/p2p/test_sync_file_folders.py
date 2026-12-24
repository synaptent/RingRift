"""Which folders the file handler reads from, with made-up folders."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from scripts.p2p.handlers import sync


class Orchestrator(sync.SyncHandlersMixin):
    node_id = "node-a"
    auth_token = ""

    def get_data_directory(self):
        return self.data


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """A data folder, a storage drive, and a folder that is neither."""
    made = {name: tmp_path / path for name, path in (("data", "ai/data"), ("drive", "drive"), ("other", "other"))}
    for name, folder in made.items():
        (folder / "games").mkdir(parents=True)
        (folder / "games" / "a.db").write_text(name)
    monkeypatch.setattr(sync, "OWC_MOUNT_PATHS", [made["drive"], tmp_path / "not-mounted"])
    return SimpleNamespace(**made)


@pytest_asyncio.fixture
async def client(folders):
    orchestrator = Orchestrator()
    orchestrator.data = folders.data
    app = web.Application()
    app.router.add_get("/sync/file", orchestrator.handle_sync_file)
    async with TestClient(TestServer(app, host="127.0.0.1")) as client:
        yield client


async def _get(client, path):
    async with client.get("/sync/file", params={"path": path}) as response:
        return response.status, await response.text()


@pytest.mark.asyncio
async def test_sends_files_from_the_data_folder_and_from_a_drive(client, folders):
    (folders.data / "file_link.db").symlink_to(folders.drive / "games" / "a.db")
    (folders.data / "folder_link").symlink_to(folders.drive / "games")
    (folders.data / "inside_link.db").symlink_to("games/a.db")
    assert await _get(client, "games/a.db") == (200, "data")
    assert await _get(client, "inside_link.db") == (200, "data")
    assert await _get(client, "file_link.db") == (200, "drive")
    assert await _get(client, "folder_link/a.db") == (200, "drive")


@pytest.mark.asyncio
async def test_the_data_folder_can_be_a_link_itself(client, folders):
    folders.data.rename(folders.other / "real-data")
    folders.data.symlink_to(folders.other / "real-data")
    assert await _get(client, "games/a.db") == (200, "data")


@pytest.mark.asyncio
async def test_a_link_to_another_folder_looks_like_a_missing_file(client, folders):
    missing = await _get(client, "games/missing.db")
    assert missing[0] == 404
    (folders.data / "file_link.db").symlink_to(folders.other / "games" / "a.db")
    (folders.data / "folder_link").symlink_to(folders.other / "games")
    # By way of the drive
    (folders.drive / "link").symlink_to(folders.other / "games")
    (folders.data / "drive_link").symlink_to(folders.drive / "link")
    for path in ("file_link.db", "folder_link/a.db", "drive_link/a.db"):
        assert await _get(client, path) == missing, path


@pytest.mark.asyncio
async def test_a_folder_whose_name_only_starts_the_same_is_another_folder(client, folders):
    lookalike = folders.drive.with_name("drive-2")
    lookalike.mkdir()
    (lookalike / "a.db").write_text("other")
    (folders.data / "link.db").symlink_to(lookalike / "a.db")
    assert (await _get(client, "link.db"))[0] == 404
