"""Shared set-up for the distributed tests."""

import asyncio
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="session", autouse=True)
def leftover_servers_keep_sleeping():
    """Keep servers that a test left running from disturbing later tests.

    Some tests start real servers in threads and leave them running. These servers
    sleep in a loop. If another test replaces asyncio.sleep, they loop without a
    pause and can hold that test up until it times out. So they get a copy of
    asyncio that such a replacement doesn't reach.
    """
    # Not at the top: app.distributed depends on the order of its first imports
    import uvicorn.server

    from app.config import cluster_listener

    for module in (cluster_listener, uvicorn.server):
        module.asyncio = SimpleNamespace(**vars(asyncio))
