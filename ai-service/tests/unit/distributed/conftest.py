"""Shared set-up for the distributed tests.

Some tests start real servers, the way the scripts do. These servers run until their
process ends, and they look up this machine's Tailscale addresses once a minute to
listen there too. So here each test closes its servers, and none finds a real address.
"""

import asyncio
import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

_running = []  # The event loop of each server, and the event that closes it


def _close_servers():
    """Ask the servers that cluster_listener runs to stop, which takes up to a second."""
    while _running:
        loop, stop = _running.pop()
        with contextlib.suppress(RuntimeError):  # The loop has closed already
            loop.call_soon_threadsafe(stop.set)


@pytest.fixture(scope="session", autouse=True)
def servers_can_be_closed():
    # Not at the top: app.distributed depends on the order of its first imports
    import uvicorn.server

    from app.config import cluster_listener

    listen_until_cancelled = cluster_listener._listen_until_cancelled

    async def listen_until_told(*args, **kwargs):
        stop = asyncio.Event()
        _running.append((asyncio.get_running_loop(), stop))
        tasks = [
            asyncio.create_task(listen_until_cancelled(*args, **kwargs)),
            asyncio.create_task(stop.wait()),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()  # Raises what went wrong, such as a port that is taken
        finally:
            for task in tasks:
                task.cancel()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cluster_listener, "_listen_until_cancelled", listen_until_told)
        # A test can put made-up addresses in their place
        patch.setattr(cluster_listener, "get_local_tailscale_ips", lambda: ("", ""))
        # A server that is still stopping must not loop without a pause while the next
        # test replaces asyncio.sleep. So these get a copy that this doesn't reach.
        for module in (cluster_listener, uvicorn.server):
            patch.setattr(module, "asyncio", SimpleNamespace(**vars(asyncio)))
        yield


@pytest.fixture(autouse=True)
def close_servers():
    """Close the servers that a test started. A test can also call this itself."""
    yield _close_servers
    _close_servers()


@pytest.fixture
def child_env():
    """The environment for a process that may start a server."""
    return {**os.environ, "PYTHONPATH": str(Path(__file__).parent / "child_process")}
