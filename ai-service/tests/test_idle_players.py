"""Players of finished games are dropped although no new move request arrives."""

import asyncio
import gc
import threading
import time
import weakref

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from app import main
from app.ai.finished_trees import tree_cleaner
from app.ai.move_capacity import MoveCapacity
from app.ai.search_gc import FullCollections

LONG_AGO = 10**6


class _Node:
    def __init__(self, parent=None):
        self.parent, self.children = parent, []
        if parent is not None:
            parent.children.append(self)


class _Player:
    """Like an MCTS player: a tree whose nodes point at each other."""

    def __init__(self):
        self.last_root = _Node()
        _Node(_Node(self.last_root))


@pytest.fixture
def players(monkeypatch):
    monkeypatch.setattr(main, "_move_capacity", MoveCapacity(4))
    monkeypatch.setattr(main, "ai_instances", {})

    def add(key, seat=None, idle_for=LONG_AGO):
        player = _Player()
        main._put_cached_ai(key, player, seat)
        main.ai_instances[key].last_access = time.time() - idle_for
        return player

    return add


async def until(check):
    for _ in range(500):
        if check():
            return
        await asyncio.sleep(0.01)
    pytest.fail("did not happen")


async def run_timer(check):
    timer = asyncio.create_task(main._prune_idle_ais(0.01))
    try:
        await until(check)
    finally:
        timer.cancel()


@pytest.mark.asyncio
async def test_idle_players_go_without_a_request_and_others_stay(players):
    gone = weakref.ref(players("old", ("a", 1), idle_for=1))
    kept = players("new", ("b", 1), idle_for=1)
    main.ai_instances["old"].last_access = time.time() - LONG_AGO
    gc.disable()  # taking the tree apart frees it, not a collection
    try:
        await run_timer(lambda: "old" not in main.ai_instances)
        assert await asyncio.to_thread(tree_cleaner.wait, 5)
        assert gone() is None
    finally:
        gc.enable()
    assert list(main.ai_instances) == ["new"]
    assert kept.last_root.children[0].children


@pytest.mark.asyncio
async def test_a_player_that_is_searching_is_never_touched(players):
    searching = threading.Event()
    slot = main._move_capacity.reserve("a", 1)
    player = players("old", ("a", 1))
    work = asyncio.create_task(slot.run(searching.wait, 10))
    # The request is over, its worker is not: as after a timeout.
    await asyncio.sleep(0.05)
    slot.close()
    players("other", ("a", 2))
    await run_timer(lambda: "other" not in main.ai_instances)
    assert main.ai_instances["old"].ai is player
    assert player.last_root.children[0].children
    # Not even when there are far too many players.
    main._prune_ai_cache(time.time())
    assert "old" in main.ai_instances
    searching.set()
    await work
    await run_timer(lambda: "old" not in main.ai_instances)


def test_too_many_players_drops_the_longest_idle_but_not_a_searching_one(players, monkeypatch):
    for number, idle in enumerate([50, 40, 30, 20, 10]):
        players(str(number), ("game", number), idle_for=idle)
    slot = main._move_capacity.reserve("game", 0)
    monkeypatch.setattr(main, "AI_INSTANCE_CACHE_MAX", 3)
    main._prune_ai_cache(time.time())
    assert list(main.ai_instances) == ["0", "3", "4"]
    slot.close()


@pytest.mark.asyncio
async def test_an_error_does_not_end_the_timer(players, monkeypatch):
    players("old")
    prune, calls = main._prune_ai_cache, []

    def once_broken(now):
        calls.append(now)
        if len(calls) == 1:
            raise RuntimeError("broken")
        prune(now)

    monkeypatch.setattr(main, "_prune_ai_cache", once_broken)
    await run_timer(lambda: not main.ai_instances)


class _Gate(_Node):
    """Taking it apart waits until the test sets ``go``."""

    def __init__(self, parent):
        self.reached, self.go = threading.Event(), threading.Event()
        self.threads = set()  # that asked for its children
        super().__init__(parent)

    @property
    def children(self):
        self.threads.add(threading.get_ident())
        self.reached.set()
        self.go.wait(20)  # an end for a test that would hang, not a time limit
        return []

    @children.setter
    def children(self, nodes):
        pass


@pytest.mark.asyncio
async def test_the_service_answers_while_a_tree_is_taken_apart(players):
    """Not timed: a full collection stops the loop too, for longer the more a process holds."""
    assert await asyncio.to_thread(tree_cleaner.wait, 20)  # trees of earlier tests
    root = players("old").last_root
    gate = _Gate(root)
    _Node(root)
    timer = asyncio.create_task(main._prune_idle_ais(0.01))
    try:
        await until(gate.reached.is_set)
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            answer = await client.get("/live")
        assert answer.status_code == 200
        assert not tree_cleaner.wait(0), "the answer had to wait for the tree"
    finally:
        gate.go.set()
        timer.cancel()
    assert await asyncio.to_thread(tree_cleaner.wait, 20)
    assert root.children == [] and gate.parent is None
    assert threading.get_ident() not in gate.threads


def test_the_service_starts_and_stops_the_timer(players, monkeypatch):
    monkeypatch.setattr(main, "AI_CACHE_PRUNE_SECONDS", 0.01)
    players("old")
    with TestClient(main.app):
        end = time.monotonic() + 10
        while main.ai_instances and time.monotonic() < end:
            time.sleep(0.01)
    assert not main.ai_instances
    players("later")
    time.sleep(0.1)
    assert "later" in main.ai_instances


def test_a_collection_follows_only_when_no_search_brings_one(monkeypatch):
    counter, done = FullCollections(), threading.Event()
    monkeypatch.setattr(counter, "_collect", done.set)
    counter.collect_when_quiet()
    assert done.wait(5)
    done.clear()
    counter._searches = 1
    counter.collect_when_quiet()
    counter._usual = (700, 10, 10)
    counter._searches = 0
    counter.collect_when_quiet()
    assert not done.wait(0.2)
