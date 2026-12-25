"""Without the compiled turn search the service keeps playing, and says so at the start and in /health."""
import logging

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ai import fast_turn_search as fts
from app.models import BoardType
from app.training.initial_state import create_initial_state


@pytest.fixture
def library(monkeypatch, tmp_path):
    """A process that has not looked for the library yet; there is none at the returned path."""
    monkeypatch.delenv("RINGRIFT_FAST_TURN_SEARCH", raising=False)
    for name, value in (("_core", None), ("_tried", False), ("_why_not", None), ("LIBRARY", tmp_path / "search.so")):
        monkeypatch.setattr(fts, name, value)
    monkeypatch.setattr("app.distributed.health_registry.health_endpoint_handler", lambda: {"status": "healthy"})
    return fts.LIBRARY


def start(caplog):
    """/health of a service that has just started, and its warnings about the search."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=main.logger.name), TestClient(main.app) as client:
        reply = client.get("/health")
    assert (reply.status_code, reply.json()["status"]) == (200, "healthy")
    return reply.json()["compiled_turn_search"], [r.getMessage() for r in caplog.records if "turn search" in r.getMessage()]


def test_in_use(library, monkeypatch, caplog):
    monkeypatch.setattr(fts, "Core", lambda path: object())
    assert start(caplog) == ({"in_use": True}, [])


@pytest.mark.parametrize("case, reason", [("missing", "not built"), ("broken", "search.so"), ("off", "RINGRIFT_FAST_TURN_SEARCH")])
def test_not_in_use(library, monkeypatch, caplog, case, reason):
    if case == "broken":
        library.write_bytes(b"not a library")
    if case == "off":
        monkeypatch.setenv("RINGRIFT_FAST_TURN_SEARCH", "0")
    search, warnings = start(caplog)
    assert search["in_use"] is False and reason in search["reason"]
    assert len(warnings) == 1 and search["reason"] in warnings[0]


def test_switched_off_while_running(library, monkeypatch, caplog):
    monkeypatch.setattr(fts, "Core", lambda path: object())
    client = TestClient(main.app)
    assert client.get("/health").json()["compiled_turn_search"] == {"in_use": True}
    fts._switch_off("the legal moves differ in game 1234")
    reply = client.get("/health")
    assert reply.status_code == 200
    search = reply.json()["compiled_turn_search"]
    assert search["in_use"] is False and "difference" in search["reason"] and "1234" not in search["reason"]


def test_the_service_plays_without_it(library):
    state = create_initial_state(BoardType.SQUARE8, 2)
    reply = TestClient(main.app).post("/ai/move", json={
        "game_state": state.model_dump(mode="json", by_alias=True), "player_number": 1, "difficulty": 2})
    assert reply.status_code == 200 and reply.json()["move"]
    assert fts.status()["in_use"] is False
