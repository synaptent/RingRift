"""``python -m scripts.monitor`` starts, and an unreachable cluster never counts as healthy."""

import sys
import time

import pytest

from scripts.monitor import (
    __main__ as cli,
    dashboard,
    health_metrics_smoke,
)

NODE = {"node_id": "node-a", "host": "node-a", "disk_percent": 10, "memory_percent": 10}


def answer(**changes) -> dict:
    peer = {**NODE, "node_id": "node-b", "last_heartbeat": time.time(), **changes}
    return {"self": NODE, "leader_id": "node-a", "role": "leader", "peers": {"node-b": peer}}


def run(monkeypatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["monitor", *arguments])
    with pytest.raises(SystemExit) as ended:
        cli.main()
    return ended.value.code or 0


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (answer(), 0),
        (answer(disk_percent=85), 1),
        (answer(last_heartbeat=0), 2),
        (None, 3),
    ],
    ids=["healthy", "degraded", "node offline", "no answer"],
)
def test_health_exit_code(monkeypatch, status, code):
    monkeypatch.setattr(dashboard, "get_node_status", lambda *_: status)
    assert run(monkeypatch, "health", "--exit-code") == code


def test_status_lists_the_nodes(monkeypatch, capsys):
    monkeypatch.setattr(dashboard, "get_node_status", lambda *_: answer())
    assert run(monkeypatch, "status") == 0
    assert "node-b" in capsys.readouterr().out


def test_status_without_an_answer_is_a_failure(monkeypatch, capsys):
    monkeypatch.setattr(dashboard, "get_node_status", lambda *_: None)
    assert run(monkeypatch, "status") == 1
    assert "No answer from localhost:8770" in capsys.readouterr().err


def test_missing_metrics_are_a_failure(monkeypatch):
    monkeypatch.setattr(health_metrics_smoke, "fetch_metrics", lambda *_: "nothing useful")
    assert run(monkeypatch, "metrics") == 1
