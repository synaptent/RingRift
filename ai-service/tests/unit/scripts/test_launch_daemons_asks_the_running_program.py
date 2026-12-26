"""launch_daemons.py speaks about the running daemons, not about a new, empty manager."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from scripts import launch_daemons

DAEMONS = {
    "auto_sync": {"state": "running", "auto_restart": True, "restart_count": 0},
    "evaluation": {"state": "failed", "auto_restart": True, "restart_count": 4},
}


@pytest.fixture(autouse=True)
def no_daemon_manager(monkeypatch):
    """No answer may come from a new manager, and nothing may be started."""

    def refuse(*args, **kwargs):
        raise AssertionError("a new DaemonManager was made")

    monkeypatch.setattr(launch_daemons, "get_daemon_manager", refuse)
    monkeypatch.setattr(launch_daemons, "setup_signal_handlers", refuse)


@pytest.fixture
def master_loop(monkeypatch):
    """A made-up status service that wants the token, like the real one."""
    monkeypatch.setenv("RINGRIFT_CLUSTER_AUTH_TOKEN", "made-up")

    class Status(BaseHTTPRequestHandler):
        def do_GET(self):
            allowed = self.path == "/status" and self.headers.get("Authorization") == "Bearer made-up"
            self.send_response(200 if allowed else 401)
            self.end_headers()
            if allowed:
                self.wfile.write(json.dumps({"running": True, "daemons": DAEMONS}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Status)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("RINGRIFT_HEALTH_PORT", str(server.server_port))
    yield server
    server.shutdown()
    server.server_close()


def _run(monkeypatch, *arguments) -> int:
    monkeypatch.setattr("sys.argv", ["launch_daemons.py", *arguments])
    return asyncio.run(launch_daemons.main())


def test_status_shows_the_running_daemons(monkeypatch, capsys, master_loop):
    assert _run(monkeypatch, "--status") == 0

    shown = capsys.readouterr().out
    assert "Total: 2 | Running: 1 | Failed: 1 | Stopped: 0" in shown
    assert "auto_sync: running" in shown
    assert "evaluation: failed [restarts: 4]" in shown


def test_daemons_with_a_problem_stand_out(monkeypatch, capsys, master_loop):
    monkeypatch.setitem(DAEMONS, "elo_sync", {"state": "degraded", "restart_count": 9})
    monkeypatch.setitem(DAEMONS, "s3_push", {"state": "import_failed"})

    assert _run(monkeypatch, "--status") == 0

    shown = capsys.readouterr().out
    assert "Total: 4 | Running: 1 | Failed: 1 | Stopped: 0 | Degraded: 1 | Import failed: 1" in shown
    assert "! elo_sync: degraded [restarts: 9]" in shown
    assert "✗ s3_push: import_failed" in shown


def test_status_as_json(monkeypatch, capsys, master_loop):
    assert _run(monkeypatch, "--status", "--json") == 0
    assert json.loads(capsys.readouterr().out)["daemons"] == DAEMONS


def test_a_refusal_is_not_shown_as_stopped(monkeypatch, capsys, master_loop):
    monkeypatch.setenv("RINGRIFT_CLUSTER_AUTH_TOKEN", "wrong")

    assert _run(monkeypatch, "--status") == 1
    assert "token is missing or wrong" in capsys.readouterr().out


def test_no_answer_is_unknown_not_stopped(monkeypatch, capsys, master_loop):
    master_loop.shutdown()
    master_loop.server_close()

    assert _run(monkeypatch, "--status") == 1
    assert "State unknown" in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [["--stop-all"], ["--stop", "auto_sync"]])
def test_stop_does_not_claim_success(monkeypatch, capsys, arguments):
    assert _run(monkeypatch, *arguments) == 1
    assert "Nothing was stopped" in capsys.readouterr().out
