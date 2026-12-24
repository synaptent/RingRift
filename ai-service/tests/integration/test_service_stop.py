"""Start the real service with the image's own command, use it and stop it during a move."""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from app.models import BoardType
from app.training.initial_state import create_initial_state

AI_SERVICE = Path(__file__).resolve().parents[2]
DOCKER_STOP_LIMIT = 10
GAME_SERVER_IDLE_LIMIT = 5  # Node's default agent drops idle connections after this.


@pytest.fixture
def service(tmp_path: Path) -> Iterator[tuple[subprocess.Popen[bytes], str]]:
    dockerfile = (AI_SERVICE / "Dockerfile").read_text(encoding="utf-8")
    start = next(line for line in dockerfile.splitlines() if line.startswith("CMD "))
    command = json.loads(start.removeprefix("CMD "))
    command[-1] = command[-1].replace("0.0.0.0", "127.0.0.1")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {
        **os.environ,
        "AI_SERVICE_PORT": str(port),
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(AI_SERVICE),
        "RINGRIFT_FORCE_CPU": "1",
    }
    url = f"http://127.0.0.1:{port}"
    log = tmp_path / "service.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            command, cwd=AI_SERVICE, env=env, stdout=output, stderr=output, start_new_session=True
        )
    try:
        for _ in range(240):
            assert process.poll() is None, log.read_text()
            try:
                if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.25)
        else:
            pytest.fail(f"The service did not start:\n{log.read_text()}")
        yield process, url
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    ("difficulty", "status"),
    [
        pytest.param(5, 200, id="four-second-move-finishes"),
        pytest.param(10, 503, id="sixteen-second-move-is-refused"),
    ],
)
def test_stops_by_itself_during_a_move(
    service: tuple[subprocess.Popen[bytes], str], difficulty: int, status: int
) -> None:
    process, url = service
    # Three-player hex8 has computer levels that need no network file.
    state = create_initial_state(board_type=BoardType.HEX8, num_players=3)
    body = {
        "game_state": state.model_dump(mode="json", by_alias=True),
        "player_number": 1,
        "difficulty": difficulty,
        "seed": 1,
    }
    with ThreadPoolExecutor(1) as pool:
        reply = pool.submit(httpx.post, f"{url}/ai/move", json=body, timeout=60)
        time.sleep(1)
        assert not reply.done()

        process.send_signal(signal.SIGTERM)
        process.wait(timeout=DOCKER_STOP_LIMIT - 1)

        response = reply.result()
    assert response.status_code == status, response.text
    if status == 503:
        assert response.json()["detail"] == "ai_service_stopping"


@pytest.mark.timeout(120)
def test_keeps_idle_connections_longer_than_the_game_server(
    service: tuple[subprocess.Popen[bytes], str],
) -> None:
    # If this side closed first, a move sent at that moment would be lost.
    connection = http.client.HTTPConnection(service[1].removeprefix("http://"), timeout=5)
    connection.request("GET", "/health")
    connection.getresponse().read()
    used = connection.sock
    time.sleep(GAME_SERVER_IDLE_LIMIT + 2)
    connection.request("GET", "/health")
    assert connection.getresponse().status == 200
    assert connection.sock is used
    connection.close()
