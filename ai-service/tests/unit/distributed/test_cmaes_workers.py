"""The CMA-ES workers must stay closed to strangers, and their coordinators must still get in.

Everything here runs over real sockets. Only the games themselves are replaced.
"""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from app.ai.multi_opponent_fitness import MultiOpponentResult
from app.config import cluster_auth
from app.distributed.client import DistributedEvaluator, WorkerClient
from app.distributed.discovery import WorkerDiscovery
from app.models import BoardType
from app.p2p import tailscale_address
from scripts import (
    cluster_worker,
    run_cmaes_optimization,
    run_distributed_gpu_cmaes as gpu_cmaes,
    run_robust_cmaes as robust_cmaes,
    run_unified_cmaes as unified_cmaes,
)
from tests.unit.distributed.test_data_server import (
    AUTH,
    BAD_HEADERS,
    LOOPBACK,
    TOKEN,
    _accepts,
    _free_port,
    _request,
    _wait_until_up,
)

AI_SERVICE = Path(__file__).resolve().parents[3]
WORKERS = ["cluster", "gpu", "unified"]
FITNESS = 0.75  # What every replaced evaluation returns
MULTI_RESULT = MultiOpponentResult(
    per_opponent={"o": FITNESS}, aggregate=FITNESS, self_play=0.5, games_played=8
)


@pytest.fixture(autouse=True)
def clean_token(monkeypatch):
    monkeypatch.delenv(cluster_auth.AUTH_TOKEN_ENV, raising=False)
    monkeypatch.delenv(cluster_auth.AUTH_TOKEN_FILE_ENV, raising=False)
    monkeypatch.setattr(cluster_auth, "_process_token", "")
    monkeypatch.setattr(cluster_auth, "DEFAULT_NODE_TOKEN_FILE", "/nonexistent/token")


@pytest.fixture
def token(monkeypatch):
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)


@pytest.fixture(autouse=True)
def tailscale():
    """No Tailscale, so tests never listen beyond this machine."""
    with patch("app.config.cluster_listener.get_local_tailscale_ips", return_value=("", "")) as ips:
        yield ips


@pytest.fixture
def work(monkeypatch):
    """The work that the workers did, in place of playing games."""
    done = []

    def stand_in(name, result):
        def run(*args, **kwargs):
            done.append(name)
            return result

        return run

    benchmark = {"batch_size": [32], "games_per_second": [1.0]}
    monkeypatch.setattr(cluster_worker, "evaluate_fitness", stand_in("evaluate", FITNESS))
    monkeypatch.setattr(cluster_worker, "get_cached_state_pool", stand_in("pool", [1, 2]))
    monkeypatch.setattr(gpu_cmaes, "GPUWorker", MagicMock(return_value=_gpu_worker()))
    monkeypatch.setattr(
        gpu_cmaes, "evaluate_candidate_fitness_gpu", stand_in("evaluate", FITNESS)
    )
    monkeypatch.setattr(gpu_cmaes, "evaluate_multi_opponent", stand_in("multi", MULTI_RESULT))
    monkeypatch.setattr(gpu_cmaes, "benchmark_parallel_games", stand_in("benchmark", benchmark))
    monkeypatch.setattr(unified_cmaes, "evaluate_fitness", stand_in("evaluate", (FITNESS, {})))
    return done


def _gpu_worker():
    """The real worker without the warm-up games."""
    worker = gpu_cmaes.GPUWorker.__new__(gpu_cmaes.GPUWorker)
    worker.device, worker.board_size, worker.num_players = "cpu", 8, 2
    return worker


@pytest.fixture
def start(work):
    """Start a worker the way its command does."""

    def run(name: str, port: int, *options: str) -> None:
        if name == "cluster":
            # Only patch sys.argv until cluster_worker.main() finishes parsing
            # CLI arguments; holding patch.object across the daemon thread's
            # lifetime lets an exiting worker restore pytest's sys.argv over a
            # later worker thread.
            parsed = threading.Event()
            real_parse_args = argparse.ArgumentParser.parse_args

            def cluster():
                try:
                    cluster_worker.main()
                finally:
                    parsed.set()

            worker_thread = threading.Thread(target=cluster, daemon=True)

            def parse_and_signal(self, args=None, namespace=None):
                try:
                    return real_parse_args(self, args, namespace)
                finally:
                    if threading.current_thread() is worker_thread:
                        parsed.set()

            with (
                patch.object(sys, "argv", ["cluster_worker.py", "--port", str(port), *options]),
                patch.object(argparse.ArgumentParser, "parse_args", parse_and_signal),
            ):
                worker_thread.start()
                assert parsed.wait(timeout=20), "cluster worker did not parse arguments"
            return

        target = {
            "gpu": lambda: gpu_cmaes.run_worker_server(port, 8, 2),
            "unified": lambda: unified_cmaes.run_http_worker(
                unified_cmaes.CMAESConfig(worker_port=port)
            ),
        }[name]
        threading.Thread(target=target, daemon=True).start()

    return run


@pytest.fixture
def worker(start):
    def run(name: str) -> int:
        port = _free_port()
        start(name, port)
        _wait_until_up(port)
        return port

    return run


# --- Who gets in ---------------------------------------------------------------

TASK = {"task_id": "t", "candidate_id": 1, "weights": {"w": 1.0}, "candidate_weights": {"w": 1.0}}
ROUTES = [
    ("cluster", "GET", "/stats", None),
    ("cluster", "GET", "/openapi.json", None),
    ("cluster", "POST", "/preload-pool", {"board_type": "square8"}),
    ("cluster", "POST", "/evaluate", TASK),
    ("gpu", "GET", "/benchmark", None),
    ("gpu", "POST", "/evaluate", {**TASK, "baseline_weights": {"w": 1.0}}),
    ("gpu", "POST", "/evaluate_multi", TASK),
    ("unified", "POST", "/evaluate", TASK),
]


def _send(port: int, method: str, path: str, headers: dict, task: dict | None) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=5)
    try:
        body = json.dumps(task) if task else None
        connection.request(
            method, path, body=body, headers={"Content-Type": "application/json", **headers}
        )
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@pytest.mark.parametrize(("name", "method", "path", "task"), ROUTES)
def test_refuses_without_the_token(worker, work, token, name, method, path, task):
    port = worker(name)
    for case, headers in BAD_HEADERS.items():
        assert _send(port, method, path, headers, task)[0] == 401, case
    assert work == []
    assert _send(port, method, path, AUTH, task)[0] == 200
    assert bool(work) == (path not in ("/stats", "/openapi.json"))


@pytest.mark.parametrize(("name", "method", "path", "task"), ROUTES)
def test_refuses_everything_if_no_token_is_configured(worker, work, name, method, path, task):
    port = worker(name)
    for headers in ({}, AUTH, {"Authorization": "Bearer "}):
        assert _send(port, method, path, headers, task)[0] == 401
    assert work == []


@pytest.mark.parametrize("name", WORKERS)
def test_only_the_plain_health_check_is_open(worker, name):
    port = worker(name)
    assert _request(port, "/health")[0] == 200
    for path in ("/health/", "/health?x=1", "/%68ealth", "/", "/docs", "/unknown"):
        assert _request(port, path)[0] == 401, path
    for method in ("HEAD", "POST", "PUT", "DELETE", "OPTIONS"):
        assert _request(port, "/health", method=method)[0] == 401, method


@pytest.mark.parametrize("name", WORKERS)
def test_a_refused_client_gets_the_answer_and_not_a_broken_connection(worker, token, name):
    """The answer is decided before the body has arrived."""
    port = worker(name)
    body = b"x" * 500_000
    with socket.create_connection((LOOPBACK, port), timeout=5) as sock:
        sock.sendall(
            b"POST /evaluate HTTP/1.1\r\nHost: w\r\nContent-Length: %d\r\n\r\n" % len(body)
        )
        time.sleep(0.2)
        sock.sendall(body)
        assert sock.makefile("rb").readline().split()[1] == b"401"


def test_unified_worker_still_evaluates_one_candidate_at_a_time(worker, token, monkeypatch):
    """Requests now arrive on separate threads, but the games share one GPU."""
    port = worker("unified")
    running, most = [], []

    def evaluate(**_):
        running.append(1)
        most.append(len(running))
        time.sleep(0.2)
        running.pop()
        return FITNESS, {}

    monkeypatch.setattr(unified_cmaes, "evaluate_fitness", evaluate)
    clients = [
        threading.Thread(target=_send, args=(port, "POST", "/evaluate", AUTH, TASK))
        for _ in range(3)
    ]
    for client in clients:
        client.start()
    time.sleep(0.1)
    assert _request(port, "/health")[0] == 200
    assert running  # The health check did not have to wait
    for client in clients:
        client.join()
    assert most == [1, 1, 1]


# --- Where they listen ---------------------------------------------------------


def _addresses_asked_for(start, name: str, count: int, *options: str) -> list[str]:
    """Look at the addresses a worker binds. Only loopback is opened for real."""
    port = _free_port()
    asked = []

    class RecordingSocket(socket.socket):
        def bind(self, address):
            if address[1] == port:
                asked.append(address[0])
                if address[0] != LOOPBACK:
                    raise OSError("not in this test")
            super().bind(address)

    with patch("socket.socket", RecordingSocket):
        start(name, port, *options)
        deadline = time.monotonic() + 5
        while len(asked) < count and time.monotonic() < deadline:
            time.sleep(0.05)
    return asked


@pytest.mark.parametrize("name", WORKERS)
def test_listens_on_loopback_and_tailscale_only(start, tailscale, name):
    tailscale.return_value = ("100.64.1.1", "fd7a:115c:a1e0::1")
    asked = _addresses_asked_for(start, name, 3)
    assert asked == [LOOPBACK, "100.64.1.1", "fd7a:115c:a1e0::1"]


@pytest.mark.parametrize("name", WORKERS)
def test_not_reachable_on_other_addresses(worker, name):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))  # Sends nothing; finds our own address
        except OSError:
            pytest.skip("no network")
        address = sock.getsockname()[0]
    if address.startswith("127."):
        pytest.skip("no network")
    port = worker(name)
    assert _accepts(port)
    assert not _accepts(port, address)


def _resolve_own_name_to(monkeypatch, *addresses: str) -> None:
    real = socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):
        if host != socket.gethostname():
            return real(host, *args, **kwargs)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0)) for address in addresses]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


@pytest.mark.parametrize("in_container", [True, False])
def test_a_container_also_listens_on_its_own_address(start, monkeypatch, in_container):
    _resolve_own_name_to(monkeypatch, LOOPBACK, "172.18.0.3", "8.8.8.8")
    monkeypatch.setenv("WORKER_CONTAINER", "1" if in_container else "0")
    monkeypatch.setenv("WORKER_HOST", "0.0.0.0")  # Older versions listened here
    asked = _addresses_asked_for(start, "cluster", 2 if in_container else 1)
    assert asked == ([LOOPBACK, "172.18.0.3"] if in_container else [LOOPBACK])


def test_a_container_without_a_private_address_does_not_start(monkeypatch):
    _resolve_own_name_to(monkeypatch, LOOPBACK, "8.8.8.8", "169.254.1.1")
    with (
        patch.object(sys, "argv", ["cluster_worker.py", "--container"]),
        pytest.raises(OSError, match="no private address"),
    ):
        cluster_worker.main()


def test_the_command_serves_and_stops_when_asked(tmp_path, child_env):
    """The whole process, as start_aws_worker.sh and Docker start and stop it."""
    port = _free_port()
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    process = subprocess.Popen(
        [sys.executable, "scripts/cluster_worker.py", "--port", str(port)],
        cwd=AI_SERVICE,
        env={**child_env, cluster_auth.AUTH_TOKEN_FILE_ENV: str(token_file)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        _wait_until_up(port, 60)
        assert _request(port, "/health")[0] == 200
        assert _request(port, "/stats")[0] == 401
        assert _request(port, "/stats", AUTH)[0] == 200
        process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=20)
    finally:
        process.kill()
    assert process.returncode == 0, output
    assert "Traceback" not in output
    assert TOKEN not in output


# --- The coordinators ----------------------------------------------------------


@pytest.fixture
def quiet(caplog, capfd):
    """Nothing the coordinators print or log may show the token."""
    caplog.set_level(logging.DEBUG)
    yield
    assert TOKEN not in caplog.text
    assert TOKEN not in "".join(capfd.readouterr())


def test_cluster_worker_client_gets_in(worker, monkeypatch, quiet):
    address = f"{LOOPBACK}:{worker('cluster')}"
    client = WorkerClient(address)
    evaluator = DistributedEvaluator([address], games_per_eval=2, fallback_fitness=-1.0)
    population = [{"w": 1.0}, {"w": 2.0}]

    # The token is what lets them in
    assert client.is_healthy()
    assert client.get_stats()["error"] == "HTTP 401"
    assert evaluator.preload_pools()[address]["error"] == "HTTP 401"
    assert evaluator.evaluate_population(population)[0] == [-1.0, -1.0]

    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    assert client.get_stats()["status"] == "healthy"
    assert evaluator.preload_pools()[address]["pool_size"] == 2
    assert evaluator.evaluate_population(population)[0] == [FITNESS, FITNESS]


def test_worker_client_keeps_the_token_on_the_private_network(token, monkeypatch):
    monkeypatch.setenv(cluster_auth.HTTPS_HOSTS_ENV, "worker.example.com")

    def sent(url):
        return WorkerClient(url)._request("/evaluate", TASK)

    for private in ("100.64.1.1:8765", "http://cmaes-worker:8765", "https://worker.example.com"):
        assert sent(private).get_header("Authorization") == AUTH["Authorization"], private
    for public in ("8.8.8.8:8765", "https://other.example.com"):
        assert sent(public).get_header("Authorization") is None, public
    # Not among the headers that urllib repeats after a redirect
    assert "Authorization" not in sent("100.64.1.1:8765").headers


@pytest.mark.parametrize("written_as", ["{}", "http://{}"])
def test_gpu_coordinator_gets_in(worker, monkeypatch, quiet, written_as):
    address = f"{LOOPBACK}:{worker('gpu')}"
    url = f"http://{address}"
    coordinator = gpu_cmaes.DistributedCoordinator([written_as.format(address)], games_per_eval=2)
    population = [np.ones(len(gpu_cmaes.WEIGHT_NAMES))] * 2
    assert coordinator.check_workers()[url]["status"] == "healthy"
    with pytest.raises(RuntimeError, match=r"All 2 evaluations failed.*HTTP 401"):
        coordinator.evaluate_population(population)
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    assert coordinator.evaluate_population(population)[0] == [FITNESS, FITNESS]


def test_unified_coordinator_gets_in(worker, monkeypatch, quiet):
    url = f"http://{LOOPBACK}:{worker('unified')}"
    coordinator = unified_cmaes.DistributedCoordinator([url], unified_cmaes.CMAESConfig())
    candidates = [{"w": 1.0}, {"w": 2.0}]
    assert coordinator.check_workers()[url]["status"] == "healthy"
    with pytest.raises(RuntimeError, match=r"All 2 evaluations failed.*HTTP 401"):
        coordinator.evaluate_candidates(candidates, {"w": 1.0})
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    assert coordinator.evaluate_candidates(candidates, {"w": 1.0}) == [FITNESS, FITNESS]


@pytest.mark.parametrize("name", ["gpu", "unified"])
def test_a_generation_without_any_result_stops_the_run(worker, token, monkeypatch, tmp_path, name):
    """One failed candidate scores 0, but a run that measures nothing must not look finished."""
    url = f"http://{LOOPBACK}:{worker(name)}"
    module = {"gpu": gpu_cmaes, "unified": unified_cmaes}[name]
    target = {"gpu": "evaluate_candidate_fitness_gpu", "unified": "evaluate_fitness"}[name]
    score = {"gpu": FITNESS, "unified": (FITNESS, {})}[name]
    monkeypatch.setattr(module, target, MagicMock(side_effect=[ValueError("no games"), score]))
    if name == "gpu":
        vectors = [np.ones(len(gpu_cmaes.WEIGHT_NAMES))] * 2
        scores = gpu_cmaes.DistributedCoordinator([url]).evaluate_population(vectors)[0]
    else:
        coordinator = unified_cmaes.DistributedCoordinator([url], unified_cmaes.CMAESConfig())
        scores = coordinator.evaluate_candidates([{"w": 1.0}] * 2, {"w": 1.0})
    assert sorted(scores) == [0.0, FITNESS]

    monkeypatch.setattr(module, target, MagicMock(side_effect=ValueError("no games")))
    strategy = MagicMock()
    strategy.CMAEvolutionStrategy.return_value.ask.return_value = [
        np.ones(len(gpu_cmaes.WEIGHT_NAMES if name == "gpu" else unified_cmaes.HEURISTIC_WEIGHT_KEYS))
    ] * 2
    strategy.CMAEvolutionStrategy.return_value.stop.side_effect = [False, True]
    monkeypatch.setitem(sys.modules, "cma", strategy)
    monkeypatch.setattr(unified_cmaes, "cma", strategy)
    monkeypatch.setattr(unified_cmaes, "PYCMA_AVAILABLE", True)
    with pytest.raises(RuntimeError, match="All 2 evaluations failed"):
        if name == "gpu":
            gpu_cmaes.run_distributed_cmaes([url], "square8", 2, 1, 2, 2, str(tmp_path))
        else:
            unified_cmaes.run_distributed_cmaes(
                unified_cmaes.CMAESConfig(backend="pycma", workers=[url], output_dir=str(tmp_path))
            )
    assert not list(tmp_path.rglob("final_results.json"))


@pytest.mark.parametrize("num_players", [2, 3])
def test_unified_worker_without_cuda_plays_real_games(token, num_players):
    config = unified_cmaes.CMAESConfig(
        worker_port=_free_port(), use_gpu=False, num_players=num_players, games_per_eval=2, max_moves=8
    )
    threading.Thread(target=unified_cmaes.run_http_worker, args=(config,), daemon=True).start()
    _wait_until_up(config.worker_port)
    url = f"http://{LOOPBACK}:{config.worker_port}"
    coordinator = unified_cmaes.DistributedCoordinator([url], config)
    weights = config.baseline_weights
    assert coordinator.check_workers()[url]["status"] == "healthy"
    # Too few moves to finish a game, which counts as a draw
    assert coordinator.evaluate_candidates([weights], weights) == [0.5]


def test_robust_coordinator_gets_in(worker, monkeypatch, quiet):
    """All three ways it asks a worker. If one fails, it plays the games itself."""
    url = f"http://{LOOPBACK}:{worker('gpu')}"
    played_here = MultiOpponentResult(
        per_opponent={}, aggregate=0.1, self_play=0.5, games_played=1
    )
    monkeypatch.setattr(robust_cmaes, "evaluate_multi_opponent", lambda **_: played_here)
    problem = robust_cmaes.MultiOpponentProblem.__new__(robust_cmaes.MultiOpponentProblem)
    problem.__dict__.update(
        config=robust_cmaes.RobustCMAESConfig(),
        worker_urls=[url],
        worker_idx=0,
        eval_count=0,
        board_size=8,
        compute_device=None,
        distributed=True,
        best_fitness=1.0,
        elite_archive=MagicMock(),
    )
    weights = robust_cmaes.weights_array_to_dict(np.ones(len(robust_cmaes.HEURISTIC_WEIGHT_KEYS)))

    def ask():
        solution = MagicMock()
        solution.values.detach().cpu().numpy.return_value = np.array(list(weights.values()))
        problem._evaluate_batch([solution])
        in_parallel = problem._evaluate_batch_parallel([(None, weights)])[0]
        return (
            problem._evaluate_via_worker(weights).aggregate,
            in_parallel and in_parallel.aggregate,
            solution.set_evals.call_args.args[0],
        )

    assert ask() == (0.1, None, 0.1)
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    assert ask() == (FITNESS, FITNESS, FITNESS)


@pytest.mark.parametrize("name", ["cluster", "gpu", "unified", "robust"])
def test_coordinators_do_not_start_without_a_token(tmp_path, monkeypatch, name):
    """Workers answer health checks without it, so the run would go on and score nothing."""
    url = f"http://{LOOPBACK}:{_free_port()}"
    monkeypatch.setattr(run_cmaes_optimization, "cma", MagicMock())

    def run():
        if name == "cluster":
            run_cmaes_optimization.run_cmaes_optimization(
                run_cmaes_optimization.CMAESConfig(
                    generations=1,
                    population_size=2,
                    games_per_eval=2,
                    sigma=0.5,
                    output_path=str(tmp_path / "out.json"),
                    baseline_path=None,
                    board_type=BoardType.SQUARE8,
                    checkpoint_dir=None,
                    distributed=True,
                    workers=[url.removeprefix("http://")],
                )
            )
        elif name == "gpu":
            gpu_cmaes.run_distributed_cmaes([url], "square8", 2, 1, 2, 2, str(tmp_path))
        elif name == "unified":
            unified_cmaes.run_distributed_cmaes(
                unified_cmaes.CMAESConfig(workers=[url], output_dir=str(tmp_path))
            )
        else:
            robust_cmaes.run_robust_cmaes(
                robust_cmaes.RobustCMAESConfig(
                    distributed=True, worker_urls=[url], output_dir=str(tmp_path)
                )
            )

    with pytest.raises(ValueError, match="no cluster auth token"):
        run()


# --- Finding workers on the local network --------------------------------------


def test_worker_announces_its_tailscale_address(monkeypatch):
    zeroconf = MagicMock()
    monkeypatch.setitem(sys.modules, "zeroconf", zeroconf)
    monkeypatch.setattr(cluster_worker, "get_local_tailscale_ipv4", lambda: "100.64.1.1")
    cluster_worker._register_bonjour("w", 8765)
    assert zeroconf.ServiceInfo.call_args.kwargs["addresses"] == [socket.inet_aton("100.64.1.1")]

    monkeypatch.setattr(cluster_worker, "get_local_tailscale_ipv4", lambda: "")
    with pytest.raises(RuntimeError, match="no Tailscale address"):
        cluster_worker._register_bonjour("w", 8765)


def _discover(announced: dict[str, list[str]]) -> dict[str, str]:
    discovery = WorkerDiscovery()
    for name, addresses in announced.items():
        found = SimpleNamespace(
            parsed_addresses=lambda a=addresses: a, port=8765, properties={"worker_id": name}
        )
        discovery.add_service(SimpleNamespace(get_service_info=lambda *_, f=found: f), "t", name)
    return {w.worker_id: w.address for w in discovery.get_workers()}


def test_discovery_ignores_workers_outside_tailscale(monkeypatch):
    """Whoever is found gets the token, and anyone on the local network can announce a worker."""
    mine = {4: "100.64.0.1", 6: "fd7a:115c:a1e0::9"}
    routes = {  # Announced address: the local address that this machine reaches it from
        "192.168.1.66": mine[4],  # As with a Tailscale exit node or subnet router
        "100.64.1.1": mine[4],
        "fd7a:115c:a1e0::1": mine[6],
        "100.64.9.9": "192.168.1.5",  # In the range, but no peer
        "100.64.8.8": "",  # No route
    }
    monkeypatch.setattr(tailscale_address, "_source_for", routes.__getitem__)
    monkeypatch.setattr(tailscale_address, "_from_interfaces", lambda n: mine[n.version])
    monkeypatch.setattr(tailscale_address, "_from_command", lambda n: "")
    announced = {
        "lan": ["192.168.1.66"],
        "mixed": ["192.168.1.66", "100.64.1.1"],
        "v6": ["fd7a:115c:a1e0::1"],
        "no-peer": ["100.64.9.9"],
        "no-route": ["100.64.8.8"],
    }
    assert _discover(announced) == {"mixed": "100.64.1.1", "v6": "fd7a:115c:a1e0::1"}

    # A machine without Tailscale finds nobody, even if its ordinary network has the same range
    monkeypatch.setattr(tailscale_address, "_from_interfaces", lambda n: "")
    monkeypatch.setattr(tailscale_address, "_from_hostname", lambda n: mine[n.version])
    assert tailscale_address.get_local_tailscale_ipv4() == mine[4]
    assert _discover(announced) == {}


def test_the_route_lookup_names_the_local_address():
    assert tailscale_address._source_for(LOOPBACK) == LOOPBACK


# --- The starters --------------------------------------------------------------


@pytest.fixture
def machine(tmp_path):
    """A worker machine with its own home. Its commands only write down how they were called."""
    home, bin_dir, log = tmp_path / "home", tmp_path / "bin", tmp_path / "calls.log"
    (home / "Development/RingRift/ai-service/venv/bin").mkdir(parents=True)
    (home / "Development/RingRift/ai-service/venv/bin/activate").touch()
    bin_dir.mkdir()
    health = '{"status": "healthy", "tasks_completed": 7}'
    for name, body in {
        # Runs the command as this machine, with its own /etc and /tmp. /tmp goes first, as
        # tmp_path can be below it
        "ssh": f"""
            while [ "$1" != host ]; do shift; done; shift
            echo "ssh $*" >> {log}
            command=$(printf '%s' "$*" | sed 's#/tmp/#{tmp_path}/#; s#/etc/ringrift#{tmp_path}/etc#')
            exec bash -c "$command" """,
        "python": f'echo "python $* file=$RINGRIFT_CLUSTER_AUTH_TOKEN_FILE" >> {log}',
        "curl": f"""
            case "$*" in *http://127.0.0.1:8765/health) ;; *) exit 7;; esac
            health='{health}'; echo "${{HEALTH:-$health}}" """,
        "pkill": "exit 1",
        "pgrep": "exit 0",
        "sleep": "exec /bin/sleep 0.3",
        "timeout": 'shift; exec "$@"',
        "nc": "exit 1",
    }.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    scripts = tmp_path / "ai-service" / "scripts"
    scripts.mkdir(parents=True)
    for name in ("cluster_setup.sh", "start_aws_worker.sh"):
        shutil.copy(AI_SERVICE / "scripts" / name, scripts)
    (scripts / "cluster_workers.txt").write_text("host\nhost\n")
    env = {**os.environ, "HOME": str(home), "PATH": f"{bin_dir}:{os.environ['PATH']}"}

    def run(script: str, *args: str, **extra: str) -> tuple[int, str, str]:
        log.write_text("")
        done = subprocess.run(
            ["bash", str(scripts / script), *args],
            env={**env, **extra},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
        return done.returncode, done.stdout, log.read_text()

    return SimpleNamespace(run=run, home=home, root=tmp_path)


def _write_token(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TOKEN)
    return path


def test_cluster_setup_starts_a_worker_that_can_read_its_token(machine):
    code, output, calls = machine.run("cluster_setup.sh", "start", "host")
    assert code != 0
    assert "No readable cluster token on host" in output
    assert "python" not in calls

    # On a Mac, then on Linux, then wherever the worker's own environment says
    mac = _write_token(machine.home / "Library/Application Support/RingRift/cluster_auth_token")
    assert f"file={mac}\n" in machine.run("cluster_setup.sh", "start", "host")[2]
    linux = _write_token(machine.root / "etc/cluster_auth_token")
    assert f"file={linux}\n" in machine.run("cluster_setup.sh", "start", "host")[2]
    other = _write_token(machine.root / "other")
    code, output, calls = machine.run(
        "cluster_setup.sh", "start", "host", RINGRIFT_CLUSTER_AUTH_TOKEN_FILE=str(other)
    )
    assert (code, f"file={other}\n" in calls) == (0, True)
    assert TOKEN not in output + calls


def test_cluster_setup_status_asks_on_the_worker(machine):
    """The worker does not answer on the local network."""
    code, output, _ = machine.run("cluster_setup.sh", "status")
    assert code == 0
    assert output.count("Worker running (tasks: 7)") == 2  # Both lines of the list

    for health, tasks in ('{"tasks_completed":12,"memory":{}}', 12), ('{"status":"healthy"}', "?"):
        _, output, _ = machine.run("cluster_setup.sh", "status", HEALTH=health)
        assert output.count(f"Worker running (tasks: {tasks})") == 2


def test_aws_starter_needs_a_token(machine):
    missing = str(machine.root / "missing")
    for options in ([], ["--daemon"]):
        code, output, calls = machine.run(
            "start_aws_worker.sh", *options, RINGRIFT_CLUSTER_AUTH_TOKEN_FILE=missing
        )
        assert (code, calls) == (1, "")
        assert missing in output

    file = _write_token(machine.root / "token")
    code, output, calls = machine.run(
        "start_aws_worker.sh", RINGRIFT_CLUSTER_AUTH_TOKEN_FILE=str(file)
    )
    assert code == 0, output
    assert calls == (
        "python scripts/cluster_worker.py --port 8766 --worker-id aws-staging"
        f" file={file}\n"
    )


def test_containers_get_the_token_as_a_file_and_stay_unpublished():
    compose = yaml.safe_load((AI_SERVICE / "docker/docker-compose.gpu.yml").read_text())
    worker, coordinator = (compose["services"][f"cmaes-{n}"] for n in ("worker", "coordinator"))
    for service in (worker, coordinator):
        assert service["secrets"] == ["cluster_auth_token"]
        assert f"{cluster_auth.AUTH_TOKEN_FILE_ENV}=/run/secrets/cluster_auth_token" in (
            service["environment"]
        )
    assert "WORKER_CONTAINER=1" in worker["environment"]
    assert "ports" not in worker
    assert "file" in compose["secrets"]["cluster_auth_token"]


# --- The worker image ----------------------------------------------------------

DOCKERFILE = AI_SERVICE / "docker/Dockerfile.cmaes-worker"

# Runs a script as if only some of the packages on this machine were installed
WITHOUT_PACKAGES = """
import runpy, sys

class Missing:
    names = set(sys.argv[1].split(","))
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in self.names:
            raise ModuleNotFoundError(f"No module named {name!r} in the image", name=name)

sys.meta_path.insert(0, Missing())
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _copy_what_the_image_copies(image: Path) -> None:
    last_stage = DOCKERFILE.read_text().rpartition("\nFROM ")[2]
    for line in last_stage.splitlines():
        if not line.startswith("COPY ") or "--from=" in line:
            continue
        _, source, destination = line.split()
        target = image / destination
        if source.endswith("/"):
            shutil.copytree(
                AI_SERVICE / source,
                target,
                symlinks=True,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        else:
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy(AI_SERVICE / source, target)


def _packages_missing_from_the_image(tmp_path: Path) -> set[str]:
    """What is installed here, less what the image installs and all that this needs."""
    shutil.copy(AI_SERVICE / "requirements.txt", tmp_path)
    writes_the_list = r"^RUN ((?:cat|echo|sort) .*requirements-worker\.txt.*)$"
    steps = re.findall(writes_the_list, DOCKERFILE.read_text(), re.M)
    subprocess.run(["bash", "-ec", "\n".join(steps)], cwd=tmp_path, check=True)
    lines = (tmp_path / "requirements-worker.txt").read_text().splitlines()

    todo = [Requirement(line.partition(" #")[0]) for line in lines]
    seen, installed = set(), set()
    while todo:
        wanted = todo.pop()
        name = canonicalize_name(wanted.name)
        if (name, frozenset(wanted.extras)) in seen:
            continue
        seen.add((name, frozenset(wanted.extras)))
        installed.add(name)
        try:
            needs = metadata.requires(name) or []
        except metadata.PackageNotFoundError:
            continue
        for need in map(Requirement, needs):
            extras = wanted.extras or {""}
            if need.marker is None or any(need.marker.evaluate({"extra": e}) for e in extras):
                todo.append(need)
    return {
        module
        for module, owners in metadata.packages_distributions().items()
        if installed.isdisjoint(map(canonicalize_name, owners))
    }


def test_the_image_has_what_its_worker_imports(tmp_path, child_env):
    """Everything short of building it: the same files, the same packages, a real evaluation."""
    image = tmp_path / "image"
    _copy_what_the_image_copies(image)
    missing = _packages_missing_from_the_image(tmp_path)
    assert "pytest" in missing
    port = _free_port()
    log = tmp_path / "log"
    with log.open("w") as output:
        process = subprocess.Popen(
            [
                *(sys.executable, "-c", WITHOUT_PACKAGES, ",".join(missing)),
                *("scripts/cluster_worker.py", "--port", str(port)),
            ],
            cwd=image,
            env={**child_env, cluster_auth.AUTH_TOKEN_ENV: TOKEN},
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 50
        while not _accepts(port):
            assert process.poll() is None and time.monotonic() < deadline, log.read_text()
            time.sleep(0.1)
        task = {
            **TASK,
            "weights": {"WEIGHT_STACK_CONTROL": 1.0},
            "games_per_eval": 2,
            "max_moves": 6,
            "eval_mode": "initial-only",
            "record_games": True,
        }
        status, answer = _send(port, "POST", "/evaluate", AUTH, task)
        assert status == 200, log.read_text()
        assert json.loads(answer)["status"] == "success", answer
    finally:
        process.kill()
        process.wait()
