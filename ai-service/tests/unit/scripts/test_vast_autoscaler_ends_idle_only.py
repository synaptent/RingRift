"""The autoscaler proposes only computers without a job for stopping. No provider is contacted."""

import pytest

from scripts import vast_autoscaler
from scripts.vast_autoscaler import ScalingConfig, ScalingState, analyze_workload, should_scale_down

IDLE = {"selfplay_jobs": 0, "training_jobs": 0}


@pytest.fixture
def choose(monkeypatch):
    """The ids proposed for stopping, for made-up computers of which 101 costs the most."""
    running = [
        {"id": 101, "ssh_host": "ssh1", "dph_total": 9.0},
        {"id": 102, "ssh_host": "ssh2", "dph_total": 5.0},
        {"id": 103, "ssh_host": "ssh3", "dph_total": 1.0},
    ]
    monkeypatch.setattr(vast_autoscaler, "get_running_instances", lambda: running)

    def run(peers):
        workload = analyze_workload({"peers": peers})
        _, _, candidates = should_scale_down(workload, ScalingConfig(min_instances=0), ScalingState())
        return [c["instance"]["id"] for c in candidates]

    return run


def test_busy_computers_are_not_proposed(choose):
    peers = {
        "vast-101": {"selfplay_jobs": 3, "training_jobs": 0},
        "vast-102": {"selfplay_jobs": 0, "training_jobs": 1},
        "vast-103": IDLE,
    }
    assert choose(peers) == [103]


def test_a_computer_nobody_reported_on_is_not_proposed(choose):
    assert choose({"vast-102": {}, "vast-103": IDLE}) == [103]


def test_the_most_expensive_idle_computers_come_first(choose):
    assert choose({"vast-101": IDLE, "vast-102": IDLE, "vast-103": IDLE}) == [101, 102]
