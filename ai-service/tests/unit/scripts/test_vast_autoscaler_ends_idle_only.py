"""The autoscaler proposes only computers without any work for stopping. No provider is contacted."""

import pytest

from scripts import vast_autoscaler
from scripts.p2p.models import NodeInfo
from scripts.vast_autoscaler import (
    WORK_FIELDS,
    ScalingConfig,
    ScalingState,
    analyze_workload,
    reports_no_work,
    should_scale_down,
)

# What /status shows for a computer that answered 5 seconds ago and does nothing
IDLE = {**dict.fromkeys(WORK_FIELDS, 0), "is_alive": True, "seconds_since_heartbeat": 5}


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
        "vast-101": {**IDLE, "selfplay_jobs": 3},
        "vast-102": {**IDLE, "training_jobs": 1},
        "vast-103": IDLE,
    }
    assert choose(peers) == [103]


def test_a_computer_with_only_a_tournament_is_not_proposed(choose):
    assert choose({"vast-102": {**IDLE, "tournament_running": True}, "vast-103": IDLE}) == [103]


@pytest.mark.parametrize(
    "old",
    [
        {"seconds_since_heartbeat": 300},
        {"seconds_since_heartbeat": -1},
        {"seconds_since_heartbeat": False},
        {"seconds_since_heartbeat": None},
        {"is_alive": False},
    ],
)
def test_an_old_report_does_not_count(choose, old):
    assert choose({"vast-102": {**IDLE, **old}, "vast-103": IDLE}) == [103]


def test_a_computer_nobody_reported_on_is_not_proposed(choose):
    assert choose({"vast-102": {}, "vast-103": IDLE}) == [103]


@pytest.mark.parametrize("other", [{"training_jobs": 1}, {"seconds_since_heartbeat": 300}, {"retired": True}])
def test_two_names_for_one_computer_must_both_report_no_work(choose, other):
    assert choose({"vast-101": {**IDLE, **other}, "VAST-101": IDLE, "vast-103": IDLE}) == [103]


@pytest.mark.parametrize("field", WORK_FIELDS)
def test_every_kind_of_work_counts_and_none_may_be_missing(field):
    assert reports_no_work(IDLE)
    assert not reports_no_work({**IDLE, field: 1})
    assert not reports_no_work({k: v for k, v in IDLE.items() if k != field})


def test_the_fields_are_the_ones_a_computer_reports():
    assert set(WORK_FIELDS) <= set(NodeInfo.__dataclass_fields__)


def test_the_most_expensive_idle_computers_come_first(choose):
    assert choose({"vast-101": IDLE, "vast-102": IDLE, "vast-103": IDLE}) == [101, 102]
