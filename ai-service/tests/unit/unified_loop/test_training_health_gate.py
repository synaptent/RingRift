"""The unified loop puts training off while too few hosts are healthy. Nothing is started or contacted."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.coordination import host_health_policy
from scripts.unified_loop import training
from scripts.unified_loop.config import ConfigState


@pytest.fixture
def choose(monkeypatch):
    """Which configuration the loop would train, with these hosts configured and these healthy."""
    monkeypatch.setattr(training, "HAS_COORDINATION", False)
    monkeypatch.setattr(training, "HAS_RESOURCE_OPTIMIZER", False)
    monkeypatch.setattr(training, "HAS_FEEDBACK_ACCELERATOR", False)
    monkeypatch.setattr(host_health_policy, "_cluster_health_cache", {})
    ready = ConfigState(board_type="square8", num_players=2, games_since_training=100)
    scheduler = SimpleNamespace(
        state=SimpleNamespace(training_in_progress=False, configs={"square8_2p": ready}),
        config=SimpleNamespace(verbose=False, min_interval_seconds=0),
        count_active_training_runs=lambda: 0,
        _max_concurrent_training=1,
        is_training_locked_elsewhere=lambda _config: False,
        _training_locks={},
        _get_dynamic_threshold=lambda _config: 50,
    )

    def run(configured: list[str], healthy: list[str]) -> str | None:
        monkeypatch.setattr("app.distributed.hosts.load_remote_hosts", lambda: dict.fromkeys(configured))
        monkeypatch.setattr(host_health_policy, "get_healthy_hosts", lambda _hosts, **_: healthy)
        return training.TrainingScheduler.should_trigger_training(scheduler)

    return run


@pytest.mark.parametrize("healthy", [[], ["a"]])
def test_training_is_put_off_while_too_few_hosts_are_healthy(choose, healthy):
    assert choose(["a", "b", "c"], healthy) is None


def test_two_healthy_hosts_are_too_few_among_many(choose):
    assert choose(list("abcdef"), ["a", "b"]) is None


@pytest.mark.parametrize(("configured", "healthy"), [([], []), (["a", "b", "c"], ["a", "b"])])
def test_otherwise_the_games_decide(choose, configured, healthy):
    assert choose(configured, healthy) == "square8_2p"
