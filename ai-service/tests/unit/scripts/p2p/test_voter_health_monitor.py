"""Unit tests for scripts.p2p.voter_health_monitor."""

from __future__ import annotations

import asyncio

import pytest

from scripts.p2p.voter_health_monitor import (
    VoterHealthConfig,
    VoterHealthMonitor,
    VoterHealthState,
)


@pytest.mark.asyncio
async def test_start_runs_monitor_loop_and_stop_cleans_up() -> None:
    """start() must launch the monitoring loop via safe_create_task and stop() cleanly."""
    checked = asyncio.Event()
    observed: list[str] = []

    async def check_voter(voter_id: str) -> tuple[bool, float]:
        observed.append(voter_id)
        checked.set()
        return True, 12.5

    monitor = VoterHealthMonitor(
        config=VoterHealthConfig(check_interval_seconds=0.05),
        get_voters_fn=lambda: ["voter-a"],
        check_voter_fn=check_voter,
    )

    await monitor.start()
    try:
        await asyncio.wait_for(checked.wait(), timeout=2.0)
        assert monitor.get_summary()["running"] is True
        assert observed
        status = monitor.get_voter_health("voter-a")
        assert status.state == VoterHealthState.HEALTHY
    finally:
        await monitor.stop()

    assert monitor.get_summary()["running"] is False
    assert monitor._task is None


@pytest.mark.asyncio
async def test_start_demotes_failing_voter_when_quorum_allows() -> None:
    """The monitoring loop demotes an unhealthy voter once thresholds are crossed."""
    demoted: list[str] = []
    done = asyncio.Event()

    async def check_voter(voter_id: str) -> tuple[bool, float]:
        if voter_id == "voter-bad":
            return False, 0.0
        return True, 5.0

    async def on_demote(voter_id: str) -> bool:
        demoted.append(voter_id)
        done.set()
        return True

    monitor = VoterHealthMonitor(
        config=VoterHealthConfig(
            check_interval_seconds=0.01,
            consecutive_failures_demote=2,
            min_voters_for_quorum=2,
        ),
        get_voters_fn=lambda: ["voter-1", "voter-2", "voter-bad"],
        check_voter_fn=check_voter,
        demote_callback=on_demote,
    )

    await monitor.start()
    try:
        await asyncio.wait_for(done.wait(), timeout=2.0)
    finally:
        await monitor.stop()

    assert demoted == ["voter-bad"]
    assert monitor.get_voter_health("voter-bad").state == VoterHealthState.DEMOTED
