"""Regressions for probe_target() error handling in scripts/autonomy_fleet_check.py."""

from __future__ import annotations

import json
import subprocess

import pytest

from scripts import autonomy_fleet_check as check


def _sample_target() -> check.AutonomyTarget:
    return check.AutonomyTarget(
        node_name="node-1",
        host_name="host-1",
        ip="192.0.2.1",
        role="trainer",
        service_name="ringrift-training",
        target_config="hex8_2p",
        primary_dir="/tmp/supplemental",
    )


def test_probe_target_returns_critical_report_on_ssh_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single hanging host must yield a critical NodeHealthReport instead of crashing."""

    def raise_timeout(cmd, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=5, stderr="connection stalled")

    monkeypatch.setattr(check.subprocess, "run", raise_timeout)

    report = check.probe_target(_sample_target(), timeout_s=5)

    assert report.status == "critical"
    assert report.service_state == "unknown"
    assert report.p2p_state == "unknown"
    assert any("timed out" in issue for issue in report.issues)


def test_probe_target_returns_critical_report_on_invalid_json_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Login banners or truncated stdout must yield a critical report instead of JSONDecodeError."""
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd, returncode=0, stdout="Welcome banner\nnot-json\n", stderr=""
        ),
    )

    report = check.probe_target(_sample_target())

    assert report.status == "critical"
    assert any("invalid JSON" in issue for issue in report.issues)
    assert "Welcome banner" in (report.ssh_error or "")


def test_probe_target_returns_critical_report_on_oserror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing ssh binary or launch failure must yield a critical report instead of crashing."""

    def raise_oserror(*_args, **_kwargs):
        raise FileNotFoundError("ssh not found")

    monkeypatch.setattr(check.subprocess, "run", raise_oserror)

    report = check.probe_target(_sample_target())

    assert report.status == "critical"
    assert "ssh not found" in (report.ssh_error or "")


def test_probe_target_parses_healthy_json_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: valid JSON probe stdout produces a healthy report."""
    payload = {
        "service_state": "active",
        "p2p_state": "active",
        "process_count": 1,
        "process_sample": "python minimal_alphazero_loop.py --supplemental-data-dir /tmp/supplemental",
        "has_supplemental_flag": True,
        "primary": {"count": 4},
        "secondary": {"count": None},
        "trainer_feed": {"count": None},
    }
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        ),
    )

    report = check.probe_target(_sample_target())

    assert report.status == "healthy"
    assert report.primary_file_count == 4
    assert report.has_supplemental_flag is True
