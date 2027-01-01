"""Regressions for S3 subprocess and JSON handling in scripts/fleet_health_check.py."""

from __future__ import annotations

import subprocess

import pytest

from scripts import fleet_health_check as check


def test_fetch_heartbeat_returns_none_on_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing/unexecutable aws CLI must return None instead of crashing fetch_heartbeat."""
    monkeypatch.setattr(check, "resolve_aws_cli", lambda: "/nonexistent/aws")

    def raise_oserror(*_args, **_kwargs):
        raise OSError("cannot execute aws")

    monkeypatch.setattr(check.subprocess, "run", raise_oserror)

    assert check.fetch_heartbeat("s3://bucket/heartbeats/", "node-1.json") is None


def test_fetch_heartbeat_rejects_non_dict_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-object JSON in S3 must not propagate into build_fleet_report and crash on .get()."""
    monkeypatch.setattr(check, "resolve_aws_cli", lambda: "aws")
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd, returncode=0, stdout="[1, 2, 3]\n", stderr=""
        ),
    )

    assert check.fetch_heartbeat("s3://bucket/heartbeats/", "node-1.json") is None


def test_list_heartbeat_keys_handles_oserror_and_null_contents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """list_heartbeat_keys must survive OSError and s3api Contents=null without crashing."""
    monkeypatch.setattr(check, "resolve_aws_cli", lambda: "aws")

    def raise_oserror(*_args, **_kwargs):
        raise OSError("exec failed")

    monkeypatch.setattr(check.subprocess, "run", raise_oserror)
    assert check.list_heartbeat_keys("s3://bucket/heartbeats/") == []

    responses = [
        subprocess.CompletedProcess(["aws"], returncode=1, stdout="", stderr="ls denied"),
        subprocess.CompletedProcess(["aws"], returncode=0, stdout='{"Contents": null}', stderr=""),
    ]
    monkeypatch.setattr(check.subprocess, "run", lambda *_a, **_kw: responses.pop(0))
    assert check.list_heartbeat_keys("s3://bucket/heartbeats/") == []


def test_list_heartbeat_keys_reports_value_error_not_timeout(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid S3 prefix ValueError must not be misreported as a timeout."""
    monkeypatch.setattr(check, "resolve_aws_cli", lambda: "aws")
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd, returncode=1, stdout="", stderr="bad prefix"
        ),
    )

    assert check.list_heartbeat_keys("not-an-s3-uri") == []
    stderr = capsys.readouterr().err
    assert "timed out" not in stderr.lower()
    assert "Invalid S3 prefix" in stderr
