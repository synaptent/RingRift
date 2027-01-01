"""Regressions for SSH/du/df output parsing in scripts/check_sync_health.py."""

from __future__ import annotations

import pytest

from scripts import check_sync_health as sync_health


def test_check_daemon_status_survives_non_numeric_ssh_banner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SSH warning banners mixed with wc -l output must not crash check_daemon_status."""
    monkeypatch.setattr(
        sync_health,
        "run_ssh_command",
        lambda _host, _cmd, **_kw: (True, "Welcome banner\nnot-a-number"),
    )

    result = sync_health.check_daemon_status("host-1")

    assert result == {"sync_daemons_running": False, "daemon_count": 0}


def test_check_owc_drive_does_not_index_error_on_four_column_df_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 4-column df output line must not raise IndexError on parts[4]."""
    responses = [
        (True, "/dev/disk2 100G 40G /Volumes/RingRift-Data"),
        (False, ""),
        (True, "5"),
        (True, "12G"),
    ]
    monkeypatch.setattr(
        sync_health,
        "run_ssh_command",
        lambda _host, _cmd, **_kw: responses.pop(0),
    )

    status = sync_health.check_owc_drive("host-1")

    assert status.name == "OWC Drive"
    assert status.file_count == 5
    assert status.total_size_gb == 12.0


def test_check_owc_drive_survives_malformed_count_and_du_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-numeric find counts or du errors ending in G/M/T must not raise ValueError."""
    responses = [
        (True, "/dev/disk2 100G 40G 60G 40% /Volumes/RingRift-Data"),
        (False, ""),
        (True, "find: permission denied\n"),
        (True, "WARNING"),
    ]
    monkeypatch.setattr(
        sync_health,
        "run_ssh_command",
        lambda _host, _cmd, **_kw: responses.pop(0),
    )

    status = sync_health.check_owc_drive("host-1")

    assert status.name == "OWC Drive"
    assert status.file_count == 0
    assert status.total_size_gb == 0.0


def test_check_daemon_status_parses_last_numeric_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: normal count or trailing integer after MOTD parses accurately."""
    monkeypatch.setattr(
        sync_health,
        "run_ssh_command",
        lambda _host, _cmd, **_kw: (True, "3"),
    )

    result = sync_health.check_daemon_status("host-1")

    assert result == {"sync_daemons_running": True, "daemon_count": 3}
