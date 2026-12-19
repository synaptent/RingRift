"""Tests for RemoteGameDiscovery.get_cluster_game_counts error handling."""

from __future__ import annotations

import subprocess

import pytest

from app.utils.game_discovery import RemoteGameDiscovery


@pytest.fixture
def remote(tmp_path):
    return RemoteGameDiscovery(hosts_config_path=tmp_path / "missing.yaml", cache_ttl=0)


def _patch_counts(remote, monkeypatch, table):
    def fake(host, *args, **kwargs):
        value = table[host]
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr(remote, "get_remote_game_counts", fake)


def test_unexpected_error_on_one_host_does_not_abort_count(remote, monkeypatch):
    _patch_counts(remote, monkeypatch, {"bad": ValueError("boom"), "good": {"hex8_2p": 5}})
    result = remote.get_cluster_game_counts(hosts=["bad", "good"])
    assert result == {"bad": {}, "good": {"hex8_2p": 5}}


def test_oserror_on_one_host_gives_empty_dict(remote, monkeypatch):
    _patch_counts(remote, monkeypatch, {"bad": OSError("ssh down"), "good": {"sq8_2p": 3}})
    result = remote.get_cluster_game_counts(hosts=["bad", "good"])
    assert result["bad"] == {}
    assert result["good"] == {"sq8_2p": 3}


def test_subprocess_timeout_on_one_host_gives_empty_dict(remote, monkeypatch):
    err = subprocess.TimeoutExpired(cmd="ssh", timeout=1)
    _patch_counts(remote, monkeypatch, {"bad": err, "good": {"hex8_2p": 1}})
    result = remote.get_cluster_game_counts(hosts=["bad", "good"])
    assert result == {"bad": {}, "good": {"hex8_2p": 1}}


def test_all_hosts_fine_all_present(remote, monkeypatch):
    table = {"a": {"hex8_2p": 1}, "b": {"sq8_2p": 2}}
    _patch_counts(remote, monkeypatch, table)
    assert remote.get_cluster_game_counts(hosts=["a", "b"]) == table
