"""Regression tests for YAML config validation in scripts/autonomy_fleet_check.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.autonomy_fleet_check import build_autonomy_targets


def test_build_autonomy_targets_raises_value_error_naming_file_on_damaged_yaml(
    tmp_path: Path,
) -> None:
    """Damaged UTF-8, bad YAML, or non-mapping structures must raise ValueError naming the file."""
    valid_roles = tmp_path / "node_roles.yaml"
    valid_roles.write_text("nodes: {}\n", encoding="utf-8")
    bad_hosts = tmp_path / "distributed_hosts.yaml"

    bad_hosts.write_text("hosts: [unterminated\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"distributed_hosts\.yaml"):
        build_autonomy_targets(role_config_path=valid_roles, hosts_config_path=bad_hosts)

    bad_hosts.write_bytes(b"\xff\xfe\x00not-utf8")
    with pytest.raises(ValueError, match=r"distributed_hosts\.yaml"):
        build_autonomy_targets(role_config_path=valid_roles, hosts_config_path=bad_hosts)

    bad_hosts.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"distributed_hosts\.yaml"):
        build_autonomy_targets(role_config_path=valid_roles, hosts_config_path=bad_hosts)

    bad_hosts.write_text("hosts:\n  - not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"distributed_hosts\.yaml"):
        build_autonomy_targets(role_config_path=valid_roles, hosts_config_path=bad_hosts)

    valid_hosts = tmp_path / "valid_hosts.yaml"
    valid_hosts.write_text("hosts: {}\n", encoding="utf-8")
    bad_roles = tmp_path / "bad_roles.yaml"

    bad_roles.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad_roles\.yaml"):
        build_autonomy_targets(role_config_path=bad_roles, hosts_config_path=valid_hosts)

    bad_roles.write_text("nodes:\n  - not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad_roles\.yaml"):
        build_autonomy_targets(role_config_path=bad_roles, hosts_config_path=valid_hosts)


def test_build_autonomy_targets_handles_null_sections_cleanly(tmp_path: Path) -> None:
    """Empty or null nodes:/hosts: YAML sections should return [] rather than AttributeError."""
    roles = tmp_path / "node_roles.yaml"
    hosts = tmp_path / "distributed_hosts.yaml"
    roles.write_text("nodes: null\n", encoding="utf-8")
    hosts.write_text("hosts: null\n", encoding="utf-8")

    assert build_autonomy_targets(role_config_path=roles, hosts_config_path=hosts) == []
