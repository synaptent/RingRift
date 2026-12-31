"""Regressions for structured error reporting in scripts/validate_training_fleet_docs.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import validate_training_fleet_docs as validator


def _write_minimal_fixture(tmp_path: Path, *, service_exists: bool, trainer_config: str = "hex8_2p") -> tuple[Path, Path]:
    repo_root = tmp_path
    service_rel = "ai-service/config/systemd/ringrift-training.service"
    if service_exists:
        service_file = repo_root / service_rel
        service_file.parent.mkdir(parents=True, exist_ok=True)
        service_file.write_text("Restart=always\nWantedBy=multi-user.target\n", encoding="utf-8")

    roles_path = repo_root / "node_roles.yaml"
    roles_path.write_text(
        f"version: 1\nnodes:\n  node-1:\n    role: trainer\n    target_config: {trainer_config}\n",
        encoding="utf-8",
    )

    deploy_path = repo_root / "deploy_minimal_loops.sh"
    deploy_path.write_text('NODES=(\n  "192.0.2.1|hex8_2p|data/loop|"\n)\n', encoding="utf-8")

    runbook_path = repo_root / "TRAINING_FLEET_RUNBOOK.md"
    runbook_path.write_text(
        "\n".join(
            [
                "docs/data/training_fleet_manifest.json",
                "ai-service/config/distributed_hosts.yaml",
                "deploy_minimal_loops.sh",
                "deploy_training_service.sh",
                "not boot-persistent",
                "Restart=always",
                "validate_training_fleet_docs.py",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    manifest_path = repo_root / "training_fleet_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_files": [service_rel],
                "runtime_inventory": {
                    "tracked_templates": [],
                    "private_file": "ai-service/config/distributed_hosts.yaml",
                },
                "nodes": [
                    {
                        "name": "node-1",
                        "role": "trainer",
                        "target_config": trainer_config,
                        "board_type": "hex8",
                        "num_players": 2,
                    }
                ],
                "script_only_canaries": [],
            }
        ),
        encoding="utf-8",
    )
    return manifest_path, runbook_path


def test_validate_reports_missing_service_file_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing .service source file must produce a structured error, not FileNotFoundError."""
    manifest_path, runbook_path = _write_minimal_fixture(tmp_path, service_exists=False)
    monkeypatch.setattr(validator, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(validator, "NODE_ROLES", tmp_path / "node_roles.yaml")
    monkeypatch.setattr(validator, "DEPLOY_MINIMAL_LOOPS", tmp_path / "deploy_minimal_loops.sh")

    result = validator.validate(manifest_path=manifest_path, runbook_path=runbook_path)

    assert result["ok"] is False
    assert any("ringrift-training.service" in err for err in result["errors"])


def test_validate_reports_malformed_trainer_target_config_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An invalid trainer target_config must be reported in errors instead of raising ValueError."""
    manifest_path, runbook_path = _write_minimal_fixture(
        tmp_path, service_exists=True, trainer_config="invalid_cfg"
    )
    monkeypatch.setattr(validator, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(validator, "NODE_ROLES", tmp_path / "node_roles.yaml")
    monkeypatch.setattr(validator, "DEPLOY_MINIMAL_LOOPS", tmp_path / "deploy_minimal_loops.sh")

    result = validator.validate(manifest_path=manifest_path, runbook_path=runbook_path)

    assert result["ok"] is False
    assert any("invalid_cfg" in err for err in result["errors"])


def test_validate_rejects_non_object_manifest_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A non-object manifest JSON must fail cleanly inside validate() instead of AttributeError."""
    manifest_path, runbook_path = _write_minimal_fixture(tmp_path, service_exists=True)
    manifest_path.write_text("[]\n", encoding="utf-8")
    monkeypatch.setattr(validator, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(validator, "NODE_ROLES", tmp_path / "node_roles.yaml")
    monkeypatch.setattr(validator, "DEPLOY_MINIMAL_LOOPS", tmp_path / "deploy_minimal_loops.sh")

    result = validator.validate(manifest_path=manifest_path, runbook_path=runbook_path)

    assert result["ok"] is False
    assert result["errors"]
