"""Contracts for complete, machine-readable GitHub workflow policy."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
CHECKER_PATH = ROOT / "scripts" / "check_github_workflows.py"
REGISTRY_PATH = ROOT / "docs" / "data" / "workflow_policy_registry.json"


def _load_checker() -> Any:
    spec = importlib.util.spec_from_file_location("check_github_workflows", CHECKER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECKER = _load_checker()


def _registry() -> dict[str, Any]:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def _discovered_paths() -> set[str]:
    workflow_dir = ROOT / ".github" / "workflows"
    return {path.relative_to(ROOT).as_posix() for pattern in ("*.yml", "*.yaml") for path in workflow_dir.glob(pattern)}


def test_required_supported_path_runs_for_every_main_pull_request() -> None:
    path = ROOT / ".github" / "workflows" / "supported-path.yml"
    # Keep the Actions key "on" a string under YAML 1.1.
    workflow = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    trigger = workflow["on"]["pull_request"]
    assert "main" in trigger["branches"]
    assert not {"paths", "paths-ignore"}.intersection(trigger)
    assert any(job.get("name") == "Supported path smoke + core gates" for job in workflow["jobs"].values())


def _workflow(name: str) -> dict[str, Any]:
    # Keep the Actions key "on" a string under YAML 1.1.
    return yaml.load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_all_checks_job_waits_for_every_other_ci_job() -> None:
    jobs = _workflow("ci.yml")["jobs"]
    gate = jobs["all-checks"]
    assert set(gate["needs"]) == set(jobs) - {"all-checks"}
    # Without always(), a failed job would skip this one instead of failing it.
    assert gate["if"] == "always()"
    assert '.result == "success"' in gate["steps"][0]["run"]


def test_browser_test_parts_cover_the_whole_suite() -> None:
    entries = _workflow("ci.yml")["jobs"]["e2e-tests"]["strategy"]["matrix"]["include"]
    shards = [entry["args"] for entry in entries if "--shard=" in entry["args"]]
    count = len(shards)
    assert [args.rsplit("--shard=", 1)[1] for args in shards] == [f"{n}/{count}" for n in range(1, count + 1)]
    # The parts must select the same tests, or some would fall between them.
    assert len({args.rsplit(" --shard=", 1)[0] for args in shards}) == 1
    latency = [entry["args"] for entry in entries if "--shard=" not in entry["args"]]
    assert latency == ["tests/e2e/websocket-move-latency.e2e.spec.ts --workers=1 --retries=0"]
    # The parts leave out exactly the latency file's one group of tests.
    title = "WebSocket move latency E2E"
    assert all(f'--grep-invert "{title}"' in args for args in shards)
    specs = {path: path.read_text(encoding="utf-8") for path in (ROOT / "tests" / "e2e").rglob("*.ts")}
    assert [path.name for path, text in specs.items() if title in text] == ["websocket-move-latency.e2e.spec.ts"]
    spec = specs[ROOT / "tests" / "e2e" / "websocket-move-latency.e2e.spec.ts"]
    assert spec.count("test.describe(") == spec.count(f"\ntest.describe('{title}'") == 1
    assert "\ntest(" not in spec


def test_python_unit_parts_cover_every_file() -> None:
    job = _workflow("ci.yml")["jobs"]["python-unit"]
    parts = job["strategy"]["matrix"]["part"]
    assert parts == [str(n) for n in range(1, len(parts) + 1)]
    # Another total would leave some files out of every part.
    command = f"scripts/run-python-unit-tests.sh ${{{{ matrix.part }}}} {len(parts)}\n"
    assert job["steps"][-1]["run"].endswith(command)
    assert job["name"].endswith(f"of {len(parts)})")


def test_python_unit_part_without_files_fails(tmp_path: Path) -> None:
    """For example after the tests folder has moved."""
    script = tmp_path / "scripts/run-python-unit-tests.sh"
    script.parent.mkdir()
    script.write_bytes((ROOT / "scripts/run-python-unit-tests.sh").read_bytes())
    (tmp_path / "ai-service/tests/unit").mkdir(parents=True)

    result = subprocess.run(["bash", str(script), "1", "5"], capture_output=True, text=True, timeout=60, check=False)

    assert result.returncode == 1
    assert "Part 1 of 5 has no test files" in result.stdout


def test_known_python_failures_exist_and_say_why() -> None:
    reason = False
    seen = set()
    for line in (ROOT / "ai-service/tests/known_failures.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            reason = bool(line)
            continue
        assert reason, f"No reason above {line}"
        line, *note = line.split()
        assert note in ([], ["random"]), f"Unknown note after {line}"
        assert line not in seen, f"Listed twice: {line}"
        seen.add(line)
        name, *test = line.split("::")
        path = ROOT / "ai-service" / name
        assert path.is_file(), f"No such file: {line}"
        source = path.read_text(encoding="utf-8")
        for part in test:
            assert re.search(rf"^\s*(class|(async )?def) {re.escape(part.split('[')[0])}\b", source, re.M), line


@pytest.mark.parametrize("name", ["ci.yml", "supported-path.yml", "parity-ci.yml"])
def test_only_pull_request_runs_can_be_cancelled(name: str) -> None:
    workflow = _workflow(name)
    concurrency = workflow["concurrency"]
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
    assert concurrency["group"].endswith(
        "-${{ github.event_name == 'pull_request' && github.event.pull_request.number || github.run_id }}"
    )
    assert "merge_group" in workflow["on"]


def test_engine_parity_reports_on_every_pull_request() -> None:
    # GitHub blocks a pull request until each required check reports a result,
    # so a paths filter here would block every pull request it leaves out.
    triggers = _workflow("parity-ci.yml")["on"]
    assert triggers["pull_request"] == {"branches": ["main", "develop"]}
    jobs = _workflow("parity-ci.yml")["jobs"]
    for job in ("replay-parity-check", "replay-parity-check-3p", "replay-parity-check-4p"):
        assert "if" not in jobs[job]
        assert "continue-on-error" not in jobs[job]


def test_config_validation_runs_in_a_merge_queue() -> None:
    assert "merge_group" in _workflow("validate-config.yml")["on"]


def test_checked_in_workflow_policy_passes_checker() -> None:
    result = subprocess.run(
        [sys.executable, str(CHECKER_PATH)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "required=4" in result.stdout
    assert "scheduled=5" in result.stdout
    assert "informational=1" in result.stdout


def test_registry_exactly_classifies_discovered_workflows() -> None:
    errors: list[str] = []

    classifications = CHECKER._validate_policy_registry(_registry(), _discovered_paths(), errors)

    assert errors == []
    assert set(classifications) == _discovered_paths()


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        (lambda data: data.update(schema_version=2), "schema_version must be 1"),
        (lambda data: data["workflows"].pop(), "workflow is unclassified"),
        (
            lambda data: data["workflows"].append(
                {
                    "path": ".github/workflows/stale.yml",
                    "classification": "required",
                    "rationale": "Stale test entry.",
                }
            ),
            "registry entry does not match a workflow file",
        ),
        (lambda data: data["workflows"].append(copy.deepcopy(data["workflows"][0])), "duplicate path"),
        (lambda data: data["workflows"][0].update(classification="optional"), "invalid workflow classification"),
        (lambda data: data["workflows"][0].update(rationale=""), "rationale must be non-empty"),
        (lambda data: data["workflows"][0].update(path="../ci.yml"), "invalid workflow path"),
    ],
)
def test_invalid_registry_is_rejected(mutation: Any, expected_error: str) -> None:
    registry = _registry()
    mutation(registry)
    errors: list[str] = []

    CHECKER._validate_policy_registry(registry, _discovered_paths(), errors)

    assert any(expected_error in error for error in errors), errors


@pytest.mark.parametrize(
    ("classification", "triggers", "expected_error"),
    [
        ("required", "workflow_dispatch: {}", "required workflow needs"),
        ("scheduled", "workflow_dispatch: {}", "scheduled workflow needs"),
        ("informational", "push:\n    branches: [main]", "informational workflow cannot"),
    ],
)
def test_trigger_mismatch_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    classification: str,
    triggers: str,
    expected_error: str,
) -> None:
    workflow = tmp_path / ".github" / "workflows" / "test.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text(f"name: Test\n\non:\n  {triggers}\n\njobs: {{}}\n", encoding="utf-8")
    monkeypatch.setattr(CHECKER, "ROOT", tmp_path)
    errors: list[str] = []

    CHECKER._check_policy_trigger_compatibility([workflow], {".github/workflows/test.yml": classification}, errors)

    assert any(expected_error in error for error in errors), errors
