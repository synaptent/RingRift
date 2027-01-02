"""Contracts for complete, machine-readable GitHub workflow policy."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
CHECKER_PATH = ROOT / "scripts" / "check_github_workflows.py"
REGISTRY_PATH = ROOT / "docs" / "data" / "workflow_policy_registry.json"
PYTHON_UNIT_SCRIPT = "scripts/run-python-unit-tests.sh"
PYTHON_TEST_SCRIPTS = (PYTHON_UNIT_SCRIPT, "scripts/run-isolated.sh", "scripts/check-pytest-log.sh")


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


def _step(job: str, **wanted: str) -> dict[str, Any]:
    (step,) = (step for step in _workflow("ci.yml")["jobs"][job]["steps"] if wanted.items() <= step.items())
    return step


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
    command = f"scripts/run-python-unit-tests.sh ${{{{ matrix.part }}}} {len(parts)} HEAD^1\n"
    assert _step("python-unit", id="unit")["run"].endswith(command)
    assert job["name"].endswith(f"of {len(parts)})")
    # Without the commit before, new lines in known_failures.txt cannot be found.
    assert job["steps"][0]["with"]["fetch-depth"] == "2"


def test_jest_parts_cover_every_file_and_their_coverage_is_merged() -> None:
    jobs = _workflow("ci.yml")["jobs"]
    job = jobs["test"]
    parts = job["strategy"]["matrix"]["part"]
    count = len(parts)
    assert parts == [str(n) for n in range(1, count + 1)]
    assert job["name"].endswith(f"of {count})")
    # Another total would leave some files out of every part.
    runs = [step["run"] for step in job["steps"] if "test:ci" in step.get("run", "")]
    assert len(runs) == 1 and f" --shard=${{{{ matrix.part }}}}/{count} " in runs[0]
    # Jest fails a part without tests unless it is told not to.
    package = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    settings = runs[0] + package["scripts"]["test:ci"] + (ROOT / "jest.config.js").read_text(encoding="utf-8")
    assert "passWithNoTests" not in settings
    merge = jobs["test-coverage"]
    assert merge["needs"] == "test"
    inputs = f"coverage-parts/jest-coverage-part-{{{','.join(parts)}}}/lcov.info"
    assert [step["run"] for step in merge["steps"] if "run" in step] == [
        f"python3 scripts/merge_lcov.py coverage/lcov.info {inputs}"
    ]


def test_skipped_tests_table_names_every_part() -> None:
    jobs = _workflow("ci.yml")["jobs"]
    job = jobs["skipped-tests"]
    expected = set()
    for name in job["needs"]:
        step = _step(name, name="Keep the results for the table of skipped tests")
        # Without this a failed job would be missing from the table.
        assert step["if"] == "${{ !cancelled() }}"
        assert step["continue-on-error"] == "true"
        assert int(step["timeout-minutes"]) <= 3
        for part in jobs[name].get("strategy", {}).get("matrix", {}).get("part", [""]):
            expected.add(f"results/{step['with']['name'].replace('${{ matrix.part }}', part)}")
    # A problem with the table must not fail a run whose tests passed.
    assert all(step["continue-on-error"] == "true" for step in job["steps"])
    assert 2 * sum(int(step["timeout-minutes"]) for step in job["steps"]) <= int(job["timeout-minutes"])
    command = _step("skipped-tests", name="Write the table")["run"]
    command = command.replace("python3 scripts/skipped_tests_summary.py", "printf '%s\\n'")
    command = command.replace('>> "$GITHUB_STEP_SUMMARY"', "")
    shown = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=60, check=True).stdout
    assert sorted(line.partition("=")[2] for line in shown.splitlines()) == sorted(expected)


def _skipped_tests_table(*arguments: str) -> str:
    command = [sys.executable, str(ROOT / "scripts" / "skipped_tests_summary.py"), *arguments]
    return subprocess.run(command, capture_output=True, text=True, timeout=60, check=True).stdout


def test_skipped_tests_table_adds_up_parts_and_shows_reasons(tmp_path: Path) -> None:
    for name, text in {
        "unit-1/tests__test_a.py": "SKIPPED [2] tests/test_a.py:3: no GPU | <cuda>\n1 passed, 2 skipped, 2 subtests passed in 0.1s\n",
        "unit-1/files": "tests/test_a.py\n",
        "unit-2/tests__test_b.py": "1 failed, 1 passed in 0.1s\n",
        "unit-2/tests__test_b.py.alone": "SKIPPED [1] tests/test_b.py: no GPU | <cuda>\n===== 2 passed, 1 skipped in 61.0s (0:01:01) =====\n",
        "unit-3/tests__test_c.py": "Killed\n",
    }.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")

    table = _skipped_tests_table(*(f"Unit={tmp_path}/unit-{part}" for part in range(1, 5)))

    assert "| Unit | 3 | 0 | 3 | tests\\_\\_test\\_c.py, unit-4 |" in table
    assert "| 3 | no GPU \\| \\<cuda\\> | tests/test\\_a.py<br>tests/test\\_b.py |" in table


def test_skipped_tests_table_names_skipped_jest_tests(tmp_path: Path) -> None:
    tests = [{"status": "passed", "fullName": "runs"}, {"status": "pending", "fullName": "is left out"}]
    results = {
        "numPassedTests": 1,
        "numFailedTests": 0,
        "numPendingTests": 1,
        "numRuntimeErrorTestSuites": 1,
        "testResults": [{"name": "/elsewhere/a.test.ts", "assertionResults": tests}],
    }
    (tmp_path / "jest-results.json").write_text(json.dumps(results), encoding="utf-8")

    table = _skipped_tests_table(f"Jest={tmp_path}")

    assert "| Jest | 1 | 1 | 1 | none |" in table
    assert "| 1 | /elsewhere/a.test.ts | is left out |" in table


def _lcov(function: int, lines: tuple[int, int], branches: tuple[int, int], name: str = "src/a.ts") -> str:
    def hit(counts: tuple[int, ...]) -> int:
        return sum(count > 0 for count in counts)

    return (
        f"TN:\nSF:{name}\nFN:1,pick,one\nFNF:1\nFNH:{hit((function,))}\nFNDA:{function},pick,one\n"
        f"DA:1,{lines[0]}\nDA:2,{lines[1]}\nLF:2\nLH:{hit(lines)}\n"
        f"BRDA:2,0,0,{branches[0]}\nBRDA:2,0,1,{branches[1]}\nBRF:2\nBRH:{hit(branches)}\nend_of_record\n"
    )


def _merge_lcov(root: Path, *reports: str | None) -> tuple[subprocess.CompletedProcess[str], Path]:
    """None stands for a part that left no report."""
    inputs = [root / f"part-{number}.info" for number in range(1, len(reports) + 1)]
    for path, report in zip(inputs, reports, strict=True):
        if report is not None:
            path.write_text(report, encoding="utf-8")
    output = root / "coverage" / "lcov.info"
    command = [sys.executable, str(ROOT / "scripts" / "merge_lcov.py"), str(output), *map(str, inputs)]
    return subprocess.run(command, capture_output=True, text=True, timeout=60, check=False), output


def test_merged_coverage_counts_what_any_part_ran(tmp_path: Path) -> None:
    unused = _lcov(0, (0, 0), (0, 0), "src/b.ts")
    first = _lcov(2, (2, 0), (0, 0)) + unused
    second = _lcov(1, (1, 3), (3, 0)) + unused
    result, output = _merge_lcov(tmp_path, first, second, unused.replace("b.ts", "a.ts") + unused)
    assert result.returncode == 0, result.stderr
    assert output.read_text(encoding="utf-8") == _lcov(3, (3, 3), (3, 0)) + unused
    assert "Lines        : 50.00% ( 2/4 )" in result.stdout
    assert "Branches     : 25.00% ( 1/4 )" in result.stdout


@pytest.mark.parametrize(
    "second",
    [
        None,
        "",
        _lcov(1, (1, 1), (1, 1)),
        _lcov(1, (1, 1), (1, 1)) * 2,
        (_lcov(1, (1, 1), (1, 1)) + _lcov(1, (1, 1), (1, 1), "src/b.ts")).replace("DA:2,", "DA:3,"),
    ],
    ids=["missing", "empty", "one file short", "other file", "other line"],
)
def test_incomplete_or_different_coverage_is_not_merged(tmp_path: Path, second: str | None) -> None:
    first = _lcov(1, (1, 1), (1, 1)) + _lcov(1, (1, 1), (1, 1), "src/b.ts")
    result, output = _merge_lcov(tmp_path, first, second)
    assert result.returncode == 1
    assert "Cannot merge the coverage of 2 parts" in result.stderr
    assert not output.exists()


CORE_PROCESSES = {
    "core-a-to-m": "tests/test_added.py",
    "core-others": "tests/test_zadded.py",
    "core-transfer": "tests/test_trusted.py",
    "service-stop": "tests/integration/test_service_stop.py",
    "turn-search": "tests/unit/ai/test_turn_guard.py",
}


def test_python_core_processes_share_out_every_file(tmp_path: Path) -> None:
    step = _step("python-core", id="core")
    names = {path.name for path in (ROOT / "ai-service" / "tests").glob("test_*.py")}
    names |= {"test_t.py", "test_Upper.py", "test_1.py", "test__.py"}
    _python_unit_tree(tmp_path, {})
    for name in names:
        (tmp_path / "ai-service/tests" / name).touch()
    (tmp_path / "scripts/run-isolated.sh").write_text('#!/bin/sh\nprintf "ran %s\\n" "$@"\necho "1 passed"\n', encoding="utf-8")

    result = _run_core_step(tmp_path, step)

    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(re.findall(r"^ran tests/(test_\S+)$", result.stdout, re.M)) == sorted(names)
    groups = result.stdout.split("::endgroup::")[:-1]
    assert sorted(re.search(r"::group::(\S+) ended", group)[1] for group in groups) == sorted(CORE_PROCESSES)
    for group in groups:
        if "::group::core-" in group:
            assert "ran tests/test_" in group  # Without a file pytest would run the whole folder.
            assert "ran -m\nran not slow and not integration and not gpu and not mcts\n" in group


@pytest.mark.parametrize("process", CORE_PROCESSES)
@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("def test_a(): assert False\n", "1 failed"),
        ("import os\ndef test_a(): os._exit(0)\n", "ended before its summary"),
        ("import os, signal\ndef test_a(): os.kill(os.getpid(), signal.SIGKILL)\n", "(exit code 137)"),
        (
            "import pytest\ndef test_a(): pass\ndef test_b(): pytest.exit('x', returncode=0)\ndef test_c(): assert False\n",
            "stopped before the last test",
        ),
    ],
    ids=["failing test", "process ended", "crash", "run stopped"],
)
def test_python_core_step_fails_when_one_process_does(tmp_path: Path, process: str, source: str, message: str) -> None:
    step = _step("python-core", id="core")
    good = (
        *(f"tests/test_{name}.py" for name in ("a", "tr", "z")),
        *(f"tests/unit/ai/test_{name}.py" for name in ("fast_turn_search", "search_move_lists", "turn_guard")),
        "tests/integration/test_service_stop.py",
    )
    _python_unit_tree(tmp_path, {})
    for folder in ("unit/ai", "integration"):
        (tmp_path / "ai-service/tests" / folder).mkdir()
    for name in good:
        (tmp_path / "ai-service" / name).write_text("def test_a(): pass\n", encoding="utf-8")

    result = _run_core_step(tmp_path, step)
    assert result.returncode == 0, result.stdout + result.stderr

    (tmp_path / "ai-service" / CORE_PROCESSES[process]).write_text(source, encoding="utf-8")
    result = _run_core_step(tmp_path, step)
    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stdout
    assert f"The tests in {process} failed or did not finish" in result.stdout
    assert ("ended before its summary" in result.stdout) == (message == "ended before its summary")


def _python_unit_tree(root: Path, files: dict[str, str], known: str = "") -> None:
    files = {f"tests/unit/{name}": source for name, source in files.items()} | {"tests/known_failures.txt": known}
    (root / "ai-service/tests/unit").mkdir(parents=True)
    for name, text in files.items():
        (root / "ai-service" / name).write_text(text, encoding="utf-8")
    (root / "scripts").mkdir()
    for script in PYTHON_TEST_SCRIPTS:
        shutil.copy(ROOT / script, root / script)


def _run_python_unit_part(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GITHUB_", "PYTEST_", "GIT_"))}
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    command = ["bash", str(root / PYTHON_UNIT_SCRIPT), *arguments]
    return subprocess.run(command, capture_output=True, text=True, timeout=120, check=False, env=env)


def _run_core_step(root: Path, step: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GITHUB_", "PYTEST_", "GIT_"))}
    env |= step["env"] | {"PATH": f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"}
    command = ["bash", "-e", "-c", step["run"]]
    return subprocess.run(
        command, cwd=root / step["working-directory"], capture_output=True, text=True, timeout=120, check=False, env=env
    )


def test_python_unit_part_without_files_fails(tmp_path: Path) -> None:
    """For example after the tests folder has moved."""
    _python_unit_tree(tmp_path, {})

    result = _run_python_unit_part(tmp_path, "1", "5")

    assert result.returncode == 1
    assert "Part 1 of 5 has no test files" in result.stdout


def test_python_unit_part_accepts_passed_skipped_and_listed_tests(tmp_path: Path) -> None:
    """Checks that the failures below come from the fault that each file shows."""
    _python_unit_tree(
        tmp_path,
        {
            "test_passes.py": "def test_a(): pass\n",
            "test_marked.py": "import pytest\n@pytest.mark.slow\ndef test_a(): assert False\n",
            "test_skipped.py": "import pytest\npytest.skip('no GPU', allow_module_level=True)\n",
            "test_listed.py": "def test_a(): assert False\n",
            "test_whole.py": "import not_there\n",
        },
        "# Reason.\ntests/unit/test_listed.py::test_a\ntests/unit/test_whole.py\n",
    )

    result = _run_python_unit_part(tmp_path, "1", "1")

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("\nok ") == 5


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("def helper(): pass\n", "did not report any test"),
        ("import os\ndef test_a(): os._exit(0)\ndef test_b(): assert False\n", "ended before its summary"),
        ("import sys\nsys.exit(0)\ndef test_a(): assert False\n", "test_bad.py"),
        (
            "import pytest\ndef test_a(): pass\ndef test_b(): pytest.exit('x', returncode=0)\ndef test_c(): assert False\n",
            "stopped before the last test",
        ),
        (
            "import pytest\ndef test_a(): pass\ndef test_b(): pytest.exit('x\\ny', returncode=0)\ndef test_c(): assert False\n",
            "stopped before the last test",
        ),
        (
            "import os\ndef test_a():\n    os.chmod(os.environ['LOGS'] + '/failed', 0o444)\n    assert False\n",
            "no result",
        ),
    ],
    ids=["no tests", "process ended", "import ended", "run stopped", "run stopped, two lines", "result not written"],
)
def test_python_unit_part_fails_when_tests_did_not_run(tmp_path: Path, source: str, message: str) -> None:
    _python_unit_tree(tmp_path, {"test_good.py": "def test_a(): pass\n", "test_bad.py": source})

    result = _run_python_unit_part(tmp_path, "1", "1")

    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stdout


def test_python_unit_part_names_each_added_known_failure(tmp_path: Path) -> None:
    old, new, random = (f"tests/unit/test_a.py::test_{name}" for name in ("old", "new[50%]", "random"))
    _python_unit_tree(tmp_path, {"test_a.py": "def test_passes(): pass\n"}, f"# Reason.\n{old}\n")

    def git(*arguments: str) -> None:
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, *arguments], cwd=tmp_path, check=True, capture_output=True, timeout=60)

    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "before")
    assert "stops requiring" not in _run_python_unit_part(tmp_path, "1", "1", "HEAD").stdout

    listed = tmp_path / "ai-service/tests/known_failures.txt"
    listed.write_text(f"# Another reason.\n{old}\n{new}\n{random} random\n", encoding="utf-8")
    git("commit", "-qam", "after")
    result = _run_python_unit_part(tmp_path, "1", "1", "HEAD^1")

    assert result.returncode == 0, result.stdout + result.stderr
    (warning,) = (line for line in result.stdout.splitlines() if "stops requiring" in line)
    assert warning.startswith("::warning file=ai-service/tests/known_failures.txt::")
    assert warning.split("%0A")[1:] == [new.replace("%", "%25"), f"{random} random"]

    missing = _run_python_unit_part(tmp_path, "1", "1", "no-such-commit")
    assert missing.returncode == 1
    assert "Cannot compare the known failures" in missing.stdout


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


def test_docker_image_uses_the_checked_node_version() -> None:
    version = (ROOT / ".nvmrc").read_text(encoding="utf-8").strip()
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.findall(r"^FROM node:(\S+)", dockerfile, re.MULTILINE) == [f"{version}-alpine"] * 2


def test_workflows_take_the_node_version_from_nvmrc() -> None:
    pinned = [
        path.name
        for path in sorted((ROOT / ".github/workflows").glob("*.y*ml"))
        if re.search(r"^\s*node-version:", path.read_text(encoding="utf-8"), re.MULTILINE)
    ]
    assert pinned == []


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
    assert "scheduled=6" in result.stdout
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
