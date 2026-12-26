"""scripts/validate-monitoring-configs.sh only reports success for what it checked.

A small stand-in plays the part of Docker. Nothing is downloaded or started.
"""

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "scripts/validate-monitoring-configs.sh"


def run(tmp_path: Path, docker: str, *options: str) -> tuple[int, str, str]:
    """Run the script with a stand-in for Docker; return code, output and Docker calls."""
    stand_in = tmp_path / "docker"
    calls = tmp_path / "calls.txt"
    stand_in.write_text(f'#!/bin/bash\necho "$*" >> "{calls}"\n{docker}\n')
    stand_in.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    done = subprocess.run(["bash", str(SCRIPT), *options], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    return done.returncode, done.stdout + done.stderr, calls.read_text() if calls.exists() else ""


def test_without_docker_it_does_not_report_success(tmp_path):
    code, output, _ = run(tmp_path, "exit 1")
    assert code == 2
    assert "Not checked: promtool and amtool" in output
    assert "passed" not in output.lower()


def test_the_official_tools_are_really_called_for_every_loaded_file(tmp_path):
    code, output, calls = run(tmp_path, "exit 0")
    assert code == 0, output
    runs = [line for line in calls.splitlines() if line.startswith("run ")]
    # Without --entrypoint the image starts Prometheus itself instead of the tool.
    assert all("--entrypoint promtool" in line or "--entrypoint amtool" in line for line in runs)
    for name in ("alerts.yml", "alerting-rules.yaml", "staging-alerts.yml"):
        assert any(line.endswith(f"check rules /etc/prometheus/{name}") for line in runs), name
    assert any(line.endswith("check config /etc/prometheus/prometheus.yml") for line in runs)
    assert any(line.endswith("test rules /etc/prometheus/alerts.test.yml") for line in runs)
    assert any(line.endswith("check-config /etc/alertmanager/alertmanager.yml") for line in runs)


@pytest.mark.parametrize("options", [(), ("--docker-only",)])
def test_a_tool_that_finds_a_fault_makes_the_check_fail(tmp_path, options):
    code, output, _ = run(tmp_path, '[[ "$*" == *"check rules"* ]] && { echo "made-up fault"; exit 1; }; exit 0', *options)
    assert code == 1
    assert "made-up fault" in output


def test_yaml_only_says_what_was_left_out(tmp_path):
    code, output, calls = run(tmp_path, "exit 1", "--yaml-only")
    assert code == 0
    assert "promtool and amtool were not asked" in output
    assert calls == ""
