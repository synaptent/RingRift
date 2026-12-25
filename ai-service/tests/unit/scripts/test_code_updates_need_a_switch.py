"""The P2P service and the Vast start script fetch new code only with RINGRIFT_P2P_AUTO_UPDATE.

git is a stand-in that writes down what it is asked, so nothing is fetched or overwritten.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

AI_SERVICE = Path(__file__).resolve().parents[3]
SETTING = "RINGRIFT_P2P_AUTO_UPDATE"
OFF = [None, "", "0", "false"]
ON = ["1", "true", "True", "yes", "on"]


def _service_step(home: Path) -> str:
    """The step of the service that deals with new code, as systemd hands it to bash."""
    text = (AI_SERVICE / "config/systemd/ringrift-p2p.service").read_text()
    steps = [line for line in text.splitlines() if line.startswith("ExecStart") and "git " in line]
    assert len(steps) == 1
    command = re.fullmatch(r"ExecStartPre=/bin/bash -c '([^']*)'", steps[0])[1]
    # systemd itself replaces a single $, and turns $$ into $
    assert "$" not in command.replace("$$", "")
    return command.replace("$$", "$").replace("/home/ubuntu", str(home))


def _vast_step(home: Path) -> str:
    text = (AI_SERVICE / "deploy/vast/onstart.sh").read_text()
    function = re.search(r"^setup_ringrift\(\) \{\n.*?^\}\n", text, re.MULTILINE | re.DOTALL)[0]
    return f"set -e\n{function}\nsetup_ringrift"


def _asked_of_git(step, home: Path, value: str | None) -> tuple[list[str], str]:
    tools = home / "tools"
    tools.mkdir()
    asked = home / "asked"
    asked.touch()
    git = tools / "git"
    git.write_text(f'#!/bin/bash\necho "$*" >> "{asked}"\n')
    git.chmod(0o755)
    env = {"HOME": str(home), "PATH": f"{tools}:/usr/bin:/bin"}
    if value is not None:
        env[SETTING] = value
    done = subprocess.run(
        ["/bin/bash", "-c", step(home)], env=env, cwd=home, capture_output=True, text=True, timeout=30
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return asked.read_text().splitlines(), done.stdout


@pytest.fixture
def home(tmp_path: Path) -> Path:
    (tmp_path / "ringrift/.git").mkdir(parents=True)
    (tmp_path / "ringrift/ai-service").mkdir()
    return tmp_path


@pytest.mark.parametrize("value", OFF)
@pytest.mark.parametrize("step", [_service_step, _vast_step])
def test_no_new_code_unless_switched_on(home: Path, step, value) -> None:
    asked, said = _asked_of_git(step, home, value)
    assert asked == []
    assert f"No new code fetched: {SETTING} is not on" in said


@pytest.mark.parametrize("value", ON)
@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (_service_step, ["pull origin main"]),
        (_vast_step, ["fetch origin", "reset --hard origin/main"]),
    ],
)
def test_new_code_when_switched_on(home: Path, step, expected, value) -> None:
    asked, said = _asked_of_git(step, home, value)
    assert asked == expected
    assert "No new code fetched" not in said
