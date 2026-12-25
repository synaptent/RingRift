"""The settings that the node installers write, with a made-up node.

Only the lines that choose and write settings are run, in a temporary folder.
Nothing is installed or started.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[3] / "deploy"
COORDINATOR = "http://100.64.1.1:8770"


def _run(script: str, tmp_path: Path, *args: str, **env: str) -> str:
    assert "/etc/" not in script
    result = subprocess.run(
        ["bash", "-c", script, "setup", *args],
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), **env},
        cwd=tmp_path, capture_output=True, text=True, timeout=30, check=True,
    )
    return result.stdout


def _node_conf(tmp_path: Path, **env: str) -> dict[str, str]:
    text = (DEPLOY / "setup_node_resilience.sh").read_text(encoding="utf-8")
    choose = text[: text.index("is_truthy() {")]
    write = text[text.index("cat > /etc/ringrift/node.conf") : text.index("chmod 600 /etc/ringrift/node.conf")]
    script = (choose + write).replace("/etc/ringrift", str(tmp_path))
    _run(script, tmp_path, "node-a", COORDINATOR, RINGRIFT_DIR="/srv/ringrift/ai-service", **env)
    lines = (tmp_path / "node.conf").read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if not line.startswith("#"))


def test_the_installer_writes_every_setting_the_service_reads(tmp_path):
    conf = _node_conf(tmp_path, RINGRIFT_ADVERTISE_HOST="100.64.1.2")
    unit = (DEPLOY / "systemd" / "ringrift-p2p.service").read_text(encoding="utf-8")
    start = unit[unit.index("\nExecStart=") : unit.index("\nRestart=")]
    read = set(re.findall(r"\$\{([A-Z0-9_]+)", start))
    assert {"NODE_ID", "RINGRIFT_AI_PATH", "P2P_SEEDS", "ADVERTISE_HOST"} <= read
    assert read <= conf.keys()
    assert conf["RINGRIFT_AI_PATH"] == "/srv/ringrift/ai-service"
    assert conf["P2P_SEEDS"] == COORDINATOR
    assert conf["ADVERTISE_HOST"] == "100.64.1.2"


def test_without_an_address_the_node_finds_its_own(tmp_path):
    assert "ADVERTISE_HOST" not in _node_conf(tmp_path)


@pytest.mark.parametrize(("asked", "written"), [({}, "0"), ({"RINGRIFT_P2P_AUTO_UPDATE": "1"}, "1")])
def test_automatic_updates_are_off_unless_asked_for(tmp_path, asked, written):
    assert _node_conf(tmp_path, **asked)["RINGRIFT_P2P_AUTO_UPDATE"] == written

    text = (DEPLOY / "setup_node_resilience_macos.sh").read_text(encoding="utf-8")
    choose = text[text.index("sanitize_int_or_empty() {") : text.index("P2P_GIT_UPDATE_CHECK_INTERVAL_OVERRIDE=")]
    assert _run(choose + 'echo "$P2P_AUTO_UPDATE"', tmp_path, **asked).strip() == written
