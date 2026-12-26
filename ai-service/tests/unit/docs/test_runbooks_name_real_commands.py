"""Runbooks are read when something is broken, so what they tell people to run must exist.

These tests only read files. Nothing from the runbooks is run.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

AI_SERVICE = Path(__file__).resolve().parents[3]
P2P = AI_SERVICE / "scripts" / "p2p"
RUNBOOKS = sorted((AI_SERVICE / "docs" / "runbooks").glob("*.md"))

SCRIPT = re.compile(r"(?<![\w/.-])scripts/[\w/]+\.(?:py|sh)\b")
MODULE = re.compile(r"python3? -m ((?:app|scripts)\.[\w.]+)")
ADDRESS = re.compile(r":8770(/[\w/.-]*\w)")


def _p2p_addresses() -> list[re.Pattern[str]]:
    """The addresses the P2P orchestrator answers, with `{name}` parts as patterns."""
    routes = re.findall(r'Route\(\s*"[A-Z*]+",\s*"([^"]+)"', (P2P / "routes.py").read_text())
    for handler in (P2P / "handlers").glob("*.py"):
        routes += re.findall(r'router\.add_\w+\(\s*"([^"]+)"', handler.read_text())

    patterns = []
    for route in routes:
        parts = re.split(r"(\{[^}]+\})", route)
        patterns.append(
            re.compile(
                "".join(
                    (".*" if ":.*" in part else "[^/]+") if part.startswith("{") else re.escape(part)
                    for part in parts
                )
            )
        )
    return patterns


def _module_exists(module: str) -> bool:
    path = AI_SERVICE / module.replace(".", "/")
    return path.with_suffix(".py").exists() or (path / "__main__.py").exists()


def test_the_lists_are_not_empty():
    assert len(RUNBOOKS) > 20
    assert len(_p2p_addresses()) > 100


@pytest.mark.parametrize("runbook", RUNBOOKS, ids=lambda path: path.stem)
def test_runbook_names_only_what_exists(runbook: Path):
    text = runbook.read_text()
    addresses = _p2p_addresses()

    missing = {
        script
        for script in SCRIPT.findall(text)
        if not (AI_SERVICE / script).exists() and not (AI_SERVICE.parent / script).exists()
    }
    missing |= {module for module in MODULE.findall(text) if not _module_exists(module)}
    missing |= {
        address
        for address in ADDRESS.findall(text)
        if not any(pattern.fullmatch(address) for pattern in addresses)
    }

    assert not missing, f"{runbook.name} names things that don't exist: {sorted(missing)}"


@pytest.mark.parametrize("runbook", RUNBOOKS, ids=lambda path: path.stem)
def test_changing_requests_carry_the_cluster_token(runbook: Path):
    """The orchestrator refuses every POST without the token."""
    commands = runbook.read_text().replace("\\\n", " ").splitlines()
    refused = [
        command.strip()
        for command in commands
        if "curl -X POST" in command and ":8770/" in command and "Authorization: Bearer" not in command
    ]

    assert not refused, f"{runbook.name} has requests that would be refused: {refused}"
