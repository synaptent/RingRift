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

# Scripts that define their options in another file
OPTIONS_DEFINED_IN = {
    "scripts/p2p_orchestrator.py": "scripts/p2p/entrypoint.py",
    "scripts/selfplay.py": "app/training/selfplay_config.py",
}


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


def _commands(runbook: Path) -> list[str]:
    """The lines of a runbook, with commands that continue on the next line joined."""
    return runbook.read_text().replace("\\\n", " ").splitlines()


@pytest.mark.parametrize("runbook", RUNBOOKS, ids=lambda path: path.stem)
def test_scripts_have_the_options_they_are_called_with(runbook: Path):
    unknown = set()
    for command in _commands(runbook):
        for script, arguments in re.findall(r"(?<![\w/.-])(scripts/[\w/]+\.py)([^|;&`#]*)", command):
            path = AI_SERVICE / OPTIONS_DEFINED_IN.get(script, script)
            if not path.exists():
                continue
            known = set(re.findall(r"[\"'](--[a-z][\w-]*)[\"']", path.read_text()))
            for option in re.findall(r"(?<=\s)--[a-z][\w-]*", arguments):
                # argparse accepts the beginning of an option as well
                if not any(name.startswith(option) for name in known):
                    unknown.add(f"{script} {option}")

    assert not unknown, f"{runbook.name} uses options that don't exist: {sorted(unknown)}"


@pytest.mark.parametrize("runbook", RUNBOOKS, ids=lambda path: path.stem)
def test_changing_requests_carry_the_cluster_token(runbook: Path):
    """The orchestrator refuses every POST without the token."""
    refused = [
        command.strip()
        for command in _commands(runbook)
        if "curl -X POST" in command and ":8770/" in command and "Authorization: Bearer" not in command
    ]

    assert not refused, f"{runbook.name} has requests that would be refused: {refused}"
