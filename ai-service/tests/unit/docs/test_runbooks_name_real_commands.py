"""Runbooks are read when something is broken, so what they tell people to run must exist.

These tests only read files. Nothing from the runbooks is run.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

AI_SERVICE = Path(__file__).resolve().parents[3]
P2P = AI_SERVICE / "scripts" / "p2p"
RUNBOOKS = sorted((AI_SERVICE / "docs" / "runbooks").glob("*.md"))

SCRIPT = re.compile(r"(?<![\w/.-])scripts/[\w/]+\.(?:py|sh)\b")
MODULE = re.compile(r"python3? -m ((?:app|scripts)\.[\w.]+)")
ADDRESS = re.compile(r":8770(/[\w/.-]*\w)")
IMPORT = re.compile(r"^\s*from ((?:app|scripts)[\w.]*) import (\([^)]*\)|[^\n#]+)", re.M)
STATUS_WITH_JQ = re.compile(r":8770/status[\"']?\s*\|\s*jq(?: -r)? (['\"])(.*?)\1", re.S)
STATUS_WITH_PYTHON = re.compile(r":8770/status\s*\|\s*python3 -c '(.*?)'", re.S)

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


def _names_in(module: str) -> set[str] | None:
    """Everything a module defines or imports; None if there is no such module. Nothing is imported."""
    path = AI_SERVICE / module.replace(".", "/")
    source = next((p for p in (path.with_suffix(".py"), path / "__init__.py") if p.exists()), None)
    if source is None:
        return None
    names = {p.stem for p in path.glob("*.py")} | {p.name for p in path.glob("*/")}
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


@pytest.mark.parametrize("runbook", RUNBOOKS, ids=lambda path: path.stem)
def test_reading_requests_carry_the_token_where_it_is_needed(runbook: Path):
    """Only the addresses named in the access policy answer without the token."""
    policy = (P2P / "access_policy.py").read_text()
    answers_all = set(re.findall(r'^\s*"(/[\w/-]*)",$', policy, re.M)) | {"/health"}
    refused = [
        command.strip()
        for command in _commands(runbook)
        if "curl" in command
        and "-X POST" not in command
        and "Authorization: Bearer" not in command
        and "%{http_code}" not in command  # tries out that the address refuses
        and any(address not in answers_all for address in ADDRESS.findall(command))
    ]

    assert "/status" in answers_all
    assert not refused, f"{runbook.name} has requests that would be refused: {refused}"


@pytest.mark.parametrize("runbook", RUNBOOKS, ids=lambda path: path.stem)
def test_python_examples_import_only_what_exists(runbook: Path):
    wrong = []
    for module, imported in IMPORT.findall(runbook.read_text()):
        names = _names_in(module)
        if names is None:
            wrong.append(module)
            continue
        wanted = re.findall(r"\w+", re.sub(r"#.*|\bas \w+", "", imported))
        wrong += [f"{module}.{name}" for name in wanted if name not in names]
    assert not wrong, f"{runbook.name} imports what doesn't exist: {wrong}"


@pytest.mark.parametrize("runbook", RUNBOOKS, ids=lambda path: path.stem)
def test_status_fields_are_ones_the_orchestrator_answers(runbook: Path):
    answered = set(re.findall(r'^\s+"(\w+)":', (P2P / "mixins" / "status_monitoring_mixin.py").read_text(), re.M))
    text = runbook.read_text()
    asked = []
    for _, expression in STATUS_WITH_JQ.findall(text):
        asked += re.findall(r"(?:^|,)[\s(]*\.(\w+)", expression)
    for program in STATUS_WITH_PYTHON.findall(text):
        asked += re.findall(r'(?<![\w.])d\.get\(\\?"(\w+)', program)
    assert {"leader_id", "alive_peers"} <= answered
    wrong = sorted(set(asked) - answered)
    assert not wrong, f"{runbook.name} reads fields that /status doesn't have: {wrong}"


@pytest.mark.parametrize("runbook", RUNBOOKS, ids=lambda path: path.stem)
def test_links_lead_to_a_page(runbook: Path):
    links = re.findall(r"\]\(([^)#:\s]+\.md)", runbook.read_text())
    wrong = sorted({link for link in links if not (runbook.parent / link).exists()})
    assert not wrong, f"{runbook.name} links to pages that don't exist: {wrong}"


@pytest.mark.parametrize("runbook", RUNBOOKS, ids=lambda path: path.stem)
def test_no_command_misleads_or_ends_too_much(runbook: Path):
    """`launch_daemons.py --status` shows the daemons of the master loop as stopped, and `pkill` with
    a common word ends healthy programs as well."""
    bad = [
        command.strip()
        for command in _commands(runbook)
        if re.match(r"\s*python3? scripts/launch_daemons\.py --status", command)
        or re.search(r"pkill\b.*(train|selfplay)", command)
    ]

    assert not bad, f"{runbook.name}: {bad}"
