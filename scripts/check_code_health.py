"""Reject growth relative to the base tree, not to an editable report in the PR."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from scripts.code_health_baseline import (
    JS_SUFFIXES, PY_MARKER, ROOT, SNAPSHOT, is_production, production_lines,
)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8")


def python_sites(source: str) -> list[str]:
    """Keep the containing test and full condition, without line numbers or comments."""
    sites = []

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = (*scope, node.name)
        target = node.func if isinstance(node, ast.Call) else node
        if isinstance(target, ast.Attribute) and PY_MARKER.fullmatch(ast.unparse(target)):
            sites.append(".".join(scope) + ": " + ast.unparse(node))
        else:
            for child in ast.iter_child_nodes(node):
                visit(child, scope)

    visit(ast.parse(source), ())
    return sites


def check_changes(changes: dict[str, tuple[str, str]], baseline: dict) -> list[str]:
    # A listed hotspot can shrink but cannot grow back up to its reported size.
    rows = baseline["largest_noncanonical_modules"]
    hotspots = {row["path"] for row in rows}
    limit = min(row["lines"] for row in rows)
    errors = []
    javascript = {}
    for name, (before, after) in changes.items():
        path = Path(name)
        if is_production(path):
            size = production_lines(path, after.splitlines())
            if size is None:
                continue
            old = production_lines(path, before.splitlines()) or 0
            ceiling = old if name in hotspots and before else max(limit, old)
            if size > ceiling:
                errors.append(f"{name}: {size} lines exceeds {ceiling} (base: {old})")
        elif path.is_relative_to("tests") or path.is_relative_to("ai-service/tests"):
            if path.suffix == ".py":
                extra = Counter(python_sites(after)) - Counter(python_sites(before))
                if extra:
                    errors.append(f"{name}: {extra.total()} new or changed skip/xfail site(s)")
            else:
                javascript[name] = (before, after)
    if javascript:
        result = subprocess.run(
            ["node", "scripts/check_test_markers.cjs"], cwd=ROOT, check=True,
            input=json.dumps(javascript), text=True, stdout=subprocess.PIPE,
        )
        errors.extend(json.loads(result.stdout))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="Git revision to compare against")
    args = parser.parse_args()
    base = git("rev-parse", "--verify", "--end-of-options", args.base + "^{commit}").strip()
    baseline = json.loads(git("show", f"{base}:{SNAPSHOT.relative_to(ROOT)}"))
    changed = git(
        "diff", "--name-status", "--no-renames", "--diff-filter=AMT", "-z",
        base, "--", "src", "tests", "ai-service",
    ).split("\0")[:-1]
    changes = {}
    for status, name in zip(changed[::2], changed[1::2], strict=True):
        path = ROOT / name
        if path.is_symlink() or path.suffix not in JS_SUFFIXES | {".py"}:
            continue
        relative = Path(name)
        if not (is_production(relative) or relative.is_relative_to("tests")
                or relative.is_relative_to("ai-service/tests")):
            continue
        before = "" if status == "A" else git("show", f"{base}:{name}")
        changes[name] = (before, path.read_text(encoding="utf-8"))
    errors = check_changes(changes, baseline)
    print(f"Code health vs {base[:9]}: {len(changes)} changed sources, {len(errors)} violations.")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
