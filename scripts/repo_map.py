#!/usr/bin/env python3
"""Rewrite the table of parts in docs/REPOSITORY_MAP.md.

Sizes and links are counted here. Whether a part works, how that was checked and
what should happen to it is judgement, kept in docs/data/repository_map.json.

Usage:
    python3 scripts/repo_map.py            # rewrite the table
    python3 scripts/repo_map.py --check    # only: is every tracked file in a part?
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AI = ROOT / "ai-service"
DATA = ROOT / "docs/data/repository_map.json"
PAGE = ROOT / "docs/REPOSITORY_MAP.md"
START, END = "<!-- parts:start -->", "<!-- parts:end -->"
CODE = {".py", ".ts", ".tsx", ".js", ".cjs", ".mjs", ".sh"}

sys.path.insert(0, str(AI))
from scripts.audit_import_graph import build_import_graph
from scripts.check_import_integrity import ImportChecker


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [name for name in out.split("\0") if name]


def assign(files: list[str], parts: list[dict]) -> tuple[dict[str, list[str]], list[str]]:
    """Give each file to the part with the longest matching path."""
    prefixes = sorted(((p, part["name"]) for part in parts for p in part["paths"]), key=lambda x: -len(x[0]))
    found: dict[str, list[str]] = defaultdict(list)
    left = []
    for name in files:
        part = next((n for p, n in prefixes if name == p or (p.endswith("/") and name.startswith(p))), None)
        if part is None and "/" not in name:
            part = next((n for p, n in prefixes if p == "./"), None)
        (found[part] if part else left).append(name)
    return found, left


def lines_of(files: list[str]) -> int:
    paths = [ROOT / f for f in files if Path(f).suffix in CODE and not (ROOT / f).is_symlink()]
    return sum(p.read_bytes().count(b"\n") for p in paths if p.is_file())


def live_and_unused() -> tuple[set[str], set[str]]:
    """Python files the live AI server can reach, and app files no other program file imports."""
    graph, paths = build_import_graph(AI, ("app", "scripts"), include_local_imports=True)
    todo, live = ["app.main"], set()
    while todo:
        module = todo.pop()
        if module in live or module not in paths:
            continue
        live.add(module)
        todo.extend(graph.get(module, ()))
        todo.append(module.rpartition(".")[0])
    imported = {target for source, targets in graph.items() for target in targets if target != source}

    def names(modules: set[str]) -> set[str]:
        return {paths[m].relative_to(ROOT).as_posix() for m in modules}

    unused = {m for m in paths if m.startswith("app.") and m not in imported and paths[m].name != "__init__.py"}
    return names(live), names(unused - {"app.main"})


def main() -> int:
    parts = json.loads(DATA.read_text(encoding="utf-8"))["parts"]
    found, left = assign(tracked_files(), parts)
    for name in left:
        print(f"In no part: {name}")
    empty = [part["name"] for part in parts if not found[part["name"]]]
    for name in empty:
        print(f"Part without files: {name}")
    if "--check" in sys.argv[1:]:
        return 1 if left or empty else 0

    live, unused = live_and_unused()
    broken = Counter(f"ai-service/{item.path}" for item in ImportChecker(AI).find_broken())
    rows = [
        "| Part | Files | Code lines | Reached by the live AI server | Imported by no program | Broken imports | Use | Works today? | Verdict |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for part in parts:
        files = found[part["name"]]
        python = [f for f in files if f.startswith(("ai-service/app/", "ai-service/scripts/")) and f.endswith(".py")]
        counts = [str(sum(f in group for f in python)) for group in (live, unused)] if python else ["", ""]
        bad = str(sum(broken[f] for f in python)) if python else ""
        rows.append(
            f"| **{part['name']}** | {len(files)} | {lines_of(files)} | {counts[0]} | {counts[1]} | {bad} "
            f"| {part['use']} | {part['works']} | {part['verdict']} |"
        )
    page = PAGE.read_text(encoding="utf-8")
    before, rest = page.split(START)
    after = rest.split(END)[1]
    PAGE.write_text(before + START + "\n\n" + "\n".join(rows) + "\n\n" + END + after, encoding="utf-8")
    print(f"Wrote {len(parts)} parts to {PAGE.relative_to(ROOT)}")
    return 1 if left or empty else 0


if __name__ == "__main__":
    sys.exit(main())
