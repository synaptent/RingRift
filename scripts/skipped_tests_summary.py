"""Write Markdown tables of how many tests ran, and which were skipped and why.

usage: skipped_tests_summary.py NAME=FOLDER...

Each folder holds the results of one part of a check: the --json files of Jest, or
what pytest printed with -rs (.log and .py). Folders with the same name are added up. This only
reports, so a part without results is named in the table and is not an error.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

PYTEST_COUNTS = re.compile(r"^(?:=+ )?(\d+ [a-z ]+(?:, \d+ [a-z ]+)*) in [\d.]+s", re.MULTILINE)
PYTEST_SKIP = re.compile(r"^SKIPPED \[(\d+)\] (\S+?)(?::\d+)?: (.*)$", re.MULTILINE)

RESULTS = {".json", ".log", ".py", ".alone"}


@dataclass
class Check:
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    # pytest: reason, then files. Jest keeps no reasons, so: file, then tests.
    details: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    headings: tuple[str, str] = ("Reason", "Files")
    missing: list[str] = field(default_factory=list)


def add_jest(check: Check, text: str) -> None:
    results = json.loads(text)
    check.passed += results["numPassedTests"]
    check.failed += results["numFailedTests"] + results["numRuntimeErrorTestSuites"]
    check.skipped += results["numPendingTests"]
    check.headings = ("File", "Tests")
    for file in results["testResults"]:
        name = file["name"].removeprefix(f"{Path.cwd()}/")
        for test in file["assertionResults"]:
            if test["status"] == "pending":
                check.details[name][test["fullName"]] += 1


def add_pytest(check: Check, text: str) -> None:
    *_, last = PYTEST_COUNTS.findall(text) or [""]
    counts = {kind: int(number) for number, kind in (entry.split(maxsplit=1) for entry in last.split(", ") if entry)}
    if not counts:
        raise ValueError("pytest did not finish")
    check.passed += counts.get("passed", 0)
    check.failed += counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
    check.skipped += counts.get("skipped", 0)
    for number, file, reason in PYTEST_SKIP.findall(text):
        check.details[reason][file] += int(number)


def add_folder(check: Check, folder: Path) -> None:
    files = sorted(path for path in folder.rglob("*") if path.suffix in RESULTS)
    if not files:
        check.missing.append(folder.name)
    for path in files:
        # A file of tests that failed beside others was run again alone, and that result counts.
        if path.with_name(f"{path.name}.alone") in files:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            (add_jest if path.suffix == ".json" else add_pytest)(check, text)
        except (ValueError, KeyError):
            check.missing.append(path.name)


def cell(text: str) -> str:
    return re.sub(r"([\\`*_\[\]|<>&~])", r"\\\1", " ".join(text.split()))


def table(headings: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    lines = [headings, ("---",) * len(headings), *rows]
    return "".join(f"| {' | '.join(map(str, line))} |\n" for line in lines)


def report(checks: dict[str, Check]) -> str:
    rows = [
        (cell(name), check.passed, check.failed, check.skipped, cell(", ".join(check.missing)) or "none")
        for name, check in checks.items()
    ]
    parts = ["## Skipped tests\n", table(("Check", "Passed", "Failed", "Skipped", "Parts without a result"), rows)]
    for name, check in checks.items():
        if check.details:
            order = sorted(check.details.items(), key=lambda item: (-item[1].total(), item[0]))
            details = [(places.total(), cell(what), "<br>".join(map(cell, sorted(places)))) for what, places in order]
            parts.append(f"<details><summary>{name}: {check.skipped} skipped</summary>\n")
            parts.append(table(("Skipped", *check.headings), details))
            parts.append("</details>\n")
    return "\n".join(parts)


def main(arguments: list[str]) -> int:
    checks: dict[str, Check] = defaultdict(Check)
    for argument in arguments:
        name, _, folder = argument.partition("=")
        add_folder(checks[name], Path(folder))
    print(report(checks))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
