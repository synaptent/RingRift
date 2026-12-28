"""Report Playwright outcomes without printing titles, attachments or captured output."""

import json
import sys
from collections import Counter
from pathlib import Path


def tests_in(suites):
    for suite in suites:
        for spec in suite["specs"]:
            yield from spec["tests"]
        yield from tests_in(suite.get("suites", []))


def summarize(report: dict) -> dict:
    if report["errors"]:
        raise ValueError("Playwright reported errors outside the tests")
    expected = {key: report["stats"][key] for key in ("expected", "flaky", "skipped", "unexpected")}
    if any(type(count) is not int or count < 0 for count in expected.values()):
        raise ValueError("Invalid Playwright totals")
    outcomes = Counter()
    first = Counter()
    recovered = unexpected_passes = 0
    for test in tests_in(report["suites"]):
        outcome = test["status"]
        if outcome not in expected or test["expectedStatus"] not in {"passed", "skipped", "failed"}:
            raise ValueError("Unknown outcome")
        outcomes[outcome] += 1
        attempts = test["results"]
        if not attempts and outcome == "skipped":
            first["skipped"] += 1
            continue
        if not attempts or any(
            attempt["retry"] != i or attempt["status"] not in {"passed", "failed", "timedOut", "skipped"}
            for i, attempt in enumerate(attempts)
        ):
            raise ValueError("Missing, interrupted or unordered attempts")
        initial, final = attempts[0]["status"], attempts[-1]["status"]
        if outcome == "expected" and final != test["expectedStatus"]:
            raise ValueError("Inconsistent final status")
        if outcome == "flaky" and len(attempts) < 2:
            raise ValueError("Missing retry history")
        first[initial] += 1
        if final == "passed":
            if test["expectedStatus"] != "passed":
                unexpected_passes += 1
            elif initial in {"failed", "timedOut"}:
                recovered += 1
    if not outcomes or outcomes != Counter(expected) or first.total() == first["skipped"]:
        raise ValueError("Empty, incomplete or entirely skipped shard")
    return {
        "first_attempts": dict(first),
        "outcomes": dict(outcomes),
        "retry_assisted_passes": recovered,
        "unexpected_passes": unexpected_passes,
    }


def main(path: Path) -> int:
    try:
        summary = summarize(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"Browser first attempts unavailable: missing or invalid report ({type(exc).__name__})")
        return 1
    print(json.dumps(summary, sort_keys=True))
    if summary["retry_assisted_passes"] or summary["outcomes"].get("flaky"):
        print("::warning::Flaky Playwright results: inspect this shard's HTML report.")
    return int(bool(summary["unexpected_passes"] or summary["outcomes"].get("unexpected")))


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
