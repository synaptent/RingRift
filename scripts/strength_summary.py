"""Show the evidence behind the AI strength job, separate from its exit policy."""

import json
import os
import sys
from pathlib import Path


def summarize(report):
    rows = []
    total = 0
    missing = report["skipped_pools"]
    incomplete = bool(missing)
    for name, result in sorted(report["matchups"].items()):
        gate = result["gate"]
        counts = [gate[key] for key in ("wins", "losses", "draws")]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError(f"Invalid game counts for {name}")
        games = sum(counts)
        total += games
        # CI permits missing pools. The policy's 'passes' flag is not a result.
        verdict = "met" if gate["passes"] else "not met"
        if not games:
            verdict = "not measured"
            incomplete = True
        elif games == gate["draws"]:
            verdict = "no decisive games"
        rows.append(f"| {name} | {games} | {' / '.join(map(str, counts))} | {verdict} |")

    heading = f"AI strength: {total} games"
    if not total:
        heading = "AI strength not measured: 0 games"
    elif missing:
        heading += " (partial pool coverage)"
    lines = [
        f"## {heading}",
        "",
        "| Matchup | Games | Wins / losses / draws | Threshold |",
        "| --- | ---: | --- | --- |",
        *rows,
    ]
    if missing:
        lines.extend(["", "Unavailable evaluation pools:"])
        lines.extend(f"- `{pool}`: {why}" for pool, why in sorted(missing.items()))
    return "\n".join(lines), incomplete or not total


if __name__ == "__main__":
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    summary, incomplete = summarize(report)
    print(summary)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as output:
        print(summary, file=output)
    if incomplete:
        print("::warning::Incomplete AI strength evidence. See the job summary for game counts.")
