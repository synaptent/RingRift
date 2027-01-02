"""Add up the lcov reports of test runs that each ran a part of the suite.

usage: merge_lcov.py OUTPUT INPUT...

Every report must list the same files, lines, branches and functions. Jest does
that for each part, because it also reports the files that no test loaded.
"""

import sys
from collections import Counter
from pathlib import Path

COUNTED = {"DA": "Lines", "BRDA": "Branches", "FNDA": "Functions"}
COVERED = {"LH": "DA", "BRH": "BRDA", "FNH": "FNDA"}


def split_count(line: str) -> tuple[str, int]:
    """Separate how often something ran from the description of what it is."""
    kind, _, value = line.partition(":")
    if kind in COVERED:
        return kind, 0
    if kind == "FNDA":
        count, name = value.split(",", 1)
        return f"FNDA:{name}", int(count)
    if kind in COUNTED:
        place, count = line.rsplit(",", 1)
        return place, int(count)
    return line, 0


def merge(reports: list[str]) -> tuple[str, dict[str, tuple[int, int]]]:
    """Return the merged report, and the covered and total number of each kind."""
    merged, record = [], []
    covered, found = Counter(), Counter()
    for lines in zip(*(report.splitlines() for report in reports), strict=True):
        places, counts = zip(*map(split_count, lines), strict=True)
        if len(set(places)) != 1:
            raise ValueError(f"the reports describe different code: {' and '.join(sorted(set(places)))}")
        record.append((places[0], sum(counts)))
        if places[0] != "end_of_record":
            continue
        kinds = [(place.partition(":")[0], count) for place, count in record]
        hits = Counter(kind for kind, count in kinds if kind in COUNTED and count)
        covered += hits
        found.update(kind for kind, _ in kinds if kind in COUNTED)
        for (kind, count), (place, _) in zip(kinds, record, strict=True):
            if kind in COVERED:
                merged.append(f"{kind}:{hits[COVERED[kind]]}")
            elif kind == "FNDA":
                merged.append(f"FNDA:{count},{place.removeprefix('FNDA:')}")
            else:
                merged.append(f"{place},{count}" if kind in COUNTED else place)
        record = []
    if record or not merged:
        raise ValueError("a report is empty or incomplete")
    totals = {label: (covered[kind], found[kind]) for kind, label in COUNTED.items()}
    return "\n".join(merged) + "\n", totals


def main(output: Path, inputs: list[Path]) -> int:
    try:
        report, totals = merge([path.read_text(encoding="utf-8") for path in inputs])
    except (OSError, ValueError) as exc:
        print(f"Cannot merge the coverage of {len(inputs)} parts: {exc}", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"Coverage of {len(inputs)} parts together")
    for label, (covered, found) in sorted(totals.items()):
        print(f"{label:<13}: {100 * covered / max(found, 1):.2f}% ( {covered}/{found} )")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), [Path(name) for name in sys.argv[2:]]))
