#!/usr/bin/env python3
"""Validate local trainer histories and prepare a results snapshot for review."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

from generate_results_visuals import generate_visuals

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS_ROOT = ROOT / "ai-service" / "data"
HEADLINE_CONFIGS = ("hex8_2p", "square8_2p", "square8_3p")
PROGRESSION_CONFIG = "square8_2p"


def timestamp(value):
    if type(value) in (float, int):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            return parsed.astimezone(timezone.utc)
    raise ValueError("expected a timezone-aware timestamp")


def load_history(path, config, now):
    data = path.read_bytes()
    records = []
    gaps = []
    previous_iteration = 0
    previous_time = None
    promotions = 0
    board, players = config.split("_")
    player_count = int(players[:-1])
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            if (
                row.get("config", config) != config
                or row.get("board_type", board) != board
                or row.get("num_players", player_count) != player_count
            ):
                raise ValueError("wrong configuration")
            iteration = row["iteration"]
            if type(iteration) is not int or iteration <= previous_iteration:
                raise ValueError("expected strictly increasing positive integer iterations")
            if iteration > previous_iteration + 1:
                gaps.append([previous_iteration + 1, iteration - 1])
            previous_iteration = iteration
            observed = timestamp(row["timestamp"])
            if observed > now or (previous_time and observed <= previous_time):
                raise ValueError("future or non-increasing timestamp")
            if type(row["estimated_elo"]) not in (int, float) or not math.isfinite(
                row["estimated_elo"]
            ):
                raise ValueError("invalid estimated Elo")
            if (
                type(row["promoted"]) is not bool
                or type(row["total_promotions"]) is not int
            ):
                raise ValueError("invalid promotion fields")
            promotions += int(row["promoted"])
            if row["total_promotions"] != promotions:
                raise ValueError("inconsistent promotion count")
            previous_time = observed
            records.append(row)
        except (KeyError, ValueError, OverflowError, OSError) as exc:
            raise ValueError(f"{config} line {line_number}: {exc}") from exc
    if not records:
        raise ValueError(f"{config}: empty history")
    return records, previous_time, hashlib.sha256(data).hexdigest(), gaps


def prepare(snapshot, roots, window, now):
    sources = {}
    histories = {}
    headlines = []
    dates = []
    existing = {item["config"]: item for item in snapshot["headline"]}
    if set(existing) != set(HEADLINE_CONFIGS):
        raise ValueError("unexpected headline configurations")
    for config in HEADLINE_CONFIGS:
        paths = [
            root / folder / "metrics.jsonl"
            for root in roots
            for folder in (f"proven_experiments/{config}", f"minimal_loop_{config}")
            if (root / folder / "metrics.jsonl").is_file()
        ]
        if len(paths) != 1:
            raise ValueError(f"{config}: expected one history, found {len(paths)}")
        path = paths[0]
        root = next(root for root in roots if path.is_relative_to(root))
        metadata = json.loads((root / "sources.json").read_text(encoding="utf-8"))[
            config
        ]
        origin = metadata["origin"]
        if not isinstance(origin, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9._/-]{0,127}", origin
        ):
            raise ValueError(f"{config}: expected a local run identifier")
        records, latest, digest, gaps = load_history(path, config, now)
        if digest != metadata["sha256"]:
            raise ValueError(f"{config}: SHA-256 mismatch")
        if any(source["sha256"] == digest for source in sources.values()):
            raise ValueError(
                f"{config}: same history assigned to multiple configurations"
            )
        sources[config] = {
            "origin": origin,
            "sha256": digest,
            "records": len(records),
            "missing_iteration_ranges": gaps,
            "latest_timestamp": latest.isoformat(),
        }
        if latest.date() < date.fromisoformat(snapshot["training_as_of"]):
            raise ValueError(
                f"{config}: training evidence predates the published snapshot"
            )
        dates.append(latest.date())
        histories[config] = records

    # Every figure must describe the same period as the chart caption.
    training_date = min(dates)
    for config, history in histories.items():
        records = [
            row for row in history if timestamp(row["timestamp"]).date() <= training_date
        ]
        if not records:
            raise ValueError(f"{config}: no records through {training_date}")
        headlines.append(
            {
                "config": config,
                "start_elo": existing[config]["start_elo"],
                "best_elo": round(max(row["estimated_elo"] for row in records), 1),
                "promotions": records[-1]["total_promotions"],
            }
        )
        if config == PROGRESSION_CONFIG:
            points = [
                {
                    "iteration": row["iteration"],
                    "elo": round(row["estimated_elo"], 1),
                    "promoted": row["promoted"],
                }
                for row in records[-window:]
            ]
    return {
        "verified_at": now.isoformat(),
        "sources": sources,
        "snapshot": {
            **snapshot,
            "training_as_of": training_date.isoformat(),
            "headline": headlines,
            "square8_2p_progression": {"config": PROGRESSION_CONFIG, "points": points},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default="docs/data/results_snapshot.json")
    parser.add_argument("--out-dir", default="docs/assets/results")
    parser.add_argument("--metrics-root", action="append", type=Path)
    parser.add_argument(
        "--source", type=Path, help="Validate a local bundle without writing files."
    )
    parser.add_argument("--import-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--progression-window", type=int, default=5)
    parser.add_argument(
        "--as-of", help="Assert the derived training date (YYYY-MM-DD)."
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.import_only and not args.source:
        parser.error("results:import requires --source")
    if args.progression_window < 1 or (args.source and args.metrics_root):
        parser.error("use a positive window and one source mode")
    snapshot_path = ROOT / args.snapshot
    roots = (
        [args.source] if args.source else args.metrics_root or [DEFAULT_METRICS_ROOT]
    )
    try:
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        report = prepare(
            snapshot, roots, args.progression_window, datetime.now(timezone.utc)
        )
        if args.as_of and args.as_of != report["snapshot"]["training_as_of"]:
            raise ValueError("--as-of must match the derived training date")
        if not args.dry_run and not args.source:
            out_dir = ROOT / args.out_dir
            # Render both charts before replacing any public artifact.
            with tempfile.TemporaryDirectory(dir=snapshot_path.parent) as folder:
                staged = Path(folder) / "snapshot.json"
                staged.write_text(
                    json.dumps(report["snapshot"], indent=2) + "\n", encoding="utf-8"
                )
                generate_visuals(staged, Path(folder))
                out_dir.mkdir(parents=True, exist_ok=True)
                for chart in Path(folder).glob("*.svg"):
                    chart.replace(out_dir / chart.name)
                staged.replace(snapshot_path)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    if args.json or args.dry_run or args.source:
        print(json.dumps(report, indent=2))
    else:
        print(f"Updated {snapshot_path} and {out_dir}")


if __name__ == "__main__":
    main()
