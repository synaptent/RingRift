#!/usr/bin/env python3
"""Automated NPZ conversion for gumbel selfplay data.

Monitors JSONL files for each config and triggers NPZ conversion when
they reach the target game count (default: 200 games).

Usage:
    # Run once to check and convert ready configs
    python scripts/auto_convert_gumbel.py --check-once

    # Run continuously, checking every 5 minutes
    python scripts/auto_convert_gumbel.py --interval 300
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# All 12 configurations
CONFIGS = [
    ("square8", 2),
    ("square8", 3),
    ("square8", 4),
    ("square19", 2),
    ("square19", 3),
    ("square19", 4),
    ("hex8", 2),
    ("hex8", 3),
    ("hex8", 4),
    ("hexagonal", 2),
    ("hexagonal", 3),
    ("hexagonal", 4),
]

def count_games_in_jsonl(path: Path) -> int:
    """Count games in a JSONL file."""
    if not path.exists():
        return 0
    count = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def find_gumbel_files(base_dir: Path, board: str, players: int) -> list[Path]:
    """Find all gumbel JSONL files for a specific board/player config.

    Avoids short prefixes like ``board[:3]`` (which previously matched both
    ``hex8``/``hexagonal`` and ``square8``/``square19`` into the same batch).
    """
    short_aliases: dict[str, tuple[str, ...]] = {
        "square8": ("square8", "sq8"),
        "square19": ("square19", "sq19"),
        "hex8": ("hex8",),
        "hexagonal": ("hexagonal",),
    }
    aliases = short_aliases.get(board, (board,))
    seen: dict[Path, Path] = {}
    for alias in aliases:
        patterns = (
            f"gumbel_{alias}_{players}p.jsonl",
            f"gumbel_{alias}_{players}p_*.jsonl",
            f"*gumbel*{alias}_{players}p.jsonl",
            f"*gumbel*{alias}_{players}p_*.jsonl",
        )
        for pattern in patterns:
            for candidate in base_dir.glob(f"**/{pattern}"):
                if candidate.is_file() and not candidate.name.startswith("_combined_"):
                    resolved = candidate.resolve()
                    seen.setdefault(resolved, resolved)
    return sorted(seen.values(), key=lambda p: str(p))


def convert_to_npz(
    input_files: list[Path],
    output_path: Path,
    board: str,
    players: int,
    *,
    gpu_selfplay: bool = False,
) -> bool:
    """Run NPZ conversion via repeatable --input flags (no lossy temp concat)."""
    if not input_files:
        logger.error("No input JSONL files provided for %s_%dp", board, players)
        return False

    resolved_inputs = [Path(f).resolve() for f in input_files]
    resolved_output = Path(output_path).resolve()
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    # Stage into a fresh sibling file so a converter exiting 0 without writing
    # can never silently reuse a stale pre-existing output file.
    tmp_output = resolved_output.parent / f".{resolved_output.stem}.{os.getpid()}.{time.time_ns()}.tmp.npz"

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "jsonl_to_npz.py"),
    ]
    for input_file in resolved_inputs:
        cmd.extend(["--input", str(input_file)])
    cmd.extend(
        [
            "--output",
            str(tmp_output),
            "--board-type",
            board,
            "--num-players",
            str(players),
        ]
    )
    if gpu_selfplay:
        cmd.append("--gpu-selfplay")

    env = os.environ.copy()
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{PROJECT_ROOT}{os.pathsep}{existing_py}" if existing_py else str(PROJECT_ROOT)
    )

    logger.info(f"Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            env=env,
        )

        if result.returncode != 0:
            logger.error(f"Conversion failed: {result.stderr}")
            return False

        if not tmp_output.is_file() or tmp_output.stat().st_size == 0:
            logger.error("Conversion exited 0 without producing non-empty %s", resolved_output)
            return False

        os.replace(tmp_output, resolved_output)
        logger.info(f"Conversion complete: {resolved_output}")
        return True
    finally:
        if tmp_output.exists():
            tmp_output.unlink(missing_ok=True)


def check_and_convert(
    selfplay_dir: Path,
    output_dir: Path,
    target_games: int = 200,
    force: bool = False,
    *,
    gpu_selfplay: bool = False,
) -> dict:
    """Check all configs and convert those with enough games."""
    results = {}

    for board, players in CONFIGS:
        config_name = f"{board}_{players}p"
        output_path = output_dir / f"gumbel_{config_name}.npz"

        # Skip only if a non-empty converted artifact already exists (unless force)
        if output_path.is_file() and output_path.stat().st_size > 0 and not force:
            logger.info(f"{config_name}: Already converted, skipping")
            results[config_name] = {"status": "exists", "games": 0}
            continue

        # Find JSONL files
        files = find_gumbel_files(selfplay_dir, board, players)
        total_games = sum(count_games_in_jsonl(f) for f in files)

        if total_games < target_games:
            logger.info(f"{config_name}: {total_games}/{target_games} games (waiting)")
            results[config_name] = {"status": "waiting", "games": total_games}
            continue

        logger.info(f"{config_name}: {total_games} games (converting...)")
        success = convert_to_npz(
            files, output_path, board, players, gpu_selfplay=gpu_selfplay
        )
        results[config_name] = {
            "status": "converted" if success else "failed",
            "games": total_games,
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Auto-convert gumbel selfplay to NPZ")
    parser.add_argument(
        "--selfplay-dir",
        type=Path,
        default=Path("data/selfplay"),
        help="Directory containing JSONL files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/training"),
        help="Output directory for NPZ files",
    )
    parser.add_argument(
        "--target-games",
        type=int,
        default=200,
        help="Target games per config",
    )
    parser.add_argument(
        "--check-once",
        action="store_true",
        help="Check once and exit",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Check interval in seconds (default: 5 min)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-convert even if NPZ exists",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.check_once:
        results = check_and_convert(
            args.selfplay_dir,
            args.output_dir,
            args.target_games,
            args.force,
        )
        print("\n=== CONVERSION STATUS ===")
        for config, info in sorted(results.items()):
            print(f"{config}: {info['status']} ({info['games']} games)")
        return

    # Continuous monitoring
    logger.info(f"Starting continuous monitoring (interval: {args.interval}s)")
    while True:
        check_and_convert(
            args.selfplay_dir,
            args.output_dir,
            args.target_games,
            args.force,
        )
        logger.info(f"Sleeping {args.interval}s...")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
