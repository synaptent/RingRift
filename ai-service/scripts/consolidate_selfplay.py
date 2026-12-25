#!/usr/bin/env python3
"""Consolidate scattered selfplay games into canonical databases.

Usage:
    python scripts/consolidate_selfplay.py

Games are only added: neither a canonical database nor a source is deleted or replaced.
A new game gets in only if it passes the replay check. 1,000 games take from 1 minute (square8,
2 players) to about half an hour (hexagonal). An interrupted run can go on where it was.
The exit code is 1 if a source has a game that isn't in its canonical database in full.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.coordination.canonical_replay_check import NO_LIMIT, ReplayRound
from app.coordination.pulled_databases import merge_pulled

CONFIGS = [
    f"{board}_{players}p" for board in ("hex8", "square8", "square19", "hexagonal") for players in (2, 3, 4)
]


def consolidate_config(config: str, base_dir: Path, dest_dir: Path) -> bool:
    """Merge all databases of a config, and tell whether canonical has every game of them."""
    canonical = dest_dir / f"canonical_{config}.db"
    replay = ReplayRound(canonical, NO_LIMIT)
    complete = True
    for source in sorted((base_dir / config).rglob("games.db")):
        merged, missing = merge_pulled(source, canonical, replay)
        print(f"{config}: {merged} new games from {source}")
        if missing is not None:
            print(f"ERROR: {config}: {canonical.name} doesn't have everything of {source}: {missing}", file=sys.stderr)
            complete = False
    return complete


def main(
    base_dir: Path = Path("data/selfplay/p2p_hybrid"),
    dest_dir: Path = Path("data/games"),
) -> int:
    incomplete = [config for config in CONFIGS if not consolidate_config(config, base_dir, dest_dir)]
    if incomplete:
        print(f"ERROR: Not everything was merged for {', '.join(incomplete)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
