#!/usr/bin/env python3
"""Report what takes space on the OWC drive. It never deletes, moves or renames a file.

Usage:
    python scripts/owc_lifecycle_manager.py --status
    python scripts/owc_lifecycle_manager.py --target-free-gb 500  # Report only below the target
    python scripts/owc_lifecycle_manager.py --daemon              # The same every 2 hours

A .bak file or a node's folder can hold the only copy of its games, and a -wal file
holds games that are not in its database yet. Check that each game is stored elsewhere
before you delete anything by hand.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import time
from collections.abc import Iterator
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

OWC_BASE = Path("/Volumes/RingRift-Data")
DEFAULT_TARGET_FREE_GB = 500
DAEMON_INTERVAL_SECONDS = 7200  # 2 hours
LARGEST_SHOWN = 10
GB = 1024 ** 3

# Active nodes (update from distributed_hosts.yaml)
ACTIVE_NODES = {
    "lambda-gh200-8", "lambda-gh200-9", "lambda-gh200-10",
    "lambda-gh200-11", "lambda-gh200-12", "lambda-gh200-13",
    "lambda-gh200-14",
    "hetzner-cpu1", "hetzner-cpu2", "hetzner-cpu3",
    "mac-studio", "local-mac",
}


def _files(folder: Path) -> Iterator[tuple[Path, os.stat_result]]:
    """All files in a folder, without following links."""
    for root, _, names in os.walk(folder):
        for name in names:
            path = Path(root) / name
            try:
                yield path, path.lstat()
            except OSError:
                continue


def find_reported() -> dict[str, list[tuple[int, Path]]]:
    """Size and path of old, spare or temporary data, by kind."""
    reported: dict[str, list[tuple[int, Path]]] = {
        "Old model snapshots": [],
        "Data of nodes that are not active": [],
        "Backup files (.bak)": [],
        "Database journals": [],
        "Partial copies older than 30 days": [],
        "Self-play files older than 30 days": [],
    }
    models, nodes, backups, journals, partial, selfplay = reported.values()
    month_ago = time.time() - 30 * 86400
    node_sizes: dict[Path, int] = {}

    for path, info in _files(OWC_BASE):
        entry = (info.st_size, path)
        folders = path.relative_to(OWC_BASE).parts[:-1]
        if folders[:1] == ("selfplay_repository",) and len(folders) > 1 and folders[1] not in ACTIVE_NODES:
            node = OWC_BASE / folders[0] / folders[1]
            node_sizes[node] = node_sizes.get(node, 0) + info.st_size
        elif path.name.endswith(("-wal", "-shm", "-journal")):
            journals.append(entry)
        elif path.name.endswith(".bak"):
            backups.append(entry)
        elif folders == ("canonical_models",) and re.search(r"_\d{8}_\d{6}\.pth$", path.name):
            models.append(entry)
        elif folders == ("selfplay_local",) and info.st_mtime < month_ago:
            if path.name.endswith(".partial"):
                partial.append(entry)
            elif path.name.endswith((".jsonl", ".jsonl.gz")):
                selfplay.append(entry)

    nodes.extend((size, node) for node, size in node_sizes.items())
    return reported


def report(target_free_gb: float | None = None) -> None:
    """Print the state of the drive; with a target, only if less space is free."""
    if not OWC_BASE.exists():
        logger.error(f"OWC drive not mounted at {OWC_BASE}")
        return
    usage = shutil.disk_usage(OWC_BASE)
    print(f"{OWC_BASE}: {usage.free / GB:.1f} GB of {usage.total / GB:.1f} GB free")
    if target_free_gb is not None:
        if usage.free >= target_free_gb * GB:
            return
        logger.warning(f"Below the target of {target_free_gb:.0f} GB. Nothing is deleted automatically.")

    for kind, entries in find_reported().items():
        if not entries:
            continue
        print(f"\n{kind}: {len(entries)}, {sum(size for size, _ in entries) / GB:.2f} GB")
        for size, path in sorted(entries, reverse=True)[:LARGEST_SHOWN]:
            print(f"  {size / GB:9.2f} GB  {path}")
        if len(entries) > LARGEST_SHOWN:
            print(f"  and {len(entries) - LARGEST_SHOWN} smaller")


def main() -> None:
    parser = argparse.ArgumentParser(description="Report what takes space on the OWC drive; deletes nothing")
    parser.add_argument("--status", action="store_true", help="Report even if enough space is free")
    parser.add_argument(
        "--target-free-gb", type=float, default=DEFAULT_TARGET_FREE_GB,
        help=f"Report if less than this is free (default: {DEFAULT_TARGET_FREE_GB})",
    )
    parser.add_argument("--daemon", action="store_true", help="Check every 2 hours")
    args = parser.parse_args()

    target = None if args.status else args.target_free_gb
    report(target)
    while args.daemon:
        time.sleep(DAEMON_INTERVAL_SECONDS)
        report(target)


if __name__ == "__main__":
    main()
