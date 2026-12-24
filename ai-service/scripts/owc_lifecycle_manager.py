#!/usr/bin/env python3
"""OWC Drive Lifecycle Manager (Report-Only).

Monitors free space on the OWC external drive on mac-studio and reports
large or old files with their sizes for operator review.

This script is strictly report-only: it never deletes, moves, renames, or
replaces game files (databases and their -wal/-shm/-journal sidecars,
.jsonl/.jsonl.gz, .bak/.partial copies, node selfplay folders, or
quarantined files) or unverified backups.

Usage:
    # Check status (report-only)
    python scripts/owc_lifecycle_manager.py --status

    # Report candidates when free space is below target (no deletions)
    python scripts/owc_lifecycle_manager.py --target-free-gb 500

    # Dry run (identical report-only behavior)
    python scripts/owc_lifecycle_manager.py --dry-run

    # Daemon mode (report every 2 hours, no deletions)
    python scripts/owc_lifecycle_manager.py --daemon
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

_AI_SERVICE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_SERVICE_ROOT not in sys.path:
    sys.path.insert(0, _AI_SERVICE_ROOT)

from app.utils.game_files import may_hold_games

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OWC_BASE = Path("/Volumes/RingRift-Data")
S3_BUCKET = os.environ.get("RINGRIFT_S3_BUCKET", "ringrift-models-20251214")
DEFAULT_TARGET_FREE_GB = 500
DAEMON_INTERVAL_SECONDS = 7200  # 2 hours

# Nodes known to be terminated (update as needed)
TERMINATED_NODES = {
    "lambda-gh200-1", "lambda-gh200-2", "lambda-gh200-3",
    "lambda-gh200-4", "lambda-gh200-5",
    "lambda-gh200-training", "lambda-gh200-auto",
}

# Active nodes (update from distributed_hosts.yaml)
ACTIVE_NODES = {
    "lambda-gh200-8", "lambda-gh200-9", "lambda-gh200-10",
    "lambda-gh200-11", "lambda-gh200-12", "lambda-gh200-13",
    "lambda-gh200-14",
    "hetzner-cpu1", "hetzner-cpu2", "hetzner-cpu3",
    "mac-studio", "local-mac",
}

_JOURNAL_SUFFIXES = ("-wal", "-shm", "-journal")


@dataclass
class CleanupCandidate:
    """A file or directory reported for manual review (never auto-deleted)."""

    path: Path
    size_bytes: int
    priority: int  # Lower = listed first
    category: str
    description: str
    holds_game_files: bool = False


@dataclass
class CleanupResult:
    """Result of a report-only OWC lifecycle check."""

    freed_bytes: int = 0
    items_cleaned: int = 0
    items_skipped: int = 0
    items_reported: int = 0
    errors: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)


def get_owc_free_bytes() -> int | None:
    """Get free bytes on OWC drive."""
    if not OWC_BASE.exists():
        return None
    stat = os.statvfs(str(OWC_BASE))
    return stat.f_bavail * stat.f_frsize


def get_owc_total_bytes() -> int | None:
    """Get total bytes on OWC drive."""
    if not OWC_BASE.exists():
        return None
    stat = os.statvfs(str(OWC_BASE))
    return stat.f_blocks * stat.f_frsize


def bytes_to_gb(b: int) -> float:
    return b / (1024 ** 3)


def _format_size(size_bytes: int) -> str:
    if size_bytes >= 1024 ** 3:
        return f"{bytes_to_gb(size_bytes):.2f}GB ({size_bytes} bytes)"
    if size_bytes >= 1024 ** 2:
        return f"{size_bytes / (1024 ** 2):.2f}MB ({size_bytes} bytes)"
    return f"{size_bytes} bytes"


def get_dir_size(path: Path) -> int:
    """Get total size of a directory without following symlinks."""
    total = 0
    try:
        for entry in os.scandir(str(path)):
            try:
                if entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
                elif entry.is_dir(follow_symlinks=False):
                    total += get_dir_size(Path(entry.path))
            except (PermissionError, OSError):
                continue
    except (PermissionError, OSError):
        pass
    return total


def _dir_holds_game_files(path: Path) -> bool:
    """Return True if any file inside path matches may_hold_games()."""
    try:
        for root, _dirs, filenames in os.walk(str(path), followlinks=False):
            root_path = Path(root)
            for filename in filenames:
                if may_hold_games(root_path / filename):
                    return True
    except (PermissionError, OSError):
        return True
    return False


def _safe_file_size(path: Path) -> int | None:
    """Return file size without following symlinks, or None if unavailable."""
    try:
        st = path.lstat()
    except OSError:
        return None
    return st.st_size


def find_cleanup_candidates() -> list[CleanupCandidate]:
    """Find files/directories on OWC to report with their sizes (report-only)."""
    candidates: list[CleanupCandidate] = []
    seen_paths: set[Path] = set()

    # Category 1: Old model snapshots with timestamps (report-only: no verified S3 proof)
    models_dir = OWC_BASE / "canonical_models"
    if models_dir.is_dir() and not models_dir.is_symlink():
        timestamp_pattern = re.compile(r"_\d{8}_\d{6}\.pth$")
        try:
            entries = list(models_dir.iterdir())
        except OSError:
            entries = []
        for f in entries:
            if f.is_symlink() or not f.is_file() or not timestamp_pattern.search(f.name):
                continue
            size = _safe_file_size(f)
            if size is None:
                continue
            seen_paths.add(f)
            candidates.append(CleanupCandidate(
                path=f,
                size_bytes=size,
                priority=1,
                category="old_model_snapshot",
                description=f"Old model snapshot: {f.name} ({_format_size(size)})",
                holds_game_files=may_hold_games(f),
            ))

    # Category 2: Terminated or unknown node selfplay repositories (never deleted)
    repo_dir = OWC_BASE / "selfplay_repository"
    if repo_dir.is_dir() and not repo_dir.is_symlink():
        try:
            node_dirs = list(repo_dir.iterdir())
        except OSError:
            node_dirs = []
        for node_dir in node_dirs:
            if node_dir.is_symlink() or not node_dir.is_dir():
                continue
            if node_dir.name in TERMINATED_NODES:
                category = "terminated_node"
                label = "Terminated node data"
            elif node_dir.name not in ACTIVE_NODES:
                category = "unknown_node"
                label = "Unknown node data"
            else:
                continue
            size = get_dir_size(node_dir)
            holds_games = _dir_holds_game_files(node_dir)
            game_note = " [holds game files]" if holds_games else ""
            seen_paths.add(node_dir)
            candidates.append(CleanupCandidate(
                path=node_dir,
                size_bytes=size,
                priority=2,
                category=category,
                description=f"{label}: {node_dir.name} ({_format_size(size)}){game_note}",
                holds_game_files=holds_games,
            ))

    # Category 3: Rotated backup files (.bak) under games directories (never deleted)
    for search_dir in (OWC_BASE / "ai-service-live" / "data" / "games", OWC_BASE / "games"):
        if not search_dir.is_dir() or search_dir.is_symlink():
            continue
        for root, _dirs, filenames in os.walk(str(search_dir), followlinks=False):
            root_path = Path(root)
            for filename in filenames:
                if not filename.lower().endswith(".bak"):
                    continue
                f = root_path / filename
                if f.is_symlink() or f in seen_paths:
                    continue
                size = _safe_file_size(f)
                if size is None:
                    continue
                seen_paths.add(f)
                candidates.append(CleanupCandidate(
                    path=f,
                    size_bytes=size,
                    priority=3,
                    category="rotated_backup",
                    description=f"Rotated backup: {f.name} ({_format_size(size)})",
                    holds_game_files=True,
                ))

    # Category 4: WAL/SHM/journal sidecar files across OWC_BASE (never deleted)
    if OWC_BASE.is_dir() and not OWC_BASE.is_symlink():
        for root, _dirs, filenames in os.walk(str(OWC_BASE), followlinks=False):
            root_path = Path(root)
            for filename in filenames:
                lower = filename.lower()
                if not lower.endswith(_JOURNAL_SUFFIXES):
                    continue
                f = root_path / filename
                if f.is_symlink() or f in seen_paths:
                    continue
                size = _safe_file_size(f)
                if size is None:
                    continue
                seen_paths.add(f)
                candidates.append(CleanupCandidate(
                    path=f,
                    size_bytes=size,
                    priority=4,
                    category="journal_file",
                    description=f"Journal sidecar: {f.name} ({_format_size(size)})",
                    holds_game_files=may_hold_games(f) or True,
                ))

    # Category 5: selfplay_local .partial and .jsonl/.jsonl.gz older than 30 days (never deleted)
    local_dir = OWC_BASE / "selfplay_local"
    if local_dir.is_dir() and not local_dir.is_symlink():
        cutoff = time.time() - (30 * 86400)
        try:
            local_entries = list(local_dir.iterdir())
        except OSError:
            local_entries = []
        for f in local_entries:
            if f.is_symlink() or not f.is_file() or f in seen_paths:
                continue
            try:
                st = f.lstat()
            except OSError:
                continue
            if st.st_mtime >= cutoff:
                continue
            name_lower = f.name.lower()
            if name_lower.endswith(".partial"):
                seen_paths.add(f)
                candidates.append(CleanupCandidate(
                    path=f,
                    size_bytes=st.st_size,
                    priority=4,
                    category="incomplete_selfplay",
                    description=f"Partial selfplay copy: {f.name} ({_format_size(st.st_size)})",
                    holds_game_files=True,
                ))
            elif name_lower.endswith((".jsonl", ".jsonl.gz")) or may_hold_games(f):
                seen_paths.add(f)
                candidates.append(CleanupCandidate(
                    path=f,
                    size_bytes=st.st_size,
                    priority=5,
                    category="old_selfplay_local",
                    description=f"Old selfplay file: {f.name} ({_format_size(st.st_size)})",
                    holds_game_files=True,
                ))

    # Sort by priority, then size (largest first within same priority)
    candidates.sort(key=lambda c: (c.priority, -c.size_bytes))
    return candidates


def show_status() -> None:
    """Show OWC drive status and reported files with sizes (report-only)."""
    if not OWC_BASE.exists():
        logger.error(f"OWC drive not mounted at {OWC_BASE}")
        return

    free = get_owc_free_bytes()
    total = get_owc_total_bytes()
    if free is None or total is None:
        logger.error(f"Could not read disk space for {OWC_BASE}")
        return
    used = total - free
    pct = (used / total * 100) if total else 0.0

    print(f"\n{'='*60}")
    print(f"OWC Drive Status (Report-Only): {OWC_BASE}")
    print(f"{'='*60}")
    print(f"Total:     {bytes_to_gb(total):.1f} GB")
    print(f"Used:      {bytes_to_gb(used):.1f} GB ({pct:.1f}%)")
    print(f"Free:      {bytes_to_gb(free):.1f} GB")
    print()

    # Show top-level directory sizes
    print("Directory breakdown:")
    dirs = []
    for entry in sorted(OWC_BASE.iterdir()):
        if entry.is_dir() and not entry.is_symlink():
            size = get_dir_size(entry)
            if size > 1024 ** 3:  # Only show > 1GB
                dirs.append((entry.name, size))
    dirs.sort(key=lambda x: -x[1])
    for name, size in dirs:
        print(f"  {name:40s} {bytes_to_gb(size):>8.1f} GB")

    # Show reported items (never auto-deleted)
    candidates = find_cleanup_candidates()
    if candidates:
        total_reported = sum(c.size_bytes for c in candidates)
        print(
            f"\nReported items ({len(candidates)} items, "
            f"{bytes_to_gb(total_reported):.1f} GB total; report-only, not auto-deleted):"
        )
        by_category: dict[str, list[CleanupCandidate]] = {}
        for c in candidates:
            by_category.setdefault(c.category, []).append(c)
        for cat, items in sorted(by_category.items(), key=lambda x: x[1][0].priority):
            cat_total = sum(i.size_bytes for i in items)
            print(f"  [{items[0].priority}] {cat}: {len(items)} items, {bytes_to_gb(cat_total):.1f} GB")
            for item in items:
                print(f"      - {item.path} ({_format_size(item.size_bytes)})")
    print()


def run_cleanup(
    target_free_gb: float = DEFAULT_TARGET_FREE_GB,
    dry_run: bool = False,
    skip_s3_verify: bool = False,
) -> CleanupResult:
    """Report OWC disk space and candidate files with their sizes (never deletes)."""
    del dry_run, skip_s3_verify  # Retained for CLI/caller compatibility; always report-only.
    result = CleanupResult()

    if not OWC_BASE.exists():
        result.errors.append(f"OWC drive not mounted at {OWC_BASE}")
        return result

    free = get_owc_free_bytes()
    if free is None:
        result.errors.append(f"Could not read free space for {OWC_BASE}")
        return result

    target_free = int(target_free_gb * (1024 ** 3))

    if free >= target_free:
        logger.info(
            f"OWC has {bytes_to_gb(free):.1f}GB free, "
            f"target is {target_free_gb:.0f}GB. No space shortage."
        )
        return result

    needed = target_free - free
    logger.warning(
        f"OWC is short of space by {bytes_to_gb(needed):.1f}GB "
        f"(current: {bytes_to_gb(free):.1f}GB, target: {target_free_gb:.0f}GB). "
        f"Report-only mode: no files will be deleted automatically."
    )

    candidates = find_cleanup_candidates()
    for candidate in candidates:
        detail = f"REPORT ONLY (kept): {candidate.path} ({_format_size(candidate.size_bytes)}) [{candidate.category}]"
        logger.info(detail)
        result.details.append(detail)
        result.items_reported += 1
        result.items_skipped += 1

    total_reported = sum(c.size_bytes for c in candidates)
    logger.warning(
        f"Report-only summary: {result.items_reported} items reported "
        f"({_format_size(total_reported)}), 0 deleted, 0.0GB freed; "
        f"still need {bytes_to_gb(needed):.1f}GB via manual review/verified archiving."
    )

    return result


def daemon_loop(target_free_gb: float) -> None:
    """Run as a report-only daemon, logging OWC status periodically."""
    logger.info(
        f"Starting OWC lifecycle monitor (report-only, "
        f"target: {target_free_gb:.0f}GB free, interval: {DAEMON_INTERVAL_SECONDS}s)"
    )
    while True:
        try:
            free = get_owc_free_bytes()
            if free is None:
                logger.warning("OWC drive not mounted, skipping cycle")
            else:
                target_free = int(target_free_gb * (1024 ** 3))
                if free < target_free:
                    logger.warning(
                        f"OWC free space ({bytes_to_gb(free):.1f}GB) "
                        f"below target ({target_free_gb:.0f}GB), generating report"
                    )
                    result = run_cleanup(target_free_gb=target_free_gb)
                    logger.info(
                        f"Report-only cycle complete: {result.items_reported} items reported, "
                        f"0 deleted, {len(result.errors)} errors"
                    )
                else:
                    logger.info(
                        f"OWC OK: {bytes_to_gb(free):.1f}GB free "
                        f"(target: {target_free_gb:.0f}GB)"
                    )
        except Exception as e:
            logger.error(f"Daemon cycle error: {e}", exc_info=True)

        time.sleep(DAEMON_INTERVAL_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OWC Drive Lifecycle Manager (report-only; never deletes files)",
    )
    parser.add_argument("--status", action="store_true", help="Show drive status and reported files")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report-only mode (retained for compatibility; the script never deletes files)",
    )
    parser.add_argument(
        "--target-free-gb", type=float, default=DEFAULT_TARGET_FREE_GB,
        help=f"Target free space in GB for reporting shortage (default: {DEFAULT_TARGET_FREE_GB})",
    )
    parser.add_argument("--daemon", action="store_true", help="Run as a report-only daemon")
    parser.add_argument(
        "--skip-s3-verify",
        action="store_true",
        help="Retained for CLI compatibility (no-op; this script is report-only and never deletes files)",
    )
    args = parser.parse_args()

    if args.status:
        show_status()
        return

    if args.daemon:
        daemon_loop(args.target_free_gb)
        return

    result = run_cleanup(
        target_free_gb=args.target_free_gb,
        dry_run=args.dry_run,
        skip_s3_verify=args.skip_s3_verify,
    )

    print(f"\n{'='*40}")
    print("OWC Lifecycle Report (Report-Only)")
    print(f"{'='*40}")
    print(f"Items reported: {result.items_reported}")
    print(f"Items cleaned:  {result.items_cleaned}")
    print(f"Items skipped:  {result.items_skipped}")
    print(f"Space freed:    {bytes_to_gb(result.freed_bytes):.1f} GB")
    if result.errors:
        print(f"Errors:         {len(result.errors)}")
        for err in result.errors:
            print(f"  - {err}")
    if result.details:
        print("\nDetails:")
        for d in result.details:
            print(f"  {d}")

    free = get_owc_free_bytes()
    if free is not None:
        print(f"\nOWC free space: {bytes_to_gb(free):.1f} GB")


if __name__ == "__main__":
    main()
