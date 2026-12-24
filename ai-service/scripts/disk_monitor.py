#!/usr/bin/env python3
"""Disk monitoring and cleanup for RingRift cluster nodes.

Aggressive disk cleanup for space-constrained nodes (especially Vast.ai).
Runs as a cron job or standalone to prevent disk full scenarios.

Uses centralized THRESHOLDS from app.monitoring.thresholds (December 2025).

Usage:
    # Check disk and clean if needed (uses centralized threshold)
    python scripts/disk_monitor.py

    # Force cleanup even if below threshold
    python scripts/disk_monitor.py --force

    # Dry run - show what would be cleaned
    python scripts/disk_monitor.py --dry-run
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Add app/ to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Unified thresholds from canonical source (app.config.thresholds)
try:
    from app.config.thresholds import (
        DISK_SYNC_TARGET_PERCENT,
        DISK_PRODUCTION_HALT_PERCENT,
        get_threshold,
    )
    DISK_WARNING = DISK_SYNC_TARGET_PERCENT     # 70
    DISK_CRITICAL = DISK_PRODUCTION_HALT_PERCENT  # 85
    DISK_FATAL = get_threshold("disk", "fatal", 95)
    HAS_THRESHOLDS = True
except ImportError:
    HAS_THRESHOLDS = False
    DISK_WARNING = 70
    DISK_CRITICAL = 85
    DISK_FATAL = 95

from app.utils.game_files import may_hold_games

# Unified resource guard - 80% utilization limits (enforced 2025-12-16)
try:
    from app.utils.resource_guard import (
        LIMITS as RESOURCE_LIMITS,
        get_disk_usage as unified_get_disk_usage,
    )
    HAS_RESOURCE_GUARD = True
except ImportError:
    HAS_RESOURCE_GUARD = False
    unified_get_disk_usage = None
    RESOURCE_LIMITS = None


@dataclass
class CleanupResult:
    """Result of a cleanup operation."""
    path: str
    size_bytes: int
    deleted: bool
    reason: str


TEMP_DIR = "/tmp"
SYSTEM_LOG_DIR = "/var/log/ringrift"


def get_disk_usage(path: str = "/") -> tuple[int, int, float]:
    """Get disk usage stats. Returns (used_bytes, total_bytes, percent_used).

    Uses unified resource_guard utilities when available for consistent
    80% max utilization enforcement across the codebase.
    """
    # Use unified utilities when available
    if HAS_RESOURCE_GUARD and unified_get_disk_usage is not None:
        try:
            percent, _, total_gb = unified_get_disk_usage(path)
            total = int(total_gb * 1024**3)
            used = int(total * percent / 100)
            return used, total, percent
        except (OSError, ValueError, TypeError, AttributeError):
            pass  # Fall through to original implementation

    # Fallback to original implementation
    stat = os.statvfs(path)
    total = stat.f_blocks * stat.f_frsize
    free = stat.f_bavail * stat.f_frsize
    used = total - free
    percent = (used / total) * 100 if total > 0 else 0
    return used, total, percent


def format_size(size_bytes: int) -> str:
    """Format bytes as human-readable size."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if abs(size_bytes) < 1024.0:
            return f"{size_bytes:.1f}{unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f}PB"


def find_old_files(directory: str, max_age_days: int, patterns: list[str]) -> list[Path]:
    """Find files older than max_age_days matching patterns."""
    cutoff = time.time() - (max_age_days * 86400)
    old_files = []

    for pattern in patterns:
        full_pattern = os.path.join(directory, pattern)
        for filepath in glob.glob(full_pattern, recursive=True):
            try:
                path = Path(filepath)
                if path.is_file() and path.stat().st_mtime < cutoff:
                    old_files.append(path)
            except (OSError, PermissionError):
                continue

    return old_files


def find_large_files(directory: str, min_size_mb: int = 100) -> list[tuple[Path, int]]:
    """Find files larger than min_size_mb."""
    min_size = min_size_mb * 1024 * 1024
    large_files = []

    try:
        for root, dirs, files in os.walk(directory):
            # Skip .git directories
            dirs[:] = [d for d in dirs if d != '.git']

            for f in files:
                filepath = Path(root) / f
                try:
                    size = filepath.stat().st_size
                    if size > min_size:
                        large_files.append((filepath, size))
                except (OSError, PermissionError):
                    continue
    except (OSError, PermissionError):
        pass

    return sorted(large_files, key=lambda x: x[1], reverse=True)


def _is_ours_and_old(path: Path, min_age_seconds: float = 86400) -> bool:
    """Whether path belongs to this user, is no link, and nothing in it changed for a day."""
    for item in (path, *path.rglob("*")) if path.is_dir() and not path.is_symlink() else (path,):
        info = item.lstat()
        if info.st_uid != os.getuid() or time.time() - info.st_mtime < min_age_seconds:
            return False
    return not path.is_symlink()


def cleanup_temp_files(dry_run: bool = False) -> list[CleanupResult]:
    """Clean up temporary files that belong to this user and did not change for a day.

    Links, and files that may hold games, stay. A program can still have an old
    log open that it no longer writes to: such a log is deleted.
    """
    results = []

    temp_patterns = [
        os.path.join(TEMP_DIR, "*.log"),
        os.path.join(TEMP_DIR, "pytest-*"),
    ]

    for pattern in temp_patterns:
        for filepath in glob.glob(pattern):
            try:
                path = Path(filepath)
                if not _is_ours_and_old(path):
                    continue
                if path.is_file():
                    size = path.stat().st_size
                    if may_hold_games(path):
                        continue
                    if not dry_run:
                        path.unlink()
                    results.append(CleanupResult(
                        path=str(path),
                        size_bytes=size,
                        deleted=not dry_run,
                        reason="temp_file"
                    ))
                elif path.is_dir():
                    size = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
                    if any(may_hold_games(f) for f in path.rglob("*")):
                        continue
                    if not dry_run:
                        shutil.rmtree(path)
                    results.append(CleanupResult(
                        path=str(path),
                        size_bytes=size,
                        deleted=not dry_run,
                        reason="temp_dir"
                    ))
            except (OSError, PermissionError):
                continue

    return results


def cleanup_old_logs(ringrift_path: str, max_age_days: int = 3, dry_run: bool = False) -> list[CleanupResult]:
    """Clean up old log files, except those that may hold games."""
    results = []
    log_dirs = [
        os.path.join(ringrift_path, "ai-service/logs"),
        SYSTEM_LOG_DIR,
    ]

    for log_dir in log_dirs:
        if not os.path.exists(log_dir):
            continue

        for path in find_old_files(log_dir, max_age_days, ["**/*.log"]):
            if may_hold_games(path):
                continue
            try:
                size = path.stat().st_size
                if not dry_run:
                    path.unlink()
                results.append(CleanupResult(
                    path=str(path),
                    size_bytes=size,
                    deleted=not dry_run,
                    reason="old_log"
                ))
            except (OSError, PermissionError):
                continue

    return results


def report_game_data(ringrift_path: str, limit: int = 20, max_seconds: float = 60) -> None:
    """Print the largest files and folders with game data. They are never deleted here.

    Counting stops after max_seconds, because the callers stop the whole script after five minutes.
    """
    deadline = time.monotonic() + max_seconds
    root = Path(ringrift_path)
    data = root / "ai-service" / "data"
    entries = [*data.glob("games/*"), *data.glob("selfplay/*"), *data.glob("deprecated*"), *data.glob("selfplay_old*")]
    if (root / "data").is_dir():  # Old location
        entries.append(root / "data")

    sizes = sorted(((_size_bytes(path, deadline), path) for path in entries), key=lambda entry: entry[0], reverse=True)
    if not sizes:
        return
    at_least = "at least " if time.monotonic() > deadline else ""
    print(f"Game data, left in place: {at_least}{format_size(sum(size for size, _ in sizes))}")
    for size, path in sizes[:limit]:
        print(f"  {format_size(size)}  {path}")
    if len(sizes) > limit:
        print(f"  and {len(sizes) - limit} smaller entries")


def _size_bytes(path: Path, deadline: float) -> int:
    """Size of a file, or of the files in a folder counted before the deadline."""
    if not path.is_dir():
        files = iter([path])
    else:  # os.walk skips folders that vanish meanwhile
        files = (Path(folder) / name for folder, _, names in os.walk(path) for name in names)

    total = 0
    for file in files:
        if time.monotonic() > deadline:
            break
        try:
            total += file.stat().st_size
        except OSError:
            continue
    return total


def cleanup_venv_cache(ringrift_path: str, dry_run: bool = False) -> list[CleanupResult]:
    """Clean up Python cache folders, without following links out of ringrift_path."""
    results = []

    for folder, subfolders, _ in os.walk(ringrift_path):
        cache = Path(folder) / "__pycache__"
        has_cache = "__pycache__" in subfolders and not cache.is_symlink()
        subfolders[:] = [name for name in subfolders if name != "__pycache__" and not name.startswith(".")]
        if not has_cache:
            continue
        try:
            size = sum(f.stat().st_size for f in cache.rglob('*') if f.is_file())
            if not dry_run:
                shutil.rmtree(cache)
            results.append(CleanupResult(
                path=str(cache),
                size_bytes=size,
                deleted=not dry_run,
                reason="pycache"
            ))
        except (OSError, PermissionError):
            continue

    return results


def run_cleanup(ringrift_path: str, threshold: int | None = None, force: bool = False,
                dry_run: bool = False, aggressive: bool = False) -> dict:
    """Run full disk cleanup if needed.

    Uses centralized thresholds from app.monitoring.thresholds:
    - DISK_WARNING (70%): Normal cleanup threshold
    - DISK_CRITICAL (85%): Aggressive cleanup threshold
    - DISK_FATAL (95%): Emergency cleanup threshold
    """
    # Use centralized threshold if not specified
    if threshold is None:
        threshold = DISK_WARNING

    # Always measure disk usage on the volume that actually contains the RingRift
    # checkout/data. On macOS (APFS split volumes) and some container overlays,
    # checking "/" can under-report the real pressure where RingRift lives.
    used, total, percent = get_disk_usage(ringrift_path)

    print(f"Disk usage: {format_size(used)} / {format_size(total)} ({percent:.1f}%)")
    print(f"Thresholds: warning={DISK_WARNING}%, critical={DISK_CRITICAL}%, fatal={DISK_FATAL}%")

    if percent < threshold and not force:
        print(f"Disk usage {percent:.1f}% is below threshold {threshold}%, skipping cleanup")
        return {"cleaned": False, "reason": "below_threshold", "percent_used": percent}

    print(f"Running cleanup (threshold: {threshold}%, force: {force}, dry_run: {dry_run})...")

    all_results = []

    # Run cleanup steps in order of aggressiveness
    all_results.extend(cleanup_temp_files(dry_run))
    all_results.extend(cleanup_old_logs(ringrift_path, max_age_days=3, dry_run=dry_run))
    all_results.extend(cleanup_venv_cache(ringrift_path, dry_run=dry_run))

    if aggressive or percent > DISK_CRITICAL:
        report_game_data(ringrift_path)

    # Summarize results
    total_freed = sum(r.size_bytes for r in all_results if r.deleted)

    print("\nCleanup complete:")
    print(f"  Files processed: {len(all_results)}")
    print(f"  Space freed: {format_size(total_freed)}")

    # Show new disk usage (same volume as RingRift checkout)
    new_used, new_total, new_percent = get_disk_usage(ringrift_path)
    print(f"  New disk usage: {format_size(new_used)} / {format_size(new_total)} ({new_percent:.1f}%)")

    return {
        "cleaned": True,
        "files_cleaned": len([r for r in all_results if r.deleted]),
        "bytes_freed": total_freed,
        "old_percent": percent,
        "new_percent": new_percent,
        "dry_run": dry_run,
    }


def main():
    parser = argparse.ArgumentParser(description="Disk monitoring and cleanup")
    parser.add_argument("--threshold", type=int, default=None,
                        help=f"Disk usage percent threshold to trigger cleanup (default: {DISK_WARNING}%% from THRESHOLDS)")
    parser.add_argument("--force", action="store_true",
                        help="Force cleanup even if below threshold")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be cleaned without deleting")
    parser.add_argument("--aggressive", action="store_true",
                        help=f"Use aggressive cleanup (triggers at {DISK_CRITICAL}%% without this flag)")
    parser.add_argument("--ringrift-path",
                        default=os.environ.get("RINGRIFT_DIR",
                                              os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                        help="Path to RingRift directory")

    args = parser.parse_args()
    threshold = DISK_WARNING if args.threshold is None else args.threshold

    # Log threshold source for debugging
    if HAS_THRESHOLDS:
        print("Using centralized thresholds from app.monitoring.thresholds")
    else:
        print("Using fallback thresholds (app.monitoring.thresholds not available)")

    result = run_cleanup(
        ringrift_path=args.ringrift_path,
        threshold=threshold,
        force=args.force,
        dry_run=args.dry_run,
        aggressive=args.aggressive,
    )

    # Exit with error if still over threshold after cleanup
    if result.get("new_percent", 0) > threshold and not args.dry_run:
        print("\nWARNING: Still above threshold after cleanup!")
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
