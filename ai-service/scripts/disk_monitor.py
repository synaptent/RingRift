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
import sqlite3
import subprocess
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
_QUARANTINE_DIR_PREFIXES = ("quarantine_", "quarantine-")
_QUARANTINE_DIR_SUFFIXES = ("_quarantine", "-quarantine")


def _path_is_game_or_quarantined(path: Path) -> bool:
    name_lower = path.name.lower()
    if ".jsonl" in name_lower or ".db" in name_lower or ".sqlite" in name_lower:
        return True
    for part in path.parts[:-1]:
        part_lower = part.lower()
        if (
            part_lower in {"quarantine", "quarantined"}
            or part_lower.startswith(_QUARANTINE_DIR_PREFIXES)
            or part_lower.endswith(_QUARANTINE_DIR_SUFFIXES)
        ):
            return True
    return False


def _is_protected_game_file(path: Path) -> bool:
    """Return True for game records, databases/sidecars, or anything in a quarantine folder."""
    if _path_is_game_or_quarantined(path):
        return True
    if path.is_symlink():
        try:
            return _path_is_game_or_quarantined(path.resolve())
        except OSError:
            return True
    return False


def _contains_protected_game_file(directory: Path) -> bool:
    """Return True if a directory is quarantined or contains any protected game file."""
    if _path_is_game_or_quarantined(directory / "_"):
        return True
    try:
        for candidate in directory.rglob("*"):
            if (candidate.is_file() or candidate.is_symlink()) and _is_protected_game_file(candidate):
                return True
    except (OSError, PermissionError):
        return True
    return False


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


def cleanup_temp_files(dry_run: bool = False) -> list[CleanupResult]:
    """Clean up temporary files; report game/selfplay temp files without deleting."""
    results = []

    report_only_patterns = [
        os.path.join(TEMP_DIR, "*.db"),
        os.path.join(TEMP_DIR, "*.jsonl"),
        os.path.join(TEMP_DIR, "*.jsonl.gz"),
        os.path.join(TEMP_DIR, "selfplay_*"),
    ]
    seen_reported: set[Path] = set()
    for pattern in report_only_patterns:
        for filepath in glob.glob(pattern):
            try:
                path = Path(filepath)
                if path in seen_reported:
                    continue
                seen_reported.add(path)
                if path.is_file():
                    size = path.stat().st_size
                    print(f"  [REPORT ONLY] Keeping temp game file {path} ({format_size(size)})")
                    results.append(CleanupResult(
                        path=str(path),
                        size_bytes=size,
                        deleted=False,
                        reason="reported_game_temp_file",
                    ))
                elif path.is_dir():
                    size = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
                    print(f"  [REPORT ONLY] Keeping temp selfplay dir {path} ({format_size(size)})")
                    results.append(CleanupResult(
                        path=str(path),
                        size_bytes=size,
                        deleted=False,
                        reason="reported_game_temp_dir",
                    ))
            except (OSError, PermissionError):
                continue

    temp_patterns = [
        os.path.join(TEMP_DIR, "*.log"),
        os.path.join(TEMP_DIR, "pytest-*"),
        os.path.join(TEMP_DIR, "claude/*"),
    ]

    for pattern in temp_patterns:
        for filepath in glob.glob(pattern):
            try:
                path = Path(filepath)
                if path.is_file():
                    size = path.stat().st_size
                    if _is_protected_game_file(path):
                        print(f"  [REPORT ONLY] Keeping protected file {path} ({format_size(size)})")
                        results.append(CleanupResult(
                            path=str(path),
                            size_bytes=size,
                            deleted=False,
                            reason="reported_game_temp_file",
                        ))
                        continue
                    if not dry_run:
                        path.unlink()
                    results.append(CleanupResult(
                        path=str(path),
                        size_bytes=size,
                        deleted=not dry_run,
                        reason="temp_file"
                    ))
                elif path.is_dir() and time.time() - path.stat().st_mtime > 86400:
                    size = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
                    if _contains_protected_game_file(path):
                        print(f"  [REPORT ONLY] Keeping temp dir with game files {path} ({format_size(size)})")
                        results.append(CleanupResult(
                            path=str(path),
                            size_bytes=size,
                            deleted=False,
                            reason="reported_game_temp_dir",
                        ))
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
    """Clean up old plain log files; report game records and quarantined files only."""
    results = []
    log_dirs = [
        os.path.join(ringrift_path, "ai-service/logs"),
        SYSTEM_LOG_DIR,
    ]

    for log_dir in log_dirs:
        if not os.path.exists(log_dir):
            continue

        old_files = find_old_files(
            log_dir, max_age_days, ["**/*.log", "**/*.jsonl", "**/*.jsonl.gz"]
        )
        seen: set[Path] = set()
        for path in old_files:
            if path in seen:
                continue
            seen.add(path)
            try:
                size = path.stat().st_size
                if _is_protected_game_file(path):
                    print(f"  [REPORT ONLY] Keeping game/quarantined file {path} ({format_size(size)})")
                    results.append(CleanupResult(
                        path=str(path),
                        size_bytes=size,
                        deleted=False,
                        reason="reported_game_log_file",
                    ))
                    continue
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


def cleanup_selfplay_data(ringrift_path: str, max_age_days: int = 7,
                          keep_min_gb: float = 1.0, dry_run: bool = False) -> list[CleanupResult]:
    """Report old selfplay game files without deleting them."""
    results = []
    selfplay_dir = os.path.join(ringrift_path, "ai-service/data/selfplay")

    if not os.path.exists(selfplay_dir):
        return results

    # Find all selfplay files sorted by age (oldest first)
    all_files = []
    for pattern in ["**/*.jsonl", "**/*.jsonl.gz", "**/*.db"]:
        for filepath in glob.glob(os.path.join(selfplay_dir, pattern), recursive=True):
            try:
                path = Path(filepath)
                mtime = path.stat().st_mtime
                size = path.stat().st_size
                all_files.append((path, mtime, size))
            except (OSError, PermissionError):
                continue

    all_files.sort(key=lambda x: x[1])  # Sort by mtime, oldest first

    # Calculate total size and keep threshold for reporting
    total_size = sum(f[2] for f in all_files)
    keep_bytes = int(keep_min_gb * 1024 * 1024 * 1024)

    cutoff = time.time() - (max_age_days * 86400)
    reported_size = 0

    for path, mtime, size in all_files:
        if mtime >= cutoff:
            break  # Stop at files newer than cutoff

        if total_size - reported_size <= keep_bytes:
            break

        reported_size += size
        print(f"  [REPORT ONLY] Keeping old selfplay game file {path} ({format_size(size)})")
        results.append(CleanupResult(
            path=str(path),
            size_bytes=size,
            deleted=False,
            reason="old_selfplay_reported",
        ))

    return results


def cleanup_large_noncanonical_game_dbs(
    ringrift_path: str,
    *,
    dry_run: bool = False,
    min_size_mb: int = 256,
) -> list[CleanupResult]:
    """Report large non-canonical SQLite DBs under ai-service/data/games without deleting them."""
    results: list[CleanupResult] = []
    games_dir = Path(ringrift_path) / "ai-service" / "data" / "games"
    if not games_dir.exists():
        return results

    patterns = [
        "selfplay*.db",
        "self_play*.db",
        "*selfplay*.db",
    ]
    min_size = int(min_size_mb) * 1024 * 1024

    seen: set[Path] = set()
    for pattern in patterns:
        for filepath in games_dir.glob(pattern):
            path = filepath
            if path in seen:
                continue
            seen.add(path)

            name = path.name
            if name.startswith("canonical_"):
                continue
            try:
                size = path.stat().st_size
            except (OSError, PermissionError):
                continue
            if size < min_size:
                continue

            # Measure the DB plus common SQLite sidecars without modifying or deleting any of them.
            sidecars = [path, path.with_name(f"{name}-wal"), path.with_name(f"{name}-shm")]
            total_size = 0
            found_any = False
            for candidate in sidecars:
                try:
                    if not candidate.exists():
                        continue
                    total_size += candidate.stat().st_size
                    found_any = True
                except (OSError, PermissionError):
                    continue

            if found_any:
                print(
                    f"  [REPORT ONLY] Keeping large non-canonical game DB {path} "
                    f"({format_size(total_size)})"
                )
                results.append(
                    CleanupResult(
                        path=str(path),
                        size_bytes=total_size,
                        deleted=False,
                        reason="large_noncanonical_game_db_reported",
                    )
                )

    return results


def _dir_size_bytes(path: Path) -> int:
    """Best-effort directory size (bytes) for reporting cleanup impact."""
    try:
        result = subprocess.run(
            ["du", "-sk", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0 and (result.stdout or "").strip():
            kb = int((result.stdout or "").strip().split()[0])
            return kb * 1024
    except (subprocess.SubprocessError, subprocess.TimeoutExpired, ValueError, IndexError):
        pass

    total = 0
    try:
        for p in path.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except (OSError, PermissionError):
                continue
    except (OSError, PermissionError):
        return 0
    return total


def _get_game_ids_from_db(db_path: Path) -> set[str] | None:
    """Read game_ids strictly read-only without touching sidecars.

    Returns None when the database cannot be safely read (e.g. active -wal or
    -journal sidecar, 0-byte file, or SQLite/OS error) so callers never mistake
    an unread database for one with 0 games.
    """
    conn = None
    try:
        resolved = db_path.resolve()
        if resolved.stat().st_size == 0:
            return None
        if any(Path(f"{resolved}{suffix}").exists() for suffix in ("-wal", "-journal")):
            return None

        with open(resolved, "rb") as f:
            header = f.read(20)
        wal_mode = len(header) >= 20 and header[18:20] == b"\x02\x02"
        uri = resolved.as_uri()
        if wal_mode:
            conn = sqlite3.connect(f"{uri}?mode=ro&immutable=1", uri=True, timeout=5)
        else:
            conn = sqlite3.connect(f"{uri}?mode=ro", uri=True, timeout=5)
        conn.execute("PRAGMA query_only=ON")
        cur = conn.cursor()
        cur.execute("SELECT game_id FROM games")
        return {row[0] for row in cur.fetchall()}
    except (sqlite3.Error, OSError):
        return None
    finally:
        if conn is not None:
            conn.close()


def deduplicate_synced_databases(
    ringrift_path: str,
    *,
    dry_run: bool = False,
) -> list[CleanupResult]:
    """Report synced databases under synced/ without deleting any database."""
    results: list[CleanupResult] = []
    games_dir = Path(ringrift_path) / "ai-service" / "data" / "games"
    selfplay_db = games_dir / "selfplay.db"
    synced_dir = games_dir / "synced"

    if not synced_dir.exists() or not selfplay_db.exists():
        return results

    print("  Checking selfplay.db for existing games...")
    canonical_ids = _get_game_ids_from_db(selfplay_db)
    if canonical_ids is None:
        print("  Could not read selfplay.db (left untouched); reporting synced databases by size only")
    else:
        print(f"  Found {len(canonical_ids)} games in selfplay.db")

    for host_dir in synced_dir.iterdir():
        if not host_dir.is_dir():
            continue

        for db_file in host_dir.rglob("*.db"):
            try:
                size = db_file.stat().st_size
                if canonical_ids is None:
                    print(f"  [REPORT ONLY] Keeping synced DB {db_file} ({format_size(size)})")
                    results.append(CleanupResult(
                        path=str(db_file),
                        size_bytes=size,
                        deleted=False,
                        reason="synced_db_reported",
                    ))
                    continue

                db_ids = _get_game_ids_from_db(db_file)
                if db_ids is None:
                    print(f"  [REPORT ONLY] Keeping unreadable/active synced DB {db_file} ({format_size(size)})")
                    results.append(CleanupResult(
                        path=str(db_file),
                        size_bytes=size,
                        deleted=False,
                        reason="synced_db_unread_reported",
                    ))
                    continue

                if not db_ids:
                    continue

                overlap = db_ids & canonical_ids
                overlap_pct = len(overlap) / len(db_ids) * 100
                if overlap_pct >= 90:
                    print(
                        f"  [REPORT ONLY] Keeping synced DB {db_file} "
                        f"({format_size(size)}, {overlap_pct:.0f}% overlap)"
                    )
                    results.append(CleanupResult(
                        path=str(db_file),
                        size_bytes=size,
                        deleted=False,
                        reason=f"duplicate_db_{overlap_pct:.0f}%_overlap_reported",
                    ))
            except (OSError, PermissionError, sqlite3.Error):
                continue

    return results


def cleanup_old_synced_game_bundles(
    ringrift_path: str,
    *,
    keep_latest: int = 2,
    dry_run: bool = False,
) -> list[CleanupResult]:
    """Report synced game bundle directories under ai-service/data/games without deleting them."""
    results: list[CleanupResult] = []
    games_dir = Path(ringrift_path) / "ai-service" / "data" / "games"
    if not games_dir.exists():
        return results

    # Step 1: Report synced databases (read-only, never deletes)
    print("Inspecting synced databases (report only)...")
    results.extend(deduplicate_synced_databases(ringrift_path, dry_run=dry_run))

    # Step 2: Report synced/<host> directories without deleting them
    synced_dir = games_dir / "synced"
    if synced_dir.exists() and synced_dir.is_dir():
        for host_dir in list(synced_dir.iterdir()):
            if not host_dir.is_dir():
                continue
            try:
                size = _dir_size_bytes(host_dir)
                print(f"  [REPORT ONLY] Keeping synced directory {host_dir} ({format_size(size)})")
                results.append(CleanupResult(
                    path=str(host_dir),
                    size_bytes=size,
                    deleted=False,
                    reason="synced_dir_reported",
                ))
            except (OSError, PermissionError):
                continue

    # Step 3: Report older synced_* bundle directories without deleting them
    candidates = [
        p for p in games_dir.glob("synced_*")
        if p.is_dir()
    ]

    if not candidates:
        return results

    candidates.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    keep_latest = max(0, int(keep_latest))
    to_report = candidates[keep_latest:] if keep_latest else candidates

    for path in to_report:
        try:
            size = _dir_size_bytes(path)
            print(f"  [REPORT ONLY] Keeping synced bundle {path} ({format_size(size)})")
            results.append(
                CleanupResult(
                    path=str(path),
                    size_bytes=size,
                    deleted=False,
                    reason="synced_bundle_reported",
                )
            )
        except (OSError, PermissionError):
            continue

    return results


def cleanup_venv_cache(ringrift_path: str, dry_run: bool = False) -> list[CleanupResult]:
    """Clean up Python cache in venv."""
    results = []
    cache_dirs = [
        os.path.join(ringrift_path, "ai-service/venv/lib/python*/site-packages/*/__pycache__"),
        os.path.join(ringrift_path, "**/__pycache__"),
    ]

    for pattern in cache_dirs:
        for dirpath in glob.glob(pattern, recursive=True):
            try:
                path = Path(dirpath)
                if path.is_dir():
                    size = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
                    if not dry_run:
                        shutil.rmtree(path)
                    results.append(CleanupResult(
                        path=str(path),
                        size_bytes=size,
                        deleted=not dry_run,
                        reason="pycache"
                    ))
            except (OSError, PermissionError):
                continue

    return results


def cleanup_deprecated_data(ringrift_path: str, dry_run: bool = False) -> list[CleanupResult]:
    """Report deprecated data directories without deleting them."""
    results = []
    deprecated_dirs = [
        os.path.join(ringrift_path, "ai-service/data/deprecated*"),
        os.path.join(ringrift_path, "ai-service/data/selfplay_old*"),
        os.path.join(ringrift_path, "data"),  # Old location
    ]

    for pattern in deprecated_dirs:
        for dirpath in glob.glob(pattern):
            try:
                path = Path(dirpath)
                if path.is_dir():
                    size = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
                    print(f"  [REPORT ONLY] Keeping deprecated data dir {path} ({format_size(size)})")
                    results.append(CleanupResult(
                        path=str(path),
                        size_bytes=size,
                        deleted=False,
                        reason="deprecated_data_reported",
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
    free_gb = (total - used) / (1024 ** 3) if total > 0 else 0.0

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
    all_results.extend(cleanup_deprecated_data(ringrift_path, dry_run=dry_run))
    all_results.extend(cleanup_venv_cache(ringrift_path, dry_run=dry_run))

    # Use centralized thresholds for aggressive cleanup triggers
    if aggressive or percent > DISK_CRITICAL:
        print("Running aggressive cleanup (selfplay data)...")
        all_results.extend(cleanup_selfplay_data(
            ringrift_path,
            max_age_days=3 if percent > DISK_FATAL else 7,
            keep_min_gb=0.5 if percent > DISK_FATAL else 1.0,
            dry_run=dry_run
        ))
        # Prune large derived sync bundles that frequently dominate disk usage.
        all_results.extend(
            cleanup_old_synced_game_bundles(
                ringrift_path,
                keep_latest=2 if percent < DISK_FATAL else 1,
                dry_run=dry_run,
            )
        )
        # Last-resort protection for tiny disks: delete multi-GB non-canonical DBs
        # that can brick nodes (e.g. ai-service/data/games/selfplay.db).
        if force or percent > DISK_FATAL or free_gb < 2.0:
            all_results.extend(
                cleanup_large_noncanonical_game_dbs(
                    ringrift_path,
                    dry_run=dry_run,
                    min_size_mb=256 if free_gb < 2.0 else 512,
                )
            )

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

    # Log threshold source for debugging
    if HAS_THRESHOLDS:
        print("Using centralized thresholds from app.monitoring.thresholds")
    else:
        print("Using fallback thresholds (app.monitoring.thresholds not available)")

    result = run_cleanup(
        ringrift_path=args.ringrift_path,
        threshold=args.threshold,
        force=args.force,
        dry_run=args.dry_run,
        aggressive=args.aggressive,
    )

    # Exit with error if still over threshold after cleanup
    if result.get("new_percent", 0) > args.threshold and not args.dry_run:
        print("\nWARNING: Still above threshold after cleanup!")
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
