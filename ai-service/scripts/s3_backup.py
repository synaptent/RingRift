#!/usr/bin/env python3
"""Automated S3 backup script for RingRift AI models and training data.

Backs up:
- Best models (all configs)
- NNUE models
- Game databases (training data)
- Promotion history and state
- Elo leaderboards

Usage:
    python scripts/s3_backup.py                    # Full backup
    python scripts/s3_backup.py --models-only      # Models only
    python scripts/s3_backup.py --dry-run          # Show what would be backed up
    python scripts/s3_backup.py --restore data/games   # Restore to a new folder in data/restored_from_s3
"""

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing, suppress
from datetime import datetime
from pathlib import Path

# Configuration
S3_BUCKET = os.getenv("RINGRIFT_S3_BUCKET", "ringrift-models-20251214")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]
RESTORE_FOLDER = AI_SERVICE_ROOT / "data" / "restored_from_s3"

sys.path.insert(0, str(AI_SERVICE_ROOT))

from app.config.s3_switch import S3_SWITCH, s3_enabled
from app.utils.file_utils import atomic_write
from app.utils.sqlite_utils import (
    SQLITE_SIDECAR_SUFFIXES,
    has_nonempty_sqlite_journal,
    open_readonly_sqlite,
    sqlite_effective_mtime,
    write_sqlite_snapshot_file,
)

# Paths to back up
BACKUP_PATHS = {
    "models/best": AI_SERVICE_ROOT / "models",  # Best models
    "models/nnue": AI_SERVICE_ROOT / "models" / "nnue",  # NNUE models
    "data/games": AI_SERVICE_ROOT / "data" / "games",  # Game databases
    "data/state": AI_SERVICE_ROOT / "data",  # State files (promotion history, etc.)
}

# File patterns to include/exclude
INCLUDE_PATTERNS = {
    "models/best": ["ringrift_best_*.pth"],
    "models/nnue": ["*.pt"],
    # Include WAL and SHM files for complete database backup (Dec 2025 fix)
    "data/games": ["*.db", "*.db-wal", "*.db-shm"],
    "data/state": ["*.json"],
}

EXCLUDE_PATTERNS = ["*.tmp", "*.log", "__pycache__"]


def run_command(cmd: list[str], dry_run: bool = False) -> tuple[bool, str]:
    """Run a command and return success status and output."""
    if dry_run:
        print(f"  DRY RUN: {' '.join(cmd)}")
        return True, ""

    try:
        # Increased timeout: large databases (10GB+) need ~30 min at 50 Mbps
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        return result.returncode == 0, result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return False, "Command timed out"
    except Exception as e:
        return False, str(e)


def get_file_hash(filepath: Path) -> str:
    """Calculate MD5 hash of a file for change detection."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def list_s3_objects(prefix: str) -> dict[str, dict]:
    """List objects in S3 with metadata."""
    cmd = [
        "aws", "s3api", "list-objects-v2",
        "--bucket", S3_BUCKET,
        "--prefix", prefix,
        "--query", "Contents[].{Key: Key, Size: Size, ETag: ETag, LastModified: LastModified}",
        "--output", "json"
    ]
    success, output = run_command(cmd)
    if success and output.strip():
        try:
            objects = json.loads(output)
            return {obj["Key"]: obj for obj in (objects or [])}
        except json.JSONDecodeError:
            pass
    return {}


def _parse_s3_timestamp(value: object) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _sqlite_journal_header_bytes(db_path: Path) -> bytes | None:
    try:
        with open(db_path, "rb") as f:
            hdr = f.read(20)
    except OSError:
        return None
    if len(hdr) >= 20 and hdr[:16] == b"SQLite format 3\x00":
        return hdr[18:20]
    return None


def _is_wal_mode_db(db_path: Path) -> bool:
    return _sqlite_journal_header_bytes(db_path) == b"\x02\x02"


def _is_delete_mode_db(db_path: Path) -> bool:
    return _sqlite_journal_header_bytes(db_path) == b"\x01\x01"


def _iter_database_files(games_path: Path) -> list[tuple[Path, str]]:
    """Walk *games_path* following symlinked subdirectories while guarding cycles."""
    found: list[tuple[Path, str]] = []
    visited_dirs: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(games_path, followlinks=True):
        dir_p = Path(dirpath)
        try:
            st = dir_p.stat()
            dir_id = (st.st_dev, st.st_ino)
        except OSError:
            dirnames[:] = []
            continue
        if dir_id in visited_dirs:
            dirnames[:] = []
            continue
        visited_dirs.add(dir_id)

        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname == "__pycache__":
                continue
            sub_p = dir_p / dirname
            try:
                sub_st = sub_p.stat()
            except OSError:
                continue
            if (sub_st.st_dev, sub_st.st_ino) not in visited_dirs:
                kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if not filename.endswith(".db"):
                continue
            db_path = dir_p / filename
            if not db_path.is_file():
                continue
            rel = db_path.relative_to(games_path).as_posix()
            found.append((db_path, rel))

    found.sort(key=lambda item: item[1])
    return found


def _expected_db_backup_size(db_path: Path, needs_snapshot: bool) -> int:
    if not needs_snapshot:
        return db_path.stat().st_size
    with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
        page_count = conn.execute("PRAGMA page_count").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    logical_size = int(page_count) * int(page_size)
    return logical_size if logical_size > 0 else db_path.stat().st_size


def _sync_to_s3_with_status(
    local_path: Path,
    s3_prefix: str,
    include_patterns: list[str],
    dry_run: bool = False,
) -> tuple[int, int, int]:
    """Sync local directory to S3 and return ``(uploaded, deleted, failed)``."""
    if not local_path.exists():
        print(f"  Warning: {local_path} does not exist, skipping")
        return 0, 0, 0

    # Build aws s3 sync command with includes
    # NOTE: --delete intentionally omitted to prevent S3 data loss when
    # local files are cleaned up. S3 should be append-only backup.
    cmd = [
        "aws", "s3", "sync",
        str(local_path),
        f"s3://{S3_BUCKET}/{s3_prefix}/",
    ]

    # Add exclude patterns
    for pattern in EXCLUDE_PATTERNS:
        cmd.extend(["--exclude", pattern])

    # Add include patterns (after exclude to take precedence)
    for pattern in include_patterns:
        cmd.extend(["--include", pattern])

    # Exclude everything else
    cmd.extend(["--exclude", "*"])
    for pattern in include_patterns:
        cmd.extend(["--include", pattern])

    if dry_run:
        cmd.append("--dryrun")

    print(f"  Syncing {local_path} -> s3://{S3_BUCKET}/{s3_prefix}/")
    success, output = run_command(cmd)

    # Parse output to count files
    uploaded = output.count("upload:")
    deleted = output.count("delete:")

    if output.strip():
        for line in output.strip().split("\n")[:10]:  # Show first 10 lines
            print(f"    {line}")
        if output.count("\n") > 10:
            print(f"    ... and {output.count(chr(10)) - 10} more")

    return uploaded, deleted, (0 if success else 1)


def sync_to_s3(
    local_path: Path,
    s3_prefix: str,
    include_patterns: list[str],
    dry_run: bool = False
) -> tuple[int, int]:
    """Sync local directory to S3."""
    uploaded, deleted, _failed = _sync_to_s3_with_status(
        local_path, s3_prefix, include_patterns, dry_run
    )
    return uploaded, deleted


def backup_models(dry_run: bool = False) -> dict[str, int]:
    """Backup all models to S3."""
    print("\n=== Backing up Models ===")
    stats = {"uploaded": 0, "deleted": 0, "failed": 0}

    for s3_prefix, local_path in [
        ("models/best", AI_SERVICE_ROOT / "models"),
        ("models/nnue", AI_SERVICE_ROOT / "models" / "nnue"),
    ]:
        patterns = INCLUDE_PATTERNS.get(s3_prefix, ["*"])
        uploaded, deleted, failed = _sync_to_s3_with_status(
            local_path, s3_prefix, patterns, dry_run
        )
        stats["uploaded"] += uploaded
        stats["deleted"] += deleted
        stats["failed"] += failed

    return stats


def backup_databases(dry_run: bool = False) -> dict[str, int]:
    """Backup changed game databases to S3 using WAL-complete SQLite snapshots."""
    print("\n=== Backing up Game Databases ===")

    games_path = AI_SERVICE_ROOT / "data" / "games"
    if not games_path.exists():
        print(f"  No games directory found at {games_path}")
        return {"uploaded": 0, "deleted": 0, "failed": 0}

    remote_objects = list_s3_objects("data/games/")
    stats = {"uploaded": 0, "deleted": 0, "failed": 0}

    for db_path, rel in _iter_database_files(games_path):
        s3_key = f"data/games/{rel}"
        s3_uri = f"s3://{S3_BUCKET}/{s3_key}"
        needs_snapshot = has_nonempty_sqlite_journal(db_path) or _is_wal_mode_db(db_path)

        try:
            local_mtime = sqlite_effective_mtime(db_path)
            expected_size = _expected_db_backup_size(db_path, needs_snapshot)
        except (sqlite3.Error, OSError) as e:
            print(f"  Error inspecting {db_path.name} for S3 backup: {e}")
            stats["failed"] += 1
            continue

        remote = remote_objects.get(s3_key)
        if remote is not None and remote.get("Size") == expected_size:
            remote_ts = _parse_s3_timestamp(remote.get("LastModified"))
            if remote_ts is not None and remote_ts >= local_mtime:
                continue

        if dry_run:
            run_command(["aws", "s3", "cp", str(db_path), s3_uri, "--dryrun"], dry_run=True)
            continue

        if needs_snapshot:
            try:
                with tempfile.TemporaryDirectory(prefix="s3-backup-snap-") as tmp_dir:
                    snap_path = Path(tmp_dir) / db_path.name
                    write_sqlite_snapshot_file(db_path, snap_path)
                    success, output = run_command(["aws", "s3", "cp", str(snap_path), s3_uri])
            except (sqlite3.Error, OSError) as e:
                print(f"  Error snapshotting {db_path.name} for S3 backup: {e}")
                stats["failed"] += 1
                continue
        else:
            success, output = run_command(["aws", "s3", "cp", str(db_path), s3_uri])

        if success:
            stats["uploaded"] += 1
            if output.strip():
                print(f"    {output.strip().splitlines()[0]}")
        else:
            print(f"  Error uploading {db_path.name} to {s3_uri}: {output[:200]}")
            stats["failed"] += 1

    return stats


def backup_state(dry_run: bool = False) -> dict[str, int]:
    """Backup state files (promotion history, etc.)."""
    print("\n=== Backing up State Files ===")

    data_path = AI_SERVICE_ROOT / "data"
    if not data_path.exists():
        print(f"  No data directory found at {data_path}")
        return {"uploaded": 0, "deleted": 0, "failed": 0}

    uploaded, deleted, failed = _sync_to_s3_with_status(
        data_path,
        "data/state",
        ["*.json"],
        dry_run
    )

    return {"uploaded": uploaded, "deleted": deleted, "failed": failed}


def create_backup_manifest(dry_run: bool = False) -> None:
    """Create a manifest file with backup metadata."""
    manifest = {
        "timestamp": datetime.now().isoformat(),
        "bucket": S3_BUCKET,
        "paths_backed_up": list(BACKUP_PATHS.keys()),
        "machine": os.uname().nodename,
    }

    manifest_path = AI_SERVICE_ROOT / "data" / "backup_manifest.json"

    if not dry_run:
        with atomic_write(manifest_path, encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        # Upload manifest
        cmd = [
            "aws", "s3", "cp",
            str(manifest_path),
            f"s3://{S3_BUCKET}/manifests/backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        ]
        run_command(cmd)

    print(f"\n  Manifest created: {manifest}")


def _stale_s3_sidecar_excludes(s3_prefix: str, remote_objects: dict[str, dict]) -> list[str]:
    """Return relative paths of old S3 SQLite sidecars older than their .db object."""
    prefix_norm = s3_prefix.strip("/")
    prefix_with_slash = f"{prefix_norm}/" if prefix_norm else ""
    excludes: list[str] = []
    for key, obj in remote_objects.items():
        matched_suffix = next((s for s in SQLITE_SIDECAR_SUFFIXES if key.endswith(s)), None)
        if matched_suffix is None:
            continue
        base_key = key[: -len(matched_suffix)]
        if not base_key.endswith(".db"):
            continue
        base_obj = remote_objects.get(base_key)
        if base_obj is None:
            continue
        base_ts = _parse_s3_timestamp(base_obj.get("LastModified"))
        sidecar_ts = _parse_s3_timestamp(obj.get("LastModified"))
        if base_ts is not None and sidecar_ts is not None and base_ts > sidecar_ts:
            rel = key[len(prefix_with_slash) :] if key.startswith(prefix_with_slash) else key
            excludes.append(rel)
    excludes.sort()
    return excludes


def _prune_mismatched_restored_sidecars(local_path: Path) -> None:
    """Remove locally restored -wal/-shm sidecars beside standalone DELETE-mode DB copies."""
    if not local_path.exists():
        return
    for db_path in local_path.rglob("*.db"):
        if not db_path.is_file():
            continue
        if _is_delete_mode_db(db_path):
            for suffix in ("-wal", "-shm"):
                with suppress(OSError):
                    db_path.with_name(f"{db_path.name}{suffix}").unlink(missing_ok=True)


def restore_from_s3(
    s3_prefix: str,
    local_path: Path,
    dry_run: bool = False
) -> tuple[int, str]:
    """Restore files from S3 to local, leaving out stale SQLite sidecars."""
    prefix_norm = s3_prefix.strip("/")
    remote_objects = list_s3_objects(f"{prefix_norm}/" if prefix_norm else "")
    stale_excludes = _stale_s3_sidecar_excludes(prefix_norm, remote_objects)

    cmd = [
        "aws", "s3", "sync",
        f"s3://{S3_BUCKET}/{prefix_norm}/",
        str(local_path),
    ]
    for rel_sidecar in stale_excludes:
        cmd.extend(["--exclude", rel_sidecar])

    if dry_run:
        cmd.append("--dryrun")

    print(f"  Restoring s3://{S3_BUCKET}/{prefix_norm}/ -> {local_path}")
    _success, output = run_command(cmd)

    if not dry_run:
        _prune_mismatched_restored_sidecars(local_path)

    downloaded = output.count("download:")
    return downloaded, output


def main():
    parser = argparse.ArgumentParser(description="S3 backup for RingRift AI")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done")
    parser.add_argument("--models-only", action="store_true", help="Only backup models")
    parser.add_argument("--databases-only", action="store_true", help="Only backup databases")
    parser.add_argument("--restore", type=str, metavar="PREFIX", help="Restore from S3 to a new folder in data/restored_from_s3 (e.g., 'models/best')")
    args = parser.parse_args()

    print("RingRift S3 Backup")
    print(f"  Bucket: {S3_BUCKET}")
    print(f"  Region: {AWS_REGION}")
    print(f"  Mode: {'DRY RUN' if args.dry_run else 'LIVE'}")

    if not (s3_enabled() or args.dry_run):
        print(f"\nNothing done, as {S3_SWITCH} is off.")
        return 1

    if args.restore:
        # Restore mode
        print("\n=== Restoring from S3 ===")
        s3_prefix = args.restore

        # Not over the files in use, as a database there may have games that this one lacks
        started = datetime.now().strftime("%Y%m%d_%H%M%S")
        local_path = RESTORE_FOLDER / started / s3_prefix.strip("/")
        if not local_path.resolve().is_relative_to(RESTORE_FOLDER.resolve()):
            print(f"  Not a prefix: {s3_prefix}")
            return 1

        downloaded, _output = restore_from_s3(s3_prefix, local_path, args.dry_run)
        print(f"\n  Downloaded: {downloaded} files")
        return 0

    # Backup mode
    total_stats = {"uploaded": 0, "deleted": 0, "failed": 0}

    if args.models_only:
        stats = backup_models(args.dry_run)
        total_stats["uploaded"] += stats["uploaded"]
        total_stats["deleted"] += stats["deleted"]
        total_stats["failed"] += stats.get("failed", 0)
    elif args.databases_only:
        stats = backup_databases(args.dry_run)
        total_stats["uploaded"] += stats["uploaded"]
        total_stats["deleted"] += stats["deleted"]
        total_stats["failed"] += stats.get("failed", 0)
    else:
        # Full backup
        for backup_func in [backup_models, backup_databases, backup_state]:
            stats = backup_func(args.dry_run)
            total_stats["uploaded"] += stats["uploaded"]
            total_stats["deleted"] += stats["deleted"]
            total_stats["failed"] += stats.get("failed", 0)

        create_backup_manifest(args.dry_run)

    print("\n=== Backup Summary ===")
    print(f"  Files uploaded: {total_stats['uploaded']}")
    print(f"  Files deleted from S3: {total_stats['deleted']}")
    if total_stats["failed"]:
        print(f"  Failed operations: {total_stats['failed']}")

    if args.dry_run:
        print("\n  This was a DRY RUN. Run without --dry-run to perform backup.")

    return 1 if total_stats["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
