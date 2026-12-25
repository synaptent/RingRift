#!/usr/bin/env python3
"""Cluster-wide cleanup of orphan games (games without move data).

For local and downloaded SQLite files, only completed games claiming moves
without any recorded play are candidates. Short games with moves are kept.
Files are not compacted. Every removed record is saved beside its database first.

Games can be removed only on the computer that holds the database. The cluster,
S3 and the OWC drive can only be previewed: a node may still have an older script
that saves nothing, and a cleaned copy could overwrite games saved meanwhile.

January 2026: Created as part of data integrity enforcement initiative.

Usage:
    # Preview what would be cleaned (recommended first step)
    python scripts/cluster_cleanup_orphan_games.py --dry-run

    # Preview one location (local, cluster, s3 or owc)
    python scripts/cluster_cleanup_orphan_games.py --location s3

    # Clean the databases on this computer
    python scripts/cluster_cleanup_orphan_games.py --execute --location local

Locations:
    - local: Local databases in data/games/
    - cluster: All cluster nodes (Lambda, Vast.ai, RunPod, Nebius, Vultr)
    - s3: AWS S3 bucket ringrift-training-data
    - owc: OWC external drive on mac-studio

Requirements:
    - SSH keys configured for cluster access
    - AWS credentials for S3 access (optional)
    - SSH access to mac-studio for OWC drive (optional)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import posixpath
import shlex
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.cleanup_games_without_moves import cleanup_orphan_games

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("cluster_cleanup")


# S3 bucket and prefix for game databases
S3_BUCKET = "ringrift-training-data"
S3_PREFIX = "games/"

# OWC drive configuration on mac-studio
OWC_HOST = "mac-studio"
OWC_PATH = "/Volumes/RingRift-Data/selfplay_repository"

# Node path mappings by provider
NODE_PATH_MAPPINGS = {
    "runpod": "/workspace/ringrift/ai-service",
    "vast": "~/ringrift/ai-service",
    "nebius": "~/ringrift/ai-service",
    "vultr": "/root/ringrift/ai-service",
    "hetzner": "/root/ringrift/ai-service",
    "lambda": "~/ringrift/ai-service",
}


@dataclass
class CleanupStats:
    """Statistics for cleanup operation."""

    location: str = ""
    databases_processed: int = 0
    orphans_found: int = 0
    orphans_removed: int = 0
    games_preserved: int = 0
    errors: list[str] = field(default_factory=list)
    dry_run: bool = True


def get_cluster_nodes() -> list[dict]:
    """Get cluster node configurations from distributed_hosts.yaml."""
    try:
        import yaml
        config_path = Path(__file__).parent.parent / "config" / "distributed_hosts.yaml"
        if not config_path.exists():
            logger.warning("distributed_hosts.yaml not found")
            return []

        with open(config_path) as f:
            config = yaml.safe_load(f)

        nodes = []
        # Note: YAML uses "hosts:" key, not "nodes:"
        hosts = config.get("hosts", {})
        if not hosts:
            logger.warning("No 'hosts' key found in distributed_hosts.yaml")
            return []

        for node_id, node_config in hosts.items():
            # Accept both "active" and "ready" status
            status = node_config.get("status", "")
            if status not in ("active", "ready"):
                continue
            # Skip local/coordinator nodes
            if node_id in ("local-mac", "mac-studio", "macbook-pro-3", "macbook-pro-4"):
                continue
            # Skip proxy-only nodes
            if node_config.get("role") == "proxy":
                continue

            # Determine path based on provider
            path = None
            for prefix, default_path in NODE_PATH_MAPPINGS.items():
                if node_id.startswith(prefix):
                    path = node_config.get("ringrift_path", default_path)
                    break

            if path:
                nodes.append({
                    "id": node_id,
                    "ssh_host": node_config.get("ssh_host") or node_config.get("tailscale_ip"),
                    "ssh_port": node_config.get("ssh_port", 22),
                    "ssh_user": node_config.get("ssh_user", "root"),
                    "path": path,
                })

        logger.info(f"Found {len(nodes)} cluster nodes")
        return nodes
    except Exception as e:
        logger.error(f"Error loading cluster config: {e}")
        return []


def find_local_databases(base_dir: Path) -> list[Path]:
    """Find all game databases in the local data directory."""
    databases = []
    games_dir = base_dir / "data" / "games"
    if games_dir.exists():
        databases.extend(games_dir.glob("*.db"))
        databases.extend(games_dir.glob("**/*.db"))

    # Filter out non-game databases
    databases = [
        db for db in databases
        if "jsonl" not in db.name
        and "sync" not in db.name
        and "elo" not in db.name
        and "registry" not in db.name
    ]
    return list(set(databases))


def _inspect(db_path: Path, dry_run: bool) -> tuple[int, int]:
    """Return candidates and the pre-cleanup total from the same transaction."""
    result = cleanup_orphan_games(db_path, dry_run=dry_run)
    if result.error is not None or result.total_games is None:
        raise sqlite3.DatabaseError(f"{db_path}: {result.error or 'missing game count'}")
    return len(result.orphan_games), result.total_games


def _count_copy(stats: CleanupStats, name: str, copy: Path) -> None:
    """Preview a downloaded copy."""
    candidates, total = _inspect(copy, dry_run=True)
    if candidates:
        logger.info(f"  {name}: {candidates}/{total} orphans")
    stats.orphans_found += candidates
    stats.games_preserved += total - candidates
    stats.databases_processed += 1


def count_orphan_games(db_path: Path) -> tuple[int, int]:
    """Count candidates and all games without opening the database for writes."""
    return _inspect(db_path, dry_run=True)


def cleanup_database(db_path: Path, dry_run: bool = True) -> tuple[int, int]:
    """Return actual deletions and games that would survive cleanup."""
    candidates, total = _inspect(db_path, dry_run)
    return (0 if dry_run else candidates), total - candidates


def cleanup_local(base_dir: Path, dry_run: bool = True) -> CleanupStats:
    """Clean up orphan games from local databases."""
    stats = CleanupStats(location="local", dry_run=dry_run)
    databases = find_local_databases(base_dir)
    logger.info(f"Found {len(databases)} local databases")

    for db_path in databases:
        try:
            candidates, total = _inspect(db_path, dry_run)
        except sqlite3.DatabaseError as exc:
            stats.errors.append(str(exc))
            continue

        if candidates:
            logger.info(f"  {db_path.name}: {candidates}/{total} orphans")
        stats.orphans_found += candidates
        if not dry_run:
            stats.orphans_removed += candidates
        stats.games_preserved += total - candidates
        stats.databases_processed += 1

    return stats


def _preview_only(dry_run: bool) -> None:
    if not dry_run:
        raise ValueError("Games can be removed only on the computer that holds the database")


async def cleanup_cluster_node(node: dict) -> CleanupStats:
    """Run a node's own preview via SSH. Its installed script may be an older one."""
    stats = CleanupStats(location=node["id"])

    ssh_host = node["ssh_host"]
    ssh_port = node["ssh_port"]
    ssh_user = node["ssh_user"]
    remote_path = node["path"]

    # Construct SSH command
    ssh_cmd = ["ssh", "-p", str(ssh_port), "-o", "ConnectTimeout=10",
               "-o", "StrictHostKeyChecking=no", f"{ssh_user}@{ssh_host}"]

    remote_cmd = f"cd {remote_path} && python scripts/cleanup_games_without_moves.py --dry-run"

    try:
        result = await asyncio.to_thread(
            subprocess.run,
            ssh_cmd + [remote_cmd],
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout
        )

        if result.returncode == 0:
            logger.info(f"  {node['id']}: preview completed")
            stats.databases_processed = 1
        else:
            stats.errors.append(f"SSH failed: {result.stderr[:100]}")
            logger.warning(f"  {node['id']}: SSH failed - {result.stderr[:50]}")

    except subprocess.TimeoutExpired:
        stats.errors.append("SSH timeout")
        logger.warning(f"  {node['id']}: SSH timeout")
    except Exception as e:
        stats.errors.append(str(e))
        logger.warning(f"  {node['id']}: Error - {e}")

    return stats


async def cleanup_cluster(dry_run: bool = True) -> CleanupStats:
    """Preview orphan games on all cluster nodes."""
    _preview_only(dry_run)
    total_stats = CleanupStats(location="cluster")

    nodes = get_cluster_nodes()
    logger.info(f"Found {len(nodes)} cluster nodes")

    if not nodes:
        total_stats.errors.append("No cluster nodes found")
        return total_stats

    tasks = [cleanup_cluster_node(node) for node in nodes]
    results = await asyncio.gather(*tasks)

    for result in results:
        total_stats.databases_processed += result.databases_processed
        total_stats.orphans_found += result.orphans_found
        total_stats.games_preserved += result.games_preserved
        total_stats.errors.extend(result.errors)

    return total_stats


def cleanup_s3(dry_run: bool = True) -> CleanupStats:
    """Count orphan games in copies of the S3 databases. Never changes the bucket."""
    _preview_only(dry_run)
    stats = CleanupStats(location="s3")

    try:
        import boto3
        s3 = boto3.client("s3")
        response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=S3_PREFIX)
        db_objects = [obj for obj in response.get("Contents", []) if obj["Key"].endswith(".db")]
        logger.info(f"Found {len(db_objects)} databases in S3")

        for obj in db_objects:
            key = obj["Key"]
            try:
                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_path = Path(temp_dir) / "copy.db"
                    s3.download_file(S3_BUCKET, key, str(temp_path))
                    if temp_path.stat().st_size != obj["Size"]:
                        raise RuntimeError(f"download size mismatch: expected {obj['Size']}, got {temp_path.stat().st_size}")
                    _count_copy(stats, f"s3://{S3_BUCKET}/{key}", temp_path)
            except Exception as e:  # noqa: BLE001
                stats.errors.append(f"{key}: {e}")
                logger.warning(f"  Error processing {key}: {e}")

    except ImportError:
        stats.errors.append("boto3 not installed - skipping S3")
        logger.warning("boto3 not installed - skipping S3 cleanup")
    except Exception as e:  # noqa: BLE001
        stats.errors.append(str(e))
        logger.error(f"S3 error: {e}")

    return stats


def cleanup_owc(dry_run: bool = True) -> CleanupStats:
    """Count orphan games in copies of the OWC databases. Never changes the drive."""
    _preview_only(dry_run)
    stats = CleanupStats(location="owc")
    ssh_cmd = ["ssh", "-o", "ConnectTimeout=10", f"armand@{OWC_HOST}"]
    find_cmd = f"find {shlex.quote(OWC_PATH)} -name '*.db' -type f 2>/dev/null"
    size_py = (
        "import os,sys; p=sys.argv[1]; "
        "print(*(os.path.getsize(p+s) if os.path.exists(p+s) else 0 for s in ('','-wal','-journal')))"
    )

    try:
        result = subprocess.run([*ssh_cmd, find_cmd], capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            stats.errors.append(f"SSH to {OWC_HOST} failed")
            logger.warning(f"Cannot reach OWC drive on {OWC_HOST}")
            return stats

        db_paths = [p for p in result.stdout.splitlines() if p.strip()]
        logger.info(f"Found {len(db_paths)} databases on OWC")

        for remote_path in db_paths:
            try:
                remote = shlex.quote(remote_path)
                probe = subprocess.run(
                    [*ssh_cmd, f"python3 -c {shlex.quote(size_py)} {remote}"], capture_output=True, text=True, timeout=30
                )
                if probe.returncode != 0:
                    raise RuntimeError(f"cannot read the file size: {probe.stderr.strip() or probe.returncode}")
                size, wal, journal = map(int, probe.stdout.split())
                if wal or journal:
                    raise RuntimeError("the newest games may still be in a -wal or -journal file")

                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_path = Path(temp_dir) / "copy.db"
                    # Newer versions of scp take quotes in a remote name literally, older ones need them.
                    with open(temp_path, "wb") as f:
                        dl = subprocess.run([*ssh_cmd, f"cat {remote}"], stdout=f, stderr=subprocess.PIPE, timeout=120)
                    if dl.returncode != 0:
                        raise RuntimeError(f"download failed (rc={dl.returncode})")
                    if temp_path.stat().st_size != size:
                        raise RuntimeError(f"download size mismatch: expected {size}, got {temp_path.stat().st_size}")
                    _count_copy(stats, f"owc:{posixpath.basename(remote_path)}", temp_path)

            except subprocess.TimeoutExpired:
                stats.errors.append(f"{remote_path}: timeout")
            except (OSError, RuntimeError, ValueError, sqlite3.DatabaseError, subprocess.SubprocessError) as e:
                stats.errors.append(f"{remote_path}: {e}")

    except subprocess.TimeoutExpired:
        stats.errors.append("SSH timeout")
        logger.warning(f"SSH timeout to {OWC_HOST}")
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        stats.errors.append(str(e))
        logger.error(f"OWC error: {e}")

    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cluster-wide cleanup of orphan games",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be cleaned (default)",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Actually perform cleanup; needs --location local",
    )
    parser.add_argument(
        "--location",
        choices=["local", "cluster", "s3", "owc", "all"],
        default="all",
        help="Location to preview or clean (default: all)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output",
    )
    return parser


async def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.execute and args.location != "local":
        parser.error(
            "--execute works only with --location local. Other locations can only be previewed; "
            "to clean a node, update its scripts and run them there."
        )

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    dry_run = not args.execute

    if dry_run:
        logger.info("=== DRY RUN - No changes will be made ===")
    else:
        logger.info("=== EXECUTING CLEANUP - Changes will be made ===")

    base_dir = Path(__file__).parent.parent
    all_stats: list[CleanupStats] = []

    # Run cleanup for specified locations
    if args.location in ("local", "all"):
        logger.info("\n--- Local cleanup ---")
        stats = cleanup_local(base_dir, dry_run)
        all_stats.append(stats)

    if args.location in ("cluster", "all"):
        logger.info("\n--- Cluster cleanup ---")
        stats = await cleanup_cluster(dry_run)
        all_stats.append(stats)

    if args.location in ("s3", "all"):
        logger.info("\n--- S3 cleanup ---")
        stats = cleanup_s3(dry_run)
        all_stats.append(stats)

    if args.location in ("owc", "all"):
        logger.info("\n--- OWC cleanup ---")
        stats = cleanup_owc(dry_run)
        all_stats.append(stats)

    # Print summary
    print("\n" + "=" * 60)
    print("CLEANUP SUMMARY")
    print("=" * 60)

    total_orphans_found = 0
    total_orphans_removed = 0
    total_preserved = 0
    total_dbs = 0
    total_errors = 0

    for stats in all_stats:
        print(f"\n{stats.location.upper()}:")
        print(f"  Databases processed: {stats.databases_processed}")
        print(f"  Orphans found: {stats.orphans_found}")
        if not dry_run:
            print(f"  Orphans removed: {stats.orphans_removed}")
        print(f"  Games preserved: {stats.games_preserved}")
        if stats.errors:
            print(f"  Errors: {len(stats.errors)}")
            # Identify local files that need review. Remote exceptions may
            # contain service details or raw command output.
            if stats.location == "local":
                for error in stats.errors:
                    print(f"    {error!r}")

        total_orphans_found += stats.orphans_found
        total_orphans_removed += stats.orphans_removed
        total_preserved += stats.games_preserved
        total_dbs += stats.databases_processed
        total_errors += len(stats.errors)

    print("\n" + "-" * 60)
    print("TOTALS:")
    print(f"  Databases: {total_dbs}")
    print(f"  Orphans found: {total_orphans_found}")
    if not dry_run:
        print(f"  Orphans removed: {total_orphans_removed}")
    print(f"  Games preserved: {total_preserved}")
    print(f"  Errors: {total_errors}")

    if total_errors:
        if dry_run:
            print("Preview incomplete. Resolve the errors before cleanup.")
        else:
            print("Cleanup incomplete. Review the errors and any changes already made.")
        sys.exit(1)

    if dry_run and total_orphans_found > 0:
        print("\n" + "=" * 60)
        print("To clean the databases on this computer, run with --execute --location local")
        print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
