#!/usr/bin/env python3
"""
Cluster-wide database cleanup: find and delete databases with no valid move data.

This script understands ALL ways a RingRift database can have move data:
1. GameReplayDB with game_moves table
2. JSONL aggregated databases
3. Various database naming patterns

SAFEGUARDS:
- Never deletes canonical_*.db files unless --include-canonical is specified
- Creates backups before deletion
- Dry-run by default (use --execute to actually delete)
- Detailed audit log before any deletion
- Size limits: won't delete DBs > 1GB without --force-large
- Confirms before each cluster node deletion

Usage:
    # Scan locally (dry run)
    python scripts/cluster_db_cleanup.py --scan

    # Scan with details
    python scripts/cluster_db_cleanup.py --scan --verbose

    # Actually cleanup locally
    python scripts/cluster_db_cleanup.py --execute

    # Scan entire cluster
    python scripts/cluster_db_cleanup.py --cluster --scan

    # Cleanup entire cluster
    python scripts/cluster_db_cleanup.py --cluster --execute

    # Include canonical DBs in cleanup (DANGEROUS)
    python scripts/cluster_db_cleanup.py --execute --include-canonical

    # Generate JSON report
    python scripts/cluster_db_cleanup.py --scan --json report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import sqlite3
import sys
from contextlib import closing, suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Add ai-service to path
SCRIPT_DIR = Path(__file__).parent
AI_SERVICE_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from scripts.cleanup_games_without_moves import (
    _connect as _connect_replay_db,
    cleanup_orphan_games,
)

# Size threshold for "large" databases (1GB)
LARGE_DB_THRESHOLD = 1024 * 1024 * 1024

# Minimum game duration/moves for validity
MIN_MOVES_FOR_VALID = 5


@dataclass
class DatabaseInfo:
    """Comprehensive database audit information."""
    path: str
    size_bytes: int
    exists: bool = True
    error: Optional[str] = None

    # Structure
    has_games_table: bool = False
    has_game_moves_table: bool = False
    has_game_initial_state_table: bool = False
    has_game_state_snapshots_table: bool = False

    # Counts
    total_games: int = 0
    games_with_moves: int = 0
    games_without_moves: int = 0
    total_moves: int = 0

    # Metadata
    board_types: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    game_statuses: dict = field(default_factory=dict)

    # Computed
    percent_empty: float = 100.0
    is_canonical: bool = False
    is_jsonl: bool = False
    recommendation: str = "keep"

    def to_dict(self) -> dict:
        return asdict(self)


def _nonempty_sidecars(db_path: Path) -> list[str]:
    """Return names of any non-empty (or unstatable) -wal/-journal sidecars."""
    bases = [db_path]
    if db_path.is_symlink():
        bases.append(db_path.resolve())
    found: list[str] = []
    for base in bases:
        for suffix in ("-wal", "-journal"):
            sidecar = Path(f"{base}{suffix}")
            try:
                if sidecar.stat().st_size > 0 and sidecar.name not in found:
                    found.append(sidecar.name)
            except FileNotFoundError:
                continue
            except OSError:
                if sidecar.name not in found:
                    found.append(sidecar.name)
    return found


def audit_database(db_path: Path) -> DatabaseInfo:
    """
    Audit a database using the batch 6 safe rule (cleanup_orphan_games).

    A database is recommended for deletion only if it was read completely,
    has no -wal or -journal content, is a recognized RingRift layout, and
    either holds no games or every game meets the batch 6 orphan rule.
    """
    info = DatabaseInfo(
        path=str(db_path),
        size_bytes=0,
        is_canonical=db_path.name.startswith("canonical_"),
        is_jsonl="jsonl" in db_path.name.lower(),
    )

    if not db_path.exists():
        info.exists = False
        info.error = "File not found"
        info.recommendation = "skip"
        return info

    try:
        info.size_bytes = db_path.stat().st_size
    except OSError as e:
        info.error = f"Cannot stat: {e}"
        info.recommendation = "skip"
        return info

    sidecars = _nonempty_sidecars(db_path)
    if sidecars:
        info.error = f"Refused: non-empty sidecar present ({', '.join(sidecars)})"
        info.recommendation = "skip"
        return info

    if info.size_bytes == 0:
        info.error = "Empty file (0 bytes) — not a recognized RingRift layout"
        info.recommendation = "skip"
        return info

    orphan_result = cleanup_orphan_games(db_path, dry_run=True)
    if orphan_result.error is not None or orphan_result.total_games is None:
        info.error = orphan_result.error or "Incomplete read"
        info.recommendation = "skip"
        return info

    try:
        with closing(_connect_replay_db(db_path, dry_run=True)) as conn:
            cursor = conn.cursor()
            tables = {
                row[0].lower()
                for row in cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            info.has_games_table = "games" in tables
            info.has_game_moves_table = "game_moves" in tables
            info.has_game_initial_state_table = "game_initial_state" in tables
            info.has_game_state_snapshots_table = "game_state_snapshots" in tables

            info.total_games = cursor.execute("SELECT COUNT(*) FROM games").fetchone()[0]
            if info.total_games != orphan_result.total_games:
                info.error = "Database changed during inspection"
                info.recommendation = "skip"
                return info

            info.total_moves = cursor.execute("SELECT COUNT(*) FROM game_moves").fetchone()[0]
            info.games_with_moves = cursor.execute(
                "SELECT COUNT(*) FROM games g "
                "WHERE EXISTS (SELECT 1 FROM game_moves m WHERE m.game_id = g.game_id)"
            ).fetchone()[0]
            info.games_without_moves = max(0, info.total_games - info.games_with_moves)
            info.percent_empty = (
                (info.games_without_moves / info.total_games) * 100
                if info.total_games > 0
                else 100.0
            )

            for col, target in (
                ("board_type", info.board_types),
                ("source", info.sources),
                ("game_status", info.game_statuses),
            ):
                with suppress(sqlite3.OperationalError):
                    for key, count in cursor.execute(f"SELECT {col}, COUNT(*) FROM games GROUP BY {col}"):
                        target[key or "unknown"] = count
    except (sqlite3.Error, OSError) as e:
        info.error = f"SQLite error: {e}"
        info.recommendation = "skip"
        return info

    sidecars = _nonempty_sidecars(db_path)
    if sidecars:
        info.error = f"Refused: non-empty sidecar present ({', '.join(sidecars)})"
        info.recommendation = "skip"
        return info

    removable = orphan_result.games_deleted
    if info.total_games == 0:
        info.error = "Empty database (0 games) with recognized RingRift layout"
        info.recommendation = "delete"
    elif removable == info.total_games:
        info.error = f"{removable} removable orphan games (all games meet batch 6 rule)"
        info.recommendation = "delete"
    elif removable > 0:
        info.error = f"{removable} removable orphan games ({info.total_games - removable} games retained)"
        info.recommendation = "filter"
    else:
        info.recommendation = "keep"
        if info.games_without_moves > 0:
            info.error = (
                f"Kept: {info.games_without_moves} games without game_moves "
                "have recoverable play, inline moves, or are unfinished"
            )

    return info


def find_all_databases(base_paths: list[Path]) -> list[Path]:
    """Find all .db files under the given paths."""
    databases = []
    visited = set()

    for base in base_paths:
        if not base.exists():
            continue

        if base.is_file() and base.suffix == ".db":
            real = base.resolve()
            if real not in visited:
                visited.add(real)
                databases.append(base)
            continue

        for db_path in base.rglob("*.db"):
            real = db_path.resolve()
            if real not in visited:
                visited.add(real)
                databases.append(db_path)

    return sorted(databases)


def format_size(size_bytes: int) -> str:
    """Format bytes as human-readable size."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f}{unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f}PB"


def delete_database(db_path: Path, backup: bool = True) -> tuple[bool, str]:
    """
    Delete a database with optional backup.
    Refuses files with non-empty -wal or -journal sidecars and never unlinks them.
    Returns (success, message).
    """
    if not db_path.exists():
        return False, "File not found"

    sidecars = _nonempty_sidecars(db_path)
    if sidecars:
        return False, f"Refused: non-empty sidecar present ({', '.join(sidecars)})"

    try:
        if backup:
            backup_name = f"{db_path.name}.deleted_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            backup_path = db_path.parent / backup_name
            db_path.rename(backup_path)
            message = f"Moved to backup: {backup_name}"
        else:
            db_path.unlink()
            message = "Deleted"

        # Never delete -wal or -journal sidecars; only clean an orphan -shm.
        wal = Path(f"{db_path}-wal")
        shm = Path(f"{db_path}-shm")
        if shm.exists() and not wal.exists():
            shm.unlink()

        return True, message
    except OSError as e:
        return False, f"Error: {e}"


def cleanup_database(db_path: Path, dry_run: bool = True) -> tuple[str, int]:
    """
    Clean orphan games from a database (filter mode) using batch 6's safe rule.
    Returns (action, games_removed).
    """
    sidecars = _nonempty_sidecars(db_path)
    if sidecars:
        return f"error: non-empty sidecar present ({', '.join(sidecars)})", 0

    result = cleanup_orphan_games(db_path, dry_run=dry_run)
    if result.error:
        return f"error: {result.error}", 0
    return ("would_filter" if dry_run else "filtered"), result.games_deleted


def run_local_scan(
    paths: list[Path],
    verbose: bool = False,
    include_canonical: bool = False,
    force_large: bool = False,
    execute: bool = False,
    json_output: Optional[Path] = None,
) -> int:
    """
    Scan local databases and optionally clean up.
    Returns exit code.
    """
    databases = find_all_databases(paths)

    if not databases:
        logger.info("No databases found.")
        return 0

    logger.info(f"Found {len(databases)} databases to scan...")

    results = []
    to_delete = []
    to_filter = []
    skipped_canonical = []
    skipped_large = []

    total_games = 0
    total_with_moves = 0
    total_without_moves = 0
    total_size = 0

    for db_path in databases:
        info = audit_database(db_path)
        results.append(info)

        total_games += info.total_games
        total_with_moves += info.games_with_moves
        total_without_moves += info.games_without_moves
        total_size += info.size_bytes

        # Apply safeguards
        if info.recommendation in ["delete", "filter"]:
            if info.is_canonical and not include_canonical:
                skipped_canonical.append(info)
                continue
            if info.size_bytes > LARGE_DB_THRESHOLD and not force_large:
                skipped_large.append(info)
                continue

            if info.recommendation == "delete":
                to_delete.append(info)
            else:
                to_filter.append(info)

        # Print status
        if verbose or info.recommendation != "keep" or info.error:
            emoji = {"delete": "🗑️", "filter": "🧹", "keep": "✅", "skip": "⚠️"}.get(
                info.recommendation, "❓"
            )
            print(f"\n{emoji} {db_path.name}")
            print(f"   Size: {format_size(info.size_bytes)}")
            print(f"   Games: {info.games_with_moves}/{info.total_games} with moves ({info.percent_empty:.1f}% empty)")
            print(f"   Moves: {info.total_moves}")
            if info.board_types:
                print(f"   Board types: {info.board_types}")
            if info.sources:
                top_sources = dict(sorted(info.sources.items(), key=lambda x: -x[1])[:3])
                print(f"   Sources: {top_sources}")
            if info.error:
                print(f"   Issue: {info.error}")
            if info.is_canonical:
                print(f"   ⚠️  CANONICAL database - protected by default")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total databases: {len(databases)}")
    print(f"Total games: {total_games:,}")
    if total_games > 0:
        print(f"Games with moves: {total_with_moves:,} ({total_with_moves/total_games*100:.1f}%)")
    else:
        print("Games with moves: 0")
    print(f"Games without moves: {total_without_moves:,}")
    print(f"Total size: {format_size(total_size)}")
    print()
    print(f"To DELETE (>=90% empty): {len(to_delete)}")
    print(f"To FILTER (<90% empty): {len(to_filter)}")
    print(f"To KEEP: {len(databases) - len(to_delete) - len(to_filter) - len(skipped_canonical) - len(skipped_large)}")
    if skipped_canonical:
        print(f"SKIPPED (canonical, use --include-canonical): {len(skipped_canonical)}")
    if skipped_large:
        print(f"SKIPPED (>1GB, use --force-large): {len(skipped_large)}")

    # List what would be deleted
    if to_delete:
        print(f"\n{'=' * 60}")
        print(f"DATABASES TO DELETE ({len(to_delete)}):")
        print("=" * 60)
        for info in to_delete:
            print(f"  🗑️  {Path(info.path).name}: {info.total_games} games, {info.percent_empty:.1f}% empty, {format_size(info.size_bytes)}")
            if info.is_canonical:
                print(f"      ⚠️  CANONICAL - will be deleted!")

    if to_filter:
        print(f"\n{'=' * 60}")
        print(f"DATABASES TO FILTER ({len(to_filter)}):")
        print("=" * 60)
        for info in to_filter:
            print(f"  🧹 {Path(info.path).name}: {info.games_without_moves}/{info.total_games} games to remove")

    # Execute if requested
    if execute:
        if not to_delete and not to_filter:
            print("\nNo cleanup needed.")
            return 0

        print(f"\n{'=' * 60}")
        print("EXECUTING CLEANUP")
        print("=" * 60)

        deleted_count = 0
        filtered_count = 0

        for info in to_delete:
            success, message = delete_database(Path(info.path), backup=True)
            if success:
                deleted_count += 1
                print(f"  ✓ Deleted: {Path(info.path).name} - {message}")
            else:
                print(f"  ✗ Failed: {Path(info.path).name} - {message}")

        for info in to_filter:
            action, removed = cleanup_database(Path(info.path), dry_run=False)
            if "error" not in action:
                filtered_count += removed
                print(f"  ✓ Filtered: {Path(info.path).name} - removed {removed} games")
            else:
                print(f"  ✗ Failed: {Path(info.path).name} - {action}")

        print(f"\nCleanup complete: {deleted_count} databases deleted, {filtered_count} games filtered")
    else:
        print("\n[DRY RUN] Use --execute to actually perform cleanup")

    # JSON output
    if json_output:
        output = {
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_databases": len(databases),
                "total_games": total_games,
                "games_with_moves": total_with_moves,
                "games_without_moves": total_without_moves,
                "total_size_bytes": total_size,
                "to_delete": len(to_delete),
                "to_filter": len(to_filter),
                "skipped_canonical": len(skipped_canonical),
                "skipped_large": len(skipped_large),
            },
            "databases": [info.to_dict() for info in results],
        }
        with open(json_output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nJSON report written to: {json_output}")

    return 0


_REMOTE_AUDIT_SCRIPT = """\
import json, os, sqlite3, sys
from pathlib import Path
path, node = sys.argv[1], sys.argv[2]
info = {"path": path, "node": node, "read_complete": False, "has_sidecar": False}
try:
    info["size_bytes"] = os.path.getsize(path)
    sidecars = [s for s in ("-wal", "-journal") if os.path.exists(path + s) and os.path.getsize(path + s) > 0]
    if sidecars:
        info["has_sidecar"] = True
        info["error"] = "Non-empty sidecar present: " + ", ".join(sidecars)
    else:
        conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
        cur = conn.cursor()
        tables = {r[0].lower() for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"games", "game_moves"} <= tables:
            info["error"] = "Missing normalized games/game_moves tables"
        else:
            cols = {r[1].lower() for r in cur.execute("PRAGMA table_xinfo(game_moves)")}
            if not {"move_number", "move_json"} <= cols:
                info["error"] = "Unrecognized game_moves layout"
            else:
                info["total_games"] = cur.execute("SELECT COUNT(*) FROM games").fetchone()[0]
                info["total_moves"] = cur.execute("SELECT COUNT(*) FROM game_moves").fetchone()[0]
                info["games_with_moves"] = cur.execute("SELECT COUNT(DISTINCT game_id) FROM game_moves").fetchone()[0]
                info["read_complete"] = True
        conn.close()
except Exception as e:
    info["error"] = str(e)
print(json.dumps(info))
"""


def run_cluster_scan(
    verbose: bool = False,
    include_canonical: bool = False,
    force_large: bool = False,
    execute: bool = False,
    json_output: Optional[Path] = None,
) -> int:
    """
    Scan all cluster nodes for databases (report-only).
    Refuses --cluster --execute; run locally on each node after inspection.
    Returns exit code.
    """
    if execute:
        msg = (
            "Refusing --cluster --execute: remote deletion is disabled for safety; "
            "run cleanup locally on each node after inspection."
        )
        logger.error(msg)
        print(msg)
        return 1

    try:
        from app.config.cluster_config import get_cluster_nodes
        from app.core.ssh import get_ssh_client
    except ImportError as e:
        logger.error(f"Cannot import cluster modules: {e}")
        logger.error("Run with PYTHONPATH=. from ai-service directory")
        return 1

    nodes = get_cluster_nodes()
    active_nodes = [n for n in nodes.values() if n.status == "ready"]

    if not active_nodes:
        logger.warning("No active cluster nodes found in config")
        return 1

    logger.info(f"Scanning {len(active_nodes)} cluster nodes...")

    all_results = {}

    for node in active_nodes:
        logger.info(f"\nScanning {node.name}...")

        try:
            client = get_ssh_client(node.name)

            # Find all databases on remote node
            find_cmd = """
            find ~/ringrift/ai-service/data -name '*.db' -type f 2>/dev/null || true
            """
            result = client.run(find_cmd, timeout=60)

            if not result.stdout.strip():
                logger.info(f"  No databases found on {node.name}")
                continue

            db_paths = result.stdout.strip().split("\n")
            logger.info(f"  Found {len(db_paths)} databases on {node.name}")

            # Audit each database remotely (read-only, safely quoted)
            for remote_path in db_paths:
                remote_path = remote_path.strip()
                if not remote_path:
                    continue

                audit_cmd = (
                    f"python3 -c {shlex.quote(_REMOTE_AUDIT_SCRIPT)} "
                    f"{shlex.quote(remote_path)} {shlex.quote(node.name)}"
                )
                audit_result = client.run(audit_cmd, timeout=30)
                db_name = Path(remote_path).name

                db_info = None
                if audit_result.returncode == 0 and audit_result.stdout.strip():
                    with suppress(json.JSONDecodeError):
                        db_info = json.loads(audit_result.stdout.strip())
                if not isinstance(db_info, dict):
                    err = audit_result.stderr.strip() or (
                        f"audit failed (rc={audit_result.returncode})"
                        if audit_result.returncode != 0
                        else "Could not parse audit output"
                    )
                    db_info = {"path": remote_path, "node": node.name, "read_complete": False, "error": err}
                    logger.warning(f"    Audit failed for {remote_path}: {err}")

                error = db_info.get("error")
                read_complete = bool(db_info.get("read_complete"))
                has_sidecar = bool(db_info.get("has_sidecar"))

                if error or not read_complete or has_sidecar:
                    db_info["recommendation"] = "skip"
                    reason = error or ("non-empty sidecar" if has_sidecar else "incomplete read")
                    print(f"  ⚠️ {db_name}: kept ({reason})")
                else:
                    total = db_info.get("total_games", 0)
                    with_moves = db_info.get("games_with_moves", 0)
                    pct_empty = ((total - with_moves) / total) * 100 if total > 0 else 100.0
                    db_info["recommendation"] = "keep"
                    if verbose or total == 0 or pct_empty > 0:
                        emoji = "ℹ️" if total == 0 or pct_empty > 0 else "✅"
                        print(f"  {emoji} {db_name}: {with_moves}/{total} games with moves ({pct_empty:.1f}% without game_moves)")

                all_results[f"{node.name}:{remote_path}"] = db_info

        except Exception as e:
            logger.error(f"  Error scanning {node.name}: {e}")
            continue

    # Summary: never count unread, errored, or sidecar-protected databases as useless
    total_dbs = len(all_results)
    useless_dbs = sum(
        1
        for info in all_results.values()
        if info.get("read_complete")
        and not info.get("error")
        and not info.get("has_sidecar")
        and info.get("total_games", 0) == 0
    )

    print(f"\n{'=' * 60}")
    print("CLUSTER SUMMARY")
    print("=" * 60)
    print(f"Total databases scanned: {total_dbs}")
    print(f"Useless databases (100% empty): {useless_dbs}")

    if json_output:
        output = {
            "timestamp": datetime.now().isoformat(),
            "cluster_results": all_results,
        }
        with open(json_output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nJSON report written to: {json_output}")

    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Cluster-wide database cleanup with safeguards",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Safeguards:
  - Dry-run by default (use --execute to actually delete)
  - Canonical databases protected (use --include-canonical to include)
  - Large databases (>1GB) protected (use --force-large to include)
  - Backups created before deletion

Examples:
  python scripts/cluster_db_cleanup.py --scan                    # Local dry run
  python scripts/cluster_db_cleanup.py --scan --verbose          # Detailed local scan
  python scripts/cluster_db_cleanup.py --execute                 # Local cleanup
  python scripts/cluster_db_cleanup.py --cluster --scan          # Scan all nodes
  python scripts/cluster_db_cleanup.py --cluster --execute       # Cleanup all nodes
  python scripts/cluster_db_cleanup.py --execute --include-canonical  # Include canonical
""",
    )
    parser.add_argument("--scan", action="store_true", default=True,
                        help="Scan and report (default action)")
    parser.add_argument("--execute", action="store_true",
                        help="Actually perform cleanup (creates backups)")
    parser.add_argument("--cluster", action="store_true",
                        help="Scan/cleanup all cluster nodes via SSH")
    parser.add_argument("--path", type=str, default="data/games",
                        help="Local path to scan (default: data/games)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Show all databases, not just problematic ones")
    parser.add_argument("--include-canonical", action="store_true",
                        help="Include canonical_*.db files in cleanup (DANGEROUS)")
    parser.add_argument("--force-large", action="store_true",
                        help="Include databases >1GB in cleanup (DANGEROUS)")
    parser.add_argument("--json", type=str, metavar="PATH",
                        help="Write JSON report to file")

    args = parser.parse_args()

    json_output = Path(args.json) if args.json else None

    if args.cluster:
        return run_cluster_scan(
            verbose=args.verbose,
            include_canonical=args.include_canonical,
            force_large=args.force_large,
            execute=args.execute,
            json_output=json_output,
        )
    else:
        # Local scan paths
        paths = [
            Path(args.path),
            AI_SERVICE_DIR / "data" / "games",
            AI_SERVICE_DIR / "logs" / "cmaes",
            AI_SERVICE_DIR.parent / "data" / "games",
        ]
        return run_local_scan(
            paths=[p for p in paths if p.exists()],
            verbose=args.verbose,
            include_canonical=args.include_canonical,
            force_large=args.force_large,
            execute=args.execute,
            json_output=json_output,
        )


if __name__ == "__main__":
    sys.exit(main())
