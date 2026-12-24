#!/usr/bin/env python3
"""Report normalized move coverage on closed replay databases.

A missing row can still be recoverable from a saved position. Coverage alone
cannot authorize removal, even for a file with zero normalized moves.

    python scripts/audit_and_cleanup_databases.py --scan --path data/games
    python scripts/audit_and_cleanup_databases.py --cleanup --dry-run --json

The legacy --cleanup flag without --dry-run exits 2 on a refused cleanup.
"""

import argparse
import json
import os
import sqlite3
import stat
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DatabaseAudit:
    """Counts refer to move rows only, without assessing replay validity."""

    path: str
    total_games: int
    games_with_moves: int
    total_moves: int
    games_without_moves: int
    percent_empty: float
    sources: dict[str, int]
    size_bytes: int
    recommendation: str
    error: str | None = None
    reason: str | None = None


def _closed_file(path: Path) -> os.stat_result:
    # A plain SQLite read-only open can still create WAL sidecars. Only
    # read the main file in isolation when no journal can hold newer data.
    # A second hard link could have a different journal name.
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise OSError("Expected a regular database with a single link")
    for ext in ("-wal", "-shm", "-journal"):
        try:
            Path(f"{path}{ext}").lstat()
        except FileNotFoundError:
            continue
        raise OSError("Expected a closed database without SQLite sidecars")
    return info


def audit_database(db_path: str) -> DatabaseAudit:
    """Read one stable file. Never infer that an unreadable game is disposable."""
    size = 0
    try:
        path = Path(db_path).resolve(strict=True)
        before = _closed_file(path)
        size = before.st_size
        reasons = []
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)) as conn:
            tables = {row[0].lower() for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "games" not in tables:
                raise sqlite3.DatabaseError("No games table")
            total = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
            if not total:
                reasons.append("No game rows")
            sources = {"unknown": total}
            if any(row[1].lower() == "source" for row in conn.execute("PRAGMA table_info(games)")):
                sources = dict(
                    conn.execute("SELECT COALESCE(NULLIF(source,''),'unknown'), COUNT(*) FROM games GROUP BY 1")
                )

            moves = covered = 0
            if "game_moves" not in tables:
                reasons.append("Missing game_moves table")
            else:
                if not any(row[1].lower() == "move_json" for row in conn.execute("PRAGMA table_info(game_moves)")):
                    reasons.append("Missing game_moves.move_json")
                moves = conn.execute("SELECT COUNT(*) FROM game_moves").fetchone()[0]
                # Count only matching parents. Unrelated or repeated moves
                # cannot compensate for a different game's missing rows.
                covered = conn.execute(
                    "SELECT COUNT(*) FROM games WHERE game_id IN (SELECT game_id FROM game_moves)"
                ).fetchone()[0]
            if covered < total:
                reasons.append("Missing move rows")
        after = _closed_file(path)
        if not os.path.samestat(before, after) or (size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OSError("Database changed during scan")
        return DatabaseAudit(
            path=db_path,
            total_games=total,
            games_with_moves=covered,
            total_moves=moves,
            games_without_moves=total - covered,
            percent_empty=(total - covered) * 100 / total if total else 0.0,
            sources=sources,
            size_bytes=size,
            recommendation="review" if reasons else "keep",
            reason=". ".join(reasons) or None,
        )
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        return DatabaseAudit(db_path, 0, 0, 0, 0, 0.0, {}, size, "skip", error=str(exc))


def cleanup_database(db_path: str, dry_run: bool = True) -> tuple[str, int]:
    """Compatibility entry point. Neither preview nor execute grants deletion."""
    audit = audit_database(db_path)
    if audit.error:
        return f"error: {audit.error}", 0
    if audit.reason:
        return f"review: {audit.reason}", 0
    return "keep", 0


def find_databases(root_path: str) -> list[str]:
    """Find all .db files under root_path."""
    databases = []
    for dirpath, _, filenames in os.walk(root_path):
        for filename in filenames:
            if filename.endswith(".db"):
                databases.append(os.path.join(dirpath, filename))
    return sorted(databases)


def format_size(size_bytes: int) -> str:
    """Format bytes as human-readable size."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f}{unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f}TB"


def main():
    parser = argparse.ArgumentParser(description="Audit move rows in closed game databases (read only)")
    parser.add_argument("--scan", action="store_true", help="Show move coverage (default)")
    parser.add_argument("--cleanup", action="store_true", help="Legacy option. Unsafe removals are refused")
    parser.add_argument("--dry-run", action="store_true", help="Preview review items")
    parser.add_argument("--path", default="data/games", help="Path to scan for databases")
    parser.add_argument("--json", action="store_true", help="Include JSON report")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = parser.parse_args()

    databases = find_databases(args.path)
    if not databases:
        print(f"No databases found in {args.path}")
        return 1

    results = [audit_database(path) for path in databases]
    print("Move rows only. Preserve snapshots and other replay evidence for recovery.")
    for audit in results:
        if args.verbose or audit.recommendation != "keep":
            print(f"{audit.recommendation.upper()} {audit.path}")
            if audit.error:
                print(f"   Error: {audit.error}")
                continue
            if audit.reason:
                print(f"   {audit.reason}")
            print(f"   Games with move rows: {audit.games_with_moves}/{audit.total_games}")
            print(f"   Size: {format_size(audit.size_bytes)}, Move rows: {audit.total_moves}")
            for source, count in sorted(audit.sources.items(), key=lambda x: -x[1])[:3]:
                print(f"   Source: {source}: {count}")

    total = sum(a.total_games for a in results)
    covered = sum(a.games_with_moves for a in results)
    size = sum(a.size_bytes for a in results)
    review = sum(a.recommendation == "review" for a in results)
    skipped = sum(a.recommendation == "skip" for a in results)
    print(f"Total databases: {len(results)}")
    print(f"Total games scanned: {total:,}")
    print(f"Games with move rows: {covered:,}")
    print(f"Games without move rows: {total - covered:,}")
    print(f"Total size: {format_size(size)}")
    print(f"Review: {review}, skipped: {skipped}")
    refused = args.cleanup and not args.dry_run and (review or skipped)
    if refused:
        print("Cleanup refused. Move row counts cannot establish that games may be discarded.", file=sys.stderr)

    if args.json:
        output = {
            "summary": {
                "total_databases": len(databases),
                "total_games": total,
                "games_with_moves": covered,
                "games_without_moves": total - covered,
                "total_size_bytes": size,
                "to_delete": 0,
                "to_filter": 0,
                "to_review": review,
                "skipped": skipped,
            },
            "databases": [
                {
                    "path": a.path,
                    "total_games": a.total_games,
                    "games_with_moves": a.games_with_moves,
                    "percent_empty": a.percent_empty,
                    "recommendation": a.recommendation,
                    "size_bytes": a.size_bytes,
                    "error": a.error,
                    "reason": a.reason,
                }
                for a in results
            ],
        }
        print("JSON OUTPUT:")
        print(json.dumps(output, indent=2))

    return 2 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
