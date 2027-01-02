#!/usr/bin/env python3
"""Check game databases for move data integrity.

Validates that game databases don't have corrupted move data that would
cause training data export or replay failures.

Jan 12, 2026: Created after hex8_4p corruption incident where PLACE_RING
moves had null 'to' fields causing 100% replay failures.

Usage:
    python scripts/check_database_integrity.py data/games/canonical_*.db
    python scripts/check_database_integrity.py --all
    python scripts/check_database_integrity.py --all --json
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import stat
import sys
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class IntegrityIssue:
    """Single integrity issue found in database."""

    game_id: str
    move_number: int
    issue_type: str
    description: str


@dataclass
class IntegrityReport:
    """Report of all integrity issues in a database."""

    db_path: str
    total_games: int
    total_moves: int
    issues: list[IntegrityIssue] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        """Return True if no issues found."""
        return len(self.issues) == 0

    @property
    def issue_count(self) -> int:
        """Return number of issues found."""
        return len(self.issues)


# Each check: issue type, description, and a query for the games, moves and move types it is about
CHECKS = [
    (
        "invalid_json",
        "{move_type} move is empty or no valid JSON",
        """
        SELECT game_id, move_number, move_type FROM game_moves
        WHERE move_json IS NULL OR NOT json_valid(move_json)
        """,
    ),
    (
        "null_to_field",
        "{move_type} move missing 'to' field",
        """
        SELECT game_id, move_number, move_type FROM game_moves
        WHERE lower(move_type) IN ('place_ring', 'move_stack')
        AND CASE WHEN json_valid(move_json) THEN json_extract(move_json, '$.to') IS NULL END
        """,
    ),
    (
        "negative_move_number",
        "Move has negative move_number: {move_number}",
        "SELECT game_id, move_number, move_type FROM game_moves WHERE move_number < 0",
    ),
    (
        "orphan_move",
        "Move references non-existent game",
        """
        SELECT m.game_id, m.move_number, m.move_type
        FROM game_moves m LEFT JOIN games g ON m.game_id = g.game_id
        WHERE g.game_id IS NULL
        LIMIT 100
        """,
    ),
]


def _is_sqlite_cantopen(err: sqlite3.OperationalError) -> bool:
    """Return True when err represents SQLITE_CANTOPEN (including Python 3.10)."""
    cantopen = getattr(sqlite3, "SQLITE_CANTOPEN", None)
    code = getattr(err, "sqlite_errorcode", None)
    if cantopen is not None and code is not None:
        return (code & 0xFF) == cantopen
    return "unable to open database file" in str(err).lower()


def _has_sqlite_sidecar(path: Path) -> bool:
    """Return True if a -wal or -journal sidecar exists beside path or its symlink target."""
    bases = [path]
    if os.path.islink(path):
        try:
            resolved = path.resolve()
        except OSError:
            resolved = None
        if resolved is not None and resolved != path:
            bases.append(resolved)
    return any(
        os.path.lexists(f"{base}{suffix}")
        for base in bases
        for suffix in ("-wal", "-journal")
    )


def check_database_integrity(db_path: str) -> IntegrityReport:
    """Run all integrity checks on a database.

    Args:
        db_path: Path to SQLite database file

    Returns:
        IntegrityReport with all issues found
    """
    path = Path(db_path)
    issues: list[IntegrityIssue] = []
    counts = {"games": 0, "game_moves": 0}

    def could_not_check(what: str, error: sqlite3.Error | OSError) -> None:
        # A check that didn't run has found nothing out, so the database isn't clean
        issues.append(IntegrityIssue("N/A", 0, "check_failed", f"{what}: {error}"))

    # The file can disappear between discovery and opening. Never create a
    # replacement, never open a 0-byte file (which deletes a pending -wal even
    # under mode=ro), and report an open failure just like a failed query.
    try:
        file_stat = path.stat()
        if not stat.S_ISREG(file_stat.st_mode):
            issues.append(IntegrityIssue("N/A", 0, "check_failed", f"Not a regular file: {db_path}"))
            return IntegrityReport(db_path, 0, 0, issues)
        if file_stat.st_size == 0:
            issues.append(IntegrityIssue("N/A", 0, "check_failed", f"Empty database file: {db_path}"))
            return IntegrityReport(db_path, 0, 0, issues)
        uri = path.absolute().as_uri()
        connection = sqlite3.connect(uri + "?mode=ro", uri=True)
        try:
            connection.execute("PRAGMA schema_version").fetchone()
        except sqlite3.OperationalError as err:
            connection.close()
            if not _is_sqlite_cantopen(err) or _has_sqlite_sidecar(path):
                raise
            # Closed WAL-mode DBs without -wal raise SQLITE_CANTOPEN under mode=ro on macOS.
            connection = sqlite3.connect(uri + "?mode=rw", uri=True)
            try:
                connection.execute("PRAGMA query_only=ON")
                connection.execute("PRAGMA schema_version").fetchone()
            except BaseException:
                connection.close()
                raise
        except BaseException:
            connection.close()
            raise
    except (FileNotFoundError, NotADirectoryError):
        issues.append(IntegrityIssue("N/A", 0, "file_not_found", f"Database file not found: {db_path}"))
        return IntegrityReport(db_path, 0, 0, issues)
    except (OSError, sqlite3.Error) as error:
        could_not_check("Couldn't open database", error)
        return IntegrityReport(db_path, 0, 0, issues)

    with closing(connection) as conn:
        for table in counts:
            try:
                counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except sqlite3.Error as e:
                could_not_check(f"Couldn't count {table}", e)

        for issue_type, description, query in CHECKS:
            try:
                for game_id, move_number, move_type in conn.execute(query):
                    issues.append(IntegrityIssue(
                        game_id=str(game_id),
                        move_number=move_number,
                        issue_type=issue_type,
                        description=description.format(move_number=move_number, move_type=move_type),
                    ))
            except sqlite3.Error as e:
                could_not_check(f"Couldn't check for {issue_type}", e)

    return IntegrityReport(
        db_path=db_path,
        total_games=counts["games"],
        total_moves=counts["game_moves"],
        issues=issues,
    )


def find_all_databases(base_dir: str = "data/games") -> list[str]:
    """Find all .db files in the data directory."""
    base = Path(base_dir)
    if not base.exists():
        return []
    return sorted(str(p) for p in base.glob("**/*.db") if not p.is_dir())


def print_report(report: IntegrityReport, verbose: bool = False) -> None:
    """Print integrity report to stdout."""
    status = "✓ CLEAN" if report.is_clean else f"✗ {report.issue_count} ISSUES"
    print(f"\n{report.db_path}")
    print(f"  Games: {report.total_games}, Moves: {report.total_moves}")
    print(f"  Status: {status}")

    if not report.is_clean:
        # Group by issue type
        by_type: dict[str, list[IntegrityIssue]] = {}
        for issue in report.issues:
            by_type.setdefault(issue.issue_type, []).append(issue)

        for issue_type, type_issues in by_type.items():
            print(f"    {issue_type}: {len(type_issues)} occurrences")
            if verbose:
                for issue in type_issues[:5]:
                    print(f"      - Game {issue.game_id}, move {issue.move_number}: {issue.description}")
                if len(type_issues) > 5:
                    print(f"      ... and {len(type_issues) - 5} more")


def main():
    parser = argparse.ArgumentParser(
        description="Check game databases for move data integrity"
    )
    parser.add_argument(
        "databases",
        nargs="*",
        help="Database files or patterns containing '*'. Each pattern must match at least one file.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Check all databases in data/games/ instead of naming individual databases",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show detailed issue information",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )

    args = parser.parse_args()
    if args.all and args.databases:
        parser.error("--all cannot be combined with named databases or patterns")

    # Collect databases to check
    db_paths: list[str] = []
    if args.all:
        db_paths = find_all_databases()
    elif args.databases:
        for pattern in args.databases:
            path = Path(pattern)
            if "*" not in pattern:
                db_paths.append(pattern)
                continue
            # Path.glob requires a relative pattern. Keep an unmatched request
            # in the report even when other inputs were found and passed.
            base = Path(path.anchor)
            matches = sorted(
                str(p) for p in base.glob(str(path.relative_to(base))) if not p.is_dir()
            )
            db_paths.extend(matches or [pattern])
    else:
        parser.print_help()
        sys.exit(1)

    if not db_paths:
        if args.json:
            print(
                json.dumps(
                    {
                        "databases": [],
                        "summary": {
                            "total_databases": 0,
                            "clean": 0,
                            "with_issues": 0,
                            "total_issues": 0,
                        },
                    },
                    indent=2,
                )
            )
        else:
            print("No databases found to check")
        sys.exit(1)

    # Check each database
    reports: list[IntegrityReport] = []
    for db_path in db_paths:
        report = check_database_integrity(db_path)
        reports.append(report)

    # Output results
    if args.json:
        output = {
            "databases": [
                {
                    "path": r.db_path,
                    "games": r.total_games,
                    "moves": r.total_moves,
                    "issues": [
                        {
                            "game_id": i.game_id,
                            "move_number": i.move_number,
                            "type": i.issue_type,
                            "description": i.description,
                        }
                        for i in r.issues
                    ],
                }
                for r in reports
            ],
            "summary": {
                "total_databases": len(reports),
                "clean": sum(1 for r in reports if r.is_clean),
                "with_issues": sum(1 for r in reports if not r.is_clean),
                "total_issues": sum(r.issue_count for r in reports),
            },
        }
        print(json.dumps(output, indent=2))
    else:
        print("=" * 60)
        print("DATABASE INTEGRITY CHECK")
        print("=" * 60)

        for report in reports:
            print_report(report, verbose=args.verbose)

        # Summary
        clean = sum(1 for r in reports if r.is_clean)
        with_issues = len(reports) - clean
        total_issues = sum(r.issue_count for r in reports)

        print("\n" + "=" * 60)
        print(f"SUMMARY: {len(reports)} databases checked")
        print(f"  Clean: {clean}")
        print(f"  With issues: {with_issues}")
        print(f"  Total issues: {total_issues}")
        print("=" * 60)

    # Exit with error code if issues found
    if any(not r.is_clean for r in reports):
        sys.exit(1)


if __name__ == "__main__":
    main()
