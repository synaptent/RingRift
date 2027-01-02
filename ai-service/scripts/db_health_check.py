#!/usr/bin/env python3
"""Database Health Check Utility (report-only).

This script inspects SQLite databases for corruption and schema completeness
without changing, moving, quarantining, or deleting a database or its -wal file.
SQLite may create or update the -shm file beside a database that is in use.

Features:
- Read-only integrity checks on databases
- Schema validation
- Sidecar-aware handling of 0-byte main files with pending -wal/-journal data
- Health reporting (text or JSON)

Usage:
    # Check all databases
    python scripts/db_health_check.py

    # Check specific database
    python scripts/db_health_check.py --db data/games/selfplay.db

    # Output JSON report
    python scripts/db_health_check.py --json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.utils.paths import AI_SERVICE_ROOT, DATA_DIR
from scripts.lib.logging_config import setup_script_logging

logger = setup_script_logging("db_health_check")

_REFUSAL_MESSAGE = (
    "db_health_check.py is report-only; --repair and --quarantine are not supported. "
    "Databases are never modified, moved, quarantined, or deleted."
)

# Required tables for training databases
REQUIRED_TABLES = {
    "games",
    "game_moves",
    "game_players",
    "game_initial_state",
    "game_state_snapshots",
    "game_history_entries",
    "game_choices",
    "schema_metadata",
}


def _is_closed_wal(db_path: Path) -> bool:
    """Whether a WAL-mode database has no sidecar, so no program seems to have it open."""
    with open(db_path, "rb") as f:
        wal_mode = f.read(20)[18:] == b"\x02\x02"
    return wal_mode and not any(
        Path(f"{db_path.resolve()}{suffix}").exists() for suffix in ("-wal", "-journal")
    )


def _connect_readonly(db_path: Path, *, in_use: bool = False) -> sqlite3.Connection:
    """Open a SQLite database read-only without creating -wal/-shm sidecars on closed WAL files.

    immutable=1 ignores locks and the -wal file. What it reads is only valid if no
    program opened the database meanwhile, which check_database() verifies. With
    in_use, SQLite's locks are respected, and it may create the two sidecars.
    """
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    if not in_use and _is_closed_wal(db_path):
        uri += "&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")
    except BaseException:
        conn.close()
        raise
    return conn


def _file_state(db_path: Path) -> tuple[int, int, bool]:
    """What changes when a program opens or writes a closed database."""
    stat = db_path.stat()
    return stat.st_size, stat.st_mtime_ns, _is_closed_wal(db_path)


def _nonempty_sidecars(db_path: Path) -> list[str]:
    """Return non-empty WAL/journal sidecar suffixes present beside db_path or its target."""
    bases = [db_path]
    if db_path.is_symlink():
        try:
            resolved = db_path.resolve(strict=True)
        except (OSError, RuntimeError):
            resolved = None
        if resolved is not None and resolved != db_path:
            bases.append(resolved)
    found: list[str] = []
    for suffix in ("-wal", "-journal"):
        for base in bases:
            sidecar = Path(f"{base}{suffix}")
            try:
                if sidecar.exists() and sidecar.stat().st_size > 0:
                    found.append(suffix)
                    break
            except OSError:
                continue
    return found


class DBHealthChecker:
    """Read-only database health checker."""

    def __init__(self) -> None:
        self.results: dict[str, dict[str, Any]] = {}
        self.scan_errors: list[str] = []

    def check_integrity(self, db_path: Path, *, in_use: bool = False) -> tuple[bool, str]:
        """Run read-only SQLite integrity check."""
        conn: sqlite3.Connection | None = None
        try:
            conn = _connect_readonly(db_path, in_use=in_use)
            result = conn.execute("PRAGMA integrity_check").fetchone()

            if result and result[0] == "ok":
                return True, "OK"
            detail = result[0] if result else "unknown error"
            return False, f"Integrity check failed: {detail}"
        except sqlite3.DatabaseError as e:
            if "readonly" in str(e) and "-journal" in _nonempty_sidecars(db_path):
                return False, "Unfinished write in the -journal file; needs recovery, not checked"
            return False, f"Database error: {e}"
        except (sqlite3.Error, OSError) as e:
            return False, f"Error: {e}"
        finally:
            if conn is not None:
                conn.close()

    def check_schema(self, db_path: Path, *, in_use: bool = False) -> tuple[bool, list[str]]:
        """Check if database has required tables."""
        conn: sqlite3.Connection | None = None
        try:
            conn = _connect_readonly(db_path, in_use=in_use)
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            tables = {row[0] for row in cursor.fetchall()}

            missing = sorted(REQUIRED_TABLES - tables)
            if missing:
                return False, missing
            return True, []
        except (sqlite3.Error, OSError) as e:
            return False, [str(e)]
        finally:
            if conn is not None:
                conn.close()

    def get_game_count(self, db_path: Path, *, in_use: bool = False) -> int:
        """Get number of games in database."""
        conn: sqlite3.Connection | None = None
        try:
            conn = _connect_readonly(db_path, in_use=in_use)
            count = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
            return count
        except (sqlite3.Error, OSError):
            return -1
        finally:
            if conn is not None:
                conn.close()

    def get_db_size(self, db_path: Path) -> int:
        """Get database file size in bytes."""
        return db_path.stat().st_size if db_path.exists() else 0

    def check_database(
        self,
        db_path: Path,
        repair: bool = False,
        quarantine: bool = False,
    ) -> dict[str, Any]:
        """Perform read-only health check on a database."""
        if repair or quarantine:
            raise ValueError(_REFUSAL_MESSAGE)

        result: dict[str, Any] = {
            "path": str(db_path),
            "exists": False,
            "size_bytes": 0,
            "healthy": False,
            "integrity": None,
            "schema_valid": None,
            "missing_tables": [],
            "game_count": -1,
            "message": "",
        }

        try:
            db_path.stat()
        except FileNotFoundError:
            result["message"] = "File not found"
            return result
        except OSError as e:
            result["message"] = f"Error: {e}"
            return result

        result["exists"] = True

        # A program can open, move, or remove the database during the check.
        # A read that ignores locks may then report damage or a wrong count, so
        # look again with locks.
        try:
            result["size_bytes"] = self.get_db_size(db_path)

            if result["size_bytes"] == 0:
                if not db_path.exists():
                    result["message"] = "Gone during the check"
                    return result
                sidecars = _nonempty_sidecars(db_path)
                if sidecars:
                    sidecar_list = ", ".join(sidecars)
                    result["message"] = (
                        f"0-byte main file with non-empty {sidecar_list} sidecar "
                        "(active or uncheckpointed; left in place)"
                    )
                else:
                    result["message"] = "Empty file (0 bytes; left in place)"
                return result

            before = _file_state(db_path)
            checked = self._inspect(db_path)
            if _file_state(db_path) != before:
                checked = self._inspect(db_path, in_use=True)
        except FileNotFoundError:
            result["message"] = "Gone during the check"
            return result
        except OSError as e:
            result["message"] = f"Error: {e}"
            return result
        result.update(checked)
        return result

    def _inspect(self, db_path: Path, *, in_use: bool = False) -> dict[str, Any]:
        """Run all checks once."""
        result: dict[str, Any] = {"healthy": False, "message": ""}

        # Check integrity
        integrity_ok, integrity_msg = self.check_integrity(db_path, in_use=in_use)
        result["integrity"] = integrity_msg

        if not integrity_ok:
            result["message"] = integrity_msg
            return result

        # Check schema
        schema_ok, missing = self.check_schema(db_path, in_use=in_use)
        result["schema_valid"] = schema_ok
        result["missing_tables"] = missing

        # Get game count
        result["game_count"] = self.get_game_count(db_path, in_use=in_use)

        # Determine overall health
        result["healthy"] = integrity_ok and schema_ok and result["game_count"] >= 0

        if result["healthy"]:
            result["message"] = f"Healthy ({result['game_count']} games)"
        elif missing:
            result["message"] = f"Missing tables: {', '.join(missing)}"

        return result

    def check_all_databases(
        self,
        data_dir: Path | None = None,
        repair: bool = False,
        quarantine: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Check all databases in data directory (report-only)."""
        if repair or quarantine:
            raise ValueError(_REFUSAL_MESSAGE)

        if data_dir is None:
            data_dir = DATA_DIR

        results: dict[str, dict[str, Any]] = {}
        self.scan_errors = []

        def _on_walk_error(err: OSError) -> None:
            err_path = err.filename or str(data_dir)
            if isinstance(err, FileNotFoundError):
                msg = f"Gone during scan: {err_path}"
            else:
                msg = f"Could not scan {err_path}: {err}"
            logger.warning(f"  ✗ {msg}")
            self.scan_errors.append(msg)

        # Find all .db entries without stopping if a folder vanishes or cannot be read
        for root, dirnames, filenames in os.walk(data_dir, onerror=_on_walk_error):
            dirnames.sort()
            filenames.sort()
            root_path = Path(root)
            for name in (*dirnames, *filenames):
                if not name.endswith(".db"):
                    continue
                db_path = root_path / name

                # Skip WAL and journal files
                if "-wal" in db_path.name or "-shm" in db_path.name:
                    continue

                # Skip quarantine directories/files inside data_dir without matching parent paths above it
                if any("quarantine" in part.lower() for part in db_path.relative_to(data_dir).parts):
                    continue

                logger.info(f"Checking: {db_path}")
                result = self.check_database(db_path)
                results[str(db_path)] = result

                status = "✓" if result["healthy"] else "✗"
                logger.info(f"  {status} {result['message']}")

        self.results = results
        return results

    def generate_report(self) -> str:
        """Generate a summary report."""
        if not self.results and not self.scan_errors:
            return "No databases checked."

        lines = [
            "=" * 70,
            "DATABASE HEALTH CHECK REPORT",
            f"Generated: {datetime.now().isoformat()}",
            "=" * 70,
            "",
        ]

        healthy = sum(1 for r in self.results.values() if r["healthy"])
        total = len(self.results)

        lines.append(f"Summary: {healthy}/{total} databases healthy")
        lines.append("")

        if self.scan_errors:
            lines.append("SCAN WARNINGS:")
            for msg in self.scan_errors:
                lines.append(f"  ✗ {msg}")
            lines.append("")

        # Group by health status
        unhealthy = [(p, r) for p, r in self.results.items() if not r["healthy"]]
        if unhealthy:
            lines.append("UNHEALTHY DATABASES:")
            for path, result in unhealthy:
                lines.append(f"  ✗ {path}")
                lines.append(f"    {result['message']}")
            lines.append("")

        # List healthy databases
        lines.append("HEALTHY DATABASES:")
        for path, result in self.results.items():
            if result["healthy"]:
                size_mb = result["size_bytes"] / (1024 * 1024)
                lines.append(f"  ✓ {path} ({result['game_count']} games, {size_mb:.1f} MB)")

        return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Database Health Check Utility (report-only)"
    )
    parser.add_argument("--db", type=str, help="Check specific database")
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Unsupported (refused): db_health_check.py is report-only",
    )
    parser.add_argument(
        "--quarantine",
        action="store_true",
        help="Unsupported (refused): db_health_check.py is report-only",
    )
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument("--data-dir", type=str, help="Data directory to scan")
    args = parser.parse_args()

    if args.repair or args.quarantine:
        print(f"Error: {_REFUSAL_MESSAGE}", file=sys.stderr)
        sys.exit(2)

    if args.json:
        # Keep stdout pure JSON by sending progress logs to stderr.
        for candidate_logger in (logger, logging.getLogger()):
            for handler in candidate_logger.handlers:
                if isinstance(handler, logging.StreamHandler) and handler.stream is sys.stdout:
                    handler.setStream(sys.stderr)

    checker = DBHealthChecker()

    if args.db:
        db_path = Path(args.db)
        if not db_path.is_absolute():
            db_path = AI_SERVICE_ROOT / db_path
        result = checker.check_database(db_path)
        checker.results[str(db_path)] = result
    else:
        data_dir = Path(args.data_dir) if args.data_dir else None
        checker.check_all_databases(data_dir)

    if args.json:
        print(json.dumps(checker.results, indent=2, default=str))
    else:
        print(checker.generate_report())


if __name__ == "__main__":
    main()
