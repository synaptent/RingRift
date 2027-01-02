"""Database integrity checking and repair utilities.

This module provides consolidated functions for checking and repairing SQLite
databases across the RingRift cluster. Previously duplicated in:
- scripts/p2p_orchestrator.py
- scripts/unified_ai_loop.py

Usage:
    from app.db.integrity import (
        check_database_integrity,
        check_and_repair_databases,
        recover_corrupted_database,
    )

    # Check a single database
    is_healthy, error_msg = check_database_integrity(Path("games.db"))

    # Scan and repair all databases in a directory
    results = check_and_repair_databases(
        data_dir=Path("data/games"),
        auto_repair=True,
    )
"""
from __future__ import annotations

import contextlib
import math
import os
import sqlite3
import stat
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from app.utils.sqlite_utils import has_sqlite_sidecar, open_readonly_sqlite

# Default timeout for integrity checks (30 seconds)
# Can be overridden via environment variable
DEFAULT_INTEGRITY_CHECK_TIMEOUT = float(
    os.environ.get("RINGRIFT_INTEGRITY_CHECK_TIMEOUT", "30.0")
)


class DatabaseIntegrityError(Exception):
    """Base exception for database integrity issues."""
    pass


def _has_rollback_journal(db_path: Path) -> bool:
    """Return True when a SQLite rollback -journal sidecar is present."""
    if os.path.lexists(f"{db_path}-journal"):
        return True
    if os.path.islink(db_path):
        try:
            resolved = db_path.resolve()
        except OSError:
            return False
        return resolved != db_path and os.path.lexists(f"{resolved}-journal")
    return False


def _open_for_integrity_check(
    db_path: Path,
    *,
    timeout: float,
    allow_empty: bool = False,
) -> sqlite3.Connection:
    """Open a DB for integrity checking without creating missing files or deleting -wal.

    When a rollback -journal exists, SQLite must open mode=rw (never mode=rwc) so
    it can roll back an interrupted transaction instead of failing with SQLITE_READONLY.
    """
    if _has_rollback_journal(db_path):
        return sqlite3.connect(
            f"{db_path.resolve().as_uri()}?mode=rw",
            uri=True,
            timeout=timeout,
        )
    return open_readonly_sqlite(db_path, timeout=timeout, allow_empty=allow_empty)


def check_database_integrity(
    db_path: Path,
    timeout_seconds: float | None = None,
) -> tuple[bool, str]:
    """Check SQLite database integrity using PRAGMA integrity_check.

    Args:
        db_path: Path to the SQLite database file
        timeout_seconds: Maximum time for integrity check. Defaults to
            RINGRIFT_INTEGRITY_CHECK_TIMEOUT env var or 30 seconds.
            Set to 0 or negative for no timeout (not recommended for large DBs).

    Returns:
        Tuple of (is_healthy: bool, error_message: str or "ok")

    Note:
        For large databases, PRAGMA integrity_check can take minutes.
        This function uses subprocess to enforce the timeout reliably.
        If the check times out, it falls back to a quick header validation.
    """
    if timeout_seconds is None:
        timeout_seconds = DEFAULT_INTEGRITY_CHECK_TIMEOUT
    elif (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
    ):
        raise ValueError(
            f"timeout_seconds must be a finite number, got {timeout_seconds!r}"
        )

    db_path = Path(db_path)
    try:
        file_stat = db_path.stat()
    except FileNotFoundError:
        return False, f"file does not exist: {db_path}"
    except OSError as e:
        return False, f"check failed: {e}"
    if not stat.S_ISREG(file_stat.st_mode):
        return False, f"not a regular file: {db_path}"
    if file_stat.st_size == 0 and has_sqlite_sidecar(db_path):
        return False, f"empty database file with pending sidecar: {db_path}"

    # If timeout disabled, use direct connection (faster but can hang)
    if timeout_seconds <= 0:
        return _check_integrity_direct(db_path)

    # Use subprocess for reliable timeout enforcement. When a hot -journal
    # exists, open via URI mode=rw (never creating a missing file) so SQLite
    # can roll back an interrupted write instead of failing with SQLITE_READONLY.
    if _has_rollback_journal(db_path):
        cli_cmd = ["sqlite3", f"{db_path.resolve().as_uri()}?mode=rw", "PRAGMA integrity_check;"]
    else:
        cli_cmd = ["sqlite3", "-readonly", str(db_path), "PRAGMA integrity_check;"]

    try:
        result = subprocess.run(
            cli_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if result.returncode == 0:
            output = result.stdout.strip()
            if output == "ok":
                return True, "ok"
            else:
                return False, output or "unknown integrity error"
        else:
            error_msg = result.stderr.strip() or "sqlite3 command failed"
            if not has_sqlite_sidecar(db_path) and (
                result.returncode == 14
                or "unable to open database file" in error_msg.lower()
            ):
                # Closed WAL-mode DBs without sidecars fail under -readonly on macOS SQLite.
                return _check_integrity_with_interrupt(db_path, timeout_seconds)
            return False, error_msg
    except subprocess.TimeoutExpired:
        # Timeout - fall back to quick header check
        return _check_integrity_quick(db_path)
    except FileNotFoundError:
        # sqlite3 CLI not available, fall back to Python with interrupt
        return _check_integrity_with_interrupt(db_path, timeout_seconds)
    except OSError as e:
        # File system errors (permissions, disk full, etc.)
        return False, f"check failed: {e}"


def _check_integrity_direct(db_path: Path) -> tuple[bool, str]:
    """Direct integrity check without timeout (for small DBs or when timeout disabled)."""
    conn = None
    try:
        conn = _open_for_integrity_check(db_path, timeout=10.0, allow_empty=True)
        cursor = conn.cursor()
        cursor.execute("PRAGMA integrity_check")
        result = cursor.fetchone()
        if result and result[0] == "ok":
            return True, "ok"
        else:
            return False, result[0] if result else "unknown error"
    except sqlite3.DatabaseError as e:
        return False, str(e)
    except OSError as e:
        # File system errors (permissions, disk full, etc.)
        return False, f"check failed: {e}"
    finally:
        if conn is not None:
            conn.close()


def _check_integrity_quick(db_path: Path) -> tuple[bool, str]:
    """Quick integrity check when full check times out.

    This validates:
    1. File is readable
    2. SQLite header is valid (first 16 bytes)
    3. Can open and query basic schema

    Returns:
        Tuple of (is_likely_ok: bool, status_message: str)
    """
    try:
        # Check file exists and is readable
        if not db_path.exists():
            return False, "file does not exist"
        if db_path.stat().st_size < 100:  # Minimum SQLite header size
            return False, "file too small to be valid SQLite database"

        # Check SQLite magic header
        with open(db_path, "rb") as f:
            header = f.read(16)
        if not header.startswith(b"SQLite format 3"):
            return False, "invalid SQLite header"

        # Try to open and query schema (validates page structure)
        conn = _open_for_integrity_check(db_path, timeout=5.0)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT count(*) FROM sqlite_master")
            cursor.fetchone()
        finally:
            conn.close()

        # Passed quick checks - likely OK but not verified
        return True, "ok (quick check - full check timed out)"

    except sqlite3.DatabaseError as e:
        return False, f"quick check failed: {e}"
    except OSError as e:
        # File system errors (permissions, disk full, etc.)
        return False, f"quick check error: {e}"


def _check_integrity_with_interrupt(
    db_path: Path,
    timeout_seconds: float,
) -> tuple[bool, str]:
    """Integrity check with interrupt capability (fallback when sqlite3 CLI unavailable)."""
    import threading

    conn = None
    result_container = {"result": None, "error": None}

    def run_check():
        nonlocal conn
        try:
            conn = _open_for_integrity_check(db_path, timeout=10.0, allow_empty=True)
            cursor = conn.cursor()
            cursor.execute("PRAGMA integrity_check")
            result_container["result"] = cursor.fetchone()
        except sqlite3.Error as e:
            result_container["error"] = e
        finally:
            if conn is not None:
                with contextlib.suppress(sqlite3.ProgrammingError, OSError):
                    conn.close()
                conn = None

    def interrupt_check():
        if conn is not None:
            with contextlib.suppress(RuntimeError, OSError):
                conn.interrupt()

    check_thread = threading.Thread(target=run_check, daemon=True)
    check_thread.start()
    check_thread.join(timeout=timeout_seconds)

    if check_thread.is_alive():
        # Timeout - interrupt the connection
        interrupt_check()
        check_thread.join(timeout=2.0)  # Give it a moment to clean up
        # Fall back to quick check
        return _check_integrity_quick(db_path)

    if result_container["error"]:
        return False, str(result_container["error"])

    result = result_container["result"]
    if result and result[0] == "ok":
        return True, "ok"
    else:
        return False, result[0] if result else "unknown error"


# Files that belong to a database. -wal and -journal can hold data the main file lacks.
_SIDECARS = ("-wal", "-shm", "-journal")


def _has_database_files(path: Path) -> bool:
    # A dangling link or a lone journal also reserves the name.
    return any(os.path.lexists(f"{path}{suffix}") for suffix in ("", *_SIDECARS))


def _next_archive(db_path: Path) -> Path:
    """Leave complete and interrupted attempts intact, even within the same second."""
    prefix = db_path.parent / "corrupted" / f"{db_path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
    attempt = 0
    while True:
        suffix = f"_{attempt}" if attempt else ""
        backup = Path(f"{prefix}{suffix}.db.corrupted")
        if not _has_database_files(backup) and not _has_database_files(Path(f"{backup}.rebuilt")):
            return backup
        attempt += 1


def _has_wal_files(path: Path) -> bool:
    return any(Path(f"{path}{suffix}").exists() for suffix in ("-wal", "-shm"))


@contextlib.contextmanager
def _writers_blocked(db_path: Path) -> Iterator[Callable[[], None]]:
    """Keep other processes from writing to a database while it is replaced.

    Raises sqlite3.OperationalError if the database is in use or cannot be opened,
    because it may then be healthy. SQLite can't write to a file it can't read, so
    such a file needs no lock.
    """
    before = db_path.stat()
    uri = f"{db_path.resolve().as_uri()}?mode=rw"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0, isolation_level=None)
    try:
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            raise
        except sqlite3.DatabaseError:
            pass  # Too damaged to lock
        if not os.path.samestat(before, db_path.stat()):
            raise OSError("another process replaced it")

        def prepare_archive() -> None:
            # The dump needs its own reader. Before detaching the WAL index,
            # exclude even idle connections that might still be using it.
            if conn.in_transaction and _has_wal_files(db_path):
                version = conn.execute("PRAGMA data_version").fetchone()
                conn.rollback()
                conn.execute("PRAGMA busy_timeout=0")
                if conn.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone() != ("exclusive",):
                    raise sqlite3.OperationalError("could not exclude WAL readers")
                conn.execute("BEGIN EXCLUSIVE")
                if conn.execute("PRAGMA data_version").fetchone() != version:
                    raise sqlite3.OperationalError("database changed during lock upgrade")
            if not os.path.samestat(before, db_path.stat()):
                raise OSError("another process replaced the database")

        yield prepare_archive
    finally:
        conn.close()


def _archive_with_sidecars(db_path: Path, backup_path: Path) -> Path:
    """Move originals without ever giving two WAL indexes the same database.

    A replacement can inherit the old WAL index if the main file disappears
    first. Removing the index while two names refer to the same main file can
    instead create two independent indexes and lose commits. Under exclusive
    access, detach the index and atomically move the main file into a fresh
    directory. Only then publish the archive under its usual flat name.
    """
    if _has_database_files(backup_path):
        raise FileExistsError(backup_path)
    if not _has_wal_files(db_path):
        _move_files(db_path, backup_path)
        return backup_path

    # Never rename over a public path. An interruption after the rename
    # leaves the complete archive in corrupted/moving-*/.
    folder = Path(tempfile.mkdtemp(prefix="moving-", dir=backup_path.parent))
    staged = folder / backup_path.name
    try:
        try:
            _move_files(db_path, staged, private=True)
        except OSError as exc:
            if staged.exists():
                raise OSError(f"Archive kept at {staged}, cleanup failed: {exc}") from exc
            raise
        try:
            _move_files(staged, backup_path)
        except OSError as exc:
            if staged.exists():
                print(f"[DBIntegrity] Archive kept at {staged}: {exc}")
                return staged
            raise
        return backup_path
    finally:
        with contextlib.suppress(OSError):
            folder.rmdir()  # Never remove a file left by an interrupted move.


def _move_files(source: Path, target: Path, *, private: bool = False) -> None:
    """Link the data-bearing sidecars before making the main file visible."""
    if _has_database_files(target):
        raise FileExistsError(target)
    linked: list[tuple[Path, Path]] = []
    try:
        for suffix in _SIDECARS:
            live, backup = Path(f"{source}{suffix}"), Path(f"{target}{suffix}")
            if live.exists():
                os.link(live, backup)
                linked.append((live, backup))
        if private:
            Path(f"{source}-shm").unlink(missing_ok=True)
            source.rename(target)
        else:
            os.link(source, target)
            linked.append((source, target))
    except OSError:
        for live, backup in linked:
            if live.exists() and live.samefile(backup):
                backup.unlink()
        raise
    if private:
        # A writer that wins the old name owns its sidecars, too. A check
        # followed by unlink alone could delete its new WAL between calls.
        _detach_sidecars(source, linked)
    else:
        for live, backup in reversed(linked):
            if live.exists() and live.samefile(backup):
                live.unlink()


def _detach_sidecars(source: Path, linked: list[tuple[Path, Path]]) -> None:
    """Reserve the name with something SQLite cannot open, even without a lock.

    A connection opened on an empty placeholder can delete the new WAL on
    its first read long after cleanup. A crash here can leave an empty
    directory at the live name, with the original safe in corrupted/moving-*/.
    """
    try:
        source.mkdir(mode=0o700)
    except FileExistsError:
        return
    try:
        for live, backup in linked:
            if live.exists() and live.samefile(backup):
                live.unlink()
    finally:
        source.rmdir()


def _remove_with_sidecars(db_path: Path) -> None:
    """Remove a partial database file and any SQLite sidecars."""
    for suffix in ("", *_SIDECARS):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)


def _import_dump(dump: bytes, rebuilt_path: Path, *, mode: int = 0o600) -> bool:
    """Build a new database from a dump. Leaves nothing behind if that fails."""
    # Only clean up a database this attempt created. SQLite otherwise opens
    # an existing file and a failed import would remove the previous recovery.
    if _has_database_files(rebuilt_path):
        raise FileExistsError(rebuilt_path)
    rebuilt_path.touch(mode=mode, exist_ok=False)
    ok = False
    try:
        result = subprocess.run(
            ["sqlite3", str(rebuilt_path)],
            input=dump,
            capture_output=True,
            timeout=600
        )
        ok = result.returncode == 0 and check_database_integrity(rebuilt_path)[0]
    except (OSError, subprocess.SubprocessError):
        pass
    finally:
        if not ok:
            _remove_with_sidecars(rebuilt_path)
    return ok


def recover_corrupted_database(
    db_path: Path,
    log_prefix: str = "[DBIntegrity]"
) -> bool:
    """Attempt to recover a corrupted database using .dump and reimport.

    This function:
    1. Blocks writers. A database that is in use is left alone
    2. Dumps the database to SQL using sqlite3 .dump command
    3. Builds and verifies a new database next to the archive, not at db_path,
       where another process may meanwhile save new games
    4. Archives the corrupted original to a 'corrupted' subdirectory
    5. Puts the new database at db_path, unless another process started one there

    The original is never deleted, only moved to the archive. An interrupted
    WAL move can leave it under corrupted/moving-*/ and an empty directory
    at the database path. Check the archive before removing that directory.

    Args:
        db_path: Path to the corrupted database
        log_prefix: Prefix for log messages (e.g., "[P2P]" or "[UnifiedLoop]")

    Returns:
        True if recovery succeeded, False otherwise
    """
    corrupted_dir = db_path.parent / "corrupted"

    try:
        corrupted_dir.mkdir(parents=True, exist_ok=True)
        with _writers_blocked(db_path) as prepare_archive:
            backup_path = _next_archive(db_path)
            rebuilt_path = Path(f"{backup_path}.rebuilt")
            dump = subprocess.run(
                ["sqlite3", str(db_path), ".dump"],
                capture_output=True,
                timeout=300
            )
            prepare_archive()
            # After a read error the dump ends in ROLLBACK, which imports as an empty database
            if (
                dump.returncode != 0
                or not dump.stdout
                or dump.stdout.rstrip().endswith(b"ROLLBACK; -- due to errors")
            ):
                print(f"{log_prefix} Cannot dump {db_path.name}, archiving corrupted file")
                _archive_with_sidecars(db_path, backup_path)
                return False

            # Keep the source read/write bits, subject to this process's umask.
            rebuilt = _import_dump(dump.stdout, rebuilt_path, mode=db_path.stat().st_mode & 0o666)
            backup_path = _archive_with_sidecars(db_path, backup_path)

        if not rebuilt:
            print(f"{log_prefix} Recovery failed for {db_path.name}, kept backup at {backup_path}")
            return False
        try:
            os.link(rebuilt_path, db_path)  # Unlike a rename, never replaces a file
        except OSError as e:
            print(
                f"{log_prefix} Could not put {db_path.name} back: {e}. "
                f"The recovered database is at {rebuilt_path}"
            )
            return False
        rebuilt_path.unlink()
        print(f"{log_prefix} Successfully recovered {db_path.name}")
        return True

    except subprocess.TimeoutExpired:
        print(f"{log_prefix} Recovery timed out for {db_path.name}")
        return False
    except sqlite3.OperationalError as e:
        print(f"{log_prefix} Left {db_path.name} in place, it is in use or cannot be opened: {e}")
        return False
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"{log_prefix} Recovery error for {db_path.name}: {e}")
        return False


def check_and_repair_databases(
    data_dir: Path,
    auto_repair: bool = True,
    min_size_bytes: int = 1024 * 1024,  # Only check DBs > 1MB
    recursive: bool = False,
    log_prefix: str = "[DBIntegrity]"
) -> dict[str, Any]:
    """Scan and repair corrupted SQLite databases.

    Args:
        data_dir: Directory to scan for .db files
        auto_repair: Whether to attempt automatic recovery (True) or just move (False)
        min_size_bytes: Minimum file size to check (smaller files are skipped)
        recursive: Whether to scan subdirectories (using rglob)
        log_prefix: Prefix for log messages

    Returns:
        Dict with counts: checked, healthy, corrupted, recovered, failed, corrupted_files
    """
    results = {
        "checked": 0,
        "healthy": 0,
        "corrupted": 0,
        "recovered": 0,
        "failed": 0,
        "corrupted_files": [],
    }

    if not data_dir.exists():
        return results

    # Choose glob pattern based on recursive flag
    db_files = data_dir.rglob("*.db") if recursive else data_dir.glob("*.db")

    for db_path in db_files:
        # Skip non-regular files (e.g., *.db directories) and small files
        try:
            file_stat = db_path.stat()
        except OSError:
            continue
        if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size < min_size_bytes:
            continue

        # Skip files in corrupted subdirectories under data_dir
        try:
            rel_parts = db_path.relative_to(data_dir).parts[:-1]
        except ValueError:
            rel_parts = db_path.parts[:-1]
        if "corrupted" in rel_parts:
            continue

        results["checked"] += 1
        is_healthy, error_msg = check_database_integrity(db_path)

        if not is_healthy and "database is locked" in error_msg:
            print(f"{log_prefix} Skipped {db_path.name}, another process is using it")
            continue

        if is_healthy:
            results["healthy"] += 1
        else:
            results["corrupted"] += 1
            results["corrupted_files"].append(str(db_path))
            print(f"{log_prefix} CORRUPTED: {db_path.name} - {error_msg}")

            if auto_repair:
                if recover_corrupted_database(db_path, log_prefix=log_prefix):
                    results["recovered"] += 1
                else:
                    results["failed"] += 1
            else:
                # Just move to corrupted directory without recovery attempt
                corrupted_dir = db_path.parent / "corrupted"
                try:
                    corrupted_dir.mkdir(parents=True, exist_ok=True)
                    with _writers_blocked(db_path) as prepare_archive:
                        backup_path = _next_archive(db_path)
                        prepare_archive()
                        backup_path = _archive_with_sidecars(db_path, backup_path)
                    results["failed"] += 1  # Counts as failed since no recovery attempted
                    print(f"{log_prefix} Moved corrupted DB to {backup_path}")
                except (OSError, sqlite3.OperationalError) as e:
                    print(f"{log_prefix} Failed to move corrupted DB: {e}")

    return results


def get_database_stats(db_path: str | Path) -> dict[str, Any] | None:
    """Get statistics about a database file without creating or mutating it.

    Args:
        db_path: Path to the SQLite database

    Returns:
        Dict with stats or None if database cannot be read
    """
    db_path = Path(db_path)
    try:
        with contextlib.closing(
            open_readonly_sqlite(db_path, timeout=5.0, allow_empty=True)
        ) as conn:
            cursor = conn.cursor()

            stats = {
                "path": str(db_path),
                "size_mb": db_path.stat().st_size / (1024 * 1024),
                "tables": {},
            }

            # Get list of tables
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]

            for table in tables:
                try:
                    # Quote reserved keywords or non-identifier names while preserving
                    # plain unquoted identifiers for standard table names.
                    if table.isidentifier() and table.upper() not in {
                        "ADD", "ALL", "ALTER", "AND", "AS", "BETWEEN", "BY", "CASE",
                        "CHECK", "COLLATE", "COLUMN", "COMMIT", "CONSTRAINT", "CREATE",
                        "DEFAULT", "DELETE", "DISTINCT", "DROP", "ELSE", "END", "EXISTS",
                        "FOREIGN", "FROM", "FULL", "GROUP", "HAVING", "IN", "INDEX",
                        "INNER", "INSERT", "INTO", "IS", "JOIN", "KEY", "LEFT", "LIKE",
                        "LIMIT", "NOT", "NULL", "ON", "OR", "ORDER", "OUTER", "PRIMARY",
                        "REFERENCES", "RIGHT", "SELECT", "SET", "TABLE", "THEN", "TO",
                        "TRANSACTION", "UNION", "UNIQUE", "UPDATE", "VALUES", "WHEN",
                        "WHERE",
                    }:
                        table_sql = table
                    else:
                        escaped = table.replace('"', '""')
                        table_sql = f'"{escaped}"'
                    cursor.execute(f"SELECT COUNT(*) FROM {table_sql}")
                    count = cursor.fetchone()[0]
                    stats["tables"][table] = count
                except (sqlite3.Error, OSError):
                    stats["tables"][table] = -1  # Error reading table

            return stats

    except (sqlite3.Error, OSError):
        return None
