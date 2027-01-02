"""SQLite connection utilities with memory-safe defaults.

February 2026: Added after diagnosing kernel panics caused by unbounded SQLite
memory usage on the coordinator node (128 GB Mac Studio). Without pragmas,
multi-GB game databases (up to 11 GB) caused 34+ GB of disk writes and OOM.

IMPORTANT: In Python 3.11, sqlite3.Connection used as a context manager
(``with conn:``) only commits/rolls back but does NOT close the connection.
This caused massive connection leaks (1900+ open FDs) when ``connect_safe()``
was used with ``with`` statements. _SafeConnection wraps the connection to
auto-close on context exit.
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
_SQLITE_CANTOPEN_CODE = 14
_SQLITE_BUSY_CODE = 5
_SQLITE_LOCKED_CODE = 6
_READONLY_SQLITE_ERRORS = frozenset(
    code
    for code in (
        getattr(sqlite3, "SQLITE_READONLY", 8),
        getattr(sqlite3, "SQLITE_READONLY_ROLLBACK", 776),
    )
    if code is not None
)


def _validate_positive_timeout(timeout: float) -> None:
    """Validate that a SQLite timeout is a finite positive number (not bool)."""
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(f"timeout must be a finite positive number, got {timeout!r}")


def _validate_int_bound(name: str, value: int, *, minimum: int) -> None:
    """Validate an integer parameter (excluding bool) against a lower bound."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        bound_desc = "positive" if minimum == 1 else f">= {minimum}"
        raise ValueError(f"{name} must be a {bound_desc} integer, got {value!r}")


def sqlite_cantopen_error(msg: str) -> sqlite3.OperationalError:
    """Build a SQLITE_CANTOPEN OperationalError safely on Python 3.10 and 3.11+."""
    err = sqlite3.OperationalError(msg)
    cantopen = getattr(sqlite3, "SQLITE_CANTOPEN", _SQLITE_CANTOPEN_CODE)
    with contextlib.suppress(AttributeError):
        err.sqlite_errorcode = cantopen
    return err


def is_sqlite_cantopen(exc: BaseException) -> bool:
    """Return whether exc represents SQLITE_CANTOPEN on Python 3.10 or 3.11+."""
    err_code = getattr(exc, "sqlite_errorcode", None)
    if err_code is not None:
        return err_code == getattr(sqlite3, "SQLITE_CANTOPEN", _SQLITE_CANTOPEN_CODE)
    return "unable to open database file" in str(exc).lower()


def _sidecar_bases(path: Path) -> list[Path]:
    """Return *path* and, if it is a symlink, its resolved target path."""
    bases = [path]
    if os.path.islink(path):
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError):
            resolved = None
        if resolved is not None and resolved != path:
            bases.append(resolved)
    return bases


def has_sqlite_sidecar(path: Path) -> bool:
    return any(
        os.path.lexists(f"{base}{suffix}")
        for base in _sidecar_bases(path)
        for suffix in SQLITE_SIDECAR_SUFFIXES
    )


class _SafeConnection:
    """Wrapper around sqlite3.Connection that closes on context manager exit.

    In Python < 3.12, sqlite3.Connection.__exit__ only commits/rolls back
    but does NOT close the connection. This wrapper ensures close() is called,
    which is critical because connect_safe() enables mmap_size=64MB per
    connection — leaked connections accumulate memory-mapped file handles.
    """

    __slots__ = ("_conn",)

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # Proxy attribute access to the underlying connection
    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    def __enter__(self) -> sqlite3.Connection:
        return self._conn

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None:
            try:
                self._conn.commit()
            finally:
                self._conn.close()
        else:
            try:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.rollback()
            finally:
                with contextlib.suppress(Exception):
                    self._conn.close()

    def close(self) -> None:
        self._conn.close()


def connect_safe(
    db_path: str | Path,
    *,
    timeout: float = 30.0,
    cache_size_kb: int = 65536,  # 64 MB
    mmap_size: int = 67108864,   # 64 MB
    wal_mode: bool = True,
    row_factory: type | None = sqlite3.Row,
) -> _SafeConnection:
    """Open a SQLite connection with memory-limiting pragmas.

    Returns a _SafeConnection wrapper that auto-closes on context manager exit.
    Can also be used without ``with`` — call ``.close()`` explicitly.

    Default pragmas prevent unbounded cache/mmap growth that caused OOM:
    - cache_size: 64 MB (default is 2 MB but can balloon with large result sets)
    - mmap_size: 64 MB (prevents OS from mapping entire multi-GB databases)
    - wal_autocheckpoint: 4000 pages (~64 MB) to bound WAL file growth
    - synchronous=NORMAL for WAL mode performance

    Args:
        db_path: Path to the SQLite database file.
        timeout: Connection timeout in seconds.
        cache_size_kb: Maximum cache size in KB (negative PRAGMA value).
        mmap_size: Maximum memory-mapped I/O size in bytes.
        wal_mode: Whether to enable WAL journal mode.
        row_factory: Row factory for the connection (default: sqlite3.Row).

    Returns:
        _SafeConnection wrapping configured sqlite3.Connection.
    """
    _validate_positive_timeout(timeout)
    _validate_int_bound("cache_size_kb", cache_size_kb, minimum=1)
    _validate_int_bound("mmap_size", mmap_size, minimum=0)
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    try:
        if row_factory is not None:
            conn.row_factory = row_factory
        if wal_mode:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(f"PRAGMA cache_size=-{cache_size_kb}")
        conn.execute(f"PRAGMA mmap_size={mmap_size}")
        conn.execute("PRAGMA wal_autocheckpoint=4000")
        return _SafeConnection(conn)
    except BaseException:
        # Don't leak the open connection if configuration fails; a failing
        # close() must not mask the original error.
        with contextlib.suppress(Exception):
            conn.close()
        raise


def open_readonly_sqlite(
    db_path: str | Path,
    *,
    timeout: float = 5.0,
    allow_empty: bool = False,
    recover_hot_journal: bool = False,
) -> sqlite3.Connection:
    """Open a SQLite database for reading without modifying it or deleting a WAL.

    Handles SQLite pitfalls:
    - An empty database file is rejected before SQLite opens it, because SQLite
      would delete a ``-wal`` file next to it even under ``mode=ro``. Schema
      initialization can opt into opening a bare empty file without sidecars.
    - macOS's SQLite raises ``SQLITE_CANTOPEN`` for a WAL-mode database without
      a ``-wal`` file under ``mode=ro``; in that case reopen with ``mode=rw``
      and ``PRAGMA query_only=ON``.
    - When ``recover_hot_journal=True``, a non-empty DELETE-mode database left
      with a hot rollback ``-journal`` after a crash is rolled back via
      ``mode=rw`` before enabling ``PRAGMA query_only=ON`` so training readers
      keep reading the last committed state.
    """
    _validate_positive_timeout(timeout)
    path = Path(db_path)
    bases = _sidecar_bases(path)
    wal_paths = [base.with_name(base.name + "-wal") for base in bases]
    try:
        size: int | None = path.stat().st_size
    except OSError:
        size = None
    if size == 0 and (not allow_empty or has_sqlite_sidecar(path)):
        existing_wal = next((wp for wp in wal_paths if wp.exists()), None)
        if existing_wal is not None:
            msg = f"Refusing to open empty database {path} beside WAL file {existing_wal.name}"
        else:
            msg = f"Refusing to open empty database {path}"
        raise sqlite_cantopen_error(msg)

    try:
        uri = path.resolve().as_uri()
    except (OSError, RuntimeError) as e:
        raise sqlite_cantopen_error(f"Cannot resolve database path {path}: {e}") from e
    needs_journal_recovery = False
    conn = sqlite3.connect(f"{uri}?mode=ro", uri=True, timeout=timeout)
    try:
        conn.execute("PRAGMA schema_version").fetchone()
        return conn
    except sqlite3.OperationalError as e:
        with contextlib.suppress(Exception):
            conn.close()
        err_code = getattr(e, "sqlite_errorcode", None)
        is_closed_wal = is_sqlite_cantopen(e) and not any(wp.exists() for wp in wal_paths)
        is_readonly_err = (
            err_code in _READONLY_SQLITE_ERRORS
            if err_code is not None
            else "readonly" in str(e).lower()
        )
        has_hot_journal = False
        if size:
            for base in bases:
                journal_path = base.with_name(base.name + "-journal")
                try:
                    if journal_path.stat().st_size > 0:
                        has_hot_journal = True
                        break
                except OSError:
                    continue
        if recover_hot_journal and is_readonly_err and has_hot_journal:
            needs_journal_recovery = True
        elif not is_closed_wal:
            raise
    except BaseException:
        with contextlib.suppress(Exception):
            conn.close()
        raise
    conn = sqlite3.connect(f"{uri}?mode=rw", uri=True, timeout=timeout)
    try:
        if needs_journal_recovery:
            conn.execute("PRAGMA schema_version").fetchone()
            conn.execute("PRAGMA query_only=ON")
        else:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA schema_version").fetchone()
        return conn
    except BaseException:
        with contextlib.suppress(Exception):
            conn.close()
        raise


def write_sqlite_snapshot(
    source: sqlite3.Connection, target: sqlite3.Connection, *, timeout: float = 30.0
) -> None:
    """Copy committed pages into a private, empty database and check it can stand alone."""
    _validate_positive_timeout(timeout)
    deadline = time.monotonic() + timeout

    def give_up_if_locked(status: int, remaining: int, total: int) -> None:
        # backup() alone retries indefinitely when the database stays locked.
        busy = getattr(sqlite3, "SQLITE_BUSY", _SQLITE_BUSY_CODE)
        locked = getattr(sqlite3, "SQLITE_LOCKED", _SQLITE_LOCKED_CODE)
        if status in (busy, locked) and time.monotonic() > deadline:
            raise sqlite3.OperationalError(f"Database stayed locked for {timeout:g} seconds")

    source.backup(target, progress=give_up_if_locked)
    if target.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
        raise sqlite3.DatabaseError("Cannot make a standalone SQLite backup")
    check = target.execute("PRAGMA quick_check").fetchall()
    if check != [("ok",)]:
        raise sqlite3.DatabaseError(f"Integrity check failed: {check}")


def backup_sqlite(source: Path, destination: Path) -> Path:
    """Publish a complete SQLite backup, picking another name if the first is taken."""
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".backup-") as folder:
        staged = Path(folder) / "snapshot"
        staged.touch(mode=0o600)
        with (
            contextlib.closing(open_readonly_sqlite(source, allow_empty=True)) as original,
            contextlib.closing(sqlite3.connect(staged)) as copy,
        ):
            write_sqlite_snapshot(original, copy)

        # Never overwrite an earlier backup or pair this one with its old WAL.
        for attempt in range(100):
            candidate = destination
            if attempt:
                if destination.suffix == source.suffix:
                    candidate = destination.with_name(f"{destination.stem}_{attempt}{destination.suffix}")
                else:
                    candidate = Path(f"{destination}_{attempt}")
            if has_sqlite_sidecar(candidate):
                continue
            try:
                os.link(staged, candidate)
            except FileExistsError:
                continue
            return candidate
        raise FileExistsError(f"No free backup name for {destination}")


SNAPSHOT_FREE_SPACE_MARGIN_BYTES = 64 * 1024 * 1024


def has_nonempty_sqlite_journal(db_path: Path) -> bool:
    """Return True if *db_path* is a .db file with a non-empty -wal or -journal sidecar."""
    bases = _sidecar_bases(db_path)
    if not any(base.suffix.lower() == ".db" for base in bases):
        return False
    for base in bases:
        for suffix in ("-wal", "-journal"):
            try:
                if base.with_name(f"{base.name}{suffix}").stat().st_size > 0:
                    return True
            except OSError:
                pass
    return False


def sqlite_effective_mtime(db_path: Path) -> float:
    """Return the newest mtime across *db_path* and any non-empty -wal/-journal sidecars."""
    effective = db_path.stat().st_mtime
    bases = _sidecar_bases(db_path)
    if not any(base.suffix.lower() == ".db" for base in bases):
        return effective
    for base in bases:
        for suffix in ("-wal", "-journal"):
            try:
                st = base.with_name(f"{base.name}{suffix}").stat()
                if st.st_size > 0 and st.st_mtime > effective:
                    effective = st.st_mtime
            except OSError:
                pass
    return effective


def write_sqlite_snapshot_file(
    source: Path,
    destination: Path,
    *,
    free_space_margin_bytes: int = SNAPSHOT_FREE_SPACE_MARGIN_BYTES,
) -> int:
    """Materialize a standalone, WAL-complete, integrity-checked SQLite snapshot at *destination*.

    Checks available space on *destination*'s filesystem before writing so large
    databases cannot exhaust `/tmp` (often RAM-backed tmpfs on Linux).
    Returns the snapshot byte size.
    """
    _validate_int_bound("free_space_margin_bytes", free_space_margin_bytes, minimum=0)
    source = Path(source)
    destination = Path(destination)
    if not destination.is_symlink() and destination.is_dir():
        raise IsADirectoryError(f"Snapshot destination is a directory: {destination}")
    if (
        not destination.is_symlink()
        and destination.exists()
        and source.exists()
        and os.path.samefile(source, destination)
    ):
        raise ValueError(f"Refusing to snapshot database {source} onto itself")
    if has_sqlite_sidecar(destination):
        raise FileExistsError(
            f"Refusing to overwrite snapshot destination {destination} beside existing SQLite sidecar"
        )

    required_bytes = source.stat().st_size + free_space_margin_bytes
    for base in _sidecar_bases(source):
        for suffix in ("-wal", "-journal"):
            with contextlib.suppress(OSError):
                required_bytes += base.with_name(f"{base.name}{suffix}").stat().st_size
    free_bytes = shutil.disk_usage(destination.parent).free
    if free_bytes < required_bytes:
        raise OSError(
            f"Insufficient space in {destination.parent} for snapshot of {source.name}: "
            f"{free_bytes} bytes free, need at least {required_bytes}"
        )

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".snapshot-") as folder:
        staged = Path(folder) / "snapshot"
        staged.touch(mode=0o600)
        with (
            contextlib.closing(open_readonly_sqlite(source, recover_hot_journal=True)) as src_conn,
            contextlib.closing(sqlite3.connect(str(staged))) as dst_conn,
        ):
            write_sqlite_snapshot(src_conn, dst_conn)
        snapshot_size = staged.stat().st_size
        os.replace(staged, destination)
    return snapshot_size
