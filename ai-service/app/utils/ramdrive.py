"""Ramdrive (tmpfs) utility for high-speed I/O operations.

This module provides utilities for using RAM-backed storage (/dev/shm)
to accelerate I/O-heavy operations like selfplay data generation and
model training. RAM storage is particularly useful on cloud instances
with limited or slow disk but ample RAM.

Key features:
- Auto-detection of ramdrive availability and capacity
- Automatic fallback to disk when ramdrive unavailable
- Periodic sync to persistent storage
- Graceful handling of space constraints

Usage:
    from app.utils.ramdrive import get_data_directory, RamdriveConfig

    # Simple usage with auto-detection
    data_dir = get_data_directory(prefer_ramdrive=True)

    # With explicit configuration
    config = RamdriveConfig(
        prefer_ramdrive=True,
        min_free_gb=2.0,
        sync_interval=300,
        sync_target="/path/to/persistent/storage"
    )
    data_dir = get_data_directory(config=config)
"""

from __future__ import annotations

import fnmatch
import gzip
import json
import logging
import os
import shutil
import sqlite3
import stat
import tempfile
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

from app.utils.game_files import may_hold_games
from app.utils.paths import AI_SERVICE_ROOT

logger = logging.getLogger(__name__)

__all__ = [
    # Constants
    "RAMDRIVE_PATHS",
    "RINGRIFT_SUBDIR",
    # Configuration
    "RamdriveConfig",
    "RamdriveStatus",
    # Syncer class
    "RamdriveSyncer",
    "SystemResources",
    # Argument parsing helpers
    "add_ramdrive_args",
    # Core functions
    "detect_ramdrive",
    "get_auto_storage_path",
    "get_checkpoints_directory",
    "get_config_from_args",
    "get_data_directory",
    "get_games_directory",
    "get_logs_directory",
    "get_models_directory",
    "get_ramdrive_path",
    "get_system_resources",
    "is_ramdrive_available",
    "log_storage_recommendation",
    "should_use_ramdrive",
]

# Standard ramdrive locations
RAMDRIVE_PATHS = [
    "/dev/shm",      # Linux default
    "/run/shm",      # Some Linux distros
    "/tmp",          # macOS (often tmpfs)
]

# A linked folder on the real disk may lead to one of these. OWC_BASE_PATH names another one
STORAGE_DRIVE = "/Volumes/RingRift-Data"

# Default subdirectory for RingRift data
RINGRIFT_SUBDIR = "ringrift"


@dataclass
class RamdriveConfig:
    """Configuration for ramdrive usage."""

    # Whether to prefer ramdrive over disk storage
    prefer_ramdrive: bool = True

    # Minimum free space required (GB) to use ramdrive
    min_free_gb: float = 1.0

    # Maximum space to use on ramdrive (GB), 0 = no limit
    max_use_gb: float = 0.0

    # Interval for syncing to persistent storage (seconds), 0 = no sync
    sync_interval: int = 0

    # Target path for periodic sync (if empty, no sync)
    sync_target: str = ""

    # Subdirectory within ramdrive for this application
    subdirectory: str = "data"

    # Fallback path if ramdrive unavailable
    fallback_path: str = ""

    # Callback when sync completes
    on_sync_complete: Callable[[Path, Path, bool], None] | None = None


@dataclass
class RamdriveStatus:
    """Status information about ramdrive."""
    available: bool = False
    path: Path | None = None
    total_gb: float = 0.0
    free_gb: float = 0.0
    used_gb: float = 0.0
    is_tmpfs: bool = False


def detect_ramdrive() -> RamdriveStatus:
    """Detect available ramdrive and its status.

    Returns:
        RamdriveStatus with availability and capacity info.
    """
    for path_str in RAMDRIVE_PATHS:
        path = Path(path_str)
        if not path.exists():
            continue

        try:
            # Check if it's actually a tmpfs/ramfs
            is_tmpfs = False
            if os.path.exists("/proc/mounts"):
                with open("/proc/mounts") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 3 and parts[1] == path_str:
                            is_tmpfs = parts[2] in ("tmpfs", "ramfs")
                            break

            # Get disk usage
            usage = shutil.disk_usage(path)
            total_gb = usage.total / (1024 ** 3)
            free_gb = usage.free / (1024 ** 3)
            used_gb = usage.used / (1024 ** 3)

            # Consider it available if writable and has some space
            if os.access(path, os.W_OK) and free_gb > 0.1:
                return RamdriveStatus(
                    available=True,
                    path=path,
                    total_gb=total_gb,
                    free_gb=free_gb,
                    used_gb=used_gb,
                    is_tmpfs=is_tmpfs,
                )
        except (OSError, PermissionError) as e:
            logger.debug(f"Cannot access {path}: {e}")
            continue

    return RamdriveStatus(available=False)


def get_data_directory(
    prefer_ramdrive: bool = False,
    config: RamdriveConfig | None = None,
    base_name: str = "data",
) -> Path:
    """Get the appropriate data directory based on configuration.

    Args:
        prefer_ramdrive: Whether to prefer ramdrive over disk.
        config: Optional detailed configuration.
        base_name: Base name for the data directory (e.g., "data", "games").

    Returns:
        Path to the data directory (created if necessary).
    """
    if config is None:
        config = RamdriveConfig(prefer_ramdrive=prefer_ramdrive)

    # Check ramdrive availability
    if config.prefer_ramdrive:
        status = detect_ramdrive()

        if status.available and status.free_gb >= config.min_free_gb:
            ramdrive_dir = status.path / RINGRIFT_SUBDIR / config.subdirectory / base_name
            try:
                ramdrive_dir.mkdir(parents=True, exist_ok=True)
                logger.info(
                    f"Using ramdrive at {ramdrive_dir} "
                    f"(free: {status.free_gb:.1f}GB, total: {status.total_gb:.1f}GB)"
                )
                return ramdrive_dir
            except (OSError, PermissionError) as e:
                logger.warning(f"Cannot create ramdrive directory: {e}")
        elif status.available:
            logger.warning(
                f"Ramdrive available but insufficient space: "
                f"{status.free_gb:.1f}GB < {config.min_free_gb:.1f}GB required"
            )
        else:
            logger.info("Ramdrive not available, using disk storage")

    # Fallback to disk storage
    if config.fallback_path:
        fallback = Path(config.fallback_path) / base_name
    else:
        # Use ai-service/data as default
        fallback = AI_SERVICE_ROOT / "data" / base_name

    fallback.mkdir(parents=True, exist_ok=True)
    logger.info(f"Using disk storage at {fallback}")
    return fallback


def get_games_directory(prefer_ramdrive: bool = False, config: RamdriveConfig | None = None) -> Path:
    """Get the games data directory."""
    return get_data_directory(prefer_ramdrive, config, base_name="games")


def get_logs_directory(prefer_ramdrive: bool = False, config: RamdriveConfig | None = None) -> Path:
    """Get the logs directory."""
    return get_data_directory(prefer_ramdrive, config, base_name="logs")


def get_models_directory(prefer_ramdrive: bool = False, config: RamdriveConfig | None = None) -> Path:
    """Get the models directory."""
    return get_data_directory(prefer_ramdrive, config, base_name="models")


def get_checkpoints_directory(prefer_ramdrive: bool = False, config: RamdriveConfig | None = None) -> Path:
    """Get the checkpoints directory."""
    return get_data_directory(prefer_ramdrive, config, base_name="checkpoints")


_MARKER_NAME = ".ramdrive_sync_state"
_LOCK_NAME = f"{_MARKER_NAME}.lock"
_TMP_PREFIX = ".ramdrive_sync_tmp_"
_TMP_SUFFIX = ".part"
_DB_SUFFIXES = (".db", ".sqlite", ".sqlite3")
_SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
_COPY_CHUNK_SIZE = 65536
_LOCK_TIMEOUT = 120.0  # Seconds to wait for another program that copies the same folder
_BACKUP_TIMEOUT = 30.0  # Seconds to wait for a locked database
# Rewritten as a whole by their programs, so a newer version replaces the older one
_STATE_SUFFIXES = (".json", ".npz", ".pt")
# In tables with one of these words in the name, the values must stay as well as the rows
_RECORD_WORDS = ("game", "move", "match", "result")
# Findings, places and values worked out from the games: they may lose rows
_OTHER_TABLES = {"orphaned_games", "game_locations", "synced_games", "game_fingerprints", "game_nnue_features"}
# What GameReplayDB and the parity check write when a game has ended or been checked
# Not metadata_json: the p2p converter keeps the moves only there
_CHANGING_COLUMNS = {
    "completed_at", "game_status", "winner", "termination_reason", "total_moves", "total_turns", "duration_ms",
    "source", "quality_score", "quality_category", "engine_mode", "opponent_type",
    "opponent_model_id", "parity_status", "parity_checked_at", "parity_divergence_move",
}  # fmt: skip


def _has_sidecar(path: Path) -> bool:
    return any(os.path.lexists(f"{path}{suffix}") for suffix in _SQLITE_SIDECAR_SUFFIXES)


def _is_db_name(name: str) -> bool:
    return name.lower().endswith(_DB_SUFFIXES)


def _sqlite_ro_uri(path: Path) -> str:
    return f"{Path(os.path.abspath(path)).as_uri()}?mode=ro"


def _read_exact(stream, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        data = stream.read(remaining)
        if not data:
            break
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def _stream_continues(new_stream, old_stream) -> bool:
    while True:
        old_chunk = old_stream.read(_COPY_CHUNK_SIZE)
        if not old_chunk:
            return True
        if _read_exact(new_stream, len(old_chunk)) != old_chunk:
            return False


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _table_continues(conn: sqlite3.Connection, name: str) -> bool:
    """Whether every row of old.table is still in main.table, whatever the table is for.

    Rows are matched by their key. Where that is only a number or missing, and in records
    of something played, their values must be the same too: only _CHANGING_COLUMNS may get
    another value. When in doubt the answer is False, which costs one more copy.
    """
    table = _quoted(name)
    old_columns, new_columns = (
        {row[1]: row for row in conn.execute(f"PRAGMA {schema}.table_info({table})")} for schema in ("old", "main")
    )
    if old_columns.keys() - new_columns.keys():
        return conn.execute(f"SELECT 1 FROM old.{table} LIMIT 1").fetchone() is None
    key = [column for column, row in old_columns.items() if row[5]]
    only_a_number = len(key) == 1 and "INT" in old_columns[key[0]][2].upper()
    kept = [f"new.{column} IS was.{column}" for column in (map(_quoted, key) if key else ["rowid"])]
    if not key or only_a_number or any(word in name.lower() for word in _RECORD_WORDS):
        for column in old_columns:
            value = _quoted(column)
            same = "IS NOT NULL" if column in _CHANGING_COLUMNS else f"IS was.{value}"
            kept.append(f"(was.{value} IS NULL OR new.{value} {same})")
    lost_row = conn.execute(
        f"SELECT 1 FROM old.{table} AS was WHERE NOT EXISTS "
        f"(SELECT 1 FROM main.{table} AS new WHERE {' AND '.join(kept)}) LIMIT 1"
    ).fetchone()
    return lost_row is None


def _database_continues(new_path: Path, old_path: Path) -> bool:
    if _has_sidecar(old_path):
        return False  # In use, or its newest games are in the -wal file
    try:
        with closing(sqlite3.connect(_sqlite_ro_uri(new_path), uri=True, timeout=5.0)) as conn:
            # immutable: leaves no -wal or -shm file next to the old database
            conn.execute("ATTACH DATABASE ? AS old", (f"{_sqlite_ro_uri(old_path)}&immutable=1",))
            tables = {row[0] for row in conn.execute("SELECT name FROM old.sqlite_master WHERE type = 'table'")}
            return all(
                _table_continues(conn, table) for table in tables - _OTHER_TABLES if not table.startswith("sqlite_")
            )
    except (sqlite3.Error, OSError):
        return False


def _same_beginning(new_path: Path, old_path: Path, opener: Callable = open) -> bool:
    try:
        with opener(old_path, "rb") as old_f, opener(new_path, "rb") as new_f:
            return _stream_continues(new_f, old_f)
    except (OSError, EOFError, zlib.error):
        return False


def _file_continues(new_path: Path, old_path: Path, original_name: str) -> bool:
    """Whether new_path may replace old_path, which this RAM disk wrote earlier.

    For .jsonl files and databases, only if all recorded games, moves and results are
    still in it. Files such as .json, .npz and .pt are always replaced.
    """
    lower = original_name.lower()
    if _is_db_name(lower):
        return _database_continues(new_path, old_path)
    if lower.endswith(_STATE_SUFFIXES) or not may_hold_games(Path(original_name)):
        return True
    return _same_beginning(new_path, old_path) or (
        lower.endswith(".gz") and _same_beginning(new_path, old_path, gzip.open)
    )


def _split_name_and_ending(name: str) -> tuple[str, str]:
    lower = name.lower()
    for ending in (".jsonl.gz", ".jsonl", ".sqlite3", ".sqlite", ".db"):
        if lower.endswith(ending):
            return name[: -len(ending)], name[-len(ending) :]
    p = Path(name)
    return p.stem, p.suffix


def _identity(st: os.stat_result) -> tuple:
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def _disk_state(path: Path) -> tuple:
    """What changes when another program writes, replaces or opens the file."""
    st = os.lstat(path)
    return (*_identity(st), _has_sidecar(path))


@contextmanager
def _locked(path: Path) -> Iterator[int | None]:
    """Wait until no other program copies from the same RAM folder."""
    if fcntl is None:
        yield None
        return
    # Every user may write to /dev/shm, so do not follow a link that someone put there
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{path} is not a regular file")
        deadline = time.monotonic() + _LOCK_TIMEOUT
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise OSError(f"another program held {path} for {_LOCK_TIMEOUT:.0f} seconds") from None
                time.sleep(0.05)
        try:
            yield fd
        finally:
            # A worker process forked meanwhile has a copy of fd, so closing it would not be enough
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _claim(path: Path) -> tuple | None:
    """Create path as an empty file and return its state, or None if the name is taken."""
    if _has_sidecar(path):
        return None
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    try:
        return (*_identity(os.fstat(fd)), False)
    finally:
        os.close(fd)


def _claim_dated_name(dst_parent: Path, name: str) -> tuple[Path, tuple]:
    stem, ending = _split_name_and_ending(name)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = dst_parent / f"{stem}.{stamp}{ending}"
    idx = 0
    while (state := _claim(path)) is None:
        idx += 1
        path = dst_parent / f"{stem}.{stamp}-{idx}{ending}"
    return path, state


def _leads_to_storage_drive(link: Path, ram_root: Path) -> bool:
    """Tell whether a linked folder is on the storage drive. It must be there, and not in the RAM disk."""
    drive = Path(os.path.realpath(os.getenv("OWC_BASE_PATH") or STORAGE_DRIVE))
    place = Path(os.path.realpath(link))
    if place == ram_root or ram_root in place.parents or drive == Path(drive.anchor):
        return False
    return place.is_dir() and (place == drive or drive in place.parents)


def _backup_sqlite(src: Path, dst: Path) -> None:
    src_conn: sqlite3.Connection | None = None
    dst_conn: sqlite3.Connection | None = None
    deadline = time.monotonic() + _BACKUP_TIMEOUT

    def give_up_if_locked(status: int, remaining: int, total: int) -> None:
        # backup() alone would try again for as long as the database is locked
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) and time.monotonic() > deadline:
            raise sqlite3.OperationalError(f"{src} stayed locked for {_BACKUP_TIMEOUT:.0f} seconds")

    try:
        src_conn = sqlite3.connect(_sqlite_ro_uri(src), uri=True, timeout=min(5.0, _BACKUP_TIMEOUT))
        dst_conn = sqlite3.connect(str(dst), timeout=5.0)
        src_conn.backup(dst_conn, progress=give_up_if_locked)
        dst_conn.execute("PRAGMA journal_mode=DELETE").fetchall()
        check = dst_conn.execute("PRAGMA quick_check").fetchall()
        if check != [("ok",)]:
            raise sqlite3.DatabaseError(f"integrity check failed: {check}")
    finally:
        if dst_conn is not None:
            dst_conn.close()
        if src_conn is not None:
            src_conn.close()
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            Path(f"{dst}{suffix}").unlink(missing_ok=True)


def _copy_file_bytes(src: Path, dst_fd: int) -> None:
    with os.fdopen(dst_fd, "wb") as out_f, open(src, "rb") as in_f:
        while True:
            chunk = in_f.read(_COPY_CHUNK_SIZE)
            if not chunk:
                break
            out_f.write(chunk)
        out_f.flush()
        os.fsync(out_f.fileno())  # Before it replaces the older copy, also on a power cut


def _file_signature(src: Path, is_db: bool) -> tuple:
    st = os.lstat(src)
    wal_sig = None
    if is_db:
        wal_path = Path(f"{src}-wal")
        try:
            if not wal_path.is_symlink():
                wal_st = os.lstat(wal_path)
                wal_sig = (wal_st.st_mtime_ns, wal_st.st_size, wal_st.st_ino)
        except OSError:
            wal_sig = None
    return (st.st_mtime_ns, st.st_size, st.st_ino, wal_sig)


class RamdriveSyncer:
    """Background syncer for ramdrive data to persistent storage.

    It never replaces a file on disk that this RAM disk did not write, and replaces
    its own copies only if no recorded game gets lost (see _file_continues). Otherwise
    the copy gets a dated name. Several programs may copy from one RAM folder.

    Nothing else should write to the copies while it runs: a program that has one open
    goes on writing to the replaced file.
    """

    def __init__(
        self,
        source_dir: Path,
        target_dir: Path,
        interval: int = 300,
        patterns: list[str] | None = None,
        on_complete: Callable[[Path, Path, bool], None] | None = None,
    ):
        """Initialize the syncer.

        Args:
            source_dir: Source directory (ramdrive).
            target_dir: Target directory (persistent storage).
            interval: Sync interval in seconds.
            patterns: File patterns to sync (e.g., ["*.db", "*.jsonl"]).
            on_complete: Callback when sync completes (source, target, success).
        """
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        self.interval = interval
        self.patterns = patterns or ["*.db", "*.jsonl", "*.npz"]
        self.on_complete = on_complete

        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._sync_lock = threading.Lock()
        self._last_sync_time = 0.0
        self._sync_count = 0
        self._error_count = 0
        # By file: its state on the RAM disk, and that of its copy, when it was last copied
        self._synced_signatures: dict[str, tuple] = {}

    def start(self) -> None:
        """Start background sync thread."""
        if self._running:
            return

        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(target=self._sync_loop, daemon=True)
        self._thread.start()
        logger.info(
            f"Started ramdrive syncer: {self.source_dir} -> {self.target_dir} "
            f"(every {self.interval}s)"
        )

    def stop(self, final_sync: bool = True) -> None:
        """Stop background sync and optionally perform final sync."""
        self._running = False
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None

        if final_sync:
            logger.info("Performing final sync before shutdown...")
            self.sync_now()

    def sync_now(self) -> bool:
        """Perform immediate sync."""
        with self._sync_lock:
            try:
                success = self._copy_files()
                self._last_sync_time = time.time()
                self._sync_count += 1
                if not success:
                    self._error_count += 1

                if self.on_complete:
                    self.on_complete(self.source_dir, self.target_dir, success)

                return success

            except (OSError, sqlite3.Error, ValueError) as e:
                logger.error(f"Sync failed: {e}")
                self._error_count += 1
                if self.on_complete:
                    self.on_complete(self.source_dir, self.target_dir, False)
                return False

    def _sync_loop(self) -> None:
        """Background sync loop."""
        while self._running:
            if self._stop_event.wait(self.interval):
                break
            if self._running:
                try:
                    self.sync_now()
                except Exception:
                    logger.exception("Ramdrive sync failed unexpectedly; it goes on at the next interval")

    def _matches_patterns(self, rel_path: Path) -> bool:
        name = rel_path.name
        rel_posix = rel_path.as_posix()
        for pattern in self.patterns:
            if not pattern:
                continue
            if "/" in pattern:
                if PurePosixPath(rel_posix).match(pattern) or fnmatch.fnmatch(rel_posix, pattern):
                    return True
            elif fnmatch.fnmatch(name, pattern):
                return True
        return False

    def _marker_path(self) -> Path:
        return self.source_dir / _MARKER_NAME

    def _load_marker_data(self) -> dict[str, dict[str, str]]:
        marker = self._marker_path()
        if marker.is_symlink() or not marker.exists():
            return {}
        try:
            raw = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            logger.warning(f"Cannot read ramdrive marker {marker}: {e}")
            return {}
        if not isinstance(raw, dict) or not isinstance(raw.get("targets"), dict):
            logger.warning(f"Invalid ramdrive marker format in {marker}")
            return {}
        cleaned: dict[str, dict[str, str]] = {}
        for target_key, mapping in raw["targets"].items():
            if not isinstance(target_key, str) or not isinstance(mapping, dict):
                continue
            valid_map: dict[str, str] = {}
            for rel_key, disk_name in mapping.items():
                if (
                    isinstance(rel_key, str)
                    and isinstance(disk_name, str)
                    and disk_name
                    and disk_name not in (".", "..")
                    and "/" not in disk_name
                    and "\\" not in disk_name
                ):
                    valid_map[rel_key] = disk_name
            cleaned[target_key] = valid_map
        return cleaned

    def _save_target_map(self, target_key: str, target_map: dict[str, str]) -> None:
        marker = self._marker_path()
        if marker.is_symlink():
            raise OSError(f"Refusing to write marker through symlink: {marker}")
        all_targets = self._load_marker_data()
        all_targets[target_key] = dict(target_map)
        payload = json.dumps({"targets": all_targets}, sort_keys=True).encode("utf-8")
        tmp_path: Path | None = None
        replaced = False
        try:
            fd, tmp_name = tempfile.mkstemp(
                dir=self.source_dir,
                prefix=f"{_MARKER_NAME}.",
                suffix=_TMP_SUFFIX,
            )
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "wb") as out_f:
                out_f.write(payload)
                out_f.flush()
            os.replace(tmp_path, marker)
            replaced = True
        finally:
            if not replaced and tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _prepare_target_dir(self, src_root: Path, dst_root: Path, rel_parent: Path) -> Path | None:
        """Return the folder for a file, or None if it would lead somewhere that isn't allowed."""
        current = self.target_dir
        allowed_root = dst_root
        for part in rel_parent.parts:
            if part in ("", "."):
                continue
            if part == "..":
                return None
            current = current / part
            if current.is_symlink():
                if not _leads_to_storage_drive(current, src_root):
                    return None
                allowed_root = Path(os.path.realpath(current))
            real = Path(os.path.realpath(current))
            if allowed_root != dst_root and (real == src_root or src_root in real.parents):
                return None  # The RAM disk is further down in the linked folder
            if not current.exists():
                current.mkdir(exist_ok=True)
        resolved = Path(os.path.realpath(current))
        if resolved != allowed_root and allowed_root not in resolved.parents:
            return None
        return current

    def _copy_files(self) -> bool:
        """Sync matching files from source_dir to target_dir safely."""
        self.target_dir.mkdir(parents=True, exist_ok=True)
        if not self.source_dir.exists():
            return True
        with _locked(self.source_dir / _LOCK_NAME):
            return self._copy_files_locked()

    def _copy_files_locked(self) -> bool:
        src_root = Path(os.path.realpath(self.source_dir))
        dst_root = Path(os.path.realpath(self.target_dir))
        if src_root == dst_root:
            logger.warning(f"Source and target directories are the same ({src_root}); skipping sync")
            return True

        target_inside_source = src_root in dst_root.parents
        source_inside_target = dst_root in src_root.parents
        target_key = str(dst_root)
        target_map = self._load_marker_data().get(target_key, {})

        all_ok = True
        synced = 0

        def _on_walk_error(err: OSError) -> None:
            nonlocal all_ok
            logger.error(f"Cannot scan ramdrive folder {err.filename}: {err}")
            all_ok = False

        for dirpath, dirnames, filenames in os.walk(
            self.source_dir, followlinks=False, onerror=_on_walk_error
        ):
            current_dir = Path(dirpath)
            rel_dir = current_dir.relative_to(self.source_dir)

            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                child = current_dir / dname
                if child.is_symlink():
                    continue
                child_real = Path(os.path.realpath(child))
                if target_inside_source and child_real == dst_root:
                    continue
                if source_inside_target:
                    projected = dst_root / rel_dir / dname
                    if projected == src_root or src_root in projected.parents:
                        continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                if (
                    fname == _MARKER_NAME
                    or fname.startswith(f"{_MARKER_NAME}.")
                    or (fname.startswith(_TMP_PREFIX) and fname.endswith(_TMP_SUFFIX))
                    or fname.lower().endswith(_SQLITE_SIDECAR_SUFFIXES)
                ):
                    continue

                src_file = current_dir / fname
                if src_file.is_symlink() or not src_file.is_file():
                    continue

                rel_path = rel_dir / fname
                if not self._matches_patterns(rel_path):
                    continue

                ok, copied = self._sync_one_file(
                    src_file=src_file,
                    rel_path=rel_path,
                    src_root=src_root,
                    dst_root=dst_root,
                    source_inside_target=source_inside_target,
                    target_key=target_key,
                    target_map=target_map,
                )
                if ok:
                    if copied:
                        synced += 1
                else:
                    all_ok = False

        logger.debug(f"Synced {synced} files: {self.source_dir} -> {self.target_dir}")
        return all_ok

    def _sync_one_file(
        self,
        *,
        src_file: Path,
        rel_path: Path,
        src_root: Path,
        dst_root: Path,
        source_inside_target: bool,
        target_key: str,
        target_map: dict[str, str],
    ) -> tuple[bool, bool]:
        """Copy one file atomically. Returns (ok, copied)."""
        rel_posix = rel_path.as_posix()
        is_db = _is_db_name(rel_path.name)
        tmp_path: Path | None = None
        final_dst: Path | None = None
        claimed_state: tuple | None = None
        replaced = False
        try:
            sig = _file_signature(src_file, is_db=is_db)
            # A linked folder may lead somewhere else next time, where a file of this name isn't ours.
            # And two of them may lead to the same place, where each file needs a name of its own
            real_parent = Path(os.path.realpath(self.target_dir / rel_path.parent))
            map_key = rel_posix if real_parent == dst_root / rel_path.parent else f"{rel_posix} -> {real_parent}"
            mapped_name = target_map.get(map_key)
            if mapped_name is not None and rel_posix in self._synced_signatures:
                known_copy = self.target_dir / rel_path.parent / mapped_name
                if known_copy.exists() and self._synced_signatures[rel_posix] == (sig, _disk_state(known_copy)):
                    return True, False

            dst_parent = self._prepare_target_dir(src_root, dst_root, rel_path.parent)
            if dst_parent is None:
                logger.error(f"Refusing to write outside target directory for {rel_posix}")
                return False, False

            dst_parent_real = Path(os.path.realpath(dst_parent))
            if source_inside_target and (
                dst_parent_real == src_root or src_root in dst_parent_real.parents
            ):
                logger.warning(f"Skipping {rel_posix}: target lies inside source directory")
                return True, False

            fd, tmp_name = tempfile.mkstemp(
                dir=dst_parent,
                prefix=_TMP_PREFIX,
                suffix=_TMP_SUFFIX,
            )
            tmp_path = Path(tmp_name)

            if is_db:
                os.close(fd)
                _backup_sqlite(src_file, tmp_path)
            else:
                _copy_file_bytes(src_file, fd)
            shutil.copymode(src_file, tmp_path)

            # Only a file that this RAM disk wrote may be replaced
            final_name = mapped_name or rel_path.name
            final_dst = dst_parent / final_name
            if Path(os.path.realpath(dst_parent)) != real_parent:  # Somebody has just changed a link
                logger.error(f"Refusing to write outside target directory: {final_dst}")
                return False, False
            if final_dst.exists() and os.path.samefile(src_file, final_dst):
                logger.warning(f"Skipping {rel_posix}: source and destination are the same file")
                return True, False

            state = claimed_state = _claim(final_dst)
            if claimed_state is None:
                if mapped_name is not None and final_dst.is_file() and not final_dst.is_symlink():
                    state = _disk_state(final_dst)
                if state is None or not _file_continues(tmp_path, final_dst, rel_path.name):
                    usual_dst = final_dst
                    final_dst, claimed_state = _claim_dated_name(dst_parent, rel_path.name)
                    final_name = final_dst.name
                    state = claimed_state
                    logger.warning(
                        f"{usual_dst} stays as it is, because it may hold other data. "
                        f"{rel_posix} from the RAM disk goes to {final_dst}. "
                        "Programs that look for the usual file name will not find it there."
                    )

            if mapped_name != final_name:
                target_map[map_key] = final_name
                try:
                    self._save_target_map(target_key, target_map)
                except OSError:
                    if mapped_name is None:
                        del target_map[map_key]
                    else:
                        target_map[map_key] = mapped_name
                    raise

            if _disk_state(final_dst) != state:
                if claimed_state is not None:  # The reserved name now belongs to the other program
                    del target_map[map_key]
                    self._save_target_map(target_key, target_map)
                raise OSError(f"another program just changed {final_dst}; the next sync tries again")

            os.replace(tmp_path, final_dst)
            replaced = True
            self._synced_signatures[rel_posix] = (sig, _disk_state(final_dst))
            return True, True

        except (OSError, sqlite3.Error, ValueError) as e:
            logger.error(f"Failed to sync {rel_posix}: {e}")
            return False, False
        finally:
            if not replaced:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                if claimed_state and os.path.lexists(final_dst) and _disk_state(final_dst) == claimed_state:
                    final_dst.unlink()  # Still the empty file from above

    @property
    def stats(self) -> dict:
        """Get sync statistics."""
        return {
            "sync_count": self._sync_count,
            "error_count": self._error_count,
            "last_sync_time": self._last_sync_time,
            "source_dir": str(self.source_dir),
            "target_dir": str(self.target_dir),
            "interval": self.interval,
        }


def add_ramdrive_args(parser, include_auto: bool = True) -> None:
    """Add standard ramdrive arguments to an argparse parser.

    Args:
        parser: argparse.ArgumentParser instance.
        include_auto: Whether to include --auto-ramdrive flag.
    """
    group = parser.add_argument_group("Storage Options")
    group.add_argument(
        "--ram-storage", "--ramdrive",
        action="store_true",
        help="Use RAM-backed storage (/dev/shm) for faster I/O"
    )
    if include_auto:
        group.add_argument(
            "--auto-ramdrive",
            action="store_true",
            help="Auto-detect if ramdrive should be used (RAM-rich + disk-limited machines)"
        )
    group.add_argument(
        "--data-dir",
        type=str,
        default="",
        help="Override data directory path"
    )
    group.add_argument(
        "--sync-interval",
        type=int,
        default=0,
        help="Sync ramdrive to disk every N seconds (0 = no sync)"
    )
    group.add_argument(
        "--sync-target",
        type=str,
        default="",
        help="Target directory for ramdrive sync"
    )


def get_config_from_args(args, data_path: Path | None = None) -> RamdriveConfig:
    """Create RamdriveConfig from parsed arguments.

    Args:
        args: Parsed argparse namespace with ramdrive arguments.
        data_path: Optional path to check disk space for auto-detection.

    Returns:
        RamdriveConfig instance.
    """
    # Determine if ramdrive should be used
    force_ramdrive = getattr(args, "ram_storage", False)
    auto_ramdrive = getattr(args, "auto_ramdrive", False)

    if auto_ramdrive and not force_ramdrive:
        # Auto-detect based on system resources
        prefer_ramdrive = should_use_ramdrive(data_path=data_path)
        if prefer_ramdrive:
            logger.info("Auto-detection recommends using ramdrive")
    else:
        prefer_ramdrive = force_ramdrive

    return RamdriveConfig(
        prefer_ramdrive=prefer_ramdrive,
        fallback_path=getattr(args, "data_dir", ""),
        sync_interval=getattr(args, "sync_interval", 0),
        sync_target=getattr(args, "sync_target", ""),
    )


# Module-level convenience for checking ramdrive status
_cached_status: RamdriveStatus | None = None


def is_ramdrive_available(min_free_gb: float = 1.0) -> bool:
    """Quick check if ramdrive is available with sufficient space."""
    global _cached_status
    if _cached_status is None:
        _cached_status = detect_ramdrive()
    return _cached_status.available and _cached_status.free_gb >= min_free_gb


def get_ramdrive_path() -> Path | None:
    """Get the ramdrive path if available."""
    global _cached_status
    if _cached_status is None:
        _cached_status = detect_ramdrive()
    return _cached_status.path if _cached_status.available else None


@dataclass
class SystemResources:
    """System resource information for auto-detection."""
    total_ram_gb: float = 0.0
    available_ram_gb: float = 0.0
    total_disk_gb: float = 0.0
    free_disk_gb: float = 0.0
    disk_usage_percent: float = 0.0
    ramdrive_free_gb: float = 0.0
    is_ram_rich: bool = False
    is_disk_limited: bool = False
    recommend_ramdrive: bool = False


def get_system_resources(data_path: Path | None = None) -> SystemResources:
    """Detect system resources to determine if ramdrive should be preferred.

    Args:
        data_path: Path to check disk space for. Defaults to current directory.

    Returns:
        SystemResources with RAM/disk info and recommendations.
    """
    resources = SystemResources()

    # Get RAM info
    try:
        with open("/proc/meminfo") as f:
            meminfo = f.read()
        for line in meminfo.split("\n"):
            if line.startswith("MemTotal:"):
                resources.total_ram_gb = int(line.split()[1]) / (1024 * 1024)
            elif line.startswith("MemAvailable:"):
                resources.available_ram_gb = int(line.split()[1]) / (1024 * 1024)
    except (FileNotFoundError, PermissionError):
        # macOS or other system - try sysctl
        try:
            import subprocess
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                resources.total_ram_gb = int(result.stdout.strip()) / (1024 ** 3)
                # Estimate available as 70% of total on macOS
                resources.available_ram_gb = resources.total_ram_gb * 0.7
        except (subprocess.SubprocessError, ValueError):
            pass

    # Get disk info
    check_path = data_path or Path.cwd()
    try:
        usage = shutil.disk_usage(check_path)
        resources.total_disk_gb = usage.total / (1024 ** 3)
        resources.free_disk_gb = usage.free / (1024 ** 3)
        resources.disk_usage_percent = (usage.used / usage.total) * 100
    except (OSError, PermissionError):
        pass

    # Get ramdrive info
    ramdrive_status = detect_ramdrive()
    if ramdrive_status.available:
        resources.ramdrive_free_gb = ramdrive_status.free_gb

    # Determine if machine is RAM-rich
    # RAM-rich: > 32GB total RAM or > 16GB available
    resources.is_ram_rich = (
        resources.total_ram_gb > 32 or
        resources.available_ram_gb > 16
    )

    # Determine if disk is limited
    # Disk-limited: < 50GB free OR > DISK_SYNC_TARGET_PERCENT used OR total < 100GB
    # See app.config.thresholds for canonical disk thresholds (70/85/90%)
    resources.is_disk_limited = (
        resources.free_disk_gb < 50 or
        resources.disk_usage_percent > 70 or  # DISK_SYNC_TARGET_PERCENT
        resources.total_disk_gb < 100
    )

    # Recommend ramdrive if:
    # 1. RAM-rich AND disk-limited, OR
    # 2. Ramdrive has > 8GB free and disk usage > 60%, OR
    # 3. Ramdrive has more free space than disk
    resources.recommend_ramdrive = (
        (resources.is_ram_rich and resources.is_disk_limited) or
        (resources.ramdrive_free_gb > 8 and resources.disk_usage_percent > 60) or
        (resources.ramdrive_free_gb > resources.free_disk_gb and resources.ramdrive_free_gb > 4)
    )

    return resources


def should_use_ramdrive(
    data_path: Path | None = None,
    min_ramdrive_gb: float = 4.0,
    force: bool | None = None,
) -> bool:
    """Determine if ramdrive should be used based on system resources.

    Args:
        data_path: Path to check disk space for.
        min_ramdrive_gb: Minimum ramdrive space required.
        force: If provided, override auto-detection.

    Returns:
        True if ramdrive should be used.
    """
    if force is not None:
        return force

    resources = get_system_resources(data_path)

    if not is_ramdrive_available(min_ramdrive_gb):
        return False

    return resources.recommend_ramdrive


def get_auto_storage_path(
    base_name: str = "data",
    subdirectory: str = "",
    fallback_path: Path | None = None,
    min_ramdrive_gb: float = 4.0,
    force_ramdrive: bool | None = None,
) -> tuple[Path, bool]:
    """Automatically select storage path based on system resources.

    This is the main entry point for scripts that want automatic
    ramdrive selection based on machine characteristics.

    Args:
        base_name: Base directory name (e.g., "games", "training").
        subdirectory: Subdirectory within the storage location.
        fallback_path: Path to use if ramdrive not available/recommended.
        min_ramdrive_gb: Minimum ramdrive space required.
        force_ramdrive: Override auto-detection (True=force ramdrive, False=force disk).

    Returns:
        Tuple of (path, using_ramdrive).
    """
    use_ramdrive = should_use_ramdrive(
        data_path=fallback_path,
        min_ramdrive_gb=min_ramdrive_gb,
        force=force_ramdrive,
    )

    if use_ramdrive:
        ramdrive_status = detect_ramdrive()
        if ramdrive_status.available:
            path = ramdrive_status.path / RINGRIFT_SUBDIR
            if subdirectory:
                path = path / subdirectory
            path = path / base_name
            path.mkdir(parents=True, exist_ok=True)
            logger.info(
                f"Auto-selected ramdrive storage: {path} "
                f"(ramdrive: {ramdrive_status.free_gb:.1f}GB free)"
            )
            return path, True

    # Fall back to disk
    if fallback_path:
        path = fallback_path / base_name
    else:
        path = AI_SERVICE_ROOT / "data" / base_name

    if subdirectory:
        path = path.parent / subdirectory / path.name

    path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Using disk storage: {path}")
    return path, False


def log_storage_recommendation(data_path: Path | None = None) -> None:
    """Log storage recommendation based on system resources.

    Useful for debugging and understanding why ramdrive was/wasn't selected.
    """
    resources = get_system_resources(data_path)
    ramdrive_status = detect_ramdrive()

    logger.info("=" * 60)
    logger.info("STORAGE AUTO-DETECTION REPORT")
    logger.info("=" * 60)
    logger.info(f"System RAM:     {resources.total_ram_gb:.1f}GB total, {resources.available_ram_gb:.1f}GB available")
    logger.info(f"Disk:           {resources.total_disk_gb:.1f}GB total, {resources.free_disk_gb:.1f}GB free ({resources.disk_usage_percent:.1f}% used)")
    logger.info(f"Ramdrive:       {ramdrive_status.path} - {resources.ramdrive_free_gb:.1f}GB free" if ramdrive_status.available else "Ramdrive:       Not available")
    logger.info(f"RAM-rich:       {'Yes' if resources.is_ram_rich else 'No'}")
    logger.info(f"Disk-limited:   {'Yes' if resources.is_disk_limited else 'No'}")
    logger.info(f"Recommendation: {'USE RAMDRIVE' if resources.recommend_ramdrive else 'USE DISK'}")
    logger.info("=" * 60)
