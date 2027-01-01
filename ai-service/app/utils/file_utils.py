"""File operation utilities for safe, atomic file handling.

This module provides utilities for file operations that are safe against
crashes, interruptions, and concurrent access.

Usage:
    from app.utils.file_utils import atomic_write, read_safe, write_atomic

    # Atomic write with context manager
    with atomic_write("/path/to/file.txt") as f:
        f.write("content")

    # Safe read with fallback
    content = read_safe("/path/to/file.txt", default="")

    # Convenience functions
    write_atomic("/path/to/file.txt", "content")
"""

from __future__ import annotations

import contextlib
import os
import shutil
import stat
import tempfile
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path


def prepare_staged_file(
    staged: str | Path,
    target: str | Path,
    *,
    sync: bool = True,
) -> None:
    """Flush a staged file to disk and match an existing target's permissions."""
    staged_path = Path(staged)
    if sync:
        with contextlib.suppress(OSError), staged_path.open("rb") as f:
            os.fsync(f.fileno())
    try:
        target_mode = stat.S_IMODE(Path(target).stat().st_mode)
    except OSError:
        return
    with contextlib.suppress(OSError):
        os.chmod(staged_path, target_mode)


def atomic_copy_file(src: str | Path, dst: str | Path, *, sync: bool = True) -> None:
    """Copy a file via sibling staging, fsync, mode preservation, and atomic replace."""
    src_path, dst_path = Path(src), Path(dst)
    if dst_path.exists() and os.path.samefile(src_path, dst_path):
        return
    with atomic_output_path(dst_path) as staged:
        shutil.copy2(src_path, staged)
        prepare_staged_file(staged, dst_path, sync=sync)


def atomic_symlink(target: str | Path, link_path: str | Path) -> None:
    """Create or update a symlink atomically without removing any live link first."""
    dst = Path(link_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = dst.parent / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_link.symlink_to(target)
        os.replace(tmp_link, dst)
    finally:
        if tmp_link.is_symlink() or tmp_link.exists():
            with contextlib.suppress(OSError):
                tmp_link.unlink()


@contextmanager
def atomic_output_path(
    path: str | Path, *, temp_suffix: str | None = None, staging_prefix: str = ".atomic-"
) -> Generator[Path, None, None]:
    """Stage one output privately on the target volume, then publish on success.

    With a suffix, preserve the callback's expected filename inside the private
    directory. A storage backend can identify its own in-flight transfers by
    the staging directory prefix. Close the output before leaving the context.
    """
    path = Path(path).absolute()
    name = "payload" if temp_suffix is None else path.with_suffix(path.suffix + temp_suffix).name
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=staging_prefix) as staging:
        staged = Path(staging) / name
        yield staged
        os.replace(staged, path)


@contextmanager
def atomic_write(
    path: str | Path,
    mode: str = "w",
    encoding: str = "utf-8",
    sync: bool = False,
) -> Generator:
    """Write to a file atomically using a temporary file and rename.

    This ensures that the file is either fully written or not modified at all,
    preventing partial writes on crash or interrupt.

    Args:
        path: Target file path
        mode: File mode ("w" for text, "wb" for binary)
        encoding: Text encoding (ignored for binary mode)
        sync: If True, fsync before rename (slower but safer)

    Yields:
        File object for writing

    Example:
        with atomic_write("config.json") as f:
            json.dump(data, f, indent=2)

        with atomic_write("data.bin", mode="wb") as f:
            f.write(binary_data)
    """
    path = Path(path).absolute()
    # The kernel applies the current umask without a process-wide change.
    with atomic_output_path(path) as tmp_path, tmp_path.open(mode, encoding=None if "b" in mode else encoding) as f:
        yield f
        f.flush()
        try:
            target_mode = stat.S_IMODE(path.stat().st_mode)
        except FileNotFoundError:
            pass  # Keep the mode assigned at creation.
        else:
            os.fchmod(f.fileno(), target_mode)
        if sync:
            os.fsync(f.fileno())


def write_atomic(
    path: str | Path,
    content: str | bytes,
    encoding: str = "utf-8",
    sync: bool = False,
) -> None:
    """Write content to a file atomically.

    Convenience function for atomic file writes without context manager.

    Args:
        path: Target file path
        content: Content to write (str or bytes)
        encoding: Text encoding (only used for str content)
        sync: If True, fsync before rename

    Example:
        write_atomic("config.txt", "key=value")
        write_atomic("data.bin", b"\\x00\\x01\\x02")
    """
    mode = "wb" if isinstance(content, bytes) else "w"
    with atomic_write(path, mode=mode, encoding=encoding, sync=sync) as f:
        f.write(content)


def read_safe(
    path: str | Path,
    default: str | None = None,
    encoding: str = "utf-8",
) -> str | None:
    """Read a text file safely with fallback on error.

    Args:
        path: File to read
        default: Value to return if file doesn't exist or can't be read
        encoding: Text encoding

    Returns:
        File contents or default value

    Example:
        content = read_safe("config.txt", default="")
    """
    path = Path(path)
    if not path.exists():
        return default

    try:
        return path.read_text(encoding=encoding)
    except (OSError, UnicodeDecodeError):
        return default


def read_bytes_safe(
    path: str | Path,
    default: bytes | None = None,
) -> bytes | None:
    """Read a binary file safely with fallback on error.

    Args:
        path: File to read
        default: Value to return if file doesn't exist or can't be read

    Returns:
        File contents or default value
    """
    path = Path(path)
    if not path.exists():
        return default

    try:
        return path.read_bytes()
    except OSError:
        return default


def file_exists(path: str | Path) -> bool:
    """Check if a file exists (not a directory).

    Args:
        path: Path to check

    Returns:
        True if path exists and is a file
    """
    path = Path(path)
    return path.exists() and path.is_file()


def ensure_file_dir(path: str | Path) -> Path:
    """Ensure the parent directory of a file exists.

    Args:
        path: File path

    Returns:
        The path as a Path object
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def backup_file(
    path: str | Path,
    suffix: str = ".bak",
    overwrite: bool = True,
) -> Path | None:
    """Create a backup copy of a file.

    Args:
        path: File to backup
        suffix: Suffix for backup file
        overwrite: Whether to overwrite existing backup

    Returns:
        Path to backup file, or None if source doesn't exist
    """
    import shutil

    path = Path(path)
    if not path.exists():
        return None

    backup_path = path.with_suffix(path.suffix + suffix)
    if backup_path.exists() and not overwrite:
        return backup_path

    shutil.copy2(path, backup_path)
    return backup_path


def remove_safe(path: str | Path) -> bool:
    """Remove a file, returning success status.

    Args:
        path: File to remove

    Returns:
        True if file was removed, False if it didn't exist
    """
    path = Path(path)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def get_file_size(path: str | Path) -> int:
    """Get file size in bytes, or 0 if file doesn't exist.

    Args:
        path: File path

    Returns:
        File size in bytes, or 0 if not found
    """
    path = Path(path)
    try:
        return path.stat().st_size
    except (FileNotFoundError, OSError):
        return 0


def get_file_mtime(path: str | Path) -> float:
    """Get file modification time as Unix timestamp.

    Args:
        path: File path

    Returns:
        Modification time as float, or 0.0 if not found
    """
    path = Path(path)
    try:
        return path.stat().st_mtime
    except (FileNotFoundError, OSError):
        return 0.0


__all__ = [
    "atomic_copy_file",
    "atomic_output_path",
    "atomic_symlink",
    "atomic_write",
    "backup_file",
    "ensure_file_dir",
    "file_exists",
    "get_file_mtime",
    "get_file_size",
    "prepare_staged_file",
    "read_bytes_safe",
    "read_safe",
    "remove_safe",
    "write_atomic",
]
