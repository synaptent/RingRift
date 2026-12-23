"""Publish a prepared NPZ file without moving the last good output out of place."""

from __future__ import annotations

import contextlib
import os
import stat
import time
import uuid
from collections.abc import Callable
from pathlib import Path


class ExportBusyError(RuntimeError):
    """Another exporter holds the output lock."""


def _archive(live: Path) -> Path | None:
    try:
        mode = live.lstat().st_mode
    except FileNotFoundError:
        return None
    if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
        raise ValueError(f"Cannot archive non-file output: {live}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    for attempt in range(100):
        suffix = f"_{attempt}" if attempt else ""
        archive = Path(f"{live}.archived_{stamp}{suffix}")
        try:
            if stat.S_ISLNK(mode):
                archive.symlink_to(os.readlink(live))
            else:
                os.link(live, archive)
        except FileExistsError:
            continue
        return archive
    raise FileExistsError(f"No free archive name for {live}")


def _discard_redundant_archive(live: Path, archive: Path) -> None:
    # On an ambiguous replace failure keep the backup unless the original is still live.
    with contextlib.suppress(OSError):
        if live.is_symlink() and archive.is_symlink():
            if os.readlink(live) == os.readlink(archive):
                archive.unlink()
        elif os.path.samestat(live.lstat(), archive.lstat()):
            archive.unlink()


@contextlib.contextmanager
def _publication_lock(live: Path):
    """Only a holder of the current sidecar may publish or remove it."""
    import fcntl

    lock_path = Path(f"{live}.lock")
    for _ in range(3):
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ExportBusyError(f"Another export is writing to {live}") from exc
            # A previous writer can unlink this inode between open and flock.
            # In that case close the orphan and try the current name instead.
            held = os.fstat(lock.fileno())
            try:
                if not os.path.samestat(held, lock_path.lstat()):
                    continue
            except FileNotFoundError:
                continue
            try:
                yield
            finally:
                # Retire the name while still locked. Closing releases flock.
                with contextlib.suppress(OSError):
                    if os.path.samestat(held, lock_path.lstat()):
                        lock_path.unlink()
            return
    raise ExportBusyError(f"Export lock changed repeatedly for {live}")


def publish_npz(
    output_path: str | Path,
    write: Callable[[Path], None],
    validate: Callable[[Path], None],
    *,
    archive_existing: bool,
    require_absent: bool = False,
    on_published: Callable[[os.stat_result], None] | None = None,
) -> Path | None:
    """Write and validate beside the destination. Write and validation failures must raise.

    Return the archive path if an existing file was preserved. An archive requires
    hard-link support for regular files. An unsupported link leaves the live file intact.
    With require_absent, refuse any existing directory entry (including a dangling
    symlink) under the publication lock, before staging.
    An optional observer receives the committed inode's stat while locked.
    It must not raise or perform cache I/O. Missing stats skip notification.
    """
    live = Path(output_path)
    with _publication_lock(live):
        # A killed writer can leave a partial file. Dataset scans must never see it as an NPZ.
        temp = live.parent / f".{uuid.uuid4().hex}.partial"
        try:
            previous = live.lstat().st_mode
        except FileNotFoundError:
            previous = None
        if require_absent and previous is not None:
            raise FileExistsError(
                f"Output {live} already exists. Nothing was published. Choose a new --output path."
            )
        # New files follow the process umask. Keep replacements private until validated.
        mode = 0o666 if previous is None else 0o600
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        pinned = None
        try:
            os.close(fd)
            write(temp)
            validate(temp)
            if on_published is not None:
                # Keep the exact file we validated, even if the name changes.
                pinned = os.open(temp, os.O_RDONLY)
            if previous is not None and stat.S_ISREG(previous):
                temp.chmod(previous & 0o777)
            archive = _archive(live) if archive_existing else None
            try:
                os.replace(temp, live)
            except BaseException:
                if archive is not None:
                    _discard_redundant_archive(live, archive)
                raise
            if pinned is not None and on_published is not None:
                # Rename can change ctime. A failed observation cannot undo a commit.
                try:
                    published = os.fstat(pinned)
                except OSError:
                    pass
                else:
                    on_published(published)
            return archive
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        finally:
            if pinned is not None:
                with contextlib.suppress(OSError):
                    os.close(pinned)
