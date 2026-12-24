"""Replace a SQLite database on another node without mixing it with old side files.

SQLite reads ``x.db-wal`` or ``x.db-journal`` together with ``x.db``. If a push replaces
only ``x.db``, SQLite applies the old side file to the new database. It then shows old
rows, and its integrity check can still say "ok".

So a push copies the database under another name first (staged_path), then runs
install_command on the node. That deletes the old database before its side files and
moves the new one in last. If it stops halfway, there is no database at that path until
the next push, but never a new one next to old side files.

A program that has the old database open during the switch is not covered: SQLite deletes
``x.db-wal`` by name when it closes.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import shlex
from contextlib import suppress
from pathlib import Path

SIDE_FILES = ("-wal", "-shm", "-journal")

# Reads standard input. macOS nodes may only have md5.
_MD5 = "{ md5sum 2>/dev/null || md5 -q; }"


def quote_remote_path(path: str) -> str:
    """Quote a path for a remote shell command, keeping a leading ``~/`` expandable."""
    if path == "~":
        return path
    if path.startswith("~/"):
        return "~/" + shlex.quote(path[2:])
    if path.startswith("-"):
        path = f"./{path}"  # Otherwise commands read it as an option
    return shlex.quote(path)


def has_side_files(path: Path) -> bool:
    """Check whether a local database has side files, so that x.db alone is not all of it."""
    return any(Path(f"{path}{suffix}").exists() for suffix in SIDE_FILES)


def file_md5(path: Path) -> str:
    """Hash a file the way the commands below do on the node."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def _split(target: str) -> tuple[str, str]:
    folder, slash, name = target.rpartition("/")
    return folder + slash or "./", name


def staged_path(target: str, digest: str) -> str:
    """Name the copy that is not in place yet.

    It depends on the content, so a push can resume its own copy but never mixes two
    databases. It does not end in .db, so nothing on the node picks it up.
    """
    folder, name = _split(target)
    return f"{folder}.{name}.{digest[:12]}.push"


def is_staged_path(path: str) -> bool:
    return re.search(r"(^|/)\.[^/]+\.[0-9a-f]{12}\.push\Z", path) is not None


def _has_digest(path: str, digest: str) -> str:
    return f"[ \"$({_MD5} 2>/dev/null < {quote_remote_path(path)} | cut -d' ' -f1)\" = {digest} ]"


def discard_command(target: str, digest: str) -> str:
    """Build the command that deletes the copy at staged_path() if it is incomplete.

    It stays if its hash can't be computed, as it may be complete then.
    """
    staged = quote_remote_path(staged_path(target, digest))
    return (
        f"{{ sum=$(md5sum < {staged}) || sum=$(md5 -q < {staged}); }} 2>/dev/null && "
        f'sum=${{sum%% *}} && [ ${{#sum}} = 32 ] && [ "$sum" != {digest} ] && rm -f {staged}'
    )


def _is_in_place(target: str, digest: str) -> str:
    quoted = quote_remote_path(target)
    alone = " && ".join(f"[ ! -e {quoted}{suffix} ]" for suffix in SIDE_FILES)
    return f"{alone} && {_has_digest(target, digest)}"


def prepare_command(target: str, digest: str) -> str:
    """Build the command to run on the node before copying to staged_path().

    Prints "folder" if a folder is in the way and "unchanged" if there is nothing to copy.
    Also deletes copies of this database that a failed push left more than an hour ago.
    """
    folder, name = _split(target)
    staged_name = _split(staged_path(target, digest))[1]
    quoted_folder = quote_remote_path(folder)
    return (
        f"if [ -d {quote_remote_path(target)} ]; then echo folder; "
        f"elif {_is_in_place(target, digest)}; then echo unchanged; "
        f"else mkdir -p {quoted_folder} && find {quoted_folder} -maxdepth 1 -type f "
        f"-name {shlex.quote(f'.{name}.????????????.push*')} ! -name {shlex.quote(f'{staged_name}*')} "
        "-mmin +60 -delete; fi"
    )


def replace_database(staged: Path, target: Path) -> None:
    """Do what install_command does, for a node that fetched the copy itself."""
    if target.name.endswith(".db"):
        for suffix in ("", *SIDE_FILES):
            Path(f"{target}{suffix}").unlink(missing_ok=True)
    staged.replace(target)


def install_command(target: str, digest: str) -> str:
    """Build the command that puts the copy at staged_path() in place of the database.

    Fails without changing anything if the copy is incomplete. Can be repeated.
    """
    quoted = quote_remote_path(target)
    staged = staged_path(target, digest)
    old = " ".join([quoted, *(f"{quoted}{suffix}" for suffix in SIDE_FILES)])
    return (
        # The order matters, see the top of this file
        f"{{ [ ! -d {quoted} ] && {_has_digest(staged, digest)} && "
        f"rm -f {old} && mv -f {quote_remote_path(staged)} {quoted}; }} || "
        # The connection may have dropped after an earlier try did it
        f"{{ {_is_in_place(target, digest)}; }}"
    )


async def push_database(
    source: Path,
    node: str,
    remote_dest: str,
    ssh_opts: str,
    rsync_args: list[str],
    timeout: float,
) -> tuple[int | None, bytes]:
    """Copy a prepared database to node and put it in place. Returns the exit code and the error."""
    digest = await asyncio.to_thread(file_md5, source)
    staged = staged_path(remote_dest, digest)
    cmd = [
        "rsync",
        *rsync_args,
        "-e",
        ssh_opts,
        str(source),
        f"{node}:{staged}",
    ]

    async def run(command: list[str]) -> tuple[int | None, bytes, bytes]:
        proc = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except BaseException:  # Also if cancelled, or it would run on beside the next push
            with suppress(ProcessLookupError):
                proc.kill()
            raise
        return proc.returncode, stdout, stderr

    on_node = [*shlex.split(ssh_opts), node]
    returncode, state, stderr = await run([*on_node, prepare_command(remote_dest, digest)])
    if state.strip() == b"folder":
        return 1, f"Remote path is a folder, not a database: {remote_dest}".encode()
    if returncode == 0 and state.strip() != b"unchanged":
        returncode, _, stderr = await run(cmd)
        if returncode == 0:
            returncode, _, stderr = await run([*on_node, install_command(remote_dest, digest)])
            if returncode:
                # If a game was saved meanwhile, this copy is of no use, and the next push would
                # leave another beside it, as its digest differs. A complete one can be used again
                await run([*on_node, discard_command(remote_dest, digest)])
    return returncode, stderr
