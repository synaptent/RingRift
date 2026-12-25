"""Replace a SQLite database on another node without mixing it with old side files.

SQLite reads ``x.db-wal`` or ``x.db-journal`` together with ``x.db``. If a push replaces
only ``x.db``, SQLite applies the old side file to the new database. It then shows old
rows, and its integrity check can still say "ok".

So a push copies the database under another name first (staged_path), then runs
install_command on the node. Without old side files, the new database replaces the old one
in one step. Otherwise that deletes the old database before its side files and moves the
new one in last. If it stops halfway, there is no database at that path, but never a new one
next to old side files. The complete copy is at ``.x.db-checked`` then. Nothing cleans that up,
and the next push puts it back before it does anything else.

A program that has the old database open during the switch is not covered: SQLite deletes
``x.db-wal`` by name when it closes.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import inspect
import logging
import os
import pathlib
import re
import shlex
import sqlite3
import sys
import time
from contextlib import closing, suppress
from pathlib import Path

logger = logging.getLogger(__name__)

SIDE_FILES = ("-wal", "-shm", "-journal")
REPLACEMENT_REFUSED_PREFIX = "DATABASE_REPLACEMENT_REFUSED:"
CANNOT_CHECK_PREFIX = f"{REPLACEMENT_REFUSED_PREFIX} cannot check:"
INCOMPLETE_COPY = "Staged database missing or incomplete"
PUT_BACK_PREFIX = "DATABASE_PUT_BACK:"
LOCK_WAIT_SECONDS = 60.0

# Reads standard input. macOS nodes may only have md5.
_MD5 = "{ md5sum 2>/dev/null || md5 -q; }"


class DatabaseReplacementRefusedError(RuntimeError):
    """Raised when replacing a database would lose games or the target cannot be checked."""


def raise_if_refused(message: str | bytes | None) -> None:
    """Raise DatabaseReplacementRefusedError if the output of a node says that it refused a copy."""
    if isinstance(message, bytes):
        message = message.decode("utf-8", errors="replace")
    for line in (message or "").splitlines():
        if REPLACEMENT_REFUSED_PREFIX in line:
            raise DatabaseReplacementRefusedError(line[line.index(REPLACEMENT_REFUSED_PREFIX):].strip())


def check_database_replacement(staged: str, target: str) -> str | None:
    """Return None if staged may replace target, or one line that says why not.

    It may not if a game would be missing, have fewer moves, or be unfinished again. A game
    that is unfinished in the target doesn't count, as its program may have dropped it since.
    The status alone doesn't say that: a game stopped at the move limit is saved as "active".

    The line starts with CANNOT_CHECK_PREFIX if the two could not be compared. The copy can be
    good then, so it should not be deleted.

    Uses only the Python standard library, as install_command() runs its source on the node.
    """
    conn = None
    try:
        if os.path.isdir(target):
            return f"{REPLACEMENT_REFUSED_PREFIX} target is a folder"
        if not os.path.exists(target):
            return None
        has_side_file = any(
            os.path.exists(target + suffix) and os.path.getsize(target + suffix) for suffix in ("-wal", "-journal")
        )
        if not os.path.getsize(target):
            if has_side_file:  # SQLite would delete it
                return f"{CANNOT_CHECK_PREFIX} target is empty, but its side file is not"
            return None

        def attach(path: str, name: str, options: str) -> set[str]:
            """Attach a database and return its tables."""
            conn.execute(f"ATTACH DATABASE ? AS {name}", (f"{pathlib.Path(path).resolve().as_uri()}?{options}",))
            return {row[0] for row in conn.execute(f"SELECT name FROM {name}.sqlite_master WHERE type = 'table'")}

        def columns(table: str) -> set[str]:
            schema, name = table.split(".")
            return {row[1] for row in conn.execute(f"PRAGMA {schema}.table_info({name})")}

        conn = sqlite3.connect(":memory:", uri=True, timeout=30.0)
        try:
            old_tables = attach(target, "old", "mode=ro")
        except sqlite3.OperationalError as exc:
            # macOS's SQLite can't open a closed WAL database for reading only. A locked one stays refused
            if has_side_file or "unable to open" not in str(exc):
                raise
            conn.close()
            conn = sqlite3.connect(":memory:", uri=True, timeout=30.0)
            old_tables = attach(target, "old", "mode=ro&immutable=1")
        if "games" not in old_tables:
            return None

        new_tables = attach(staged, "new", "mode=ro&immutable=1")
        if "games" not in new_tables:
            return f"{REPLACEMENT_REFUSED_PREFIX} staged copy has no games table"

        def unfinished(schema: str, alias: str) -> str:
            if not {"game_status", "completed_at"} <= columns(f"{schema}.games"):
                return "0"
            status = f"{alias}.game_status IN ('waiting', 'active', 'paused', 'in_progress')"
            return f"COALESCE({status} AND {alias}.completed_at IS NULL, 0)"

        joins = "LEFT JOIN new.games AS n ON n.game_id = o.game_id"
        lost = f"n.game_id IS NULL OR {unfinished('new', 'n')}"
        if "total_moves" in columns("old.games") & columns("new.games"):
            lost += " OR n.total_moves IS NULL AND o.total_moves IS NOT NULL OR n.total_moves < o.total_moves"
        if "game_moves" in old_tables:
            # Rows can stay when the moves in them are lost, see LostMovesError
            has_json = "move_json" in columns("old.game_moves")
            moves = "COUNT(NULLIF(move_json, ''))" if has_json else "COUNT(*)"
            count = f"(SELECT game_id, {moves} AS moves FROM {{}}.game_moves GROUP BY game_id)"
            joins += f" LEFT JOIN {count.format('old')} AS om ON om.game_id = o.game_id"
            if "game_moves" in new_tables and (not has_json or "move_json" in columns("new.game_moves")):
                joins += f" LEFT JOIN {count.format('new')} AS nm ON nm.game_id = o.game_id"
                lost += " OR COALESCE(nm.moves, 0) < COALESCE(om.moves, 0)"
            else:
                lost += " OR om.moves > 0"
        lost = f"({lost}) AND NOT {unfinished('old', 'o')}"
        missing = conn.execute(f"SELECT COUNT(*) FROM old.games AS o {joins} WHERE {lost}").fetchone()[0]
        if missing:
            return f"{REPLACEMENT_REFUSED_PREFIX} {missing} target games missing or shorter in staged copy"
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{CANNOT_CHECK_PREFIX} {exc}"
    finally:
        if conn is not None:
            conn.close()


def _lock_path(target: str | Path) -> pathlib.Path:
    """Return the flock file beside target. Never deleted, so two senders never lock two inodes."""
    resolved = pathlib.Path(target).expanduser().resolve()
    return resolved.with_name(f".{resolved.name}-lock")


def _open_lock(target: str) -> int:
    path = _lock_path(target)
    try:
        return os.open(path, os.O_CREAT | os.O_RDWR, 0o666)  # NFS needs it writable
    except PermissionError:
        return os.open(path, os.O_RDONLY)  # Another user made it


def _md5_of(path: str) -> str:
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            md5.update(chunk)
    return md5.hexdigest()


def _replace_locked(staged: str, target: str, digest: str = "") -> str | None:
    """Check the copy and put it in place while holding a lock. Returns one line if it didn't.

    The lock covers the target only. Another push can still delete the copy as an old one, or
    write to it again. So it first gets a name that only the holder of the lock uses, and then
    its digest is checked. If this is killed, the next push takes that name over, or the clean-up
    in prepare_command() finds it after an hour.
    """
    target = os.path.expanduser(target)
    try:
        lock_fd = _open_lock(target)
    except OSError as exc:
        return f"{CANNOT_CHECK_PREFIX} {exc}"
    try:
        deadline = time.monotonic() + LOCK_WAIT_SECONDS
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return f"{CANNOT_CHECK_PREFIX} timed out waiting for lock on {target}"
                time.sleep(min(0.05, remaining))
            except OSError as exc:
                return f"{CANNOT_CHECK_PREFIX} {exc}"
        folder, name = os.path.split(target)
        checked = os.path.join(folder, f".{name}-checked")
        if os.path.exists(checked) and not os.path.exists(target):
            for suffix in SIDE_FILES:
                with suppress(FileNotFoundError):
                    os.unlink(f"{target}{suffix}")
            os.replace(checked, target)
            print(f"{PUT_BACK_PREFIX} {checked} is {target} now, as an earlier switch stopped halfway", file=sys.stderr)
        # In the folder of the target, so that the last step can't fail for being on another disk
        own = os.path.join(folder, f".{name}.{digest[:12] or 'x' * 12}.push.own")
        try:
            os.rename(staged, own)
        except FileNotFoundError:  # Maybe another sender with the same content used it
            return INCOMPLETE_COPY
        except OSError as exc:
            return f"{CANNOT_CHECK_PREFIX} {exc}"
        with suppress(OSError):
            os.utime(own)  # Senders with older code go by the time that rsync took from the source
        complete = False
        try:
            complete = not digest or _md5_of(own) == digest
            if not complete:
                return INCOMPLETE_COPY
            refusal = check_database_replacement(own, target)
            if refusal is not None:
                return refusal
            # A program may have made a new database since an earlier switch stopped halfway
            if os.path.exists(checked) and check_database_replacement(own, checked) is not None:
                return f"{CANNOT_CHECK_PREFIX} {checked} is left from a switch that stopped halfway and has other games"
            if any(os.path.exists(f"{target}{suffix}") for suffix in SIDE_FILES):
                # The order matters, see the top of this file
                os.replace(own, checked)
                for suffix in ("", *SIDE_FILES):
                    with suppress(FileNotFoundError):
                        os.unlink(f"{target}{suffix}")
                os.replace(checked, target)
            else:
                os.replace(own, target)
                with suppress(FileNotFoundError):
                    os.unlink(checked)
            return None
        finally:
            if os.path.exists(own):  # Not used, so the next try needs it under its old name
                if complete or not os.path.exists(staged):
                    os.replace(own, staged)
                else:
                    os.unlink(own)
    finally:
        os.close(lock_fd)


_REMOTE_CHECK_SCRIPT = (
    "import fcntl, hashlib, os, pathlib, sqlite3, sys, time\n"
    "from contextlib import suppress\n"
    f"SIDE_FILES = {SIDE_FILES!r}\n"
    f"INCOMPLETE_COPY = {INCOMPLETE_COPY!r}\n"
    f"PUT_BACK_PREFIX = {PUT_BACK_PREFIX!r}\n"
    # In two parts, as a shell can print this whole command, for example if it was killed.
    # That must not look like a refusal
    f"REPLACEMENT_REFUSED_PREFIX = {REPLACEMENT_REFUSED_PREFIX[:9]!r} {REPLACEMENT_REFUSED_PREFIX[9:]!r}\n"
    f"CANNOT_CHECK_PREFIX = REPLACEMENT_REFUSED_PREFIX + {CANNOT_CHECK_PREFIX.removeprefix(REPLACEMENT_REFUSED_PREFIX)!r}\n"
    + "\n".join(
        inspect.getsource(function)
        for function in (check_database_replacement, _lock_path, _open_lock, _md5_of, _replace_locked)
    )
    + "\n"
    "refusal = _replace_locked(*sys.argv[1:])\n"
    "if refusal is not None:\n"
    "    sys.stderr.write(refusal + '\\n')\n"
    "    sys.exit(1 if refusal.startswith((CANNOT_CHECK_PREFIX, INCOMPLETE_COPY)) else 3)\n"
)


def quote_remote_path(path: str) -> str:
    """Quote a path for a remote shell command, keeping a leading ``~/`` expandable."""
    if path == "~":
        return path
    if path.startswith("~/"):
        return "~/" + shlex.quote(path[2:])
    if path.startswith("-"):
        path = f"./{path}"  # Otherwise commands read it as an option
    return shlex.quote(path)


def uses_reserved_name(path: str) -> bool:
    """Check whether another node names a file or folder that only SQLite or a replacement here may make.

    A folder can't have the name of a database either.
    """
    parts = Path(path).parts
    return any(map(is_helper_name, parts)) or any(part.endswith(".db") for part in parts[:-1])


def is_helper_name(name: str) -> bool:
    """Check whether a file name belongs to SQLite or to a replacement here.

    These are x.db-wal and the like, and .x.db-checked, .x.db-lock and .x.db.<digest>.push. Some disks ignore
    upper and lower case, so x.DB may be x.db there, but wouldn't be compared as a database.
    """
    lower = name.lower()
    return not name.endswith(".db") and (
        lower.endswith((".db", *(f".db{suffix}" for suffix in SIDE_FILES))) or (name.startswith(".") and ".db" in lower)
    )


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
    Also deletes copies of this database that a failed push left more than an hour ago. That
    goes by ctime, as rsync gives a copy the mtime of its source.
    """
    folder, name = _split(target)
    staged_name = _split(staged_path(target, digest))[1]
    quoted_folder = quote_remote_path(folder)
    return (
        f"if [ -d {quote_remote_path(target)} ]; then echo folder; "
        f"elif {_is_in_place(target, digest)}; then echo unchanged; "
        f"else mkdir -p {quoted_folder} && find {quoted_folder} -maxdepth 1 -type f "
        f"-name {shlex.quote(f'.{name}.????????????.push*')} ! -name {shlex.quote(f'{staged_name}*')} "
        "-cmin +60 -delete; fi"
    )


def replace_database(staged: Path, target: Path) -> None:
    """Do what install_command does, for a node that fetched the copy itself.

    Raises DatabaseReplacementRefusedError if games would be lost, or sqlite3.DatabaseError if
    the copy is damaged, as it may have no checksum. Both files stay then.
    This reads both databases completely, so async code has to use replace_database_in_thread.
    """
    target = target.expanduser()
    if target.name.endswith(".db"):
        with closing(sqlite3.connect(f"{staged.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as conn:
            problem = conn.execute("PRAGMA quick_check(1)").fetchone()[0]
        if problem != "ok":
            raise sqlite3.DatabaseError(f"The copy for {target} is damaged: {problem}")
        refusal = _replace_locked(str(staged), str(target))
        if refusal == INCOMPLETE_COPY:
            raise FileNotFoundError(f"The copy for {target} is gone")
        if refusal is not None:
            raise DatabaseReplacementRefusedError(refusal)
    else:
        staged.replace(target)


async def replace_database_in_thread(staged: Path, target: Path) -> None:
    """Run replace_database without blocking the event loop.

    A thread can't be stopped. So if this is cancelled, it waits for the thread before it raises
    CancelledError. Otherwise the caller could delete the copy after the check, and the thread
    then the old database.
    """
    # Not asyncio.to_thread, whose task is also cancelled when the event loop stops
    replacing = asyncio.get_running_loop().run_in_executor(None, replace_database, staged, target)
    cancelled = False
    while not replacing.done():
        try:
            await asyncio.wait([replacing])
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        replacing.exception()  # Or asyncio logs that nobody read it
        raise asyncio.CancelledError
    replacing.result()


def install_command(target: str, digest: str) -> str:
    """Build the command that puts the copy at staged_path() in place of the database.

    Fails without changing the database if the copy is incomplete, or if
    check_database_replacement refuses it or can't run. Prints why. Only a copy that would
    lose games is deleted. Can be repeated.
    """
    quoted = quote_remote_path(target)
    staged = staged_path(target, digest)
    quoted_staged = quote_remote_path(staged)
    missing_py = f"'{CANNOT_CHECK_PREFIX[:9]}''{CANNOT_CHECK_PREFIX[9:]} python3 not found on remote node'"
    script = f"from __future__ import annotations\nLOCK_WAIT_SECONDS = {LOCK_WAIT_SECONDS!r}\n{_REMOTE_CHECK_SCRIPT}"
    return (
        # The connection may have dropped after an earlier try already installed it
        f"if [ ! -e {quoted_staged} ] && {_is_in_place(target, digest)}; then :; "
        f"elif [ -d {quoted} ]; then echo {shlex.quote(f'Remote path is a folder, not a database: {target}')} >&2; exit 1; "
        f"elif ! {_has_digest(staged, digest)}; then echo '{INCOMPLETE_COPY}' >&2; exit 1; "
        f"elif ! command -v python3 >/dev/null 2>&1; then echo {missing_py} >&2; exit 1; "
        f"else python3 -c {shlex.quote(script)} {quoted_staged} {quoted} {digest}; case $? in "
        f"0) :;; "
        f"3) rm -f {quoted_staged}; exit 1;; "
        "*) exit 1;; esac; fi"
    )


async def push_database(
    source: Path,
    node: str,
    remote_dest: str,
    ssh_opts: str,
    rsync_args: list[str],
    timeout: float,
) -> tuple[int | None, bytes]:
    """Copy a prepared database to node and put it in place. Returns the exit code and the error.

    Raises DatabaseReplacementRefusedError if games there would be lost, see check_database_replacement.
    """
    digest = await asyncio.to_thread(file_md5, source)
    staged = staged_path(remote_dest, digest)
    cmd = [
        "rsync",
        *rsync_args,
        "--copy-links",  # A link would lead to a file of the node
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
            if PUT_BACK_PREFIX.encode() in stderr:
                logger.warning(f"{node}: {stderr.decode('utf-8', errors='replace').strip()}")
            if returncode:
                raise_if_refused(stderr)  # First, as an error of the clean-up below would hide it
                # If a game was saved meanwhile, this copy is of no use, and the next push would
                # leave another beside it, as its digest differs. A complete one can be used again
                await run([*on_node, discard_command(remote_dest, digest)])
    return returncode, stderr
