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
import inspect
import os
import pathlib
import re
import shlex
import sqlite3
from contextlib import suppress
from pathlib import Path

SIDE_FILES = ("-wal", "-shm", "-journal")
REPLACEMENT_REFUSED_PREFIX = "DATABASE_REPLACEMENT_REFUSED:"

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
    """Return None if staged may replace target, or a fixed refusal line otherwise.

    Uses only the Python standard library so install_command() can run this exact
    function on a remote node without importing app.
    """
    if os.path.isdir(target):
        return f"{REPLACEMENT_REFUSED_PREFIX} target is a folder"
    if not os.path.exists(target):
        return None
    try:
        target_size = os.path.getsize(target)
    except OSError as exc:
        return f"{REPLACEMENT_REFUSED_PREFIX} cannot stat target: {exc}"
    has_wal = os.path.exists(f"{target}-wal")
    has_journal = os.path.exists(f"{target}-journal")
    if target_size == 0:
        if has_wal or has_journal or os.path.exists(f"{target}-shm"):
            return f"{REPLACEMENT_REFUSED_PREFIX} target is 0 bytes beside side files"
        return None

    conn = None
    try:
        target_uri = pathlib.Path(target).resolve().as_uri()
        conn = sqlite3.connect(":memory:", uri=True, timeout=30.0)
        conn.execute("PRAGMA query_only=ON")
        try:
            conn.execute("ATTACH DATABASE ? AS target", (f"{target_uri}?mode=ro",))
            conn.execute("PRAGMA target.schema_version").fetchone()
        except sqlite3.OperationalError as exc:
            # macOS's SQLite can't open a closed WAL database for reading only. A locked one stays refused
            if has_wal or has_journal or "unable to open" not in str(exc):
                raise
            conn.close()
            conn = sqlite3.connect(":memory:", uri=True, timeout=30.0)
            conn.execute("PRAGMA query_only=ON")
            conn.execute("ATTACH DATABASE ? AS target", (f"{target_uri}?mode=ro&immutable=1",))
            conn.execute("PRAGMA target.schema_version").fetchone()

        has_games = conn.execute(
            "SELECT 1 FROM target.sqlite_master WHERE type='table' AND name='games'"
        ).fetchone()
        if has_games is None:
            return None

        target_cols = {row[1] for row in conn.execute("PRAGMA target.table_info(games)")}
        if "game_id" not in target_cols:
            return f"{REPLACEMENT_REFUSED_PREFIX} target games table has no game_id column"

        if not os.path.isfile(staged) or os.path.getsize(staged) == 0:
            return f"{REPLACEMENT_REFUSED_PREFIX} staged copy is missing or empty"
        staged_uri = pathlib.Path(staged).resolve().as_uri()
        conn.execute("ATTACH DATABASE ? AS staged", (f"{staged_uri}?mode=ro&immutable=1",))
        conn.execute("PRAGMA staged.schema_version").fetchone()
        staged_has_games = conn.execute(
            "SELECT 1 FROM staged.sqlite_master WHERE type='table' AND name='games'"
        ).fetchone()
        if staged_has_games is None:
            return f"{REPLACEMENT_REFUSED_PREFIX} staged copy has no games table"
        staged_cols = {row[1] for row in conn.execute("PRAGMA staged.table_info(games)")}
        if "game_id" not in staged_cols:
            return f"{REPLACEMENT_REFUSED_PREFIX} staged games table has no game_id column"

        moves = ""
        if "total_moves" in target_cols and "total_moves" in staged_cols:
            moves = "AND (t.total_moves IS NULL OR s.total_moves >= t.total_moves)"
        missing = conn.execute(
            "SELECT COUNT(*) FROM target.games AS t WHERE NOT EXISTS ("
            f"SELECT 1 FROM staged.games AS s WHERE s.game_id = t.game_id {moves})"
        ).fetchone()[0]
        if missing:
            return f"{REPLACEMENT_REFUSED_PREFIX} {missing} target games missing or shorter in staged copy"
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{REPLACEMENT_REFUSED_PREFIX} cannot check target: {exc}"
    finally:
        if conn is not None:
            with suppress(sqlite3.Error, OSError):
                conn.close()


_REMOTE_CHECK_SCRIPT = (
    "from __future__ import annotations\n"
    "from contextlib import suppress\n"
    "import os, pathlib, sqlite3, sys\n"
    f"REPLACEMENT_REFUSED_PREFIX = {REPLACEMENT_REFUSED_PREFIX!r}\n"
    + inspect.getsource(check_database_replacement)
    + "\n"
    "err = check_database_replacement(sys.argv[1], sys.argv[2])\n"
    "if err is not None:\n"
    "    sys.stderr.write(err + '\\n')\n"
    "    sys.exit(3)\n"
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
        refusal = check_database_replacement(str(staged), str(target))
        if refusal is not None:
            staged.unlink(missing_ok=True)
            raise DatabaseReplacementRefusedError(refusal)
        for suffix in ("", *SIDE_FILES):
            Path(f"{target}{suffix}").unlink(missing_ok=True)
    staged.replace(target)


def install_command(target: str, digest: str) -> str:
    """Build the command that puts the copy at staged_path() in place of the database.

    Fails without changing the database if the copy is incomplete or the check can't run.
    If check_database_replacement refuses the copy, or there is no python3, it deletes the
    copy and prints one line with REPLACEMENT_REFUSED_PREFIX. Can be repeated.
    """
    quoted = quote_remote_path(target)
    staged = staged_path(target, digest)
    quoted_staged = quote_remote_path(staged)
    old = " ".join([quoted, *(f"{quoted}{suffix}" for suffix in SIDE_FILES)])
    missing_py = shlex.quote(f"{REPLACEMENT_REFUSED_PREFIX} python3 not found on remote node")
    return (
        # The connection may have dropped after an earlier try already installed it
        f"if [ ! -e {quoted_staged} ] && {_is_in_place(target, digest)}; then :; "
        f"elif [ -d {quoted} ]; then echo {shlex.quote(f'Remote path is a folder, not a database: {target}')} >&2; exit 1; "
        f"elif ! {_has_digest(staged, digest)}; then echo 'Staged database missing or incomplete' >&2; exit 1; "
        f"elif ! command -v python3 >/dev/null 2>&1; then rm -f {quoted_staged}; echo {missing_py} >&2; exit 1; "
        f"else python3 -c {shlex.quote(_REMOTE_CHECK_SCRIPT)} {quoted_staged} {quoted}; case $? in "
        # The order matters, see the top of this file
        f"0) rm -f {old} && mv -f {quoted_staged} {quoted};; "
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
                raise_if_refused(stderr)
    return returncode, stderr
