"""Check for file names that other cluster nodes report."""

import re
from pathlib import Path

# Databases and models can arrive from any node, and their names become part of
# shell commands on other nodes and of local paths. A matching name is safe in a
# shell command and stays inside its folder.
# Use with fullmatch(), because "$" would also accept a trailing newline.
SAFE_FILE_NAME = re.compile(r"(?!\.\.?\Z)[A-Za-z0-9._][A-Za-z0-9._-]*")

# Copies of other nodes' databases, below data/games. Some are unfinished downloads. The
# rest are there because canonical doesn't have all of their games yet.
PULLED_FOLDER = "pulled"


def is_pulled_copy(db_path: Path, games_dir: Path) -> bool:
    """Tell whether a database in data/games is only sync_pull_mixin's to read.

    Any other program would read an unchecked file, or count its games twice.
    """
    return db_path.is_relative_to(games_dir / PULLED_FOLDER)


def databases_below(folder: Path) -> list[Path]:
    """Return the databases in a folder of copies, also those in its subfolders.

    A copy that lacks games of an earlier one is in a subfolder. Hidden folders have unfinished copies.
    """
    return sorted(
        path
        for path in folder.rglob("*.db")
        if not any(part.startswith(".") for part in path.relative_to(folder).parts)
    )
