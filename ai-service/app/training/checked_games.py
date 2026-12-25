"""Train only on games that passed the replay check (replay_filter.py).

The export writes the version of the check into each training file, under
`replay_filter_version`. Training refuses a file without it, or with another version.
A database has no such mark for the whole file, so training looks at each game: one that
canonical has as checked is used, any other is checked first and left out if it fails.

Old files can still be used with --allow-unchecked-games. Only a person should decide that,
so no program may pass it on by itself.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from app.training.replay_filter import REPLAY_FILTER_VERSION, add_left_out
from app.training.training_exclusions import TrainingExclusion

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)

OPTION = "--allow-unchecked-games"
VERSION = "replay_filter_version"
MARKS = (VERSION, "games_left_out", "copies_left_out")

# What the check found in games of databases, by id and record, as training reads them more than once
_results: dict[tuple[str, str], str | None] = {}


def add_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        OPTION, action="store_true",
        help="Also train on games that did not pass the replay check, such as those in training files from before it. "
             "They may have illegal moves, missing moves or a wrong winner. The better way is to export them again.",
    )


def checked_version(marks: Mapping[str, Any]) -> int | None:
    """The version of the check in the arrays of a training file, or None."""
    return int(np.asarray(marks[VERSION]).item()) if VERSION in marks else None


def file_problem(path: str | os.PathLike[str]) -> str | None:
    """Say why a training file can't be trusted to hold only games that passed the check, or return None."""
    try:
        if Path(path).suffix.lower() in {".h5", ".hdf5"}:
            import h5py

            with h5py.File(path, "r") as archive:
                version = int(archive[VERSION][()]) if VERSION in archive else None
        else:
            with np.load(path, allow_pickle=False) as arrays:
                version = checked_version(arrays)
    except (OSError, ValueError, TypeError, AttributeError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
        return f"it can't be read ({exc})"
    if version is None:
        return "it doesn't say that its games passed the replay check"
    if version != REPLAY_FILTER_VERSION:
        return (
            f"its games passed version {version} of the replay check, "
            f"and this program uses version {REPLAY_FILTER_VERSION}"
        )
    return None


def refuse_unchecked_files(paths: Iterable[str | os.PathLike[str]], allow: bool = False) -> None:
    """Raise TrainingExclusion if a file may hold games that didn't pass the check. Skips missing files."""
    problems = {str(path): problem for path in paths if os.path.isfile(path) and (problem := file_problem(path))}
    if not problems:
        return
    text = "; ".join(f"{path}: {problem}" for path, problem in problems.items())
    if allow:
        logger.warning(f"Training on games that may not have passed the replay check ({OPTION}). {text}")
        return
    raise TrainingExclusion(
        f"Not used for training. {text}. Make the file again with scripts/export_replay_dataset.py, "
        f"or add {OPTION} to train on it as it is"
    )


def joined_marks(files: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The marks of a file that is made from these. It gets none unless all of them passed the same version."""
    files = list(files)
    versions = {checked_version(arrays) for arrays in files}
    if len(versions) != 1 or None in versions:
        return {}
    marks: dict[str, Any] = {VERSION: np.asarray(versions.pop())}
    for name in MARKS[1:]:
        total = "{}"
        for arrays in files:
            if name in arrays:
                total = add_left_out(total, str(np.asarray(arrays[name]).item()))
        marks[name] = np.asarray(total)
    return marks


def game_problem(conn: sqlite3.Connection, game_id: str) -> str | None:
    """Check a game of an open database, which is only read. Return the first problem, or None."""
    from app.coordination.canonical_replay_check import _fingerprint, find_problem

    key = (game_id, _fingerprint(conn, game_id))
    if key not in _results:
        _results[key] = find_problem(conn, game_id)
    return _results[key]


def marked_games(conn: sqlite3.Connection) -> set[str]:
    """The games that passed the check when they got into canonical. The mark counts nowhere else."""
    from app.coordination.canonical_schema import _columns, is_canonical

    db_path = next((row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main"), "")
    if not db_path or not is_canonical(db_path) or VERSION not in _columns(conn, "games"):
        return set()
    return {row[0] for row in conn.execute(f"SELECT game_id FROM games WHERE {VERSION} = ?", (REPLAY_FILTER_VERSION,))}


def failing_games(conn: sqlite3.Connection, game_ids: Iterable[str]) -> dict[str, str]:
    """Those of the games of an open database that don't pass the check, each with its problem."""
    game_ids = list(game_ids)
    marked = marked_games(conn)
    unchecked = [game_id for game_id in game_ids if game_id not in marked]
    known = len(_results)
    if len(unchecked) >= 100:
        logger.info(f"Replay check of {len(unchecked)} games (1 to 30 minutes per 1,000, depending on the board)")
    failing = {game_id: problem for game_id in unchecked if (problem := game_problem(conn, game_id))}
    if failing and len(_results) > known:  # Told once
        reasons = ", ".join(f"{reason} {count}" for reason, count in Counter(failing.values()).most_common())
        logger.warning(f"Left out {len(failing)} of {len(game_ids)} games that fail the replay check ({reasons})")
    return failing
