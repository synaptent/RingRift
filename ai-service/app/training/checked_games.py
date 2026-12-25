"""Train only on games that passed the replay check (replay_filter.py).

The export writes the version of the check into each training file, under
`replay_filter_version`. Training refuses a file without it, or with another version.
A database has no such mark for the whole file, so training looks at each game: one that
canonical has as checked is used, any other is checked first and left out if it fails.

Old files can still be used with --allow-unchecked-games. Only a person should decide that,
so no program may pass it on by itself.
"""

from __future__ import annotations

import functools
import json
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
COUNTS = ("games_left_out", "copies_left_out", "learn_from_left_out")
KEYS = "game_keys"  # Which games the file has (see equal_games.py), and the id of each
RULES = ("learn_from", "policy_target_rule")  # Which moves it has. Without it, all of them
MARKS = (VERSION, *COUNTS, KEYS, *RULES)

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
        f"or from JSONL with scripts/jsonl_to_npz.py. For a joined file, do that with its parts and join them again. "
        f"For HDF5, do it with the .npz file and use scripts/convert_npz_to_hdf5.py. "
        f"Or add {OPTION} to train on it as it is"
    )


def refuse_own_games(allow: bool) -> None:
    """For a program that plays games and trains on them without the check. It stops before the first game."""
    if not allow:
        raise TrainingExclusion(
            "This program trains on games that it doesn't check, and training refuses their file. "
            f"Use scripts/minimal_alphazero_loop.py, which checks them, or add {OPTION}"
        )


def copied_marks(arrays: Mapping[str, Any]) -> dict[str, Any]:
    """The marks of a file that is made from this one, with some or all of its rows."""
    return {name: arrays[name] for name in MARKS if name in arrays}


class JoinedGames:
    """Finds games that are in more than one of the files that are joined, and makes the marks of the result.

    Files say in game_keys which games they have and the id of each, and in game_ids the id of each row.
    A game that an earlier file has is left out as a whole.
    """

    def __init__(self) -> None:
        self.parts: list[dict[str, Any]] = []
        self.problems: list[str] = []  # Why nobody can tell whether each game is there once
        self._games: dict[str, str] = {}  # The key of each game to its id

    def add(self, name: str, arrays: Mapping[str, Any], rows: int) -> np.ndarray:
        """Take the next file. Return which of its rows to use."""
        marks = {key: np.asarray(value).item() for key, value in copied_marks(arrays).items()}
        self.parts.append(marks)
        use = np.ones(rows, dtype=bool)
        row_ids = np.asarray(arrays["game_ids"]).astype(str) if "game_ids" in arrays else np.empty(0)
        games = json.loads(marks.get(KEYS, "null"))
        if not isinstance(games, dict) or len(row_ids) != rows or not set(row_ids.tolist()) <= set(games.values()):
            self.problems.append(f"{name} doesn't name its games")
            return use
        again = {game_id for key, game_id in games.items() if key in self._games}
        new = {key: game_id for key, game_id in games.items() if key not in self._games}
        if again.isdisjoint(new.values()):
            use = ~np.isin(row_ids, sorted(again))
            if again:
                count = len(games) - len(new)
                logger.info(f"Left out {count} of {len(games)} games of {name}, as an earlier file has them")
        else:
            self.problems.append(f"{name} has a game that an earlier file has, and a new one with the same id")
        self._games |= new
        return use

    def marks(self) -> dict[str, Any]:
        """The marks of the joined file. It says that its games passed the check only if that is known."""
        marks: dict[str, Any] = {}
        for name in RULES:
            rules = sorted({str(part.get(name, "all")) for part in self.parts})
            if len(rules) > 1:
                logger.warning(f"The joined files don't have the same moves of a game ({name}): {'; '.join(rules)}")
            if rules not in ([], ["all"]):
                marks[name] = np.asarray(rules[0] if len(rules) == 1 else f"mixed: {json.dumps(rules)}")
        versions = {part.get(VERSION) for part in self.parts}
        if len(versions) != 1 or None in versions:
            return marks
        if self.problems and len(self.parts) > 1:
            logger.warning(
                f"Training will refuse the joined file, as a game may be in it twice: {'; '.join(self.problems)}. "
                "Export the games together instead"
            )
            return marks
        for name in COUNTS:
            counts = [part[name] for part in self.parts if name in part]
            if counts:
                marks[name] = np.asarray(functools.reduce(add_left_out, counts, "{}"))
        if not self.problems:  # A file that is copied alone can have the mark without naming its games
            marks[KEYS] = np.asarray(json.dumps(self._games, sort_keys=True))
        return {VERSION: np.asarray(versions.pop()), **marks}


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
