"""Recalculate Elo ratings from the match history, on request only.

Use it through scripts/fix_elo_database.py --recalculate. Merging never needs it, see
app/training/elo_merge.py.

The history can only give the right ratings if it says which model played. It does for a
match that was saved with the content hash of its models. Without one, a name is trusted
only if nothing shows that it ever stood for another model. If a single match fails that
test, the rebuild changes nothing and says which names are the reason.

What the history can't bring back: ratings that were set by hand or imported.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config.thresholds import INITIAL_ELO_RATING, get_pinned_baseline_rating
from app.training.elo_aliases import parse_match_metadata, resolve_participant_alias
from app.training.elo_match_layout import match_columns, normalize_match, table_columns
from app.training.elo_merge import (
    CANDIDATE_PREFIX,
    MatchRater,
    get_pairings,
    has_result,
    read_matches,
    save_metadata,
    sort_by_time,
    write_transaction,
)

logger = logging.getLogger(__name__)

# Names that are given to one model after another
REUSED_PREFIXES = ("ringrift_best_", "canonical_", CANDIDATE_PREFIX)

Key = tuple[str, str, int]  # Name, board type, number of players
STATS = ("rating", "games_played", "wins", "losses", "draws")


@dataclass
class RebuildReport:
    """What a rebuild did, or would do."""

    rated: int = 0
    # Matches of candidates: known models, but candidates have no lasting rating
    unrated: int = 0
    # Rows with no result, players, board or time
    left_out: int = 0
    # Matches that don't say which model played. If there are any, nothing may be changed.
    refused: int = 0
    # The reasons, with the number of matches. A match can have several.
    refusals: Counter[str] = field(default_factory=Counter)
    # Rating and games before and after. None: no such rating.
    changes: dict[Key, tuple[tuple[float, int] | None, tuple[float, int] | None]] = field(
        default_factory=dict
    )
    # The copy of the database from before the rebuild, if it was changed
    backup: Path | None = None


class _Refused(Exception):
    """Undoes the transaction."""


def rebuild_ratings(db_path: Path, *, apply: bool = False) -> RebuildReport:
    """Replay the match history, with the arithmetic of EloService.

    Only boards and numbers of players that have matches are rebuilt. Ratings of
    candidates stay. The trial run is on a temporary copy, so without `apply`, or after a
    refusal, the database is exactly as before.

    Args:
        apply: Write the ratings, after saving a copy of the database beside it.
    """
    with tempfile.TemporaryDirectory(prefix="elo_rebuild_") as folder:
        trial = Path(folder) / "trial.db"
        copy_database(db_path, trial)
        with write_transaction(trial) as (cursor, unchecked):
            report = _replay(cursor, unchecked)
    if not apply or report.refusals or not report.rated:
        return report

    backup = db_path.with_name(f"{db_path.name}.backup_{time.time_ns()}")
    copy_database(db_path, backup)
    # Other programs may have added matches since the trial, so the answer can differ
    with contextlib.suppress(_Refused), write_transaction(db_path) as (cursor, unchecked):
        report = _replay(cursor, unchecked)
        if report.refusals or not report.rated:
            raise _Refused
        report.backup = backup
    if report.backup is None:
        backup.unlink()
    return report


def copy_database(source: Path, target: Path) -> None:
    """Copy a database that others may be writing to.

    SQLite can't open a WAL database read-only if no other program has it open.
    """
    with (
        contextlib.closing(sqlite3.connect(f"file:{source.absolute()}?mode=rw", uri=True)) as original,
        contextlib.closing(sqlite3.connect(target)) as copy,
    ):
        original.backup(copy)


def _replay(cursor: sqlite3.Cursor, unchecked: set[str]) -> RebuildReport:
    report = RebuildReport()
    columns = match_columns(cursor, needs_match_id=False)
    missing = [name for name in ("timestamp", "board_type", "num_players") if name not in columns]
    if not {"winner", "winner_id"} & columns.keys():
        missing.append("winner")
    if missing:
        raise ValueError(f"match_history has no {', '.join(missing)}, so ratings cannot be rebuilt")
    rating_columns = table_columns(cursor, "elo_ratings")
    if not rating_columns.keys() >= {"participant_id", "board_type", "num_players", "last_update", *STATS}:
        raise ValueError("elo_ratings has an unknown layout, so ratings cannot be rebuilt")

    matches = []
    for row in sort_by_time(read_matches(cursor.connection, needs_match_id=False)):
        try:
            match = normalize_match(row)
            usable = _is_usable(match)
        except (KeyError, TypeError, ValueError):
            usable = False
        if usable:
            matches.append(match)
        else:
            report.left_out += 1

    rater = MatchRater(cursor, unchecked)
    to_rate = []
    # The rating rows of each model, by content hash
    rows: dict[str, set[str]] = defaultdict(set)
    for match in matches:
        reasons, is_candidate = _reasons_against(rater, match, rows)
        if reasons:
            report.refused += 1
            report.refusals.update(reasons)
        elif is_candidate:
            report.unrated += 1
            _rate(rater, match, "metadata" in columns)  # Only marks it
        else:
            to_rate.append(match)
    split = {content: sorted(names) for content, names in rows.items() if len(names) > 1}
    for match in to_rate if split else ():
        reasons = {
            f"{' and '.join(split[content])} are one model, but have separate ratings"
            for content in parse_match_metadata(match.get("metadata"))[1].values() if content in split
        }
        report.refused += bool(reasons)
        report.refusals.update(reasons)
    if report.refusals:
        return report

    configurations = {(match["board_type"], match["num_players"]) for match in to_rate}
    before = _read_ratings(cursor, configurations)
    _reset(cursor, before, "peak_rating" in rating_columns)
    for match in to_rate:
        if not _rate(rater, match, "metadata" in columns):
            raise ValueError(f"match {match['game_id']} can't be rated, so nothing was changed")
        report.rated += 1
    _finish(cursor, before, configurations, "peak_rating" in rating_columns)

    after = _read_ratings(cursor, configurations)
    for key in before.keys() | after.keys():
        old, new = (table[key][:2] if key in table else None for table in (before, after))
        if old is None or new is None or old[1] != new[1] or abs(old[0] - new[0]) > 1e-6:
            report.changes[key] = old, new
    return report


def _is_usable(match: dict[str, Any]) -> bool:
    """Whether a match has a result between different players on a known board."""
    board_type, num_players = match.get("board_type"), match.get("num_players")
    pairings = get_pairings(match) if has_result(match) else []
    return (
        isinstance(board_type, str) and bool(board_type.strip())
        and isinstance(num_players, int) and num_players >= 2
        and bool(pairings)
        and all(isinstance(name, str) and name.strip() for pair in pairings for name in pair[:2])
        and all(a != b and winner in (a, b, None, "draw") for a, b, winner in pairings)
    )


def _reasons_against(
    rater: MatchRater, match: dict[str, Any], rows: dict[str, set[str]]
) -> tuple[set[str], bool]:
    """Get why this match can't be replayed, and whether it is one of a candidate.

    Adds the names of the rating rows that it would change to `rows`.
    """
    _, hashes, _ = parse_match_metadata(match.get("metadata"))
    reasons, is_candidate = set(), False
    for player in {name for a, b, _ in get_pairings(match) for name in (a, b)}:
        if get_pinned_baseline_rating(player) is not None:
            continue
        if player not in hashes and player.startswith(REUSED_PREFIXES):
            reasons.add(f"{player} is a reused name, and its matches don't say which model played")
        elif player.startswith(CANDIDATE_PREFIX):
            is_candidate = True
        else:
            row, _, reason = rater.resolve_player(player, hashes)
            if row is not None and player in hashes:
                rows[hashes[player]].add(row)
            # Such as "champion:gumbel_mcts:d2". Its matches are saved without a hash.
            model = player.split(":")[0]
            if reason is None and player not in hashes and model != player:
                _, _, reason = rater.resolve_player(model, {})
                reason = reason and f"{reason}, and {player} is that model with a search method"
            if reason is not None:
                reasons.add(reason)
    return reasons, is_candidate


def _rate(rater: MatchRater, match: dict[str, Any], has_metadata: bool) -> bool:
    rated = dict(match)
    done = rater.rate(rated)
    if has_metadata:
        save_metadata(rater.cursor, match, rated["metadata"])
    return done


def _read_ratings(cursor: sqlite3.Cursor, configurations: set[tuple[str, int]]) -> dict[Key, tuple]:
    peak = "peak_rating" if "peak_rating" in table_columns(cursor, "elo_ratings") else "NULL"
    rows = cursor.execute(
        f"SELECT participant_id, board_type, num_players, {', '.join(STATS)}, {peak} FROM elo_ratings"
    ).fetchall()
    return {
        row[:3]: (row[3] or 0.0, *(count or 0 for count in row[4:8]), row[8]) for row in rows
        if row[1:3] in configurations and not row[0].startswith(CANDIDATE_PREFIX)
    }


def _write_rating(cursor: sqlite3.Cursor, key: Key, values: tuple, has_peak: bool) -> None:
    names = [*STATS, "peak_rating"] if has_peak else STATS
    cursor.execute(
        f"UPDATE elo_ratings SET {', '.join(f'{name} = ?' for name in names)} "
        "WHERE participant_id = ? AND board_type = ? AND num_players = ?",
        (*values[:len(names)], *key),
    )


def _reset(cursor: sqlite3.Cursor, ratings: dict[Key, tuple], has_peak: bool) -> None:
    """Let everyone start again. The rows stay, because they have more columns, such as archived_at."""
    for key in ratings:
        pinned = get_pinned_baseline_rating(key[0])
        start = INITIAL_ELO_RATING if pinned is None else pinned
        _write_rating(cursor, key, (start, 0, 0, 0, 0, start), has_peak)


def _finish(
    cursor: sqlite3.Cursor, before: dict[Key, tuple], configurations: set[tuple[str, int]], has_peak: bool
) -> None:
    """Deal with the names under which no match was rated."""
    after = _read_ratings(cursor, configurations)
    has_aliases = bool(table_columns(cursor, "participant_aliases"))
    for key, old in before.items():
        holder = resolve_participant_alias(cursor, key[0]) if has_aliases else key[0]
        if holder != key[0] and (holder, *key[1:]) in after:
            _write_rating(cursor, key, after[(holder, *key[1:])], has_peak)
        elif after[key][1] == 0:
            if old[1] == 0:
                _write_rating(cursor, key, old, has_peak)
            else:
                cursor.execute(
                    "DELETE FROM elo_ratings WHERE participant_id = ? AND board_type = ? AND num_players = ?",
                    key,
                )
