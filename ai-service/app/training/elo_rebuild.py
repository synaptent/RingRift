"""Recalculate Elo ratings from the match history, on request only.

Use it through scripts/fix_elo_database.py --recalculate. Merging never needs it, see
app/training/elo_merge.py.

The history can only give the right ratings if it says which model played. It does for a
match that was saved with the content hash of its models. Without one, a name is trusted
only if nothing shows that it ever stood for another model. If a single match fails that
test, the rebuild changes nothing and says which names are the reason.

What the history can't bring back: ratings that were set by hand or imported, and games
that a program counted without saving a match. Losing those has to be asked for.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config.thresholds import INITIAL_ELO_RATING, get_pinned_baseline_rating
from app.training.elo_aliases import held_content, parse_match_metadata, resolve_participant_alias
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
    # Ratings that come from more than the matches, and why. They are only changed on request.
    unexplained: dict[Key, str] = field(default_factory=dict)
    # The copy of the database from before the rebuild, if it was changed
    backup: Path | None = None


class _Refused(Exception):
    """Undoes the transaction."""


def rebuild_ratings(
    db_path: Path, *, apply: bool = False, drop_unexplained: bool = False
) -> RebuildReport:
    """Replay the match history, with the arithmetic of EloService.

    Only boards and numbers of players that have matches are rebuilt. Ratings of
    candidates stay. The trial run is on a temporary copy, so without `apply`, or if that
    run is refused, the database is exactly as before.

    Args:
        apply: Write the ratings, after saving a copy of the database beside it.
        drop_unexplained: Also if that loses results that are not in the match history,
            because some programs change ratings without saving a match, and ratings can
            be imported or set by hand.
    """
    def is_allowed(report: RebuildReport) -> bool:
        return bool(report.rated) and not report.refusals and (drop_unexplained or not report.unexplained)

    with tempfile.TemporaryDirectory(prefix="elo_rebuild_") as folder:
        trial = Path(folder) / "trial.db"
        copy_database(db_path, trial)
        with write_transaction(trial) as (cursor, unchecked):
            report = _replay(cursor, unchecked)
    if not apply or not is_allowed(report):
        return report

    backup, done = db_path.with_name(f"{db_path.name}.backup_{time.time_ns()}"), False
    try:
        with contextlib.suppress(_Refused), write_transaction(db_path) as (cursor, unchecked):
            copy_database(db_path, backup)  # Nobody else can write from here on
            # Other programs may have added matches since the trial, so the answer can differ
            report = _replay(cursor, unchecked)
            if not is_allowed(report):
                raise _Refused
            report.backup = backup
        done = report.backup is not None
    finally:
        if not done:
            backup.unlink(missing_ok=True)
    return report


def copy_database(source: Path, target: Path) -> None:
    """Copy a database that others may be writing to.

    SQLite can't open a WAL database read-only if no other program has it open,
    and needs mode=rw to roll back a hot journal left after a crash.
    """
    with (
        contextlib.closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=rw", uri=True)) as original,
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
    against_candidates: Counter[Key] = Counter()
    # The models that each name has stood for, as far as the matches show
    models: dict[str, set[str]] = defaultdict(set)
    for match in matches:
        for name, content in parse_match_metadata(match.get("metadata"))[1].items():
            models[name].add(content)
    # The rating rows of each model, by content hash
    rows: dict[str, set[str]] = defaultdict(set)
    for match in matches:
        reasons, is_candidate = _reasons_against(rater, match, models, rows)
        if reasons:
            report.refused += 1
            report.refusals.update(reasons)
        elif is_candidate:
            report.unrated += 1
            _rate(rater, match, "metadata" in columns)  # Only marks it
            _, hashes, _ = parse_match_metadata(match.get("metadata"))
            for player in (name for a, b, _ in get_pairings(match) for name in (a, b)):
                row, _, _ = rater.resolve_player(player, hashes)
                against_candidates[(row or player, match["board_type"], match["num_players"])] += 1
        else:
            to_rate.append(match)
    contradictions: dict[str, set[str]] = defaultdict(set)  # By content hash
    contents: dict[str, set[str]] = defaultdict(set)
    for content, names in rows.items():
        if len(names) > 1:
            contradictions[content].add(
                f"{' and '.join(sorted(names))} are one model, but have separate ratings"
            )
        for name in names:
            contents[name].add(content)
    for name, several in contents.items():
        if len(several) > 1:
            for content in several:
                contradictions[content].add(f"{name} stands for {len(several)} models in the history")
    for match in to_rate if contradictions else ():
        reasons = set().union(*(
            contradictions.get(content, ())
            for content in parse_match_metadata(match.get("metadata"))[1].values()
        ))
        report.refused += bool(reasons)
        report.refusals.update(reasons)
    if report.refusals:
        return report

    configurations = {(match["board_type"], match["num_players"]) for match in to_rate}
    before = _read_ratings(cursor, configurations)
    _reset(cursor, before, "peak_rating" in rating_columns)
    starts: dict[Key, float] = {}
    games: Counter[Key] = Counter()  # By content hash, or by name without one
    for match in to_rate:
        _read_starts(rater, match, starts)
        _, hashes, _ = parse_match_metadata(match.get("metadata"))
        for player in (name for a, b, _ in get_pairings(match) for name in (a, b)):
            games[(hashes.get(player, player), match["board_type"], match["num_players"])] += 1
        if not _rate(rater, match, "metadata" in columns):
            raise ValueError(f"match {match['game_id']} can't be rated, so nothing was changed")
        report.rated += 1
    _finish(cursor, before, configurations, "peak_rating" in rating_columns)

    after = _read_ratings(cursor, configurations)
    for key in before.keys() | after.keys():
        old, new = (table[key][:2] if key in table else None for table in (before, after))
        if old is None or new is None or old[1] != new[1] or abs(old[0] - new[0]) > 1e-6:
            report.changes[key] = old, new
        lost = old[1] - (new[1] if new is not None else 0) if old is not None else 0
        if lost > 0:
            # The row of a reused name can still have the games of a model it stood for before
            contents = models[key[0]] | _known_contents(cursor, key[0])
            others = sum(games[(content, *key[1:])] for content in {*contents, key[0]})
            if new is not None and len(contents) > 1 and old[1] <= others:
                continue
            unrated = min(lost, against_candidates[key])
            missing_games = lost - unrated
            report.unexplained[key] = " and ".join(filter(None, (
                f"{missing_games} of {old[1]} games are not in the match history" if missing_games else "",
                f"{unrated} of {old[1]} games are matches of candidates" if unrated else "",
            )))
        elif old is not None and abs(starts.get(key, INITIAL_ELO_RATING) - INITIAL_ELO_RATING) > 1e-6:
            report.unexplained[key] = f"started at {starts[key]:.0f}, not at {INITIAL_ELO_RATING:.0f}"
    return report


def _known_contents(cursor: sqlite3.Cursor, name: str) -> set[str]:
    """Get the content hashes that the file of a name has had."""
    if not table_columns(cursor, "model_identities") or not table_columns(cursor, "participants"):
        return set()
    return {content for (content,) in cursor.execute(
        "SELECT mi.content_sha256 FROM participants p JOIN model_identities mi ON mi.model_path = p.model_path "
        "WHERE p.participant_id = ?", (name,)
    )}


def _read_starts(rater: MatchRater, match: dict[str, Any], starts: dict[Key, float]) -> None:
    """Note the rating of each player before its first match. Only EloService saves it."""
    try:
        before = json.loads(match["elo_before"])
        _, hashes, _ = parse_match_metadata(match.get("metadata"))
        for player, rating in before.items():
            row, _, _ = rater.resolve_player(player, hashes)
            if row is not None and get_pinned_baseline_rating(row) is None:
                starts.setdefault((row, match["board_type"], match["num_players"]), float(rating))
    except (AttributeError, KeyError, TypeError, ValueError):
        return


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
    rater: MatchRater, match: dict[str, Any], models: dict[str, set[str]], rows: dict[str, set[str]]
) -> tuple[set[str], bool]:
    """Get why this match can't be replayed, and whether it is one of a candidate.

    Args:
        models: The content hashes that all matches together have for each name.
        rows: Gets the names of the rating rows that the match would change, by content hash.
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
            if reason is None and player not in hashes:
                held = held_content(rater.cursor, model)
                if len(models[model] | ({held} if held else set())) > 1:
                    reason = f"missing content_sha256 for {model}"
                elif model != player:
                    _, _, reason = rater.resolve_player(model, {})
                if reason and model != player:
                    reason += f", and {player} is that model with a search method"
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
