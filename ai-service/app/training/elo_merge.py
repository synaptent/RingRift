"""Bring the matches of one Elo database into another, and rate them there.

Both ways that nodes share matches use this: EloSyncManager and scripts/elo_db_sync.py.

- merge_matches() adds the matches that a database lacks, and rates each one as if
  EloService had just recorded it. Ratings that no new match touches stay as they are.
- take_in_database() is for a node that gets the coordinator's database. The node takes
  over its ratings and rates its own newer matches on top. Nothing the node has
  recorded is lost, also not while the file was on its way.

Neither one recalculates ratings from the match history. The history doesn't say which
model a reused name held at the time, or which ratings were set by hand.

A match that can't be rated is saved with the reason under "elo_unrated" in its metadata.

EloSyncManager runs this module on other nodes:
    python3 -m app.training.elo_merge take-in FILE --db DB --sha256 HASH
    python3 -m app.training.elo_merge add --db DB < matches.json
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from app.config.thresholds import ELO_K_FACTOR, INITIAL_ELO_RATING, get_pinned_baseline_rating
from app.training.elo_algorithms import (
    build_resolved_elo_updates,
    compute_elo_update,
    pairwise_base_k,
    pairwise_results,
)
from app.training.elo_aliases import (
    find_rating_in_other_database,
    held_content,
    mark_unrated_metadata,
    parse_match_metadata,
    refresh_known_content_hashes,
    resolve_merge_participant,
    resolve_model_file_path,
    resolve_participant_alias,
    serialize_match_metadata,
)
from app.training.elo_match_layout import (
    epoch_seconds,
    get_known_match_ids,
    has_text_id,
    insert_match,
    match_columns,
    normalize_match,
    table_columns,
)

logger = logging.getLogger(__name__)

# Seconds to wait for another program that is writing
BUSY_TIMEOUT = 30.0
# Each new candidate gets the same name, so its results say nothing about the next one
CANDIDATE_PREFIX = "candidate_"
MODEL_TABLES = ("participants", "model_identities", "participant_aliases")
# What rating a match that is damaged can raise
BAD_MATCH_ERRORS = (ArithmeticError, AttributeError, LookupError, TypeError, ValueError)


def get_pairings(match: dict[str, Any]) -> list[tuple[str, str, str | None]]:
    """Get the (player, player, winner) results to rate for a normalized match.

    EloService only stores pairs. A match of 3 or 4 that EloDatabase stored whole
    is split by its rankings, as EloServiceFacade does before it saves one.
    """
    names, winner = json.loads(match['participant_ids']), match['winner']
    if len(names) == 2:
        return [(match['participant_a'], match['participant_b'], winner)]
    rankings = match.get('rankings')
    if isinstance(rankings, str):
        rankings = json.loads(rankings)
    if rankings:
        return pairwise_results(names, rankings)
    if winner in names:
        # The others lost to the winner, but nothing says how they did against each other
        return [(winner, name, winner) for name in names if name != winner]
    return pairwise_results(names, [0] * len(names))


def start_rating(
    cursor: sqlite3.Cursor,
    participant_id: str,
    board_type: str,
    num_players: int,
    source: str,
    sync_alias: bool,
) -> tuple[float, int]:
    """Get the rating and game count a player starts a match with, as EloService.get_rating() does.

    Adds the resolved player `source` (and the player's own row, if it is kept in step) if needed.
    """
    pinned = get_pinned_baseline_rating(participant_id)
    stats = cursor.execute("""
        SELECT rating, games_played, wins, losses, draws FROM elo_ratings
        WHERE participant_id = ? AND board_type = ? AND num_players = ?
    """, (source, board_type, num_players)).fetchone() or (INITIAL_ELO_RATING, 0, 0, 0, 0)
    rating = stats[0] if pinned is None else float(pinned)
    seed_ids = (source, participant_id) if sync_alias else (source,)
    for pid in dict.fromkeys(seed_ids):
        cursor.execute("""
            INSERT OR IGNORE INTO elo_ratings
            (participant_id, board_type, num_players, rating, games_played, wins, losses, draws)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (pid, board_type, num_players, rating, *stats[1:]))
    return rating, stats[1]


class MatchRater:
    """Rates matches in one database, inside the caller's transaction."""

    def __init__(self, cursor: sqlite3.Cursor, unchecked: set[str]):
        """
        Args:
            unchecked: What refresh_known_content_hashes() returned.
        """
        self.cursor, self.unchecked = cursor, unchecked
        self.rating_columns = table_columns(cursor, "elo_ratings")
        self.has_aliases = bool(table_columns(cursor, "participant_aliases"))
        # Names that got a result of a known model, while nothing here says which one they hold
        self.without_model: set[str] = set()

    def rate(self, match: dict[str, Any], finished: bool = True) -> bool:
        """Rate a normalized match and set the metadata to save with it.

        Args:
            finished: False for a game without a result, which can't be rated.

        Returns:
            False if it can't be rated. No rating has changed then, and the metadata says why.
        """
        metadata, hashes, unreadable = parse_match_metadata(match.get("metadata"))
        reason: str | None = "the game has no result"
        if finished:
            self.cursor.execute("SAVEPOINT rating")
            try:
                reason, pairings, resolved_players = self._resolve(match, hashes)
                if reason is None:
                    self._update(match, pairings, resolved_players)
            except BAD_MATCH_ERRORS as error:
                self.cursor.execute("ROLLBACK TO rating")
                reason = f"the match is damaged: {error}"
            finally:
                self.cursor.execute("RELEASE rating")
        if reason is not None:
            match["metadata"] = mark_unrated_metadata(metadata, unreadable, reason)
            return False
        match["metadata"] = serialize_match_metadata(unreadable if metadata is None else metadata)
        return True

    def _resolve(
        self, match: dict[str, Any], hashes: dict[str, str]
    ) -> tuple[str | None, list[tuple[str, str, str | None]], dict[str, tuple[str, bool]]]:
        """Find the results to rate and the row of each player, or the reason why that's impossible."""
        if not self.rating_columns:
            return "this database has no ratings", [], {}
        if not match.get("board_type") or not match.get("num_players"):
            return "no board type or number of players", [], {}
        pairings = get_pairings(match)
        players = dict.fromkeys([
            *json.loads(match["participant_ids"]),
            *(p for a, b, _ in pairings for p in (a, b)),
        ])
        resolved: dict[str, tuple[str, bool]] = {}
        for player in players:
            target, sync_alias, reason = self.resolve_player(player, hashes)
            if target is None:
                return reason, [], {}
            resolved[player] = target, sync_alias
        self.without_model.update(
            player for player, (target, _) in resolved.items()
            if player in hashes and target == player and held_content(self.cursor, player) is None
            and get_pinned_baseline_rating(player) is None
        )
        return None, pairings, resolved

    def resolve_player(self, player: str, hashes: dict[str, str]) -> tuple[str | None, bool, str | None]:
        """Find the rating row of a player.

        Returns:
            The name of the row, whether the player's own row is kept in step with it, and
            the reason if there is no such row.
        """
        if player.startswith(CANDIDATE_PREFIX):
            return None, False, f"{player} is a name that is reused for each candidate"
        target, sync_alias, reason = resolve_merge_participant(
            self.cursor, player, hashes, self.has_aliases, get_pinned_baseline_rating
        )
        if reason is None and not self.unchecked.isdisjoint((player, target)):
            reason = f"could not check the model file for {player}"
        if reason is not None or target is None:
            return None, False, reason or f"unknown player {player}"
        return target, sync_alias, None

    def find_mixed(self) -> dict[str, list[int]]:
        """Find the names whose rating has results of several models, after the matches were saved.

        Only looks at names that got a result from rate(), and that this database has no
        model file or link for. Gives the number of rated matches of each model.
        """
        if not self.without_model or "metadata" not in table_columns(self.cursor, "match_history"):
            return {}
        models: dict[str, Counter[str]] = defaultdict(Counter)
        for (raw,) in self.cursor.execute(
            "SELECT metadata FROM match_history WHERE metadata LIKE '%content_sha256%'"
        ):
            if "elo_unrated" not in raw:
                _, hashes, _ = parse_match_metadata(raw)
                for name in self.without_model & hashes.keys():
                    models[name][hashes[name]] += 1
        mixed = {
            name: sorted(counts.values(), reverse=True)
            for name, counts in sorted(models.items()) if len(counts) > 1
        }
        for name, counts in mixed.items():
            logger.warning(
                "%s has one rating for %d models (%s matches), because this database has no model "
                "file or link for the name", name, len(counts), " and ".join(map(str, counts)),
            )
        return mixed

    def _update(
        self,
        match: dict[str, Any],
        pairings: list[tuple[str, str, str | None]],
        resolved_players: dict[str, tuple[str, bool]],
    ) -> None:
        """Update the ratings with the same arithmetic as EloService.record_match()."""
        cursor = self.cursor
        shared = "rating, games_played, wins, losses, draws"
        if "peak_rating" in self.rating_columns:
            shared += ", peak_rating"
        board_type = match['board_type']
        num_players = match['num_players']
        for p_a, p_b, winner in pairings:
            resolved_a, sync_a = resolved_players[p_a]
            resolved_b, sync_b = resolved_players[p_b]
            rating_a, games_a = start_rating(cursor, p_a, board_type, num_players, resolved_a, sync_a)
            rating_b, games_b = start_rating(cursor, p_b, board_type, num_players, resolved_b, sync_b)
            update = compute_elo_update(
                participant_a=p_a,
                participant_b=p_b,
                winner=winner,
                rating_a=rating_a,
                rating_b=rating_b,
                games_a=games_a,
                games_b=games_b,
                base_k=pairwise_base_k(float(ELO_K_FACTOR), num_players),
                get_pinned_baseline_rating_fn=get_pinned_baseline_rating,
            )
            updates, _, _ = build_resolved_elo_updates(
                participant_a=p_a if sync_a else resolved_a,
                participant_b=p_b if sync_b else resolved_b,
                resolved_a=resolved_a,
                resolved_b=resolved_b,
                rating_a=rating_a,
                rating_b=rating_b,
                computation=update,
                get_pinned_baseline_rating_fn=get_pinned_baseline_rating,
            )
            now = time.time()
            for upd in updates:
                key = (upd.target_id, board_type, num_players)
                cursor.execute("""
                    UPDATE elo_ratings SET
                        rating = ?,
                        games_played = games_played + ?,
                        wins = wins + ?,
                        losses = losses + ?,
                        draws = draws + ?,
                        last_update = ?
                    WHERE participant_id = ? AND board_type = ? AND num_players = ?
                """, (upd.new_rating, upd.games_inc, upd.win_inc, upd.loss_inc, upd.draw_inc, now, *key))
                if 'peak_rating' in self.rating_columns:
                    cursor.execute("""
                        UPDATE elo_ratings SET peak_rating = MAX(COALESCE(peak_rating, rating), rating)
                        WHERE participant_id = ? AND board_type = ? AND num_players = ?
                    """, key)
                for alias_id in upd.alias_ids:
                    cursor.execute(f"""
                        UPDATE elo_ratings SET last_update = ?, ({shared}) = (
                            SELECT {shared} FROM elo_ratings
                            WHERE participant_id = ? AND board_type = ? AND num_players = ?
                        ) WHERE participant_id = ? AND board_type = ? AND num_players = ?
                    """, (now, *key, alias_id, board_type, num_players))


@contextlib.contextmanager
def write_transaction(db_path: Path) -> Iterable[tuple[sqlite3.Cursor, set[str]]]:
    """Open a database for one write transaction. Any error undoes all of it.

    Model files are checked before it starts, because hashing a large file takes a while.
    """
    conn = sqlite3.connect(db_path, timeout=BUSY_TIMEOUT, isolation_level=None)
    try:
        unchecked = refresh_known_content_hashes(conn)
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn.cursor(), unchecked
            conn.execute("COMMIT")
        except BaseException:
            conn.rollback()
            raise
    finally:
        conn.close()


def merge_matches(
    db_path: Path,
    rows: Iterable[dict[str, Any]],
    rejected: list[Any] | None = None,
    mixed: dict[str, list[int]] | None = None,
) -> tuple[int, int]:
    """Add the matches that a database does not have yet, in the given order, and rate them.

    The matches and the database can each have either match_history layout.

    Args:
        rejected: Gets the rows that cannot be saved, among them games without a result
            if EloService would take them for draws in this database. If this is left out,
            such a game counts as a draw, and any other bad row raises an error.
        mixed: Gets what MatchRater.find_mixed() returns. It is also logged.

    Returns:
        How many matches were added, and how many of those could not be rated.
    """
    matches = _normalize(rows, rejected)
    if not matches:
        return 0, 0
    inserted = unrated = 0
    with write_transaction(db_path) as (cursor, unchecked):
        columns = match_columns(cursor)
        known_ids = get_known_match_ids(cursor, columns)
        rater = MatchRater(cursor, unchecked)
        for match in matches:
            if match["game_id"] in known_ids:
                continue
            finished = rejected is None or has_result(match)
            if not finished and has_text_id(columns):
                rejected.append(match)
                continue
            cursor.execute("SAVEPOINT one_match")
            try:
                rated = rater.rate(match, finished)
                insert_match(cursor, columns, match)
            except sqlite3.IntegrityError:
                if rejected is None:
                    raise
                cursor.execute("ROLLBACK TO one_match")
                rejected.append(match)
                continue
            finally:
                cursor.execute("RELEASE one_match")
            known_ids.add(match["game_id"])
            inserted += 1
            unrated += not rated
        found = rater.find_mixed()
        if mixed is not None:
            mixed.update(found)
    log = logger.warning if unrated else logger.info
    log("Merged %d matches into %s (%d left unrated)", inserted, db_path, unrated)
    return inserted, unrated


def _normalize(rows: Iterable[dict[str, Any]], rejected: list[Any] | None) -> list[dict[str, Any]]:
    matches = []
    for row in rows:
        try:
            matches.append(normalize_match(row))
        except (KeyError, TypeError, ValueError):
            if rejected is None:
                raise
            rejected.append(row)
    return matches


def has_result(match: dict[str, Any]) -> bool:
    return bool(match["winner"] or match.get("rankings"))


def read_matches(conn: sqlite3.Connection, *, needs_match_id: bool = True) -> Iterable[dict[str, Any]]:
    """Read match_history as it is, oldest row first, with the number of each row."""
    match_columns(conn, needs_match_id=needs_match_id)
    cursor = conn.execute("SELECT rowid AS row_number, * FROM match_history ORDER BY rowid")
    names = [column[0] for column in cursor.description]
    for row in cursor:
        yield dict(zip(names, row, strict=True))


def sort_by_time(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort matches of either layout by time. Rows without a usable time come last."""
    def key(row: dict[str, Any]) -> tuple[bool, float]:
        try:
            return False, epoch_seconds(row["timestamp"])
        except (KeyError, TypeError, ValueError):
            return True, 0.0

    return sorted(rows, key=key)


def take_in_database(db_path: Path, received_path: Path) -> dict[str, Any]:
    """Take over the ratings of the coordinator's database without losing this node's matches.

    In one transaction on this node's own database, which other programs can keep open:
    1. Add the coordinator's matches that are missing here, as rated or unrated as they are there.
    2. Take over the names, models and links that are unknown here, and the ratings.
       What this node knows about the model files that it has stays, so a name that
       holds another model here gets the rating of that model, if the coordinator has
       one. A rating that the coordinator lacks goes, also one that was set by hand,
       because it may come from matches that count again in 3.
    3. Rate the matches that the coordinator does not have yet on top.

    Ratings of candidates stay, because they belong to the node that tests them.

    Returns:
        Counts of the matches that were added, are only here, and could not be rated. Also,
        if there are any: `only_here_since`, the time of the oldest match that is only here;
        `dropped`, the ratings that went or lost games because the coordinator lacks them;
        and `mixed`, what MatchRater.find_mixed() returns.
    """
    with contextlib.closing(sqlite3.connect(f"file:{received_path.absolute()}?mode=rw", uri=True)) as received:
        if received.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError(f"{received_path} is damaged")
        rejected: list[Any] = []
        theirs = {match["game_id"]: match for match in _normalize(read_matches(received), rejected)}
        if not theirs:
            raise ValueError(f"{received_path} has no matches, so its ratings are not taken over")
        if not received.execute("SELECT EXISTS (SELECT 1 FROM elo_ratings)").fetchone()[0]:
            raise ValueError(f"{received_path} has no ratings to take over")
        if table_columns(received, "model_identities"):
            # They were checked against the coordinator's files. An early time makes this
            # node check its own file, if it has one there, before it relies on them.
            received.execute("""
                UPDATE model_identities SET last_verified_at = place FROM (
                    SELECT rowid AS number, ROW_NUMBER() OVER (ORDER BY last_verified_at, rowid) AS place
                    FROM model_identities
                ) WHERE model_identities.rowid = number
            """)
            received.commit()
        if not db_path.exists():
            received.close()  # Moves everything into the main file
            # link() fails if another program has just made the database
            with contextlib.suppress(FileExistsError):
                os.link(received_path, db_path)
                return {"added": len(theirs), "only_here": 0, "unrated": 0}
            return take_in_database(db_path, received_path)
        with write_transaction(db_path) as (cursor, unchecked):
            result = _take_in(cursor, unchecked, received, theirs, rejected)
    if rejected:
        logger.warning("Left out %d match(es) with no result, players or time", len(rejected))
    logger.info("Took in %s: %s", received_path, result)
    return result


def _take_in(
    cursor: sqlite3.Cursor,
    unchecked: set[str],
    received: sqlite3.Connection,
    theirs: dict[str, dict[str, Any]],
    rejected: list[Any],
) -> dict[str, Any]:
    """Do the three steps of take_in_database()."""
    _add_missing_columns(cursor, received)
    columns = match_columns(cursor)
    added, only_here = 0, []
    known_ids = get_known_match_ids(cursor, columns)
    for row in sort_by_time(read_matches(cursor.connection)):
        try:
            match = normalize_match(row)
        except (KeyError, TypeError, ValueError):
            continue  # A damaged row was never rated
        their_match = theirs.get(match["game_id"])
        if their_match is None:
            if has_result(match):
                only_here.append(match)
        elif "metadata" in columns:
            metadata = _with_mark_of(match.get("metadata"), their_match.get("metadata"))
            save_metadata(cursor, match, metadata)
    for game_id, match in theirs.items():
        if game_id not in known_ids:
            if has_text_id(columns) and not has_result(match):
                rejected.append(match)
                continue
            try:
                insert_match(cursor, columns, match)
                added += 1
            except sqlite3.IntegrityError:
                rejected.append(match)

    before, known_there = _read_games(cursor), _read_games(received)
    _take_over_models(cursor, received)
    _take_over_ratings(cursor, received)

    rater, unrated = MatchRater(cursor, unchecked), 0
    for match in only_here:
        rated = dict(match)
        unrated += not rater.rate(rated)
        if "metadata" in columns:
            save_metadata(cursor, match, rated["metadata"])
    after = _read_games(cursor)
    dropped = [
        f"{name} {board_type} {num_players}p"
        for (name, board_type, num_players), games in sorted(before.items())
        if (name, board_type, num_players) not in known_there
        and after.get((name, board_type, num_players), -1) < games
    ]
    if dropped:
        logger.warning(
            "%d rating(s) that the coordinator lacks were dropped or lost games: %s",
            len(dropped), ", ".join(dropped),
        )
    result = {"added": added, "only_here": len(only_here), "unrated": unrated}
    details = {
        "only_here_since": min((match["timestamp"] for match in only_here), default=None),
        "dropped": dropped,
        "mixed": rater.find_mixed(),
    }
    return result | {name: value for name, value in details.items() if value}


def _read_games(conn: sqlite3.Connection | sqlite3.Cursor) -> dict[tuple[str, str, int], int]:
    """Get the number of games of each rating, except for candidates."""
    return {
        (name, *configuration): games or 0
        for name, *configuration, games in conn.execute(
            "SELECT participant_id, board_type, num_players, games_played FROM elo_ratings"
        ) if not name.startswith(CANDIDATE_PREFIX)
    }


def _read_table(conn: sqlite3.Connection | sqlite3.Cursor, table: str) -> list[dict[str, Any]]:
    names = list(table_columns(conn, table))
    if not names:
        return []
    return [dict(zip(names, row, strict=True)) for row in conn.execute(f"SELECT * FROM {table}")]


def _insert_row(cursor: sqlite3.Cursor, table: str, columns: dict[str, str], row: dict[str, Any]) -> None:
    """Add a row. Row numbers and unknown columns are left out."""
    values = {
        name: row[name] for name, kind in columns.items()
        if row.get(name) is not None and not (name == "id" and kind == "INTEGER")
    }
    names = ", ".join(f'"{name}"' for name in values)
    cursor.execute(
        f"INSERT {'' if table == 'elo_ratings' else 'OR IGNORE '}INTO {table} ({names}) VALUES ({', '.join('?' * len(values))})",
        tuple(values.values()),
    )


def _add_missing_columns(cursor: sqlite3.Cursor, received: sqlite3.Connection) -> None:
    """Bring tables that this node lacks, and columns of ratings such as archived_at."""
    for table in ("match_history", "elo_ratings", *MODEL_TABLES):
        columns = table_columns(cursor, table)
        if not columns:
            for (sql,) in received.execute(
                "SELECT sql FROM sqlite_master WHERE tbl_name = ? AND type IN ('table', 'index') "
                "AND sql IS NOT NULL ORDER BY type DESC, rowid", (table,)
            ).fetchall():
                cursor.execute(sql)
        elif table == "elo_ratings":
            for name, kind in table_columns(received, table).items():
                if name not in columns:
                    kind = kind if kind in ("INTEGER", "REAL", "TEXT") else ""
                    cursor.execute(f'ALTER TABLE {table} ADD COLUMN "{name}" {kind}')


def _take_over_models(cursor: sqlite3.Cursor, received: sqlite3.Connection) -> None:
    """Take over the names, models and links, except what this node knows from its own files."""
    participants, identities, links = MODEL_TABLES
    path_of = {
        row["participant_id"]: row.get("model_path") for row in _read_table(cursor, participants)
    }
    columns = table_columns(cursor, participants)
    their_identities: dict[str, list[dict[str, Any]]] = {}
    for row in _read_table(received, identities):
        their_identities.setdefault(row["model_path"], []).append(row)

    held_here: dict[str, set[str]] = {}
    for row in _read_table(cursor, identities):
        held_here.setdefault(row["model_path"], set()).add(row["content_sha256"])
    # What names stood for when their file was at another path
    held_elsewhere: dict[str, set[str]] = {}
    for row in _read_table(received, participants):
        name, path = row["participant_id"], row.get("model_path")
        if name not in path_of:
            _insert_row(cursor, participants, columns, row)
            path_of[name] = path
        elif (
            "model_path" in columns and path in their_identities
            and path != path_of[name] and not _has_file(path_of[name])
        ):
            cursor.execute(
                f"UPDATE {participants} SET model_path = ? WHERE participant_id = ?", (path, name)
            )
            # So that it is still known that the name has stood for these
            held_elsewhere.setdefault(path, set()).update(
                held_here.get(path_of[name], set()) | held_elsewhere.get(path_of[name], set())
            )
            path_of[name] = path

    columns = table_columns(cursor, identities)
    for path, rows in their_identities.items():
        old, known = held_elsewhere.get(path, set()), held_here.get(path, set())
        if known and _has_file(path):
            rows = [{**row, "last_verified_at": 0} for row in rows if row["content_sha256"] not in known]
        else:
            cursor.execute(f"DELETE FROM {identities} WHERE model_path = ?", (path,))
            old, known = old | known, set()
        for content in sorted(old - known - {row["content_sha256"] for row in rows}):
            _insert_row(cursor, identities, columns, {
                "model_path": path, "content_sha256": content, "last_verified_at": 0,
            })
        for row in rows:
            _insert_row(cursor, identities, columns, row)

    has_file = {name: _has_file(path) for name, path in path_of.items()}
    columns = table_columns(cursor, links)
    for row in _read_table(cursor, links):
        if not (has_file.get(row["primary_participant_id"]) and has_file.get(row["alias_participant_id"])):
            cursor.execute(f"DELETE FROM {links} WHERE id = ?", (row["id"],))
    for row in _read_table(received, links):
        _insert_row(cursor, links, columns, row)


def _has_file(model_path: str | None) -> bool:
    """Whether this node has a file there. If that can't be found out, it counts as one."""
    try:
        return bool(model_path) and resolve_model_file_path(model_path) is not None
    except OSError:
        return True


def _take_over_ratings(cursor: sqlite3.Cursor, received: sqlite3.Connection) -> None:
    """Replace all ratings except those of candidates."""
    start = len(CANDIDATE_PREFIX)
    cursor.execute(
        "DELETE FROM elo_ratings WHERE substr(participant_id, 1, ?) != ?", (start, CANDIDATE_PREFIX)
    )
    columns = table_columns(cursor, "elo_ratings")
    theirs: dict[str, list[dict[str, Any]]] = {}
    for row in _read_table(received, "elo_ratings"):
        theirs.setdefault(row["participant_id"], []).append(row)
    names = dict.fromkeys([
        *theirs, *(row["participant_id"] for row in _read_table(cursor, "participants"))
    ])
    replaced, has_links = [], bool(table_columns(cursor, "participant_aliases"))
    for name in names:
        if not name.startswith(CANDIDATE_PREFIX):
            known_as, source = find_rating_in_other_database(cursor, received, name)
            rows = list(theirs.get(name, ()))
            # The row of a name that is linked both there and here is not used, and stays as it is there
            if known_as != name or not has_links or resolve_participant_alias(cursor, name) == name:
                rows += theirs.get(source, ())
            by_configuration = {(row["board_type"], row["num_players"]): row for row in rows}
            for row in by_configuration.values():
                _insert_row(cursor, "elo_ratings", columns, {**row, "participant_id": name})
            if known_as is None:
                replaced.append(name)
    # These show the rating of the model that the coordinator has under this name. A link
    # would lead to a name of the model that the node has, which has no rating.
    for name in replaced if has_links else ():
        cursor.execute(
            "DELETE FROM participant_aliases WHERE primary_participant_id = ? OR alias_participant_id = ?",
            (name, name),
        )


def _with_mark_of(ours: Any, theirs: Any) -> Any:
    """Give this node's metadata of a match the coordinator's mark, because the ratings are the coordinator's."""
    if "elo_unrated" not in f"{ours}{theirs}":
        return ours
    our_metadata, _, unreadable = parse_match_metadata(ours)  # Drops the old mark
    with contextlib.suppress(TypeError, ValueError):
        reason = json.loads(theirs).get("elo_unrated")
        if reason is not None:
            return mark_unrated_metadata(our_metadata, unreadable, reason)
    return serialize_match_metadata(unreadable if our_metadata is None else our_metadata)


def save_metadata(cursor: sqlite3.Cursor, match: dict[str, Any], metadata: Any) -> None:
    if metadata != match.get("metadata"):
        cursor.execute(
            "UPDATE match_history SET metadata = ? WHERE rowid = ?", (metadata, match["row_number"])
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bring matches into this node's Elo database")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="add and rate the matches on standard input (JSON)")
    take_in = commands.add_parser("take-in", help="take in the coordinator's database, and delete the file")
    take_in.add_argument("received", type=Path)
    take_in.add_argument("--sha256", required=True, help="what the file must contain")
    for command in (add, take_in):
        command.add_argument("--db", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "add":
        mixed: dict[str, list[int]] = {}
        inserted, unrated = merge_matches(args.db, json.load(sys.stdin), mixed=mixed)
        print(json.dumps({"added": inserted, "unrated": unrated} | ({"mixed": mixed} if mixed else {})))
        return 0
    try:
        with open(args.received, "rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != args.sha256:
            raise ValueError(f"{args.received} arrived damaged or incomplete")
        print(json.dumps(take_in_database(args.db, args.received)))
    finally:
        args.received.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
