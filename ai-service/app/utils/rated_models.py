"""Which rows of the elo_ratings table count as rated models."""

from __future__ import annotations

import sqlite3


def rated_models_condition(conn: sqlite3.Connection) -> str:
    """Get the SQL condition for the models that a ranking of elo_ratings shows.

    Leaves out models without games, archived ones, baselines, and models that play with
    the heuristic: their ratings are too high, and say nothing about the network.
    """
    # Only databases in which models were culled have the column
    columns = {row[1] for row in conn.execute("PRAGMA table_info(elo_ratings)")}
    not_archived = "AND COALESCE(archived_at, 0) = 0" if "archived_at" in columns else ""
    return f"""(
        games_played > 0 AND rating IS NOT NULL {not_archived}
        AND participant_id NOT LIKE '%:heuristic:%'
        AND participant_id NOT IN ('random', 'heuristic')
        AND participant_id NOT LIKE 'none:%'
        AND participant_id NOT LIKE 'baseline_%'
    )"""
