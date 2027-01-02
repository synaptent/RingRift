#!/usr/bin/env python3
"""Validate games in training databases. Reports only; never deletes a game.

This script validates games stored in SQLite databases by attempting to replay
their move sequences. Games that cannot be replayed are marked as invalid.
"""

import argparse
import json
import logging
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.models import BoardType, Move, MoveType
from app.rules.default_engine import DefaultRulesEngine
from app.training.generate_data import create_initial_state
from scripts.cleanup_games_without_moves import _connect

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DELETE_REFUSED_MESSAGE = (
    "Refusing --delete/--delete-all-invalid: validate_db_games.py cannot replay "
    "ordinary GameReplayDB games and will not delete any games."
)


class _CouldNotCheckError(Exception):
    """Raised when a game cannot be read or prepared for rules-engine replay."""


def get_game_moves(conn: sqlite3.Connection, game_id: str) -> list[dict]:
    """Get moves for a game from the database.

    Raises _CouldNotCheckError on missing columns/tables or unreadable move_json.
    """
    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT move_number, player, move_type, move_json
            FROM game_moves
            WHERE game_id = ?
            ORDER BY move_number
        """, (game_id,))
        rows = cur.fetchall()
    except sqlite3.Error as exc:
        raise _CouldNotCheckError(f"Could not read game_moves: {exc}") from exc

    moves = []
    for row in rows:
        move_number, player, move_type, move_json = row

        move = {
            "move_number": move_number,
            "player": player,
            "move_type": move_type,
        }

        if not move_json:
            raise _CouldNotCheckError(f"Move {move_number} missing move_json")

        try:
            move_data = json.loads(move_json)
        except (json.JSONDecodeError, TypeError) as exc:
            raise _CouldNotCheckError(f"Move {move_number} has unreadable JSON: {exc}") from exc

        if not isinstance(move_data, dict):
            raise _CouldNotCheckError(f"Move {move_number} has non-object JSON")

        # Extract position from 'from' or 'to' field
        from_pos = move_data.get("from") or move_data.get("position")
        if from_pos and isinstance(from_pos, dict):
            move["position"] = (from_pos.get("x"), from_pos.get("y"))
        elif from_pos and isinstance(from_pos, list):
            move["position"] = tuple(from_pos[:2])

        # Extract target position
        to_pos = move_data.get("to") or move_data.get("target")
        if to_pos and isinstance(to_pos, dict):
            move["target_position"] = (to_pos.get("x"), to_pos.get("y"))
        elif to_pos and isinstance(to_pos, list):
            move["target_position"] = tuple(to_pos[:2])

        # Extract stack index
        move["stack_index"] = move_data.get("stackIndex") or move_data.get("stack_index")

        # Get capture target if present
        if move_data.get("captureTarget"):
            ct = move_data["captureTarget"]
            if isinstance(ct, dict):
                move["target_position"] = (ct.get("x"), ct.get("y"))

        # Override move type from JSON if present
        if move_data.get("type"):
            move["move_type"] = move_data["type"]

        moves.append(move)

    return moves


MOVE_TYPE_MAP = {
    "place_ring": "PLACE_RING",
    "place_marker": "PLACE_RING",
    "move_ring": "MOVE_RING",
    "move_stack": "MOVE_STACK",
    "capture": "OVERTAKING_CAPTURE",
    "chain_capture": "CHAIN_CAPTURE",
    "overtaking_capture": "OVERTAKING_CAPTURE",
    "place": "PLACE_RING",
    "move": "MOVE_RING",
    "build_stack": "BUILD_STACK",
    "swap": "SWAP_SIDES",
    "swap_sides": "SWAP_SIDES",
    "skip": "SKIP_PLACEMENT",
    "skip_placement": "SKIP_PLACEMENT",
    "line_formation": "LINE_FORMATION",
    "territory_claim": "TERRITORY_CLAIM",
}


def _parse_board_type(board_type: BoardType | str | None) -> BoardType:
    if isinstance(board_type, BoardType):
        return board_type
    if not isinstance(board_type, str) or not board_type.strip():
        raise _CouldNotCheckError(f"Unknown board type: {board_type!r}")
    try:
        return BoardType[board_type.strip().upper()]
    except KeyError:
        try:
            return BoardType(board_type.strip().lower())
        except ValueError as exc:
            raise _CouldNotCheckError(f"Unknown board type: {board_type!r}") from exc


def _categorize_uncheckable(reason: str) -> str:
    lower = reason.lower()
    if "no moves found" in lower:
        return "no_moves"
    if "no such column" in lower or "no such table" in lower or "could not read game_moves" in lower:
        return "missing_column_or_table"
    if "unreadable json" in lower or "non-object json" in lower or "missing move_json" in lower:
        return "unreadable_json"
    if "unknown board type" in lower:
        return "unknown_board_type"
    if "unknown move type" in lower:
        return "unknown_move_type"
    if "could not be constructed" in lower:
        return "move_construction"
    return "other"


def check_game_from_db(
    conn: sqlite3.Connection,
    game_id: str,
    board_type: BoardType | str | None,
    num_players: int,
    engine: DefaultRulesEngine,
) -> tuple[str, str]:
    """Check a single game by replaying its moves.

    Returns:
        (status, message) where status is one of:
        - "valid": moves were read completely and replayed cleanly
        - "invalid": moves were read completely and the rules engine rejected a move
        - "could_not_check": any read/schema/parse/unknown-type/construction error
    """
    try:
        resolved_board = _parse_board_type(board_type)
        moves = get_game_moves(conn, game_id)
    except _CouldNotCheckError as exc:
        return "could_not_check", str(exc)

    if not moves:
        return "could_not_check", "No moves found"

    try:
        state = create_initial_state(resolved_board, num_players)
    except (ValueError, KeyError, TypeError) as exc:
        return "could_not_check", f"Initial state error: {str(exc)[:80]}"

    for i, move_data in enumerate(moves):
        move_type_raw = move_data.get("move_type")
        if not isinstance(move_type_raw, str) or not move_type_raw.strip():
            return "could_not_check", f"Unknown move type: {move_type_raw!r}"
        mapped = MOVE_TYPE_MAP.get(move_type_raw.lower(), move_type_raw.upper())
        try:
            move_type = MoveType[mapped.upper()]
        except KeyError:
            return "could_not_check", f"Unknown move type: {move_type_raw!r}"

        try:
            move = Move(
                id=f"move-{i}",
                type=move_type,
                player=move_data["player"],
                from_pos=move_data.get("position"),
                to=move_data.get("target_position"),
                capture_target=move_data.get("target_position") if move_type == MoveType.CHAIN_CAPTURE else None,
            )
        except (ValueError, TypeError) as exc:
            return "could_not_check", f"Move {i} could not be constructed: {str(exc)[:80]}"

        try:
            state = engine.apply_move(state, move)
        except ValueError as exc:
            return "invalid", f"Move {i} failed: {str(exc)[:80]}"
        except (RuntimeError, TypeError, AttributeError, KeyError) as exc:
            return "could_not_check", f"Move {i} check error: {str(exc)[:80]}"

    return "valid", ""


def validate_game_from_db(
    conn: sqlite3.Connection,
    game_id: str,
    board_type: BoardType,
    num_players: int,
    engine: DefaultRulesEngine,
) -> tuple[bool, str]:
    """Validate a single game by replaying its moves.

    Returns:
        (is_valid, error_message)
    """
    status, message = check_game_from_db(conn, game_id, board_type, num_players, engine)
    return status == "valid", message


def validate_database(
    db_path: str,
    max_games: int = 100,
    delete_invalid: bool = False,
) -> dict:
    """Validate games in a database (read-only).

    Refuses deletion because this legacy validator cannot replay ordinary
    GameReplayDB games. Any game that cannot be read or constructed is counted
    separately under ``could_not_check`` rather than ``invalid``.
    """
    if delete_invalid:
        logger.error(DELETE_REFUSED_MESSAGE)
        raise RuntimeError(DELETE_REFUSED_MESSAGE)
    if isinstance(max_games, bool) or not isinstance(max_games, int) or max_games < 0:
        raise ValueError(f"max_games must be a non-negative integer, got {max_games!r}")

    engine = DefaultRulesEngine()

    with closing(_connect(Path(db_path), dry_run=True)) as conn:
        cur = conn.cursor()

        cur.execute("SELECT COUNT(*) FROM games")
        total_games = cur.fetchone()[0]

        cur.execute("""
            SELECT game_id, board_type, num_players
            FROM games
            WHERE winner IS NOT NULL
            LIMIT ?
        """, (max_games,))
        games = cur.fetchall()

        stats = {
            "total_in_db": total_games,
            "sampled": len(games),
            "valid": 0,
            "invalid": 0,
            "could_not_check": 0,
            "invalid_ids": [],
            "could_not_check_ids": [],
            "error_types": {},
            "could_not_check_reasons": {},
        }

        for game_id, board_type_str, num_players in games:
            status, error = check_game_from_db(
                conn, game_id, board_type_str, num_players, engine
            )

            if status == "valid":
                stats["valid"] += 1
            elif status == "invalid":
                stats["invalid"] += 1
                stats["invalid_ids"].append(game_id)
                if "chain capture" in error.lower():
                    stats["error_types"]["chain_capture"] = stats["error_types"].get("chain_capture", 0) + 1
                elif "no target" in error.lower():
                    stats["error_types"]["no_target"] = stats["error_types"].get("no_target", 0) + 1
                else:
                    stats["error_types"]["other"] = stats["error_types"].get("other", 0) + 1
            else:
                stats["could_not_check"] += 1
                stats["could_not_check_ids"].append(game_id)
                reason_key = _categorize_uncheckable(error)
                stats["could_not_check_reasons"][reason_key] = (
                    stats["could_not_check_reasons"].get(reason_key, 0) + 1
                )

    if stats["sampled"] > 0:
        stats["invalid_rate"] = stats["invalid"] / stats["sampled"]
        stats["could_not_check_rate"] = stats["could_not_check"] / stats["sampled"]
    else:
        stats["invalid_rate"] = 0.0
        stats["could_not_check_rate"] = 0.0

    return stats


def main():
    parser = argparse.ArgumentParser(description="Validate games in training databases")
    parser.add_argument("--db", type=str, required=True, help="Path to database")
    parser.add_argument("--max-games", type=int, default=100, help="Max games to validate")
    parser.add_argument("--delete", action="store_true", help="Delete invalid games (disabled for safety)")
    parser.add_argument("--delete-all-invalid", action="store_true",
                        help="Delete ALL invalid games (disabled for safety)")
    args = parser.parse_args()

    if args.delete or args.delete_all_invalid:
        logger.error(DELETE_REFUSED_MESSAGE)
        print(DELETE_REFUSED_MESSAGE)
        return 1

    if args.max_games < 0:
        parser.error("--max-games must be non-negative")

    db_path = args.db
    db = Path(db_path)

    try:
        if not db.exists():
            logger.error(f"Database not found: {db_path}")
            return 1
        if db.is_dir():
            parser.error(f"Database path is a directory: {db_path}")
    except OSError as exc:
        logger.error(f"Cannot inspect database path {db_path}: {exc}")
        return 1

    logger.info(f"Validating: {db_path}")
    try:
        stats = validate_database(db_path, args.max_games, delete_invalid=False)
    except (sqlite3.Error, OSError) as exc:
        logger.error(f"Failed to validate database {db_path}: {exc}")
        return 1

    logger.info(f"\nResults for {db_path}:")
    logger.info(f"  Total in DB: {stats['total_in_db']}")
    logger.info(f"  Sampled: {stats['sampled']}")
    logger.info(f"  Valid: {stats['valid']}")
    logger.info(f"  Invalid: {stats['invalid']} ({stats['invalid_rate']:.1%})")
    logger.info(f"  Could not check: {stats['could_not_check']} ({stats['could_not_check_rate']:.1%})")

    if stats["error_types"]:
        logger.info(f"  Error types: {stats['error_types']}")
    if stats["could_not_check_reasons"]:
        logger.info(f"  Could not check reasons: {stats['could_not_check_reasons']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
