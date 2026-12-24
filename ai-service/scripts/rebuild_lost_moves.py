#!/usr/bin/env python3
"""Rebuild games whose moves were lost, into a new database.

Consolidation daemons before PR 563 copied games into canonical databases without the
column that holds each move (move_json). The moves are often still in the game's last
saved position, or in another copy of the database. This script also unwraps moves that
were stored inside a second layer of JSON.

It only ever reads the databases it is given, and refuses an output that exists. A game
is written only if replaying its moves from the start ends in its saved final position
with its recorded winner. Written games are marked as excluded from training.

Verdicts in the report:
  exact          replays to its saved final position and its recorded winner
  different end  every move can be played, but the end differs. Expected for some
                 games from before a rules fix.
  no replay      a move can't be played
  not checkable  has moves, but no saved final position to compare with
  no moves       no complete list of moves was found

Example:
  PYTHONPATH=. python scripts/rebuild_lost_moves.py canonical_square8_2p.db new.db \\
      --also other/canonical_square8_2p.db --sample 20 --max-cpu-seconds 100
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from app.db.game_replay import GameReplayDB
from app.db.replay_serialization import _compute_state_hash, _decompress_json, _deserialize_state
from app.db.replay_validation import ReplayIntegrityError, apply_recorded_action, closed_snapshot_path
from app.game_engine import GameEngine
from app.models import BoardType, GameState, Move
from app.training.initial_state import create_initial_state

VERDICTS = ("exact", "different end", "no replay", "not checkable", "no moves")


def open_original(path: Path) -> sqlite3.Connection:
    """Open a database so that nothing in or next to it can change."""
    uri = closed_snapshot_path(path).as_uri() + "?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def affected_games(conn: sqlite3.Connection) -> list[str]:
    """Return the games whose moves are missing or stored in a second layer of JSON."""
    if "move_json" in columns(conn, "game_moves"):
        # A game is stored in one way throughout, so its first move is enough
        condition = "COALESCE(move_json, '') = '' OR move_json LIKE '{%\"move_json\"%'"
    else:
        condition = "1"
    return [
        row[0]
        for row in conn.execute(f"""
            SELECT game_id FROM games WHERE (
                SELECT {condition} FROM game_moves WHERE game_id = games.game_id ORDER BY move_number LIMIT 1
            ) ORDER BY game_id
        """)
    ]


def stored_state(row: sqlite3.Row, column: str) -> GameState:
    compressed = "compressed" in row.keys() and row["compressed"]  # noqa: SIM118 - a Row has no "in" for names
    return _deserialize_state(_decompress_json(row[column]) if compressed else row[column])


def stored_moves(rows: list[sqlite3.Row]) -> list[Move]:
    """Read moves from their rows, inside a second layer of JSON or not."""
    moves = []
    for row in rows:
        data = json.loads(row["move_json"])
        while isinstance(data, dict) and "move_json" in data:
            data = data["move_json"]
            if isinstance(data, str):
                data = json.loads(data)
        moves.append(Move.model_validate(data))
    return moves


def last_position(conn: sqlite3.Connection, game_id: str) -> tuple[int, GameState] | None:
    row = conn.execute(
        "SELECT * FROM game_state_snapshots WHERE game_id = ? ORDER BY move_number DESC LIMIT 1", (game_id,)
    ).fetchone()
    return (row["move_number"], stored_state(row, "state_json")) if row else None


def find_moves(
    sources: list[sqlite3.Connection], game_id: str
) -> tuple[list[Move] | None, GameState | None, str]:
    """Return a game's moves, its saved final position, and where the moves come from."""
    expected = final = None
    found: tuple[list[Move], str] | None = None
    for index, conn in enumerate(sources):
        where = "" if index == 0 else " of another file"
        rows = conn.execute("SELECT * FROM game_moves WHERE game_id = ? ORDER BY move_number", (game_id,)).fetchall()
        if expected is None:
            expected = [(row["move_type"], row["player"]) for row in rows]
        candidates = []
        try:
            position = last_position(conn, game_id)
            if position is not None:
                if final is None and position[0] == len(expected) - 1:
                    final = position[1]
                candidates.append((list(position[1].move_history), "saved position" + where))
        except (ValueError, sqlite3.Error):
            pass
        try:
            if rows and "move_json" in rows[0].keys() and rows[0]["move_json"]:  # noqa: SIM118
                candidates.insert(0, (stored_moves(rows), "stored moves" + where))
        except (ValueError, TypeError):
            pass
        for moves, origin in candidates:
            if found is None and moves and [(m.type.value, m.player) for m in moves] == expected:
                found = moves, origin
        if found and final is not None:
            break
    return (found[0] if found else None), final, (found[1] if found else "")


def starting_position(conn: sqlite3.Connection, game: sqlite3.Row, final: GameState) -> GameState:
    """Return the stored start or, without one, the usual start with the game's own settings."""
    if columns(conn, "game_initial_state"):
        row = conn.execute("SELECT * FROM game_initial_state WHERE game_id = ?", (game["game_id"],)).fetchone()
        if row:
            return stored_state(row, "initial_state_json" if "initial_state_json" in row.keys() else "state_json")  # noqa: SIM118
    rings = sum(p.rings_in_hand + p.eliminated_rings for p in final.players)
    rings += sum(len(stack.rings) for stack in final.board.stacks.values())
    start = create_initial_state(
        BoardType(game["board_type"]), game["num_players"], rings_per_player_override=rings // game["num_players"]
    )
    settings = (
        "lps_rounds_required", "victory_threshold", "territory_victory_threshold", "territory_victory_minimum",
        "rules_options", "rng_seed",
    )
    return start.model_copy(update={name: getattr(final, name) for name in settings})


def replay(start: GameState, moves: list[Move]) -> tuple[GameState, list[Move], bool]:
    """Play the moves. The strict way also checks player and phase, and records the phase."""
    try:
        state, played = start, []
        for number, move in enumerate(moves, 1):
            move = move.model_copy(update={"move_number": number, "phase": state.current_phase.value})
            state = apply_recorded_action(state, move, number)
            played.append(move)
        return state, played, True
    except ReplayIntegrityError:
        state = start
        for number, move in enumerate(moves, 1):
            try:
                state = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
            except Exception as error:
                raise ReplayIntegrityError(f"move {number}: {type(error).__name__}: {error}") from error
        return state, moves, False


def differences(replayed: GameState, final: GameState, winner: int | None) -> list[str]:
    """Name what differs between two final positions. Empty if they are the same."""

    def parts(state: GameState) -> dict[str, object]:
        board = state.board
        return {
            "stacks": {key: tuple(stack.rings) for key, stack in board.stacks.items()},
            "markers": {key: marker.player for key, marker in board.markers.items()},
            "collapsed": dict(board.collapsed_spaces),
            "players": [
                (p.player_number, p.rings_in_hand, p.eliminated_rings, p.territory_spaces) for p in state.players
            ],
            "status": state.game_status.value,
            "winner": state.winner,
        }

    ours, saved = parts(replayed), parts(final)
    names = [name for name in ours if ours[name] != saved[name]]
    if replayed.winner != winner and "winner" not in names:
        names.append("recorded winner")
    if not names and _compute_state_hash(replayed) != _compute_state_hash(final):
        names.append("other")
    return names


def write_game(
    db: GameReplayDB, output: Path, game: sqlite3.Row, players: list[sqlite3.Row],
    start: GameState, final: GameState, moves: list[Move], origin: str,
) -> None:
    """Store a game with its original details, excluded from training."""
    metadata = json.loads(game["metadata_json"] or "{}")
    metadata["moves_rebuilt_from"] = origin
    db.store_game(
        game_id=game["game_id"], initial_state=start, final_state=final, moves=moves, metadata=metadata,
        store_history_entries=False, snapshot_interval=0,
    )
    with closing(sqlite3.connect(output)) as conn, conn:
        kept = [name for name in game.keys() if name in columns(conn, "games") - {"game_id", "metadata_json"}]
        kept = [name for name in kept if name not in ("excluded_from_training", "schema_version")]
        conn.execute(
            f"UPDATE games SET {','.join(f'{name} = ?' for name in kept)}, excluded_from_training = 1 "
            "WHERE game_id = ?",
            (*(game[name] for name in kept), game["game_id"]),
        )
        for player in players:
            names = [name for name in player.keys() if name in columns(conn, "game_players")]
            conn.execute(
                f"INSERT OR REPLACE INTO game_players ({','.join(names)}) VALUES ({','.join('?' * len(names))})",
                [player[name] for name in names],
            )
    if [m.model_dump() for m in db.get_moves(game["game_id"])] != [m.model_dump() for m in moves]:
        raise RuntimeError(f"Game {game['game_id']} reads back differently")


def rebuild(
    original: Path, output: Path, others: list[Path], sample: int | None, seed: int, max_cpu_seconds: float | None,
) -> dict:
    if output.exists():
        raise FileExistsError(f"{output} exists. This script never replaces a file.")
    if output.resolve().parent in {path.resolve().parent for path in (original, *others)}:
        raise ValueError("Write to another folder than the originals")
    partial = output.with_name(output.name + ".partial")
    partial.touch(exist_ok=False)

    sources = [open_original(path) for path in (original, *others)]
    db = GameReplayDB(str(partial))
    with closing(sqlite3.connect(partial)) as conn, conn:
        conn.execute("ALTER TABLE games ADD COLUMN excluded_from_training INTEGER DEFAULT 0")
    counts: Counter[str] = Counter()
    origins: Counter[str] = Counter()
    games = []
    began = time.process_time()
    try:
        source = sources[0]
        affected = affected_games(source)
        chosen = affected if sample is None else random.Random(seed).sample(affected, min(sample, len(affected)))
        for game_id in chosen:
            if max_cpu_seconds is not None and time.process_time() - began > max_cpu_seconds:
                break
            game_began = time.process_time()
            game = source.execute("SELECT * FROM games WHERE game_id = ?", (game_id,)).fetchone()
            entry: dict[str, object] = {"game_id": game_id, "source": game["source"], "created_at": game["created_at"]}
            moves, final, origin = find_moves(sources, game_id)
            if moves is None:
                entry["verdict"] = "no moves"
            elif final is None:
                entry |= {"verdict": "not checkable", "origin": origin, "moves": len(moves)}
            else:
                entry |= {"origin": origin, "moves": len(moves)}
                start = starting_position(source, game, final)
                try:
                    replayed, played, entry["strict"] = replay(start, moves)
                except ReplayIntegrityError as error:
                    entry |= {"verdict": "no replay", "detail": str(error)[:300]}
                else:
                    differing = differences(replayed, final, game["winner"])
                    entry["verdict"] = "different end" if differing else "exact"
                    if differing:
                        entry["detail"] = ", ".join(differing)
                    else:
                        players = []
                        if columns(source, "game_players"):
                            players = source.execute(
                                "SELECT * FROM game_players WHERE game_id = ?", (game_id,)
                            ).fetchall()
                        write_game(db, partial, game, players, start, final, played, origin)
            entry["cpu_seconds"] = round(time.process_time() - game_began, 3)
            counts[str(entry["verdict"])] += 1
            if origin:
                origins[origin] += 1
            games.append(entry)
    finally:
        db.close()
        for conn in sources:
            conn.close()
    with closing(sqlite3.connect(partial)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
    os.link(partial, output)  # Fails if the output was made in the meantime
    partial.unlink()
    return {
        "original": str(original), "output": str(output), "affected": len(affected), "tried": len(games),
        "verdicts": {name: counts[name] for name in VERDICTS}, "origins": dict(origins),
        "cpu_seconds": round(time.process_time() - began, 1), "output_bytes": output.stat().st_size, "games": games,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("original", type=Path, help="Database with lost moves. Only read.")
    parser.add_argument("output", type=Path, help="New database. Must not exist, nor be next to an original.")
    parser.add_argument("--also", type=Path, action="append", default=[], help="Another copy to look in. Only read.")
    parser.add_argument("--sample", type=int, help="Try this many games, picked at random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-cpu-seconds", type=float, help="Start no further game after this")
    parser.add_argument("--report", type=Path, help="Write the result of every game to this new JSON file")
    args = parser.parse_args()

    report = rebuild(args.original, args.output, args.also, args.sample, args.seed, args.max_cpu_seconds)
    if args.report:
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=1)
    print(json.dumps({key: value for key, value in report.items() if key != "games"}, indent=1))


if __name__ == "__main__":
    main()
