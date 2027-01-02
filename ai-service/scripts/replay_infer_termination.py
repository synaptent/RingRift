#!/usr/bin/env python3
"""
Replay games through the GameEngine to infer termination reason.

This script handles JSONL files where games have board_size but are missing
victory_type or termination_reason. It replays each game through the Python
GameEngine to determine the actual termination condition.

Usage:
    python scripts/replay_infer_termination.py --input old.jsonl --output upgraded.jsonl
    python scripts/replay_infer_termination.py --input-dir data/old/ --output-dir data/upgraded/
    python scripts/replay_infer_termination.py --input-dir data/ --in-place

Requirements:
    - Python GameEngine must be available in the path
    - Games must have typed moves with players, plus a saved opening or
      board and player count. No opening means a classic start unless the
      record specifies a named rules preset. No guessed or skipped moves.
    - Use offline files. Choose a new output or --in-place (requires a
      free .jsonl.bak name). Failed replays keep the original row.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.models import BoardType, GameState, Move
from app.rules.serialization import deserialize_game_state, deserialize_move
from app.training.initial_state import create_initial_state
from app.training.replay_filter import replay_to_end
from app.utils.file_utils import atomic_write
from app.utils.victory_type import derive_victory_type

BOARD_SIZE_TO_TYPE = {
    8: BoardType.SQUARE8,
    9: BoardType.HEX8,
    10: BoardType.SQUARE10,
    19: BoardType.SQUARE19,
    25: BoardType.HEXAGONAL,
    11: BoardType.HEXAGONAL,
    13: BoardType.HEXAGONAL,
    15: BoardType.HEXAGONAL,
}
BOARD_TYPE_STR_MAP = {board.value: board for board in BoardType}
BOARD_TYPE_STR_MAP["square25"] = BoardType.HEXAGONAL


@dataclass
class ReplayResult:
    """Result of replaying a game."""

    success: bool
    termination_reason: str | None = None
    winner: int | None = None
    final_phase: str | None = None
    error: str | None = None
    moves_replayed: int = 0


def _config(game: dict[str, Any]) -> dict[str, Any]:
    config = game.get("config")
    return config if isinstance(config, dict) else {}


def get_board_type(game: dict[str, Any]) -> BoardType | None:
    """Use the declared board, never an arbitrary board close in size."""
    config = _config(game)
    named = next(
        (
            val
            for val in (
                game.get("board_type"),
                game.get("boardType"),
                config.get("board_type"),
                config.get("boardType"),
            )
            if val is not None and val != ""
        ),
        None,
    )
    size = game.get("board_size") if game.get("board_size") is not None else config.get("board_size")
    if size is not None and (isinstance(size, bool) or not isinstance(size, int)):
        raise ValueError("Invalid board size")
    if named is not None:
        if not isinstance(named, str):
            raise ValueError("Invalid board type")
        board = BOARD_TYPE_STR_MAP.get(named.strip().lower())
        if size is not None and BOARD_SIZE_TO_TYPE.get(size) != board:
            raise ValueError("Inconsistent board name and size")
        return board
    return BOARD_SIZE_TO_TYPE.get(size)


def get_num_players(game: dict[str, Any]) -> int | None:
    """A partial round cannot establish how many players the game had."""
    config = _config(game)
    count = game.get("num_players", game.get("numPlayers", config.get("num_players")))
    if count is not None and (type(count) is not int or count not in (2, 3, 4)):
        raise ValueError("Invalid player count")
    return count


def _position(raw: dict[str, Any]) -> GameState:
    """Read a Python save or a serialized rules position. Never pad missing players."""
    if not isinstance(raw, dict) or not isinstance(raw.get("board"), dict):
        raise ValueError("Missing saved board")
    if not raw["board"].get("type") or len(raw.get("players", [])) not in (2, 3, 4):
        raise ValueError("Invalid saved board or players")
    if any(raw["board"].get(field) for field in ("edges", "territoryJoins", "territory_joins")):
        raise ValueError("Joined boards require the TypeScript engine")
    if "current_phase" in raw or "board_type" in raw:
        return GameState.model_validate(raw)
    return deserialize_game_state(raw)


def _opening(game: dict[str, Any]) -> GameState:
    board = get_board_type(game)
    count = get_num_players(game)
    config = _config(game)
    if board is None and any(
        field in record for record in (game, config) for field in ("board_type", "boardType", "board_size")
    ):
        raise ValueError("Unknown board")
    if "initial_state" in game or "initialState" in game:
        state = _position(game.get("initial_state", game.get("initialState")))
        if board is not None and state.board.type != board:
            raise ValueError("Board does not match opening")
        if count is not None and len(state.players) != count:
            raise ValueError("Player count does not match opening")
    else:
        if board is None or count is None:
            raise ValueError("Need a saved opening or board and player count")
        # Older JSONL without a position used the classic starting setup.
        rules = game.get("rules", config.get("rules", "classic"))
        state = create_initial_state(board_type=board, num_players=count, rules=rules)
    for record in (game, config):
        options = record.get("rulesOptions") or record.get("rules_options")
        if options and options != state.rules_options:
            raise ValueError("Need the saved position for these rules")
    if state.board_type != state.board.type or (state.rules_options or {}).get("boardEdges"):
        raise ValueError("Inconsistent or unsupported board")
    return state


def _recorded_move(raw: dict[str, Any]) -> Move:
    if not isinstance(raw, dict) or not raw.get("type") or type(raw.get("player")) is not int:
        raise ValueError("Missing move type or player")
    move = deserialize_move(raw)
    if move is None:
        raise ValueError("Unreadable move")
    return move


def replay_game(game: dict[str, Any], verbose: bool = False) -> ReplayResult:
    """Infer only from a full legal replay. Never skip an event or accept a prefix."""
    try:
        rows = game.get("moves")
        if not isinstance(rows, list) or not rows:
            raise ValueError("No recorded moves")
        for field in ("total_moves", "num_moves"):
            if game.get(field) is not None and (type(game[field]) is not int or game[field] != len(rows)):
                raise ValueError("Incomplete recording")

        start = _opening(game)
        moves = [_recorded_move(row) for row in rows]
        saved = {}
        snapshot = game.get("final_state", game.get("finalState"))
        end = _position(snapshot) if snapshot is not None else None
        if end is not None:
            if end.board.type != start.board.type or len(end.players) != len(start.players):
                raise ValueError("Final state does not match the opening")
            saved[len(moves) - 1] = end
        final = replay_to_end(start, moves, saved)
        if isinstance(final, str):
            raise ValueError(final)
        if end is not None and end.winner is not None and end.winner != final.winner:
            raise ValueError("Final position winner disagrees with replay")
        winner = game.get("winner")
        if winner is not None and (type(winner) is not int or winner != (final.winner or 0)):
            raise ValueError("Recorded winner disagrees with replay")
        reason, _ = derive_victory_type(final)
        if reason == "ring_elimination":
            reason = "elimination"
        return ReplayResult(
            success=True,
            termination_reason=f"status:completed:{reason}",
            winner=final.winner,
            final_phase=final.current_phase.value,
            moves_replayed=len(moves),
        )
    except (ValueError, TypeError, AttributeError, KeyError, RuntimeError, IndexError) as exc:
        return ReplayResult(success=False, error=str(exc))


def needs_replay(game: dict[str, Any]) -> bool:
    """Check if a game needs replay to determine termination."""
    unknown = (None, "", "unknown", "status:unknown", "status:completed:unknown")
    return all(
        source.get(key) in unknown for source in (game, _config(game)) for key in ("termination_reason", "victory_type")
    )


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # Last-key-wins decoding could turn contradictory winners into a verified result.
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def process_file(
    input_path: Path, output_path: Path, stats: Counter, verbose: bool = False, dry_run: bool = False
) -> None:
    """Leave failed games untouched and publish only after reading the entire file."""
    in_place = input_path == output_path
    if not dry_run and not in_place and os.path.lexists(output_path):
        raise FileExistsError(f"Output already exists: {output_path}")
    if not dry_run and in_place and input_path.is_symlink():
        raise ValueError("Cannot upgrade a symbolic link in place")
    counts = Counter()
    with (
        input_path.open("rb") as source,
        nullcontext() if dry_run else atomic_write(output_path, mode="wb", sync=True) as output,
    ):
        for number, raw in enumerate(source, 1):
            if raw.strip():
                try:
                    game = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
                    if not isinstance(game, dict):
                        raise ValueError("Expected a game object")
                    counts["total"] += 1
                    if not needs_replay(game):
                        counts["already_has_termination"] += 1
                    elif dry_run:
                        counts["needs_replay"] += 1
                    else:
                        result = replay_game(game, verbose=verbose)
                        if result.success:
                            game["termination_reason"] = result.termination_reason
                            if result.winner is not None:
                                game["winner"] = result.winner
                            game["_inferred_from_replay"] = True
                            raw = (json.dumps(game, allow_nan=False) + "\n").encode("utf-8")
                            counts["replayed_success"] += 1
                            counts[f"inferred:{result.termination_reason}"] += 1
                        else:
                            counts["replay_failed"] += 1
                            if verbose:
                                print(f"Replay failed at {input_path}:{number}: {result.error}", file=sys.stderr)
                except (ValueError, TypeError, AttributeError) as exc:
                    raise ValueError(f"{input_path}:{number}: {exc}") from exc
            if output is not None:
                output.write(raw)

        if not dry_run and in_place:
            backup = input_path.with_suffix(".jsonl.bak")
            os.link(input_path, backup)
    stats.update(counts)


def main():
    parser = argparse.ArgumentParser(
        description="Replay games to infer termination reason", formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", "-i", type=Path, help="Input JSONL file")
    parser.add_argument("--output", "-o", type=Path, help="Output JSONL file")
    parser.add_argument("--input-dir", type=Path, help="Input directory (process all .jsonl files)")
    parser.add_argument("--output-dir", type=Path, help="Output directory")
    parser.add_argument("--in-place", action="store_true", help="Modify files in place (backup created)")
    parser.add_argument("--dry-run", action="store_true", help="Count games needing replay without processing")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--limit", type=int, help="Limit number of files to process")

    args = parser.parse_args()

    # Validate args
    if args.input and args.input_dir:
        parser.error("Cannot specify both --input and --input-dir")
    if not args.input and not args.input_dir:
        parser.error("Must specify either --input or --input-dir")
    if args.input and not args.output and not args.in_place and not args.dry_run:
        parser.error("Must specify --output, --in-place, or --dry-run")
    if args.input_dir and not args.output_dir and not args.in_place and not args.dry_run:
        parser.error("Must specify --output-dir, --in-place, or --dry-run")

    if args.in_place and (args.output or args.output_dir):
        parser.error("Choose --in-place or a separate output")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")
    if args.input_dir is not None and not args.input_dir.is_dir():
        parser.error(f"--input-dir is not an existing directory: {args.input_dir}")
    stats = Counter()
    files_to_process = []

    # Collect files
    if args.input:
        files_to_process.append((args.input, args.output or args.input))
    else:
        for jsonl_file in sorted(args.input_dir.rglob("*.jsonl")):
            try:
                if jsonl_file.is_dir():
                    continue
            except OSError:
                pass
            if args.output_dir:
                rel_path = jsonl_file.relative_to(args.input_dir)
                output_file = args.output_dir / rel_path
            else:
                output_file = jsonl_file
            files_to_process.append((jsonl_file, output_file))

    if args.limit is not None:
        files_to_process = files_to_process[: args.limit]

    print(f"Processing {len(files_to_process)} file(s)...")
    start_time = time.time()

    for i, (input_path, output_path) in enumerate(files_to_process):
        if args.verbose or (i + 1) % 10 == 0:
            print(f"  [{i + 1}/{len(files_to_process)}] {input_path.name}")

        if args.in_place:
            output_path = input_path
        elif not args.dry_run and input_path == output_path:
            parser.error("Use --in-place to replace the input")
        try:
            process_file(input_path, output_path, stats, args.verbose, args.dry_run)
        except (ValueError, OSError) as exc:
            parser.exit(1, f"Replay failed: {exc}\n")

    elapsed = time.time() - start_time

    # Print summary
    print("\n=== Replay Inference Summary ===")
    print(f"Time elapsed: {elapsed:.1f}s")
    print(f"Total games: {stats['total']}")
    print(f"Already had termination: {stats['already_has_termination']}")

    if args.dry_run:
        print(f"Games needing replay: {stats['needs_replay']}")
    else:
        print(f"Successfully replayed: {stats['replayed_success']}")
        print(f"Replay failed: {stats['replay_failed']}")

        print("\n=== Inferred Termination Reasons ===")
        for key, count in sorted(stats.items()):
            if key.startswith("inferred:"):
                print(f"  {count:>8}  {key[9:]}")
        if stats["replay_failed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
