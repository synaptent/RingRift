#!/usr/bin/env python
"""Import GPU selfplay JSONL games into full GameReplayDB format.

This script converts GPU selfplay JSONL records (which contain full move data)
into the canonical GameReplayDB format with state snapshots, enabling parity
validation and training pipeline usage.

It stores the first position, all moves, and the position after every 20th move
and at the end. The positions before and after every move are left out. They
took over 95% of the file, and any position can be worked out from the moves.

Usage:
    python scripts/import_gpu_selfplay_to_db.py \
        --input data/games/gpu_generated/square8_512.jsonl \
        --output data/games/gpu_square8_canonical.db
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.ai.gpu_replay import (
    RecordedMove,
    _find_matching_candidate_move,
    expand_gpu_jsonl_moves_to_canonical,
    parse_move,
    parse_position,
)
from app.board_manager import BoardManager
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameState, Move, MoveType, Position
from app.training.initial_state import create_initial_state
from app.utils.program_version import UNKNOWN
from app.utils.victory_type import derive_victory_type

# Tests and scripts/archive also read the converter from here
__all__ = [
    "RecordedMove",
    "_find_matching_candidate_move",
    "expand_gpu_jsonl_moves_to_canonical",
    "import_game",
    "parse_move",
    "parse_position",
]


def get_board_type(board_str: str) -> BoardType:
    """Convert board type string to BoardType enum."""
    board_map = {
        "square8": BoardType.SQUARE8,
        "square19": BoardType.SQUARE19,
        # Legacy alias used by early GPU/selfplay outputs.
        "square25": BoardType.HEXAGONAL,
        "hexagonal": BoardType.HEXAGONAL,
        "hex": BoardType.HEXAGONAL,
        # hex8 is a distinct board type (radius 4, 61 cells)
        "hex8": BoardType.HEX8,
    }
    return board_map.get(board_str, BoardType.SQUARE8)


def _fix_capture_target_from_board(move: Move, state: GameState) -> Move:
    """Fix captureTarget for a capture move by scanning the actual board state.

    GPU canonical export computes captureTarget as one step before landing, but this is
    incorrect when the attacker lands multiple steps past the target. The correct target
    is the first stack along the ray from from_pos toward to_pos.

    Args:
        move: The capture move with potentially incorrect capture_target
        state: Current game state with board information

    Returns:
        Move with corrected capture_target, or original move if no fix needed
    """
    if not move.from_pos or not move.to:
        return move

    from_pos = move.from_pos
    to_pos = move.to
    board = state.board

    # Compute direction
    dy = 0 if to_pos.y == from_pos.y else (1 if to_pos.y > from_pos.y else -1)
    dx = 0 if to_pos.x == from_pos.x else (1 if to_pos.x > from_pos.x else -1)

    # Scan along the ray to find the first stack
    dist = max(abs(to_pos.y - from_pos.y), abs(to_pos.x - from_pos.x))

    for step in range(1, dist + 1):
        check_y = from_pos.y + dy * step
        check_x = from_pos.x + dx * step
        check_pos = Position(x=check_x, y=check_y)

        stack = BoardManager.get_stack(check_pos, board)
        if stack is not None:
            # Found the target - update move with correct capture_target
            return move.model_copy(update={"capture_target": check_pos})

    # No stack found along path - this shouldn't happen for valid captures
    # Return original move and let apply_move handle the error
    return move


def import_game(
    db: GameReplayDB,
    game_record: dict[str, Any],
    source_file: str,
    verbose: bool = False,
    skip_expansion: bool = False,
    skip_invalid_moves: bool = False,
) -> bool:
    """Import a single game record into the database.

    Returns True on success, False on failure.
    """
    if not isinstance(game_record, dict):
        print(f"  Warning: Expected JSON object for game record, got {type(game_record).__name__}")
        return False

    game_id = game_record.get("game_id", "unknown")
    board_type_str = game_record.get("board_type", "square8")
    board_type = get_board_type(board_type_str)
    num_players = game_record.get("num_players", 2)

    # Get initial state - either from record or create default
    initial_state_dict = game_record.get("initial_state")
    if initial_state_dict:
        # Reconstruct initial state from dict (Pydantic v1 API)
        try:
            initial_state = GameState.parse_obj(initial_state_dict)
        except Exception as e:
            print(f"  Warning: Failed to parse initial_state for {game_id}: {e}")
            return False
    else:
        initial_state = create_initial_state(
            board_type=board_type,
            num_players=num_players,
        )

    # Parse moves with coordinate conversion for hex boards
    moves_data = game_record.get("moves", [])
    if not isinstance(moves_data, list):
        print(f"  Warning: Expected moves list for {game_id}, got {type(moves_data).__name__}")
        return False
    timestamp = game_record.get("timestamp", datetime.now().isoformat())

    # Detect if data is from random/CPU selfplay (already has canonical coordinates)
    # Random selfplay outputs canonical move types and coordinates - no conversion needed
    raw_source = game_record.get("source")
    source = raw_source if isinstance(raw_source, str) else ""
    is_canonical_source = "random" in source.lower() or "run_random_selfplay" in source
    skip_coord_conversion = is_canonical_source

    moves: list[Move] = []
    for i, move_dict in enumerate(moves_data):
        try:
            move = parse_move(move_dict, i + 1, timestamp, board_type, skip_coord_conversion)
            if move is not None:  # Skip unknown/bookkeeping move types
                moves.append(move)
        except Exception as e:
            print(f"  Warning: Failed to parse move {i} in {game_id}: {e}")
            return False

    if skip_expansion:
        # Random/CPU selfplay already has canonical moves with bookkeeping - replay to get final state
        # GPU canonical export may have incorrect captureTarget (computed as one step back from landing),
        # so we fix it by scanning the actual board state to find the first stack along the ray.
        #
        # December 2025: The CPU's phase machine automatically transitions after captures.
        # GPU emits explicit skip_capture moves, but the CPU may already be past capture phase.
        # We skip redundant phase moves when the CPU has auto-transitioned.
        from app.models.core import GamePhase
        canonical_moves = []
        state = initial_state
        try:
            for move in moves:
                # Skip redundant skip_capture if CPU auto-transitioned past capture phase
                if move.type == MoveType.SKIP_CAPTURE and state.current_phase not in (
                    GamePhase.CAPTURE, GamePhase.CHAIN_CAPTURE
                ):
                    continue  # CPU already transitioned, skip this

                # Skip redundant skip_placement if CPU auto-transitioned past placement phase
                if move.type == MoveType.SKIP_PLACEMENT and state.current_phase != GamePhase.RING_PLACEMENT:
                    continue

                # Fix captureTarget for capture moves by scanning the board
                if move.type in (MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT) and move.from_pos and move.to:
                    fixed_move = _fix_capture_target_from_board(move, state)
                else:
                    fixed_move = move
                canonical_moves.append(fixed_move)
                state = GameEngine.apply_move(state, fixed_move)
            final_state = state
        except Exception as e:
            print(f"  Warning: Failed to replay moves for {game_id}: {e}")
            return False
    else:
        try:
            canonical_moves, final_state = expand_gpu_jsonl_moves_to_canonical(
                moves, initial_state, verbose=verbose, skip_invalid_moves=skip_invalid_moves
            )
        except Exception as e:
            print(f"  Warning: Failed to canonicalize moves for {game_id}: {e}")
            return False

    recorded_winner = game_record.get("winner")
    if recorded_winner is not None and final_state.winner not in (None, recorded_winner):
        print(
            f"  Warning: Rejected {game_id}: the replay gives winner {final_state.winner}, "
            f"but the record says {recorded_winner}"
        )
        return False

    victory_type = game_record.get("victory_type")
    termination_reason = game_record.get("termination_reason", victory_type)
    if final_state.winner is not None:
        # The simulator stops at the winning record. The replay finishes the turn, as the rules
        # do, and can reach the ring threshold there. The reason must fit the stored position.
        victory_type, _ = derive_victory_type(final_state)
        termination_reason = (
            f"status:completed:{victory_type}" if "termination_reason" in game_record else victory_type
        )

    # The versions that made the game, not the ones that import it, and how its moves were chosen.
    # Older files don't have them.
    recorded = game_record.get("metadata")
    recorded = recorded if isinstance(recorded, dict) else {}

    # Prepare metadata
    metadata = {
        "source": f"gpu_import:{source_file}",
        "original_game_id": game_record.get("game_id"),
        "termination_reason": termination_reason,
        "victory_type": victory_type,
        "engine_mode": game_record.get("engine_mode", "gpu_heuristic"),
        "batch_id": game_record.get("batch_id"),
        "device": game_record.get("device"),
        "gpu_move_count": len(moves),
        "canonical_move_count": len(canonical_moves),
        "git_commit": recorded.get("git_commit", UNKNOWN),
        "rules_version": recorded.get("rules_version", UNKNOWN),
        "move_selection": recorded.get("move_selection", UNKNOWN),
        "selection_settings": recorded.get("selection_settings"),
    }

    # CRITICAL: Apply winner from JSONL to final_state before storing
    # GPU selfplay records winner (tiebreaker or actual) even for max-move games.
    # The replayed final_state.winner may be None if the game hit max moves without
    # a canonical victory condition. We override with the JSONL winner to ensure
    # training data has valid value targets.
    jsonl_winner = game_record.get("winner")
    if jsonl_winner is not None and final_state.winner is None:
        # Update final_state with winner from JSONL (immutable, so create copy)
        final_state = final_state.model_copy(update={"winner": jsonl_winner})

    # Store the game
    try:
        db.store_game(
            game_id=f"gpu_{board_type_str}_{game_id}",
            initial_state=initial_state,
            final_state=final_state,
            moves=canonical_moves,
            metadata=metadata,
            store_history_entries=False,
        )
        return True
    except Exception as e:
        print(f"  Warning: Failed to store game {game_id}: {e}")
        return False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Import GPU selfplay JSONL games into GameReplayDB format"
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Input JSONL file path"
    )
    parser.add_argument(
        "--output", "-o", required=True,
        help="Output SQLite DB path"
    )
    parser.add_argument(
        "--limit", "-n", type=int, default=0,
        help="Maximum number of games to import (0 = all)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print verbose debugging output for move canonicalization"
    )
    parser.add_argument(
        "--skip-expansion", action="store_true",
        help="Skip move expansion (use for random/CPU selfplay data that already has canonical moves)"
    )
    parser.add_argument(
        "--skip-invalid-moves", action="store_true",
        help="Skip invalid GPU moves instead of failing (use for GPU data with phase machine bugs)"
    )

    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit must be non-negative (0 = all)")

    input_path = Path(args.input)
    output_path = Path(args.output)
    if input_path.exists() and input_path.is_dir():
        parser.error(f"--input must be a file path, not a directory: {args.input}")
    if output_path.exists() and output_path.is_dir():
        parser.error(f"--output must be a file path, not a directory: {args.output}")
    if input_path.exists() and input_path.resolve() == output_path.resolve():
        parser.error(f"--output must not point to the same file as --input: {args.output}")

    if args.skip_invalid_moves:
        print(
            "[import] WARNING: --skip-invalid-moves can yield non-canonical histories. "
            "Use only for legacy/experimental data.",
            file=sys.stderr,
        )

    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)
    if input_path.stat().st_size == 0:
        print(f"Error: Input file is empty: {args.input}", file=sys.stderr)
        sys.exit(1)

    # Create output database
    source_file = input_path.stem

    print(f"Importing games from {args.input} to {args.output}")

    games_imported = 0
    games_failed = 0

    non_empty_lines = 0
    with contextlib.closing(GameReplayDB(args.output)) as db:
        with open(input_path, encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                if args.limit > 0 and games_imported >= args.limit:
                    break

                line = line.strip()
                if not line:
                    continue
                non_empty_lines += 1

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"  Warning: Invalid JSON at line {line_num}: {e}")
                    games_failed += 1
                    continue

                if not isinstance(record, dict):
                    print(f"  Warning: Expected JSON object at line {line_num}, got {type(record).__name__}")
                    games_failed += 1
                    continue

                if import_game(db, record, source_file, verbose=args.verbose, skip_expansion=args.skip_expansion, skip_invalid_moves=args.skip_invalid_moves):
                    games_imported += 1
                    if games_imported % 50 == 0:
                        print(f"  Imported {games_imported} games...")
                else:
                    games_failed += 1

        print("\nImport complete:")
        print(f"  Successfully imported: {games_imported}")
        print(f"  Failed: {games_failed}")
        print(f"  Output: {args.output}")

        # Verify the database
        count = db.get_game_count()
        print(f"  Total games in DB: {count}")

    if non_empty_lines == 0:
        print("Error: No JSONL records found in input file", file=sys.stderr)

    sys.exit(0 if games_imported > 0 else 1)


if __name__ == "__main__":
    main()
