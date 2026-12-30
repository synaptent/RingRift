#!/usr/bin/env python3
"""
Upgrade old JSONL schema to current standardized format.

Old schema fields:
  - board_size: int (8, 19, 25, etc.)
  - victory_type: "ring_elimination", "timeout", "territory", "lps", "stalemate"
  - stalemate_tiebreaker: optional string

New schema fields:
  - board_type: "square8", "square19", "hexagonal", etc.
  - termination_reason: "status:completed:elimination", "status:completed:lps", etc.

Each output must be new. Use --in-place to replace the input after a complete
upgrade and retain the original as .jsonl.bak (numbered if already present).
A malformed record stops that file with its line number. Earlier files in
a directory batch are independent. Publication requires hard-link support.

Usage:
  python scripts/upgrade_jsonl_schema.py --input old.jsonl --output new.jsonl
  python scripts/upgrade_jsonl_schema.py --input-dir data/old/ --output-dir data/upgraded/
"""

import argparse
import itertools
import json
import os
import stat
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

# Mapping from board_size to board_type
BOARD_SIZE_TO_TYPE = {
    8: "square8",
    9: "hex8",
    10: "square10",
    19: "square19",
    # Legacy hex embedding size used by early GPU/selfplay outputs.
    25: "hexagonal",
    11: "hexagonal",  # Common hex size
    13: "hexagonal",
    15: "hexagonal",
}

# Mapping from old victory_type to new termination_reason
VICTORY_TYPE_TO_TERMINATION = {
    "ring_elimination": "status:completed:elimination",
    "elimination": "status:completed:elimination",
    "territory": "status:completed:territory",
    "lps": "status:completed:lps",
    "last_player_standing": "status:completed:lps",
    "timeout": "status:completed:timeout",
    "stalemate": "status:completed:stalemate",
    "draw": "status:completed:draw",
}

# Stalemate tiebreaker mapping
STALEMATE_TIEBREAKER_TO_TERMINATION = {
    "territory": "status:completed:territory",
    "ring_count": "status:completed:elimination",
    "ring_elimination": "status:completed:elimination",
}


def infer_board_type(game: dict[str, Any]) -> str:
    """Infer board_type from available fields."""
    # A short opening fits on many boards. Use recorded geometry before coordinates.
    initial = game.get("initial_state") or game.get("initialState") or {}
    board = initial.get("board") if isinstance(initial, dict) else None
    records = [r for r in (game, game.get("config"), initial) if isinstance(r, dict)]
    if isinstance(board, dict):
        records.append({"board_type": board.get("type"), "board_size": board.get("size")})
    for record in records:
        value = record.get("board_type") or record.get("boardType")
        if not isinstance(value, str):
            continue
        value = value.lower()
        if value and value != "unknown":
            return "hexagonal" if value == "square25" else value

    # Infer from board_size
    for record in records:
        board_size = record.get("board_size") or record.get("boardSize")
        if board_size in BOARD_SIZE_TO_TYPE:
            return BOARD_SIZE_TO_TYPE[board_size]

    # Try to infer from moves (max coordinate)
    if game.get("moves"):
        max_coord = 0
        for move in game["moves"]:
            for key in ("from", "to"):
                cell = move.get(key)
                if cell:
                    max_coord = max(max_coord, cell.get("x", 0), cell.get("y", 0))

        # Infer board size from max coordinate
        if max_coord <= 7:
            return "square8"
        elif max_coord <= 18:
            return "square19"
        elif max_coord <= 24:
            return "hexagonal"

    return "unknown"


def infer_termination_reason(game: dict[str, Any]) -> str:
    """Infer termination_reason from available fields."""
    # Check if already present in new format
    if "termination_reason" in game:
        tr = game["termination_reason"] or ""
        if tr.startswith("status:completed:"):
            return tr

    # Check nested config
    config = game.get("config") or {}
    if isinstance(config, dict) and config.get("termination_reason"):
        return config["termination_reason"]

    # Map from old victory_type
    victory_type = (game.get("victory_type") or "").lower()

    # Handle stalemate with tiebreaker
    if victory_type == "stalemate" and game.get("stalemate_tiebreaker"):
        tiebreaker = game["stalemate_tiebreaker"].lower()
        if tiebreaker in STALEMATE_TIEBREAKER_TO_TERMINATION:
            return STALEMATE_TIEBREAKER_TO_TERMINATION[tiebreaker]

    # Direct mapping
    if victory_type in VICTORY_TYPE_TO_TERMINATION:
        return VICTORY_TYPE_TO_TERMINATION[victory_type]

    # Check winner_reason field (some schemas use this)
    winner_reason = (game.get("winner_reason") or "").lower()
    if winner_reason in VICTORY_TYPE_TO_TERMINATION:
        return VICTORY_TYPE_TO_TERMINATION[winner_reason]

    # Keep the existing victory and tiebreaker precedence before falling
    # back to an unprefixed reason saved by older writers.
    reason = (game.get("termination_reason") or "").lower()
    if reason in VICTORY_TYPE_TO_TERMINATION:
        return VICTORY_TYPE_TO_TERMINATION[reason]

    # If we have a winner but unknown termination, mark as unknown
    if game.get("winner") is not None:
        return "status:completed:unknown"

    return "status:unknown"


def _needs_upgrade(game: dict[str, Any]) -> bool:
    return (
        not game.get("board_type")
        or game["board_type"] == "unknown"
        or not (game.get("termination_reason") or "").startswith("status:")
    )


def upgrade_game(game: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a single game record to new schema."""
    upgraded = game.copy()

    # Add/update board_type
    if not upgraded.get("board_type") or upgraded["board_type"] == "unknown":
        upgraded["board_type"] = infer_board_type(game)

    # Add/update termination_reason
    if not (upgraded.get("termination_reason") or "").startswith("status:"):
        upgraded["termination_reason"] = infer_termination_reason(game)

    # Supply num_players when the old record has enough information.
    if "num_players" not in upgraded:
        config = game.get("config") or {}
        if isinstance(config, dict) and "num_players" in config:
            upgraded["num_players"] = config["num_players"]
        elif game.get("moves"):
            # Infer from max player number in moves
            max_player = max((m["player"] for m in game["moves"] if "player" in m), default=None)
            # A partial first turn does not establish a one-player game.
            if max_player in (2, 3, 4):
                upgraded["num_players"] = max_player

    # Add schema version marker
    upgraded["_schema_version"] = "v2"
    upgraded["_upgraded_from"] = "v1"

    return upgraded


def _backup_and_replace(source: Path, staged: Path) -> None:
    """Keep the pre-upgrade inode under a new name before replacing the input."""
    backup = source.with_suffix(".jsonl.bak")
    for n in itertools.count():
        candidate = backup if n == 0 else backup.with_name(f"{backup.name}.{n}")
        try:
            os.link(source, candidate)
        except FileExistsError:
            continue
        break
    os.replace(staged, source)


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # json.loads would silently discard every value before the last.
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON field")
    return data


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def process_file(input_path: Path, output_path: Path, stats: Counter, *, in_place: bool = False) -> int:
    """Publish one complete file, or fail without installing a partial result."""
    if in_place and (input_path != output_path or input_path.is_symlink()):
        raise ValueError("In-place upgrades require the original file, not a symbolic link")
    counts = Counter()
    if not in_place:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=".upgrade-") as tmp:
        staged = Path(tmp) / "games"
        with input_path.open("rb") as src, staged.open("wb") as dst:
            source_stat = os.fstat(src.fileno())
            for number, raw in enumerate(src, 1):
                if not raw.strip():
                    dst.write(raw)
                    continue
                try:
                    game = json.loads(
                        raw.decode("utf-8"), object_pairs_hook=_unique_fields, parse_constant=_reject_constant
                    )
                    if not isinstance(game, dict):
                        raise ValueError("expected a game object")
                    updated = upgrade_game(game) if _needs_upgrade(game) else game
                    if updated != game:
                        game = updated
                        raw = (json.dumps(game, allow_nan=False) + "\n").encode("utf-8")
                        counts["upgraded"] += 1
                    else:
                        counts["already_current"] += 1
                except (ValueError, TypeError, AttributeError, KeyError) as exc:
                    raise ValueError(f"{input_path}:{number}: {exc}") from exc
                dst.write(raw)
                counts["total"] += 1
                counts[f"board:{game['board_type']}"] += 1
                counts[f"term:{game['termination_reason']}"] += 1
            if in_place:
                os.fchmod(dst.fileno(), stat.S_IMODE(source_stat.st_mode))
            dst.flush()
            os.fsync(dst.fileno())

        if not in_place:
            # A separate output must be new, even if it aliases an input.
            os.link(staged, output_path)
        elif counts["upgraded"]:
            current = input_path.stat()
            if (
                not os.path.samestat(current, source_stat)
                or current.st_size != source_stat.st_size
                or current.st_mtime_ns != source_stat.st_mtime_ns
            ):
                raise ValueError(f"{input_path} changed during upgrade")
            _backup_and_replace(input_path, staged)

    stats.update(counts)
    return counts["upgraded"]


def main():
    parser = argparse.ArgumentParser(description="Upgrade JSONL schema to current format")
    parser.add_argument("--input", "-i", type=Path, help="Input JSONL file")
    parser.add_argument("--output", "-o", type=Path, help="New JSONL file (must not exist)")
    parser.add_argument("--input-dir", type=Path, help="Input directory (process all .jsonl files)")
    parser.add_argument("--output-dir", type=Path, help="Fresh output directory for upgraded files")
    parser.add_argument("--in-place", action="store_true", help="Modify files in place (backup created)")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without writing")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()

    # Validate args
    if args.input and args.input_dir:
        parser.error("Cannot specify both --input and --input-dir")
    if not args.input and not args.input_dir:
        parser.error("Must specify either --input or --input-dir")
    if args.input and not args.output and not args.in_place and not args.dry_run:
        parser.error("Must specify --output, --in-place, or --dry-run with --input")
    if args.input_dir and not args.output_dir and not args.in_place and not args.dry_run:
        parser.error("Must specify --output-dir, --in-place, or --dry-run with --input-dir")

    if args.in_place and (args.output or args.output_dir):
        parser.error("Choose --in-place or a separate output")
    if (args.input and args.output_dir) or (args.input_dir and args.output):
        parser.error("Match --input with --output and --input-dir with --output-dir")
    if args.input_dir and not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")

    stats = Counter()
    files_to_process = []

    # Collect files to process
    if args.input:
        files_to_process.append((args.input, args.output or args.input))
    else:
        for jsonl_file in args.input_dir.rglob("*.jsonl"):
            if args.output_dir:
                rel_path = jsonl_file.relative_to(args.input_dir)
                output_file = args.output_dir / rel_path
            else:
                output_file = jsonl_file
            files_to_process.append((jsonl_file, output_file))

    print(f"Processing {len(files_to_process)} file(s)...")

    for input_path, output_path in files_to_process:
        if args.dry_run:
            print(f"  Would process: {input_path} -> {output_path}")
            continue

        if args.verbose:
            print(f"  Processing: {input_path}")
        try:
            upgraded = process_file(input_path, output_path, stats, in_place=args.in_place)
        except (ValueError, OSError) as exc:
            parser.exit(1, f"Upgrade failed: {exc}\n")

        if args.verbose and upgraded > 0:
            print(f"    Upgraded {upgraded} games")

    # Print summary
    print("\n=== Upgrade Summary ===")
    print(f"Total games processed: {stats['total']}")
    print(f"Games upgraded: {stats['upgraded']}")
    print(f"Already current schema: {stats['already_current']}")

    print("\n=== Board Type Distribution ===")
    for key, count in sorted(stats.items()):
        if key.startswith("board:"):
            print(f"  {count:>8}  {key[6:]}")

    print("\n=== Termination Reason Distribution ===")
    for key, count in sorted(stats.items()):
        if key.startswith("term:"):
            print(f"  {count:>8}  {key[5:]}")


if __name__ == "__main__":
    main()
