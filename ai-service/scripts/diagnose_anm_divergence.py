#!/usr/bin/env python3
"""Diagnostic tool for ANM state divergence between Python and TypeScript.

This script analyzes the hexagonal ANM parity bug where:
- 7/11 hexagonal games fail with ANM state divergence
- Divergence occurs in `line_processing` phase
- Python reports `is_anm: false` (finds lines)
- TypeScript reports `is_anm: true` (no lines found)
- State hashes match (board state is identical)

Usage:
    python scripts/diagnose_anm_divergence.py \
        --parity-gate data/canonical_hexagonal.parity_gate.json \
        --verbose

    python scripts/diagnose_anm_divergence.py \
        --db data/games/canonical_hexagonal.db \
        --game-id <uuid> \
        --move-index <zero-based move index> \
        --verbose
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import subprocess
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.board_manager import BoardManager
from app.db.game_replay import GameReplayDB, _compute_state_hash
from app.models import GameState
from app.rules.global_actions import (
    global_legal_actions_summary,
    has_phase_local_interactive_move,
    is_anm_state,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def analyze_line_detection(state: GameState, player: int) -> dict:
    """Analyze line detection results for a game state.

    Returns detailed information about what lines are detected.
    """
    board = state.board
    num_players = len(state.players)

    # Get all marker information
    marker_keys = list(board.markers.keys())
    marker_details = []
    for key, marker in board.markers.items():
        marker_details.append({
            "key": key,
            "player": marker.player,
            "position": {"x": marker.position.x, "y": marker.position.y, "z": marker.position.z},
        })

    # Detect lines using Python's BoardManager
    all_lines = BoardManager.find_all_lines(board, num_players)
    player_lines = [line for line in all_lines if line.player == player]

    line_details = []
    for line in player_lines:
        line_details.append({
            "player": line.player,
            "length": line.length,
            "positions": [
                {"x": p.x, "y": p.y, "z": p.z}
                for p in line.positions
            ],
            "direction": {"x": line.direction.x, "y": line.direction.y, "z": line.direction.z},
        })

    # Get ANM-related summary
    summary = global_legal_actions_summary(state, player)

    return {
        "board_type": str(board.type),
        "board_size": board.size,
        "current_phase": str(state.current_phase),
        "current_player": state.current_player,
        "analysis_player": player,
        "marker_count": len(marker_keys),
        "marker_keys_sample": marker_keys[:10] if len(marker_keys) > 10 else marker_keys,
        "marker_details": marker_details[:20] if len(marker_details) > 20 else marker_details,
        "total_lines_detected": len(all_lines),
        "player_lines_detected": len(player_lines),
        "line_details": line_details,
        "has_phase_local_interactive_move": has_phase_local_interactive_move(state, player),
        "is_anm_state": is_anm_state(state),
        "summary": {
            "has_turn_material": summary.has_turn_material,
            "has_global_placement_action": summary.has_global_placement_action,
            "has_phase_local_interactive_move": summary.has_phase_local_interactive_move,
            "has_forced_elimination_action": summary.has_forced_elimination_action,
        },
    }


def run_typescript_analysis(db_path: str, game_id: str, move_index: int) -> dict | None:
    """Run TypeScript replay to get TS-side analysis.

    Returns the TypeScript summary or None if failed.
    """
    # Run the TypeScript replay harness
    cmd = [
        "npx", "ts-node",
        "--transpile-only",
        "scripts/selfplay-db-ts-replay.ts",
        "--db", db_path,
        "--game-id", game_id,
        "--start-at", str(move_index),
        "--end-at", str(move_index + 1),
        "--emit-summary",
        "--json",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            cwd=str(Path(__file__).resolve().parents[2]),  # RingRift root
        )

        if result.returncode != 0:
            logger.warning(f"TypeScript replay failed: {result.stderr[:500]}")
            return None

        # Parse JSON output
        for line in result.stdout.split("\n"):
            if line.strip().startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue

        return None
    except subprocess.TimeoutExpired:
        logger.warning("TypeScript replay timed out")
        return None
    except FileNotFoundError:
        logger.warning("npx or ts-node not found")
        return None


def _read_position(db_path: str, game_id: str, move_index: int) -> GameState:
    if not isinstance(db_path, str) or not Path(db_path).is_file():
        raise ValueError(f"Database not found: {db_path}")
    if not isinstance(game_id, str) or not game_id or move_index < -1:
        raise ValueError("Expected a game ID and move index >= -1")
    with GameReplayDB(db_path, read_only=True) as db:
        state = db.get_state_at_move(game_id, move_index)
    if state is None:
        raise ValueError(f"No state for {game_id} at move index {move_index}")
    return state


def analyze_divergence_from_gate(gate_file: Path, verbose: bool = False) -> bool:
    """Read a direct checker report or a single- or multi-archive gate."""
    with open(gate_file) as f:
        gate = json.load(f)

    print(f"\n{'='*60}")
    print("ANM Divergence Analysis")
    print(f"{'='*60}")
    print(f"Gate file: {gate_file}")

    report = gate.get("parity_summary", gate) or {}
    shards = report.get("per_db", [{"db": gate.get("db_path"), "summary": report}])
    if not shards:
        print("ERROR: No parity reports to analyze")
        return False
    complete = True
    total = 0
    failures = []
    warnings = []
    for shard in shards:
        summary = shard.get("summary") or {}
        rows = summary.get("semantic_divergences")
        warning_rows = summary.get("anm_warning_only_divergences", [])
        if "error" in summary or not isinstance(rows, list) or not isinstance(warning_rows, list):
            print(f"ERROR: Incomplete parity report for {shard.get('db')}: {summary.get('error')}")
            complete = False
            continue
        total += len(rows)
        for row in rows:
            if "anm_state" in (row.get("mismatch_kinds") or []):
                failures.append(("Failure", row, shard.get("db")))
        # A matching hash puts an ANM-only mismatch in its own list. Such
        # warnings still prevent a canonical parity pass.
        warnings.extend(("Warning", row, shard.get("db")) for row in warning_rows)

    print(f"Total failures: {total}")
    print(f"ANM failures: {len(failures)}")
    print(f"ANM warnings: {len(warnings)}")
    findings = (failures + warnings)[:3]
    if not findings:
        if complete:
            print("No ANM failures or warnings found.")
        return complete

    # Keep the existing three-position limit and prioritize semantic failures.
    if len(failures) + len(warnings) > len(findings):
        print(f"Showing the first {len(findings)} ANM findings.")
    for i, (label, failure, default_db) in enumerate(findings, start=1):
        game_id = failure.get("game_id", "")
        k = failure.get("diverged_at")
        db_path = failure.get("db_path", default_db)
        print(f"\n{'-'*60}")
        print(f"{label} {i}: {game_id} @ k={k}")
        print(f"Database: {db_path}")
        print(f"{'-'*60}")

        try:
            if type(k) is not int or k < 0:
                raise ValueError(f"Invalid replay step k={k}")
            # TS k=0 is the opening (DB index -1), k=1 is after DB move 0.
            state = _read_position(db_path, game_id, k - 1)
            py_summary = failure.get("python_summary") or {}
            expected = py_summary.get("state_hash")
            if expected and expected != _compute_state_hash(state):
                raise ValueError("Archive state differs from the recorded Python state hash")
        except (ValueError, OSError, sqlite3.Error) as exc:
            print(f"  ERROR: {exc}")
            complete = False
            continue

        player = state.current_player
        analysis = analyze_line_detection(state, player)

        print("\nPython Analysis:")
        print(f"  Board type: {analysis['board_type']}")
        print(f"  Phase: {analysis['current_phase']}")
        print(f"  Player: {analysis['analysis_player']}")
        print(f"  Marker count: {analysis['marker_count']}")
        print(f"  Total lines detected: {analysis['total_lines_detected']}")
        print(f"  Player lines detected: {analysis['player_lines_detected']}")
        print(f"  has_phase_local_interactive_move: {analysis['has_phase_local_interactive_move']}")
        print(f"  is_anm_state: {analysis['is_anm_state']}")

        if verbose and analysis['line_details']:
            print("\n  Lines found:")
            for j, line in enumerate(analysis['line_details'][:5]):
                positions = [f"({p['x']},{p['y']},{p['z']})" for p in line['positions']]
                print(f"    {j+1}. Player {line['player']}, length {line['length']}")
                print(f"       Positions: {' -> '.join(positions)}")

        if verbose:
            print(f"\n  Sample marker keys: {analysis['marker_keys_sample']}")

        # TypeScript summary from failure
        ts_summary = failure.get("ts_summary") or {}
        print("\nTypeScript Summary (from gate):")
        print(f"  Phase: {ts_summary.get('current_phase')}")
        print(f"  is_anm: {ts_summary.get('is_anm')}")
        print(f"  state_hash: {ts_summary.get('state_hash')}")

        # Python summary from failure
        print("\nPython Summary (from gate):")
        print(f"  Phase: {py_summary.get('current_phase')}")
        print(f"  is_anm: {py_summary.get('is_anm')}")
        print(f"  state_hash: {py_summary.get('state_hash')}")

        # Check marker key format
        if analysis['marker_details']:
            sample = analysis['marker_details'][0]
            print("\n  Key format check:")
            print(f"    Sample key: {sample['key']}")
            print(f"    Position: x={sample['position']['x']}, y={sample['position']['y']}, z={sample['position']['z']}")

            # Check if key format matches expected
            pos = sample['position']
            if pos['z'] is not None:
                expected_key = f"{pos['x']},{pos['y']},{pos['z']}"
            else:
                expected_key = f"{pos['x']},{pos['y']}"

            if sample['key'] != expected_key:
                print(f"    WARNING: Key mismatch! Expected: {expected_key}")
            else:
                print("    Key format OK")

    print(f"\n{'='*60}")
    return complete


def analyze_single_game(
    db_path: str,
    game_id: str,
    move_index: int,
    verbose: bool = False,
) -> None:
    """Analyze a specific game state for ANM divergence."""
    state = _read_position(db_path, game_id, move_index)

    player = state.current_player
    analysis = analyze_line_detection(state, player)

    print(f"\n{'='*60}")
    print(f"ANM Analysis: {game_id} @ move index {move_index}")
    print(f"{'='*60}")

    print(json.dumps(analysis, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser(description="Diagnose ANM state divergence")
    parser.add_argument(
        "--parity-gate",
        type=Path,
        help="Path to parity gate JSON file",
    )
    parser.add_argument(
        "--db",
        type=str,
        help="Path to game database",
    )
    parser.add_argument(
        "--game-id",
        type=str,
        help="Game ID to analyze",
    )
    parser.add_argument(
        "--move-index",
        type=int,
        help="Zero-based database move index, or -1 for the opening",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output",
    )

    args = parser.parse_args()

    if args.parity_gate:
        if not analyze_divergence_from_gate(args.parity_gate, args.verbose):
            sys.exit(1)
    elif args.db and args.game_id and args.move_index is not None:
        try:
            analyze_single_game(args.db, args.game_id, args.move_index, args.verbose)
        except (ValueError, OSError, sqlite3.Error) as exc:
            parser.error(str(exc))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
