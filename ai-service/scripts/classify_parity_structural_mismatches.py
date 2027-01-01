"""
Classify parity divergences as structural vs bookkeeping-only.

This script reads parity_summary.latest.json (or a supplied summary),
replays the corresponding games into the TS sandbox to dump TS states
at the reported divergence indices, and then compares:

- stacks (position -> (height, controller))
- collapsed_spaces (position -> owner)
- per-player (eliminated_rings, territory_spaces, rings_in_hand)

If any of those differ between Python and TS at the divergence point,
the entry is tagged as a *structural* mismatch; otherwise it's treated
as a bookkeeping-only mismatch (e.g. phase/turn differences with
identical board and player counts).

The output JSON can be used to decide which games to exclude from
training datasets (e.g., drop any game that has at least one
structural mismatch).

Usage (from ai-service/):

    PYTHONPATH=. python scripts/classify_parity_structural_mismatches.py \\
        --summary parity_summary.latest.json \\
        --output parity_structural_classification.json \\
        --limit-games 50

By default, it assumes TS dumps live under ../ts-replay-dumps and
that scripts/selfplay-db-ts-replay.ts is available at the repo root.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_ROOT))

from app.db.game_replay import GameReplayDB
from app.rules.serialization import serialize_game_state
from app.utils.file_utils import atomic_write
from scripts.check_ts_python_replay_parity import _dump_ts_states_for_ks
from scripts.diff_state_bundle import structural_diff


@dataclass
class StructuralClassification:
    db_path: str
    game_id: str
    ts_k: int
    structural: bool
    reason: str


def _summarize_python_state(db_path: Path, game_id: str, ts_k: int) -> dict:
    """TS step 0 precedes the first action. Do not synthesize victory here."""
    with GameReplayDB(str(db_path), read_only_snapshot=True) as db:
        state = db.get_state_at_move(game_id, ts_k - 1)
        if state is None:
            raise ValueError("missing initial state")
        return serialize_game_state(state)


def classify_structural_mismatches(
    summary_path: Path,
    dump_dir: Path,
    output_path: Path,
    limit_games: int | None = None,
) -> None:
    dump_dir = dump_dir.resolve()
    dump_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(summary_path.read_text())

    divergences: list[dict[str, Any]] = data.get("semantic_divergences", [])
    results: list[StructuralClassification] = []

    processed_games: dict[tuple[str, str, int], bool] = {}

    for idx, entry in enumerate(divergences):
        if limit_games is not None and idx >= limit_games:
            break

        db_path = Path(entry["db_path"]).resolve()
        game_id = entry["game_id"]
        ts_k = int(entry["diverged_at"])

        key = (str(db_path), game_id, ts_k)
        if key in processed_games:
            continue

        processed_games[key] = True

        try:
            py_state = _summarize_python_state(db_path, game_id, ts_k)
            _dump_ts_states_for_ks(db_path, game_id, [ts_k], dump_dir)
            path = dump_dir / f"{db_path.name}__{game_id}__k{ts_k}.ts_state.json"
            ts_state = json.loads(path.read_text())
            structural, reason = structural_diff(py_state, ts_state)
        except (ValueError, KeyError, RuntimeError, OSError, sqlite3.Error) as exc:
            structural, reason = True, f"Comparison failed: {exc}"
        results.append(
            StructuralClassification(
                db_path=str(db_path),
                game_id=game_id,
                ts_k=ts_k,
                structural=structural,
                reason=reason,
            )
        )

    # Aggregate per-game structural flags for convenience.
    per_game: dict[tuple[str, str], bool] = {}
    for r in results:
        key = (r.db_path, r.game_id)
        if r.structural:
            per_game[key] = True
        elif key not in per_game:
            per_game[key] = False

    output = {
        "entries": [asdict(r) for r in results],
        "per_game_structural": {f"{db}::{gid}": structural for (db, gid), structural in per_game.items()},
    }
    with atomic_write(output_path, encoding="utf-8") as f:
        json.dump(output, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify parity divergences as structural vs bookkeeping-only.")
    parser.add_argument(
        "--summary",
        type=str,
        default="parity_summary.latest.json",
        help="Path to parity summary JSON (default: parity_summary.latest.json)",
    )
    parser.add_argument(
        "--dump-dir",
        type=str,
        default="../ts-replay-dumps",
        help="Directory where TS replay dumps are/will be stored (default: ../ts-replay-dumps from ai-service/)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="parity_structural_classification.json",
        help="Output JSON path for structural classification results",
    )
    parser.add_argument(
        "--limit-games",
        type=int,
        default=None,
        help="Optional limit on number of divergences to classify (primarily for quick testing).",
    )

    args = parser.parse_args()
    summary_path = Path(args.summary)
    dump_dir = Path(args.dump_dir).resolve()
    output_path = Path(args.output)

    dump_dir.mkdir(parents=True, exist_ok=True)
    classify_structural_mismatches(
        summary_path=summary_path,
        dump_dir=dump_dir,
        output_path=output_path,
        limit_games=args.limit_games,
    )


if __name__ == "__main__":
    main()
