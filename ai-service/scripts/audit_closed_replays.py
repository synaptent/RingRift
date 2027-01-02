"""Classify every game in a closed SQLite file without admitting data for training.

Run from ai-service with PYTHONPATH=. The TS reader may create SQLite sidecars,
so only a verified private copy is passed to either engine. Diagnostics go to
stderr. JSON on stdout includes the complete denominator, even on rejection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import zlib
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

with redirect_stdout(sys.stderr):
    from app.db.game_replay import SCHEMA_VERSION, GameReplayDB
    from app.db.replay_serialization import (
        _compute_state_hash,
        _decompress_json,
        _deserialize_state,
    )
    from app.db.replay_validation import closed_snapshot_path
    from app.rules.history_validation import validate_canonical_history_for_game
    from scripts.check_ts_python_replay_parity import (
        check_game_parity,
        recorded_outcome_mismatches,
        replay_python_post_move_summaries,
    )


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def closed_digest(path):
    return digest(closed_snapshot_path(path))


# The ordered fingerprint covers buried rings and active movement cursors.
# Also check the raw snapshot, including player identities and turn history.
_SNAPSHOT_FIELDS = {
    "snapshot_configuration": (
        "board_type",
        "rules_options",
        "max_players",
        "victory_threshold",
        "territory_victory_threshold",
        "territory_victory_minimum",
        "rng_seed",
    ),
    "snapshot_cursor": (
        "must_move_from_stack_key",
        "chain_capture_state",
        "pending_line_reward_elimination",
        "current_phase",
        "current_player",
        "winner",
        "game_status",
    ),
    "snapshot_lps": (
        "lps_current_round_actor_mask",
        "lps_current_round_first_player",
        "lps_round_index",
        "lps_exclusive_player_for_completed_round",
        "lps_consecutive_exclusive_rounds",
        "lps_consecutive_exclusive_player",
        "lps_rounds_required",
    ),
    "snapshot_totals": ("total_rings_in_play", "total_rings_eliminated"),
}


def _check_snapshot(saved, replayed, ply, reject):
    for issue, fields in _SNAPSHOT_FIELDS.items():
        if any(getattr(saved, field) != getattr(replayed, field) for field in fields):
            reject(issue, ply)
    if (
        saved.board.type != replayed.board.type
        or saved.board.size != replayed.board.size
    ):
        reject("snapshot_configuration", ply)
    if saved.board.stacks != replayed.board.stacks:
        reject("snapshot_stacks", ply)
    if saved.board.eliminated_rings != replayed.board.eliminated_rings:
        reject("snapshot_totals", ply)
    if (
        saved.board.collapsed_spaces != replayed.board.collapsed_spaces
        or saved.board.markers != replayed.board.markers
    ):
        reject("snapshot_territory", ply)

    def players(state):
        return sorted(
            (
                p.player_number,
                p.id,
                p.type,
                p.rings_in_hand,
                p.eliminated_rings,
                p.territory_spaces,
            )
            for p in state.players
        )

    if players(saved) != players(replayed):
        reject("snapshot_players", ply)
    if len(saved.move_history) != ply or len(replayed.move_history) != ply:
        reject("snapshot_index", ply)
    for index, (a, b) in enumerate(
        zip(saved.move_history, replayed.move_history, strict=False), 1
    ):
        if a != b:
            reject("snapshot_history", index)
            break


def inspect_game(db, path, meta, bundles):
    gid = meta["game_id"]
    count = meta["total_moves"]
    state = db.get_initial_state(gid)
    result = {
        "id": gid,
        "seed": meta["rng_seed"],
        "source": meta["source"],
        "board": meta["board_type"],
        "players": meta["num_players"],
        "moves": count,
        "status": meta["game_status"],
        "winner": meta["winner"],
        "reason": meta["termination_reason"],
        "history": "not_run",
        "parity": "not_run",
        "issues": [],
        "first_issue_ply": None,
    }

    def reject(kind, ply=None):
        if kind not in result["issues"]:
            result["issues"].append(kind)
        if ply is not None and (
            result["first_issue_ply"] is None or ply < result["first_issue_ply"]
        ):
            result["first_issue_ply"] = ply

    if meta["schema_version"] != SCHEMA_VERSION:
        reject("legacy_schema")
    if state is None:
        reject("missing_initial", 0)
        return result
    if (
        state.board.type.value != result["board"]
        or len(state.players) != result["players"]
    ):
        reject("configuration", 0)
    if not meta["termination_reason"]:
        reject("missing_reason")
    if state.rng_seed is not None:
        if result["seed"] is not None and result["seed"] != state.rng_seed:
            reject("seed_mismatch", 0)
        result["seed"] = state.rng_seed

    report = validate_canonical_history_for_game(db, gid)
    result["history"] = "pass" if report.is_canonical else "fail"
    if not report.is_canonical:
        reject("phase_contract", report.issues[0].move_number + 1)
    records = db.get_move_records(gid)
    if not count or len(records) != count:
        reject("move_count", min(len(records), count) + 1)
    for k, record in enumerate(records):
        data = record["move"]
        if record["moveNumber"] != k or data.get("moveNumber") != k + 1:
            reject("numbering", k + 1)
        if (
            not record["phase"]
            or record["player"] != data.get("player")
            or record["moveType"] != data.get("type")
        ):
            reject("move_metadata", k + 1)

    with db._get_conn() as conn:
        snapshots = conn.execute(
            "SELECT move_number, state_hash, state_json, compressed FROM game_state_snapshots "
            "WHERE game_id=? ORDER BY move_number",
            (gid,),
        ).fetchall()
    if not snapshots or snapshots[-1]["move_number"] != count - 1:
        reject("missing_final_snapshot", count)

    by_index = {snap["move_number"]: snap for snap in snapshots}
    if any(not 0 <= idx < count for idx in by_index):
        reject("snapshot_index")

    def observe(idx, actual):
        snap = by_index.get(idx)
        if snap is None:
            return
        raw = snap["state_json"]
        try:
            saved = _deserialize_state(
                _decompress_json(raw) if snap["compressed"] else raw
            )
        except (ValueError, TypeError, OSError, EOFError, zlib.error):
            reject("snapshot_unreadable", idx + 1)
            return
        _check_snapshot(saved, actual, idx + 1, reject)
        if idx == count - 1:
            result["recorded_hash"] = snap["state_hash"]
            if (
                saved.winner != meta["winner"]
                or saved.current_phase.value != "game_over"
                or saved.game_status.value != "completed"
            ):
                reject("saved_outcome", count)
        if not snap["state_hash"]:
            reject("missing_snapshot_hash", idx + 1)
        elif snap["state_hash"] != _compute_state_hash(saved) or snap[
            "state_hash"
        ] != _compute_state_hash(actual):
            reject("snapshot_hash", idx + 1)

    try:
        summaries = replay_python_post_move_summaries(
            db, gid, strict=True, on_state=observe
        )
    except Exception as exc:  # noqa: BLE001 - a corrupt record must not erase the remaining denominator
        match = re.search(r"at move (\d+)", str(exc))
        result["first_parity_ply"] = int(match[1]) if match else None
        reject("python_replay", result["first_parity_ply"])
        result["error"] = str(exc)[:240]
        return result
    if len(summaries) != count or not count:
        reject("move_count")
        return result
    final = summaries[count - 1]
    result.update(
        replayed_status=final.game_status,
        replayed_winner=final.winner,
        replayed_hash=final.state_hash,
    )
    for problem in recorded_outcome_mismatches(meta, final):
        reject(problem, count)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", gid):
        bundles = None
    try:
        parity = check_game_parity(
            path, gid, state_bundles_dir=bundles, read_only_snapshot=True
        )
    except Exception as exc:  # noqa: BLE001 - preserve errors and keep checking later games
        result["parity"] = "error"
        # The TS harness increments k before dispatch, so k is one-based.
        message = str(exc)
        match = re.search(r'"kind":\s*"ts-replay-error",\s*"k":\s*(\d+)', message)
        result["first_parity_ply"] = int(match[1]) if match else None
        result["error"] = "ts-replay-error" if match else message[:300]
        reject("parity_error", result["first_parity_ply"])
        return result
    result["parity"] = (
        "pass" if parity.structure == "good" and not parity.mismatch_kinds else "fail"
    )
    if parity.structure != "good":
        reject(parity.structure, 0)
    for mismatch in parity.mismatch_kinds:
        reject(mismatch, parity.diverged_at)
    result["first_parity_ply"] = parity.diverged_at
    return result


def audit(source, bundles=None):
    source = Path(source)
    resolved_source = closed_snapshot_path(source)
    sha = digest(resolved_source)
    results = []
    with tempfile.TemporaryDirectory(prefix="rr-audit-") as tmp:
        path = Path(tmp) / "experimental_snapshot.db"
        shutil.copyfile(resolved_source, path)
        if closed_digest(source) != sha or digest(path) != sha:
            raise RuntimeError("source changed while copying")
        with GameReplayDB(str(path), read_only_snapshot=True) as db:
            with db._get_conn() as conn:
                if conn.execute("PRAGMA quick_check").fetchall()[0][0] != "ok":
                    raise ValueError("SQLite integrity check failed")
                version_row = conn.execute(
                    "SELECT value FROM schema_metadata WHERE key='schema_version'"
                ).fetchone()
                if version_row is None:
                    raise ValueError("Missing schema_version in schema_metadata")
                version = version_row[0]
                ids = [
                    r[0]
                    for r in conn.execute("SELECT game_id FROM games ORDER BY game_id")
                ]
            for i, gid in enumerate(ids):
                try:
                    row = inspect_game(
                        db, path, db.get_game_metadata(gid), bundles if i < 3 else None
                    )
                except Exception as exc:  # noqa: BLE001 - return explicit per-game failures
                    row = {
                        "id": gid,
                        "issues": ["read_error"],
                        "error": str(exc)[:260],
                        "history": "error",
                        "parity": "not_run",
                    }
                results.append(row)
                print(i + 1, len(ids), json.dumps(row), file=sys.stderr, flush=True)
            if digest(path) != sha or closed_digest(source) != sha:
                raise RuntimeError("checksum changed during inspection")
    return {
        "sha256": sha,
        "schema": version,
        "games": len(ids),
        "review_only": True,
        "eligible_for_training": False,
        "audit_rules_sha256": digest(
            Path(__file__).resolve().parents[2] / "RULES_CANONICAL_SPEC.md"
        ),
        "original_rules_version": "unverified",
        "issues": Counter(issue for r in results for issue in r["issues"]),
        "history": Counter(r["history"] for r in results),
        "parity": Counter(r["parity"] for r in results),
        "clean": sum(not r["issues"] for r in results),
        "records": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument(
        "--bundles",
        type=Path,
        help="Write diagnostic state bundles for the first three games only",
    )
    args = parser.parse_args()
    os.environ.setdefault("RINGRIFT_PARITY_PROGRESS_EVERY", "0")
    with redirect_stdout(sys.stderr):
        result = audit(args.db, args.bundles)
    print(json.dumps(result, indent=2))
    return int(
        not result["games"]
        or result["clean"] != result["games"]
        or int(result["schema"]) != SCHEMA_VERSION
    )


if __name__ == "__main__":
    raise SystemExit(main())
