from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _players(state):
    return {p["playerNumber"]: (p["eliminatedRings"], p["territorySpaces"], p["ringsInHand"]) for p in state["players"]}


def _board(state, reverse=False):
    board = state["board"]
    return {
        "stacks": {
            key: (
                v["stackHeight"],
                v["controllingPlayer"],
                v["capHeight"],
                tuple(reversed(v["rings"])) if reverse else tuple(v["rings"]),
            )
            for key, v in board["stacks"].items()
        },
        "markers": {key: v["player"] for key, v in board["markers"].items()},
        "collapsed": board["collapsedSpaces"],
    }


def structural_diff(py_state, ts_state, *, python_ring_order="top_first"):
    """Compare serialized bundles without normalizing away owners or buried rings."""
    if python_ring_order not in ("top_first", "bottom_first"):
        raise ValueError("unknown Python ring order")
    left = _board(py_state, reverse=python_ring_order == "bottom_first")
    right = _board(ts_state)
    reasons = []
    if _players(py_state) != _players(ts_state):
        reasons.append("player counters differ")
    if py_state["totalRingsEliminated"] != ts_state["totalRingsEliminated"]:
        reasons.append("total eliminations differ")
    for label, items in left.items():
        other = right[label]
        keys = sorted(k for k in items.keys() | other.keys() if items.get(k) != other.get(k))
        if keys:
            reasons.append(f"{label} differ at {len(keys)} cells, including {keys[:5]}")
    return bool(reasons), "; ".join(reasons) or "no structural differences"


def diff_state_from_bundle(bundle_path: Path, ts_k: int | None = None) -> None:
    """Load a state_bundle emitted by the parity harness and print a concise diff."""
    with bundle_path.open("r", encoding="utf-8") as f:
        bundle = json.load(f)

    db_path = bundle.get("db_path")
    game_id = bundle.get("game_id")
    diverged_at = int(bundle.get("diverged_at") or 0)
    mismatch_kinds = bundle.get("mismatch_kinds") or []
    mismatch_context = bundle.get("mismatch_context")
    ts_k_values = bundle.get("ts_k_values") or []
    view_mode = bundle.get("view_mode")
    ts_event_metadata_all = bundle.get("ts_event_metadata") or {}

    if ts_k is None:
        # Step zero is the starting position, before any move.
        ts_k = diverged_at if bundle.get("diverged_at") is not None else int((ts_k_values or [0])[-1])

    py_states = bundle.get("python_states") or {}
    ts_states = bundle.get("ts_states") or {}

    py_raw = py_states.get(str(ts_k))
    ts_raw = ts_states.get(str(ts_k))

    # Extract TS event metadata for the chosen k, if present.
    ts_meta_for_k = None
    if isinstance(ts_event_metadata_all, dict):
        ts_meta_for_k = ts_event_metadata_all.get(str(ts_k))

    print(f"Bundle: {bundle_path}")
    print(f"DB:     {db_path}")
    print(f"Game:   {game_id}")
    print(f"view_mode: {view_mode}")
    print(f"ts_k:   {ts_k}")
    print(f"diverged_at: {diverged_at}")
    print(f"mismatch_kinds: {mismatch_kinds}")
    print(f"mismatch_context: {mismatch_context}")
    if ts_meta_for_k is not None:
        print(
            "ts_event_metadata: "
            f"event_kind={ts_meta_for_k.get('event_kind')} "
            f"db_move_index={ts_meta_for_k.get('db_move_index')} "
            f"view={ts_meta_for_k.get('view')}"
        )
    print(f"available_ts_k_values: {ts_k_values}")
    print()

    if py_raw is None or ts_raw is None:
        missing = "Python" if py_raw is None else "TS"
        raise ValueError(f"No {missing} state recorded for ts_k={ts_k}")

    for name, state in (("Python", py_raw), ("TS", ts_raw)):
        board = state["board"]
        print(
            f"{name} phase={state['currentPhase']} player={state['currentPlayer']} "
            f"status={state['gameStatus']} winner={state.get('winner')} "
            f"stacks={len(board['stacks'])} collapsed={len(board['collapsedSpaces'])} "
            f"total_elims={state['totalRingsEliminated']}"
        )
    # Bundles written before the explicit order tag retained Python storage order.
    structural, reason = structural_diff(
        py_raw, ts_raw, python_ring_order=bundle.get("python_ring_order", "bottom_first")
    )
    print(f"structural_diff={structural}")
    print(f"reason={reason}")
    players_py, players_ts = _players(py_raw), _players(ts_raw)
    for num in sorted(set(players_py) | set(players_ts)):
        print(f"  P{num}: PY={players_py.get(num)} TS={players_ts.get(num)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect a parity state_bundle JSON and print a concise TS vs Python "
            "structural diff at a chosen ts_k (default: diverged_at)."
        )
    )
    parser.add_argument(
        "--bundle",
        required=True,
        help="Path to a *.state_bundle.json file emitted by check_ts_python_replay_parity.py.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help=(
            "TS replay step index k to diff. When omitted, defaults to diverged_at "
            "from the bundle (or the last entry in ts_k_values)."
        ),
    )
    args = parser.parse_args()

    bundle_path = Path(args.bundle).resolve()
    if not bundle_path.exists():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")

    diff_state_from_bundle(bundle_path, ts_k=args.k)


if __name__ == "__main__":
    main()
