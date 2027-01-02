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


def _parse_step_index(value: Any, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer for {field}, got {type(value).__name__}")
    return value


def _validate_state(state: Any, *, side: str, ts_k: int) -> dict[str, Any]:
    if not isinstance(state, dict):
        raise ValueError(
            f"Expected JSON object for {side} state at ts_k={ts_k}, got {type(state).__name__}"
        )
    for key in ("board", "players", "currentPhase", "currentPlayer", "gameStatus", "totalRingsEliminated"):
        if key not in state:
            raise ValueError(f"{side} state at ts_k={ts_k} is missing required field '{key}'")
    board = state["board"]
    if not isinstance(board, dict):
        raise ValueError(f"{side} state board at ts_k={ts_k} must be a JSON object")
    for board_key in ("stacks", "markers", "collapsedSpaces"):
        if not isinstance(board.get(board_key), dict):
            raise ValueError(f"{side} state board.{board_key} at ts_k={ts_k} must be a JSON object")
    if not isinstance(state["players"], list):
        raise ValueError(f"{side} state players at ts_k={ts_k} must be a list")
    for idx, player in enumerate(state["players"]):
        if not isinstance(player, dict):
            raise ValueError(
                f"{side} state players[{idx}] at ts_k={ts_k} must be a JSON object"
            )
        for pkey in ("playerNumber", "eliminatedRings", "territorySpaces", "ringsInHand"):
            if pkey not in player:
                raise ValueError(
                    f"{side} state players[{idx}] at ts_k={ts_k} is missing required field '{pkey}'"
                )
        pnum = player["playerNumber"]
        if isinstance(pnum, bool) or not isinstance(pnum, int):
            raise ValueError(
                f"{side} state players[{idx}].playerNumber at ts_k={ts_k} must be an integer"
            )
    for cell, stack in board["stacks"].items():
        if not isinstance(stack, dict):
            raise ValueError(
                f"{side} state board.stacks[{cell!r}] at ts_k={ts_k} must be a JSON object"
            )
        for skey in ("stackHeight", "controllingPlayer", "capHeight", "rings"):
            if skey not in stack:
                raise ValueError(
                    f"{side} state board.stacks[{cell!r}] at ts_k={ts_k} is missing required field '{skey}'"
                )
        if not isinstance(stack["rings"], list):
            raise ValueError(
                f"{side} state board.stacks[{cell!r}].rings at ts_k={ts_k} must be a list"
            )
    for cell, marker in board["markers"].items():
        if not isinstance(marker, dict):
            raise ValueError(
                f"{side} state board.markers[{cell!r}] at ts_k={ts_k} must be a JSON object"
            )
        if "player" not in marker:
            raise ValueError(
                f"{side} state board.markers[{cell!r}] at ts_k={ts_k} is missing required field 'player'"
            )
    return state


def diff_state_from_bundle(bundle_path: Path, ts_k: int | None = None) -> None:
    """Load a state_bundle emitted by the parity harness and print a concise diff."""
    if not bundle_path.exists():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")
    if not bundle_path.is_file():
        raise ValueError(f"Bundle path is not a file: {bundle_path}")
    if ts_k is not None:
        ts_k = _parse_step_index(ts_k, field="ts_k")

    try:
        with bundle_path.open("r", encoding="utf-8") as f:
            bundle = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in bundle {bundle_path}: {exc}") from exc

    if not isinstance(bundle, dict):
        raise ValueError(
            f"Expected JSON object in bundle {bundle_path}, got {type(bundle).__name__}"
        )

    db_path = bundle.get("db_path")
    game_id = bundle.get("game_id")
    raw_diverged_at = bundle.get("diverged_at")
    diverged_at = (
        0
        if raw_diverged_at is None
        else _parse_step_index(raw_diverged_at, field="diverged_at")
    )
    mismatch_kinds = bundle.get("mismatch_kinds") or []
    mismatch_context = bundle.get("mismatch_context")
    raw_ts_k_values = bundle.get("ts_k_values")
    if raw_ts_k_values is None:
        ts_k_values: list[int] = []
    elif isinstance(raw_ts_k_values, list):
        ts_k_values = [
            _parse_step_index(item, field="ts_k_values") for item in raw_ts_k_values
        ]
    else:
        raise ValueError(
            f"Expected list for ts_k_values, got {type(raw_ts_k_values).__name__}"
        )
    view_mode = bundle.get("view_mode")
    ts_event_metadata_all = bundle.get("ts_event_metadata")
    if ts_event_metadata_all is not None and not isinstance(ts_event_metadata_all, dict):
        raise ValueError(
            f"Expected JSON object for ts_event_metadata, got {type(ts_event_metadata_all).__name__}"
        )

    if ts_k is None:
        # Step zero is the starting position, before any move.
        ts_k = diverged_at if raw_diverged_at is not None else (ts_k_values[-1] if ts_k_values else 0)

    raw_py_states = bundle.get("python_states")
    if raw_py_states is None:
        py_states: dict[str, Any] = {}
    elif isinstance(raw_py_states, dict):
        py_states = raw_py_states
    else:
        raise ValueError(
            f"Expected JSON object for python_states, got {type(raw_py_states).__name__}"
        )

    raw_ts_states = bundle.get("ts_states")
    if raw_ts_states is None:
        ts_states: dict[str, Any] = {}
    elif isinstance(raw_ts_states, dict):
        ts_states = raw_ts_states
    else:
        raise ValueError(
            f"Expected JSON object for ts_states, got {type(raw_ts_states).__name__}"
        )

    py_raw = py_states.get(str(ts_k))
    ts_raw = ts_states.get(str(ts_k))

    # Extract TS event metadata for the chosen k, if present.
    ts_meta_for_k = None
    if ts_event_metadata_all is not None:
        ts_meta_for_k = ts_event_metadata_all.get(str(ts_k))
        if ts_meta_for_k is not None and not isinstance(ts_meta_for_k, dict):
            raise ValueError(
                f"Expected JSON object for ts_event_metadata[{ts_k!r}], got {type(ts_meta_for_k).__name__}"
            )

    if py_raw is None or ts_raw is None:
        missing = "Python" if py_raw is None else "TS"
        raise ValueError(f"No {missing} state recorded for ts_k={ts_k}")

    py_state = _validate_state(py_raw, side="Python", ts_k=ts_k)
    ts_state = _validate_state(ts_raw, side="TS", ts_k=ts_k)

    ring_order = bundle.get("python_ring_order")
    if ring_order is None:
        # Bundles written before the explicit order tag retained Python storage order.
        ring_order = "bottom_first"

    structural, reason = structural_diff(
        py_state, ts_state, python_ring_order=ring_order
    )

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

    for name, state in (("Python", py_state), ("TS", ts_state)):
        board = state["board"]
        print(
            f"{name} phase={state['currentPhase']} player={state['currentPlayer']} "
            f"status={state['gameStatus']} winner={state.get('winner')} "
            f"stacks={len(board['stacks'])} collapsed={len(board['collapsedSpaces'])} "
            f"total_elims={state['totalRingsEliminated']}"
        )
    print(f"structural_diff={structural}")
    print(f"reason={reason}")
    players_py, players_ts = _players(py_state), _players(ts_state)
    for num in sorted(set(players_py) | set(players_ts)):
        print(f"  P{num}: PY={players_py.get(num)} TS={players_ts.get(num)}")


def main(argv: list[str] | None = None) -> int:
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
    args = parser.parse_args(argv)

    try:
        bundle_path = Path(args.bundle).resolve()
        diff_state_from_bundle(bundle_path, ts_k=args.k)
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        parser.error(f"--bundle: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
