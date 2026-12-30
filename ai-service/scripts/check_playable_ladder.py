"""Probe the ordinary-game AI ladder locally, without starting any matches.

Run from ai-service with PYTHONPATH=. This is a smoke test, never an Elo test.
Print every advertised tier and fail on a missing, illegal, or degraded reply
from an available tier. Use --require-full for the two-board release gate.
"""

import argparse
import json
import re
import sys
from contextlib import redirect_stdout

from fastapi.testclient import TestClient

with redirect_stdout(sys.stderr):
    from app.main import _move_capacity, app
from app.ai.mcts_tree import _move_key
from app.game_engine import GameEngine
from app.models import AI_BOARDS, BoardType, Move
from app.rules.core import hash_game_state
from app.rules.standard_rules import rules_for_new_game
from app.training.initial_state import create_initial_state

REFUSALS = {
    "quarantined": "quarantined_checkpoint",
    "checksum_mismatch": "checkpoint_checksum_mismatch",
}


def check_selection(client, params):
    response = client.get("/internal/ladder/health", params=params)
    response.raise_for_status()
    (tier,) = response.json()["tiers"]
    if any(tier[key] != value for key, value in params.items()):
        raise ValueError(f"wrong selection returned for {params}")
    if tier["availability"] not in {
        "available",
        *REFUSALS,
        "missing_checkpoint",
        "missing_profile",
        "load_failed",
        "unconfigured",
    }:
        raise ValueError(f"unresolved selection {params}")
    digest = tier["artifacts"].get("sha256")
    if tier["availability"] == "available" and tier["use_neural_net"] and (
        not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
    ):
        raise ValueError(f"unidentified network for {params}")
    return {
        **params,
        "engine": tier["ai_type"],
        "availability": tier["availability"],
        "sha256": digest,
        "use_neural_net": tier["use_neural_net"],
    }


def reply_matches(row, payload, legal):
    try:
        chosen = Move.model_validate(payload["move"]) if payload.get("move") else None
    except (TypeError, ValueError):
        row["legal"] = False
        return False
    name = payload.get("model_id")
    minimax = row["engine"] == "minimax"
    passes = payload.get("nnue_forward_passes" if minimax else "cnn_forward_passes")
    positions = payload.get("cnn_positions")
    row["legal"] = bool(chosen and chosen.player == 1 and any(_move_key(m) == _move_key(chosen) for m in legal))
    return bool(
        row["legal"]
        and payload.get("fallback_reason") is None
        and payload.get("fallback_used", False) is False
        and row["engine"] == payload.get("ai_type")
        and payload.get("difficulty") == row["difficulty"]
        and payload.get("use_neural_net") is row["use_neural_net"]
        and (isinstance(name, str) and bool(name.strip()) if row["use_neural_net"] else name is None)
        and (
            not row["use_neural_net"]
            or (type(passes) is int and passes > 0 and (
                minimax or (type(positions) is int and positions >= passes)
            ))
        )
        and payload.get("model_sha256") == row["sha256"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rules", choices=("standard", "classic"), default="standard",
        help="Probe new games with points (default) or reproduce a classic opening.",
    )
    parser.add_argument("--require-full", action="store_true")
    parser.add_argument(
        "--all-selections",
        action="store_true",
        help="Resolve readiness individually for all 120 selections. Play only on the release boards.",
    )
    parser.add_argument(
        "--all-openings",
        action="store_true",
        help="Resolve all 120 selections and play each available opening once, including 3-4 players.",
    )
    args = parser.parse_args()
    client = TestClient(app)
    rows = client.get("/internal/ladder/health").json()["tiers"]
    keys = {(row["board_type"], row["num_players"], row["difficulty"]) for row in rows}
    expected = {(bt.value, n, d) for bt in AI_BOARDS for n in (2, 3, 4) for d in range(1, 11)}
    if keys != expected or len(rows) != 120:
        raise SystemExit("Missing or duplicate public tier")
    selections = {}
    if args.all_selections or args.all_openings:
        for key in sorted(keys):
            board_name, players, level = key
            params = {"board_type": board_name, "num_players": players, "difficulty": level}
            selections[key] = check_selection(client, params)
    report = []
    failures = []
    release = {(BoardType.HEX8.value, 2), (BoardType.SQUARE8.value, 2)}
    targets = {(board, n) for board, n, _ in keys} if args.all_openings else release
    for board_name, players in sorted(targets):
        board = BoardType(board_name)
        state = create_initial_state(board_type=board, num_players=players, rules=args.rules)
        if players == 2:
            # An opt-in training swap experiment must not change an ordinary game.
            state.rules_options = rules_for_new_game(board, players, args.rules)
        legal = GameEngine.get_valid_moves(state, 1)
        for level in range(1, 11):
            params = {"board_type": board_name, "num_players": players, "difficulty": level}
            row = dict(selections.get((board_name, players, level)) or check_selection(client, params))
            report.append(row)
            if row["availability"] != "available":
                if (board_name, players) in release and (level <= 3 or args.require_full):
                    failures.append(params)
                if row["availability"] not in REFUSALS:
                    continue
            # The generator calls every game "self-play". Use independent
            # seats and let late work drain before starting another probe.
            if not _move_capacity.wait_until_idle(30):
                raise TimeoutError(f"previous search did not drain before {params}")
            state.id = f"qualification-{board_name}-{players}-{level}"
            response = client.post(
                "/ai/move",
                json={
                    "game_state": state.model_dump(mode="json", by_alias=True),
                    "player_number": 1,
                    "difficulty": level,
                    "seed": 1214,
                },
            )
            payload = response.json()
            row["http_status"] = response.status_code
            if not response.is_success:
                detail = payload.get("detail")
                row["reason"] = detail if isinstance(detail, str) and re.fullmatch(r"[a-z_]+", detail) else "request_failed"
            if row["availability"] in REFUSALS:
                row["refused"] = response.status_code == 503 and payload.get("detail") == REFUSALS[row["availability"]]
                if not row["refused"] and params not in failures:
                    failures.append(params)
                continue
            row.update({
                k: payload.get(k)
                for k in (
                    "ai_type", "model_id", "model_sha256", "fallback_reason",
                    "eval_mode", "thinking_time_ms", "nnue_forward_passes",
                    "cnn_forward_passes", "cnn_positions", "simulation_budget", "search_stats_summary",
                )
            })
            row["effective_neural"] = payload.get("use_neural_net")
            row["fallback_used"] = payload.get("fallback_used", False)
            if not response.is_success or not reply_matches(row, payload, legal):
                failures.append(params)
                continue
            if args.all_openings:
                move = Move.model_validate(payload["move"])
                after = GameEngine.apply_move(state, move)
                row["move"] = move.model_dump(
                    mode="json", by_alias=True, exclude_none=True,
                    exclude={"id", "timestamp", "think_time"},
                )
                row["choices"] = len(legal)
                row["after"] = hash_game_state(after)
    print(
        json.dumps(
            {
                "rules": args.rules,
                "inventory_size": len(keys),
                "selections": list(selections.values()),
                "probes": report,
                "failures": failures,
            },
            indent=2,
        ),
        file=sys.__stdout__,
    )
    return int(bool(failures))


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        raise SystemExit(main())
