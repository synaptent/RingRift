#!/usr/bin/env python3
"""Compare the Python and TypeScript engines on games with optional rules, move by move.

The optional rules are ``scoring: multiplier``, ``pointsTarget``, ``territoryClaim``, ``recovery``,
``landTarget``, ``landSpaces``, ``claimStacks``, ``realMoves`` and ``leaveRing`` in ``rulesOptions``.
The TypeScript engine, the source of truth, plays random games (scripts/optional-rules-games.ts). Python replays them and compares, at every position, the
allowed moves, and after every move the board, points, eliminated rings, phase, player and winner.

Needs node_modules in the repository. Ends with 1 if anything differs.

Usage (from ai-service/):
  PYTHONPATH=. python scripts/check_optional_rules_parity.py --games 8
  PYTHONPATH=. python scripts/check_optional_rules_parity.py --games 8 --standard
  PYTHONPATH=. python scripts/check_optional_rules_parity.py --games 8 --standard expert --only 'hex8 '
  PYTHONPATH=. python scripts/check_optional_rules_parity.py --games 8 --option recovery=empty-hand
  PYTHONPATH=. python scripts/check_optional_rules_parity.py --games 8 --drop scoring    # must differ
  PYTHONPATH=. python scripts/check_optional_rules_parity.py --games 1 --save games.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from app.game_engine import GameEngine
from app.models import BoardType, GameState, GameStatus, Move, Position
from app.rules.core import get_territory_victory_minimum, get_victory_threshold, hash_game_state
from app.rules.multiplier_scoring import points_of
from app.rules.standard_rules import RULES_CHOICES
from app.training.initial_state import create_initial_state

REPO = Path(__file__).resolve().parents[2]
#: Board, players, the board's usual rings, moves to play at most and share of the games (large boards are slow).
BOARDS = (
    ("square8", 2, 18, 600, 1.0),
    ("square8", 3, 18, 600, 1.0),
    ("square8", 4, 18, 600, 1.0),
    ("hex8", 2, 18, 600, 1.0),
    ("hex8", 3, 18, 600, 1.0),
    ("hex8", 4, 18, 600, 1.0),
    ("square10", 2, 36, 400, 0.5),
    ("square10", 3, 36, 400, 0.5),
    ("square10", 4, 36, 400, 0.5),
    ("square19", 2, 72, 250, 0.1),
    ("square19", 3, 72, 250, 0.1),
    ("hexagonal", 2, 96, 250, 0.1),
    ("hexagonal", 4, 96, 250, 0.1),
)
WITHOUT_PLACE = frozenset(
    "skip_placement no_placement_action no_movement_action skip_capture no_line_action "
    "no_territory_action skip_territory_processing skip_recovery swap_sides".split()
)


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _square(pos: Position | None) -> list[int | None] | None:
    return [pos.x, pos.y, pos.z] if pos else None


def _squares(points: Any) -> list[str]:
    return sorted(_json(_square(p)) for p in points or ())


def choice(move: Move) -> str:
    """The same text as ``choice`` in optional-rules-games.ts: what the player chooses and what it costs."""
    kind = move.type.value
    actor = ["overtaking_capture" if kind == "continue_capture_segment" else kind, move.player]
    key: list[Any]
    if kind in WITHOUT_PLACE:
        key = actor
    elif kind in ("process_line", "choose_line_option") and move.formed_lines:
        lines = sorted(_json([line.player, _squares(line.positions)]) for line in move.formed_lines)
        collapsed = move.collapsed_markers
        if kind == "process_line" and not collapsed:
            collapsed = tuple(p for line in move.formed_lines for p in line.positions)
        key = ["choose_line_option", move.player, lines, _squares(collapsed)]
    elif kind == "choose_territory_option" and move.disconnected_regions:
        regions = sorted(_json(_squares(r.spaces)) for r in move.disconnected_regions)
        key = [kind, move.player, regions]
    else:
        key = [*actor, _square(move.from_pos), _square(move.to)]
        if kind == "place_ring":
            key.append(move.placement_count or 1)
        elif kind == "recovery_slide":
            key += [move.recovery_mode or "line", move.recovery_option or 1,
                    _squares(move.collapse_positions), sorted(move.extraction_stacks or ())]
        else:
            key += [_square(move.capture_target), None, *[move.leaves] * bool(move.leaves)]
    cost = ""
    if kind == "eliminate_rings_from_stack":
        rings = [{"player": r["player"], "count": r["count"]} for r in move.eliminated_rings or ()]
        cost = _json([rings or None, move.elimination_context])
    return f"{kind} {_json(key)}{cost}"


def allowed(state: GameState) -> list[str]:
    player = state.current_player
    moves = GameEngine.get_valid_moves(state, player)
    if not moves:
        requirement = GameEngine.get_phase_requirement(state, player)
        moves = [GameEngine.synthesize_bookkeeping_move(requirement, state)] if requirement else []
    return sorted(map(choice, moves))


def position(state: GameState) -> dict[str, Any]:
    return {
        "phase": state.current_phase.value,
        "player": state.current_player,
        "status": state.game_status.value,
        "winner": state.winner,
        "points": list(points_of(state)),
        "ringsAtTurnStart": state.turn_points.rings_at_turn_start if state.turn_points else None,
        "eliminated": [p.eliminated_rings for p in state.players],
        "hash": _digest(hash_game_state(state)),
    }


def start(game: dict[str, Any], drop: str | None = None) -> GameState:
    board = BoardType(game["board"])
    rules = {k: v for k, v in game["rules"].items() if k != drop}
    rings = rules.get("ringsPerPlayer")
    state = create_initial_state(board, game["players"], rings_per_player_override=rings)
    assert state.victory_threshold == get_victory_threshold(board, game["players"], rings_per_player_override=rings)
    minimum = get_territory_victory_minimum(board, game["players"], rules)
    return GameState.model_validate(
        {**state.model_dump(by_alias=True), "rulesOptions": rules, "territoryVictoryMinimum": minimum}
    )


def replay(game: dict[str, Any], drop: str | None = None, trace_mode: bool = False) -> dict[str, Any] | None:
    """The first difference in a game, or None. ``drop`` leaves an option out here only."""
    state = start(game, drop)
    for number, step in enumerate(game["steps"], 1):
        played = {**step["move"], "id": str(number), "timestamp": "2026-01-01T00:00:00Z", "thinkTime": 0}
        moves = allowed(state)
        expected = step["moves"]
        if (moves if isinstance(expected, list) else _digest("\n".join(moves))) != expected:
            found: dict[str, Any] = {"what": "allowed moves", "python": moves, "typescript": expected}
            if isinstance(expected, list):
                found["python"] = sorted((Counter(moves) - Counter(expected)).elements())
                found["typescript"] = sorted((Counter(expected) - Counter(moves)).elements())
            return {"step": number, "phase": state.current_phase.value, **found}
        try:
            state = GameEngine.apply_move(state, Move.model_validate(played), trace_mode=trace_mode)
        except ValueError as error:
            return {"step": number, "what": f"Python refuses {step['move']['type']}: {error}"}
        reached = position(state)
        if reached != step["after"]:
            return {
                "step": number,
                "what": f"position after {step['move']['type']}",
                "python": {k: v for k, v in reached.items() if v != step["after"][k]},
                "typescript": {k: v for k, v in step["after"].items() if v != reached[k]},
            }
    return None


def plans(
    games: int, first_seed: int, departures: bool, only: str, standard: str | None, extra: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    """Games per board and player count that cover the options in turn, or all have the rules of new games."""
    for board, players, rings, moves, share in BOARDS:
        if only not in f"{board} {players}p":
            continue
        for i in range(max(1, round(games * share))):
            rules: dict[str, Any] = {"scoring": "multiplier"}
            if players == 2:
                rules["swapRuleEnabled"] = i % 4 == 3
            if i % 2:
                rules["territoryClaim"] = "keep-a-stack"
            if i % 3:  # a third of the games has the default target, others short and long ones
                rules["pointsTarget"] = (12, 60, 150, 1000)[i % 4]
            if i % 5 > 2:
                rules["ringsPerPlayer"] = rings * 4 // 3 if rings == 18 else rings // 2
            if players > 2 and (departures or i % 2):
                rules["departureProtocol"] = "play-on-v1"
            rules |= extra
            real_moves = "realMoves" in extra
            if real_moves and i % 4:  # few rings and no early win by points, so that the count decides
                rules |= {"pointsTarget": 1000, "ringsPerPlayer": 4 + i % 5}
            leaving = departures or (standard and (first_seed + i) % 2)
            leave = 0.02 if leaving and players > 2 else 0
            if departures and not leave:
                break
            yield {"board": board, "players": players, "seed": first_seed + i, "rules": standard or rules,
                   "extra": extra, "maxMoves": moves, "leave": leave,
                   "loseRing": 0.6 if real_moves and i % 3 else 0}


def play(wanted: list[dict[str, Any]], repo: Path, list_moves: bool = True) -> Iterator[dict[str, Any]]:
    """The games as the TypeScript engine in ``repo`` plays them."""
    command = ["node", "--import", "tsx", "scripts/optional-rules-games.ts", *["--list-moves"] * list_moves]
    for i in range(0, len(wanted), 10):
        text = "".join(_json(plan) + "\n" for plan in wanted[i : i + 10])
        done = subprocess.run(command, cwd=repo, input=text, stdout=subprocess.PIPE, text=True, check=True)
        yield from map(json.loads, done.stdout.splitlines())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=2, help="games for each board and player count")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--only", default="", help="for example 'hex8 3p'")
    parser.add_argument("--departures", action="store_true", help="games of 3 or 4 in which players leave")
    parser.add_argument("--standard", choices=RULES_CHOICES, nargs="?", const="standard",
                        help="the rules of new games (standardRules.ts)")
    parser.add_argument("--land-target", action="store_true", help="landTarget in every game")
    parser.add_argument("--claim-stacks", action="store_true", help="claimStacks in every game")
    parser.add_argument("--old-land-rules", action="store_true", help="territoryRules, the older name for both")
    parser.add_argument("--real-moves", action="store_true", help="realMoves in every game")
    parser.add_argument("--leave-ring", choices=("either", "jumps"), nargs="?", const="either", help="leaveRing in every game")
    parser.add_argument("--safe", action="store_true", help="with --leave-ring: leftRings too")
    parser.add_argument("--option", action="append", default=[], metavar="NAME=VALUE", help="this in every game")
    parser.add_argument("--drop", help="control: leave this option out in Python only")
    parser.add_argument("--repo", type=Path, default=REPO, help="another checkout to take the TypeScript engine from")
    parser.add_argument("--save", type=Path, help="write the games for a test")
    args = parser.parse_args()

    extra = {"landTarget": "alone"} if args.land_target else {}
    if args.claim_stacks:
        extra["claimStacks"] = "one-player"
    if args.old_land_rules:
        extra["territoryRules"] = "land-target"
    if args.real_moves:
        extra["realMoves"] = "played"
    if args.leave_ring:
        extra["leaveRing"] = args.leave_ring
        if args.safe:
            extra["leftRings"] = "safe"
    for option in args.option:
        name, value = option.split("=")
        extra[name] = int(value) if value.isdigit() else value
    wanted = list(plans(args.games, args.seed, args.departures, args.only, args.standard, extra))
    count: Counter[str] = Counter()
    ended: Counter[str] = Counter()
    different = []
    saved = []
    for game in play(wanted, args.repo, list_moves=not args.save):
        count["games"] += 1
        count["moves"] += len(game["steps"])
        count.update(f"move {step['move']['type']}" for step in game["steps"])
        ended[f"{game['board']} {game['players']}p: {game['reason']}"] += 1
        found = replay(game, args.drop) or replay(game, args.drop, trace_mode=True)
        if found:
            different.append({k: game[k] for k in ("board", "players", "seed", "rules")} | found)
        saved.append(game)
    if args.save:
        args.save.write_text("[\n" + ",\n".join(map(_json, saved)) + "\n]\n")
    print(json.dumps({"counts": count, "endings": ended}, indent=2, sort_keys=True))
    for difference in different[:5]:
        print(json.dumps(difference, indent=2)[:3000])
    print(f"{len(different)} of {count['games']} games differ")
    return 1 if different or not count["games"] else 0


if __name__ == "__main__":
    sys.exit(main())
