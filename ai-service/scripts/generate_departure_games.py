#!/usr/bin/env python3
"""Write random games in which players leave and the others play on (RR-CANON-R185).

tests/unit/playOnAfterDeparture.test.ts and ai-service/tests/test_play_on_after_departure.py
both read the file and must reach the same position after every move.

Usage: python scripts/generate_departure_games.py ../tests/fixtures/departure-games.json
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone

from app.db.game_replay import _simple_hash
from app.game_engine import GameEngine
from app.models import BoardType, GameState, GameStatus, Move, MoveType, Position
from app.rules.core import hash_game_state
from app.rules.final_ranking import final_ranking
from app.rules.recorded_departure import departed_seats, valid
from app.training.initial_state import create_initial_state


def start(board: str, count: int, rings: int) -> GameState:
    state = create_initial_state(BoardType(board), count, rings_per_player_override=rings)
    rules = {"ringsPerPlayer": rings, "departureProtocol": "play-on-v1"}
    return state.model_copy(update={"rules_options": rules})


def departure(state: GameState, seat: int, kind: MoveType) -> Move:
    number = len(state.move_history) + 1
    return Move(
        id=str(number),
        type=kind,
        player=seat,
        to=Position(x=0, y=0),
        timestamp=datetime(2026, 12, 23, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=number,
    )


def _play(board: str, count: int, rings: int, seed: int) -> dict:
    rng = random.Random(seed)
    # Some games lose one player early, others all but one.
    chance = rng.choice((0.01, 0.03, 0.08))
    state = start(board, count, rings)
    moves, hashes, seen = [], [], set()
    while state.game_status == GameStatus.ACTIVE:
        player = state.current_player
        kind = rng.choice((MoveType.RESIGN, MoveType.TIMEOUT))
        leaving = departure(state, rng.randint(1, count), kind)
        if rng.random() < chance and valid(state, leaving):
            move = leaving
            own = leaving.player == player
            seen.add("own turn" if own else "another turn")
            if own and state.current_phase.value != "ring_placement":
                seen.add("during a turn")
        else:
            legal = GameEngine.get_valid_moves(state, player)
            move = (
                rng.choice(legal)
                if legal
                else GameEngine.synthesize_bookkeeping_move(
                    GameEngine.get_phase_requirement(state, player), state
                )
            )
        state = GameEngine.apply_move(state, move, trace_mode=True)
        payload = json.loads(move.model_dump_json(by_alias=True, exclude_none=True))
        for key in ("id", "timestamp", "thinkTime"):
            payload.pop(key, None)
        moves.append(payload)
        hashes.append(_simple_hash(hash_game_state(state)))
    left = departed_seats(state)
    if left:
        seen.add("ended by leaving" if moves[-1]["type"] in ("resign", "timeout") else "played out")
        if len(left) > 1:
            seen.add("several left")
    ranking = final_ranking(state)
    return {
        "board": board,
        "ringsPerPlayer": rings,
        "seed": seed,
        "players": count,
        "seen": sorted(seen),
        "winner": state.winner,
        "ranks": [ranking.ranks[seat] for seat in range(1, count + 1)],
        "left": [m.player for m in state.move_history if m.type in (MoveType.RESIGN, MoveType.TIMEOUT)],
        "moves": moves,
        "hashes": hashes,
    }


def main(out_path: str) -> None:
    games = []
    seed = 0
    while len(games) < 24:
        game = _play(("square8", "hex8")[seed % 2], 3 + seed // 2 % 2, 3 + seed // 4 % 4, seed)
        seed += 1
        # Keep most room for games that went on after somebody left.
        ended = sum("ended by leaving" in g["seen"] for g in games)
        if game["left"] and ("played out" in game["seen"] or ended < 6):
            games.append(game)
    with open(out_path, "w") as f:
        json.dump(games, f, separators=(",", ":"))
        f.write("\n")
    for name in sorted({name for game in games for name in game["seen"]}):
        print(name, sum(name in game["seen"] for game in games))


if __name__ == "__main__":
    main(sys.argv[1])
