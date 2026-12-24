#!/usr/bin/env python3
"""Write final positions and their places for the TS and Python ranking tests.

tests/unit/finalRanking.test.ts and ai-service/tests/unit/rules/test_final_ranking.py
both read the file and must reach the places in it (RR-CANON-R175 to R179).

- ``positions``: made-up final positions without moves, with many ties.
- ``games``: random games with few rings, played to the end, so that players
  who lost their last ring on different turns are often level otherwise.

Usage: python scripts/generate_final_ranking_cases.py ../tests/fixtures/final-ranking.json
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Sequence

from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameState, GameStatus, MarkerInfo, Position, RingStack
from app.rules.final_ranking import final_ranking, find_elimination_turns
from app.training.initial_state import create_initial_state


def build_position(winner: int | None, seats: Sequence[Sequence[int]]) -> GameState:
    """A finished 8x8 position without moves.

    One entry per seat: territory, eliminated rings, then optionally markers (0),
    one-ring stacks (1) and rings in hand (0).
    """
    state = create_initial_state(BoardType.SQUARE8, len(seats))
    cells = (Position(x=x, y=y) for y in range(8) for x in range(8))
    board = state.board
    players = []
    for player, row in zip(state.players, seats, strict=True):
        territory, eliminated, markers, stacks, hand = [*row, *(0, 1, 0)[len(row) - 2 :]]
        seat = player.player_number
        for _ in range(territory):
            board.collapsed_spaces[next(cells).to_key()] = seat
        for _ in range(markers):
            cell = next(cells)
            board.markers[cell.to_key()] = MarkerInfo(player=seat, position=cell, type="regular")
        for _ in range(stacks):
            cell = next(cells)
            board.stacks[cell.to_key()] = RingStack(
                position=cell, rings=[seat], stack_height=1, cap_height=1, controlling_player=seat
            )
        players.append(
            player.model_copy(
                update={
                    "territory_spaces": territory,
                    "eliminated_rings": eliminated,
                    "rings_in_hand": hand,
                }
            )
        )
    return state.model_copy(
        update={
            "players": players,
            "winner": winner,
            "game_status": GameStatus.COMPLETED if winner else GameStatus.ACTIVE,
            "current_phase": GamePhase.GAME_OVER if winner else state.current_phase,
        }
    )


def _expected(state: GameState) -> dict:
    ranking = final_ranking(state)
    assert ranking is not None
    return {
        "ranks": [ranking.ranks[seat] for seat in range(1, len(state.players) + 1)],
        "unknown": list(ranking.elimination_order_unknown),
    }


def _positions(rng: random.Random) -> list[dict]:
    rows = []
    for _ in range(160):
        seats = [
            [rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1), 0]
            for _ in range(rng.choice((2, 3, 4)))
        ]
        # Somebody still has a stack, so this is not a global stalemate.
        winner = rng.randint(1, len(seats))
        seats[winner - 1][3] = 1
        if rng.random() < 0.3:
            seats[rng.randrange(len(seats))][4] = 1
        rows.append((winner, seats))
    for _ in range(80):
        # Global stalemate: every space is territory or a marker, nobody can place.
        count = rng.choice((3, 4))
        markers = [rng.randint(0, 2) for _ in range(count)]
        base = (64 - sum(markers)) // count
        spare = 64 - sum(markers) - base * count
        seats = [[base, rng.randint(0, 2), markers[i], 0, rng.randint(0, 2)] for i in range(count)]
        seats[rng.randrange(count)][0] += spare
        rows.append((rng.randint(1, count), seats))
    return [
        {"winner": winner, "seats": seats, **_expected(build_position(winner, seats))}
        for winner, seats in rows
    ]


def _play(board: str, count: int, rings: int, seed: int) -> tuple[GameState, list[dict]]:
    rng = random.Random(seed)
    state = create_initial_state(BoardType(board), count, rings_per_player_override=rings)
    state = state.model_copy(update={"rules_options": {"ringsPerPlayer": rings}})
    moves = []
    while state.game_status == GameStatus.ACTIVE:
        player = state.current_player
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
    return state, moves


def _games() -> list[dict]:
    """Games where the elimination turn matters, and a few where it does not."""
    kept: dict[str, list[dict]] = {"turn": [], "same_turn": [], "other": []}
    for seed in range(4000):
        if len(kept["turn"]) >= 12 and len(kept["same_turn"]) >= 2:
            break
        board, count, rings = (("square8", "hex8")[seed % 2], 3 + seed // 2 % 2, 2 + seed // 4 % 3)
        state, moves = _play(board, count, rings, seed)
        seats = [p.player_number for p in state.players if p.player_number != state.winner]
        turns = find_elimination_turns(state, seats)
        if turns is None:
            raise RuntimeError(f"seed {seed}: the moves do not lead back to the final position")
        expected = _expected(state)
        without_moves = _expected(state.model_copy(update={"move_history": []}))
        if not without_moves["unknown"]:
            kind = "other"
        else:
            level = [turns[seat] for seat in without_moves["unknown"]]
            kind = "turn" if len(set(level)) == len(level) else "same_turn"
        if len(kept[kind]) >= {"turn": 12, "same_turn": 6, "other": 6}[kind]:
            continue
        kept[kind].append(
            {
                "board": board,
                "ringsPerPlayer": rings,
                "seed": seed,
                "kind": kind,
                "winner": state.winner,
                # Null: the player still had a ring at the end.
                "turns": [turns[s] if s in turns and turns[s] < 1e9 else None for s in range(1, count + 1)],
                **expected,
                "moves": moves,
            }
        )
    return [game for games in kept.values() for game in games]


def main(out_path: str) -> None:
    positions, games = _positions(random.Random(175)), _games()
    with open(out_path, "w") as f:
        json.dump({"positions": positions, "games": games}, f, separators=(",", ":"))
        f.write("\n")
    kinds = [game["kind"] for game in games]
    print("positions", len(positions), "games", {kind: kinds.count(kind) for kind in set(kinds)})


if __name__ == "__main__":
    main(sys.argv[1])
