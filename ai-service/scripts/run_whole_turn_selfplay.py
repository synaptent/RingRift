#!/usr/bin/env python3
"""Let the whole-turn player (app/ai/turn_race.py) play itself and store the games.

    python scripts/run_whole_turn_selfplay.py --board hex8 --games 10 --cpu-seconds 200 --seed 1 --output new.db

Two players, square8 and hex8. Started by hand only: no queue and no other program starts it.
Needs the compiled turn search (app/ai/native/build.py).

Each game begins with a few random turns, drawn from the seed. After them the whole-turn player
chooses every move. Its search stops by time, so the same seed gives the same openings, but not
always the same games.

A game is stored only if it was played to its end, if the search covered every position, and if it
passes the replay check of the training export. A game that fails that check stops the run.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ai import fast_turn_search as fts
from app.ai.turn_race import DEFAULT_THINK_MS, TurnRaceAI
from app.ai.turn_tactics import _moves_for
from app.db.game_replay import GameReplayDB
from app.db.unified_recording import record_completed_game
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus
from app.training.initial_state import create_initial_state
from app.training.replay_filter import replay_problem
from app.utils.program_version import program_version
from app.utils.victory_type import derive_victory_type

if TYPE_CHECKING:
    from app.models import GameState, Move

SOURCE = "whole_turn_selfplay"
MOVE_SELECTION = "whole-turn-search"
OPENING_TURNS = 4


class OutOfTime(Exception):
    """The run has used its CPU time."""


class NotCovered(Exception):
    """The whole-turn search has no answer, and another player would have to choose the move."""


class CpuLimit:
    """CPU time of this process, all threads together."""

    def __init__(self, seconds: float) -> None:
        self.start, self.seconds = time.process_time(), seconds

    def used(self) -> float:
        return time.process_time() - self.start

    def check(self) -> None:
        if self.used() >= self.seconds:
            raise OutOfTime


def _apply(state: GameState, move: Move) -> GameState:
    # As in the replay: the engine takes no step by itself that would be missing in the record.
    return GameEngine.apply_move(state, move, trace_mode=True)


def random_opening(first: GameState, turns: int, rng: random.Random, limit: CpuLimit) -> tuple[GameState, list[Move]]:
    """Play random turns, again from the start if they end the game."""
    while True:
        state, moves = first, []
        for _ in range(turns):
            player = state.current_player
            while state.game_status == GameStatus.ACTIVE and state.current_player == player:
                limit.check()
                moves.append(rng.choice(_moves_for(state)))
                state = _apply(state, moves[-1])
        if state.game_status == GameStatus.ACTIVE:
            return state, moves


def play_game(
    first: GameState, game_seed: int, opening_turns: int, think_ms: int, limit: CpuLimit
) -> tuple[GameState, list[Move], dict]:
    """Play one game. Return its last position, all its steps and what to store about it."""
    rng = random.Random(game_seed)
    state, moves = random_opening(first, opening_turns, rng, limit)
    opening_moves = len(moves)
    players = {
        number: TurnRaceAI(number, AIConfig(difficulty=9, think_time=think_ms, rng_seed=rng.getrandbits(31)))
        for number in (1, 2)
    }
    values = []
    while state.game_status == GameStatus.ACTIVE:
        limit.check()
        player = players[state.current_player]
        searches = len(player.thoughts)
        move = player.select_move(state)
        found = player.thoughts[searches:]
        if move is None or any("fallback" in thought for thought in found):
            raise NotCovered
        values += [[len(moves), thought["value"], thought["exact"]] for thought in found]
        moves.append(move)
        state = _apply(state, move)
    return state, moves, {
        "move_selection": MOVE_SELECTION,
        "opening_turns": opening_turns,
        "random_opening_moves": opening_moves,  # Steps before the first move of the player
        "think_time_ms": think_ms,
        "turn_values": values,  # [step, value in log-odds for the player to move, whether it is exact]
        "termination_reason": derive_victory_type(state)[0],
    }


def run(
    board: BoardType, games: int, cpu_seconds: float, seed: int, output: Path,
    think_ms: int = DEFAULT_THINK_MS, opening_turns: int = OPENING_TURNS,
) -> dict:
    """Play up to ``games`` games into a new database. Return the counts."""
    if output.exists():
        raise FileExistsError(f"{output} exists; give a new file")
    if fts.get_core() is None:
        raise RuntimeError("The compiled turn search is missing or switched off (app/ai/native/build.py)")
    limit, database, counts = CpuLimit(cpu_seconds), GameReplayDB(str(output)), Counter()
    for index in range(games):
        game_id = str(uuid.uuid4())
        game_seed = random.Random(f"{seed}:{index}").getrandbits(31)
        first = create_initial_state(board, 2).model_copy(update={"id": game_id, "rng_seed": game_seed})
        try:
            last, moves, about = play_game(first, game_seed, opening_turns, think_ms, limit)
        except OutOfTime:
            counts["unfinished"] += 1
            break
        except NotCovered:
            counts["not covered"] += 1
            if fts.get_core() is None:
                raise RuntimeError("The turn search switched itself off: it differs from the rules engine") from None
            continue
        problem = replay_problem(first, moves, last.winner)
        if problem is not None:
            raise RuntimeError(f"Seed {seed}, game {index} does not replay: {problem}")
        about |= {"source": SOURCE, "seed": seed, "game_index": index, **program_version()}
        # The gate of the writer refuses, for example, games of more than 500 steps.
        stored = record_completed_game(
            database, first, last, moves, metadata=about, game_id=game_id, store_history_entries=False
        )
        counts["stored" if stored else "refused by the writer"] += 1
    return {**counts, "cpu_seconds": round(limit.used(), 1)}


def _above_zero(kind):
    def number(text: str):
        value = kind(text)
        if not 0 < value < float("inf"):
            raise argparse.ArgumentTypeError("must be above 0")
        return value
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--board", required=True, choices=["square8", "hex8"])
    parser.add_argument("--games", required=True, type=_above_zero(int), help="Play at most this many games")
    parser.add_argument("--cpu-seconds", required=True, type=_above_zero(float),
                        help="Stop after this much CPU time; a game that is not over is thrown away")
    parser.add_argument("--seed", required=True, type=int, help="Stored with each game")
    parser.add_argument("--output", required=True, type=Path, help="A new database")
    parser.add_argument("--think-ms", type=_above_zero(int), default=DEFAULT_THINK_MS, help="Time per turn")
    parser.add_argument("--opening-turns", type=_above_zero(int), default=OPENING_TURNS,
                        help="Random turns at the start, both players together")
    args = parser.parse_args(argv)
    try:
        counts = run(BoardType(args.board), args.games, args.cpu_seconds, args.seed, args.output,
                     args.think_ms, args.opening_turns)
    except (FileExistsError, RuntimeError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
