#!/usr/bin/env python3
"""Let the whole-turn player (app/ai/turn_race.py) play itself and store the games.

    python scripts/run_whole_turn_selfplay.py --board hex8 --games 10 --cpu-seconds 200 --seed 1 --output new.db

Two players, square8 and hex8. Started by hand only: no queue and no other program starts it.
Needs the compiled turn search (app/ai/native/build.py).

Each game begins with a few random turns, drawn from the seed. After them the whole-turn player
chooses every move. Its search stops by time, so the same seed gives the same openings, but not
always the same games.

A game is stored only if it was played to its end, if the search covered every position, and if it
passes the replay check of the training export. A game that fails that check stops the run. The last
line of the output counts every game that was started, and says why games were discarded.

The export doesn't read "move_origins" yet: it would teach the random opening as good play. Don't
train on these games before it does.
"""

from __future__ import annotations

import argparse
import contextlib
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
from app.ai.native.build import source_hash
from app.ai.turn_race import DEFAULT_THINK_MS, WEIGHTS, TurnRaceAI
from app.ai.turn_tactics import _moves_for
from app.config.thresholds import RECORDING_MAX_MOVES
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
PLAYER = "whole_turn"
OPENING_TURNS = 4


class OutOfTime(Exception):
    """The run has used its CPU time."""


class NotCovered(Exception):
    """The whole-turn search has no answer, and another player would have to choose the move."""


class TooLong(Exception):
    """The database writer would refuse the game."""


class DoesNotReplay(Exception):
    """The replay check of the training export found a problem."""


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


def first_position(board: BoardType, game_id: str, game_seed: int) -> GameState:
    state = create_initial_state(board, 2)
    # Without the difficulty 10 that every new position names. No level plays here.
    players = [player.model_copy(update={"ai_difficulty": None}) for player in state.players]
    return state.model_copy(update={"id": game_id, "rng_seed": game_seed, "players": players})


def random_opening(
    first: GameState, turns: int, rng: random.Random, limit: CpuLimit
) -> tuple[GameState, list[Move], list[str]]:
    """Play random turns, again from the start if they end the game. Return the origin of each step too."""
    while True:
        state, moves, origins = first, [], []
        for _ in range(turns):
            player = state.current_player
            while state.game_status == GameStatus.ACTIVE and state.current_player == player:
                limit.check()
                choices = _moves_for(state)
                moves.append(rng.choice(choices))
                origins.append("random" if len(choices) > 1 else "forced")
                state = _apply(state, moves[-1])
        if state.game_status == GameStatus.ACTIVE:
            return state, moves, origins


def play_game(
    first: GameState, game_seed: int, opening_turns: int, think_ms: int, limit: CpuLimit
) -> tuple[GameState, list[Move], dict]:
    """Play one game. Return its last position, all its steps and what to store about it."""
    rng = random.Random(game_seed)
    state, moves, origins = random_opening(first, opening_turns, rng, limit)
    opening_moves = len(moves)
    players = {
        number: TurnRaceAI(number, AIConfig(difficulty=9, think_time=think_ms, rng_seed=rng.getrandbits(31)))
        for number in (1, 2)
    }
    values = []
    while state.game_status == GameStatus.ACTIVE:
        limit.check()
        if len(moves) >= RECORDING_MAX_MOVES:
            raise TooLong
        player = players[state.current_player]
        searches = len(player.thoughts)
        move = player.select_move(state)
        found = player.thoughts[searches:]
        if move is None or any("fallback" in thought for thought in found):
            raise NotCovered
        values += [[len(moves), thought["value"], thought["exact"], thought["expansions"]] for thought in found]
        origins.append("search" if len(_moves_for(state)) > 1 else "forced")
        moves.append(move)
        state = _apply(state, move)
    return state, moves, {
        "move_selection": MOVE_SELECTION,
        # One word for each step: "random" (drawn in the opening), "search" (chosen by the
        # player), or "forced" (an automatic step, or the only legal one)
        "move_origins": origins,
        # As in the replies of the service. The writer would say "heuristic".
        "player_1_ai_type": PLAYER,
        "player_2_ai_type": PLAYER,
        # With "git_commit" and the speed of the computer, all that sets the strength of the player
        "player_settings": {
            "player": "turn_race",
            "think_time_ms": think_ms,
            "weights": list(WEIGHTS[first.board.type]),
            "search_options": {},  # Those of TurnRaceAI: none, so its defaults
            "compiled_search": source_hash(),  # Of turn_search.cpp; a library built from another file isn't used
        },
        "opening_turns": opening_turns,
        "random_opening_moves": opening_moves,  # Steps of the opening, automatic ones too
        # [step, value in log-odds for the player to move, whether it is exact, positions expanded]
        "turn_values": values,
        "termination_reason": derive_victory_type(state)[0],
    }


def run(
    board: BoardType, games: int, cpu_seconds: float, seed: int, output: Path,
    think_ms: int = DEFAULT_THINK_MS, opening_turns: int = OPENING_TURNS,
) -> dict:
    """Play up to ``games`` games into a new database. Return the counts, with "stopped" if a fault ended the run."""
    if output.exists():
        raise FileExistsError(f"{output} exists; give a new file")
    if fts.get_core() is None:
        raise RuntimeError("The compiled turn search is missing or switched off (app/ai/native/build.py)")
    if (create_initial_state(board, 2).rules_options or {}).get("swapRuleEnabled"):
        raise RuntimeError("The swap rule is on (RINGRIFT_TRAINING_ENABLE_SWAP_RULE), but the search never decides a swap")
    limit = CpuLimit(cpu_seconds)
    started, saved, discarded, stopped = 0, 0, Counter(), None
    with contextlib.closing(GameReplayDB(str(output))) as database:
        while started < games and stopped is None and limit.used() < cpu_seconds:
            index, started = started, started + 1
            game_id = str(uuid.uuid4())
            game_seed = random.Random(f"{seed}:{index}").getrandbits(31)
            first = first_position(board, game_id, game_seed)
            try:
                last, moves, about = play_game(first, game_seed, opening_turns, think_ms, limit)
                problem = replay_problem(first, moves, last.winner)
                if problem is not None:
                    raise DoesNotReplay(problem)
            except OutOfTime:
                discarded["CPU limit"] += 1
            except TooLong:
                discarded[f"not over after {RECORDING_MAX_MOVES} steps"] += 1
            except NotCovered:
                discarded["position not covered"] += 1
                if fts.get_core() is None:
                    stopped = "the turn search switched itself off: it differs from the rules engine"
            except DoesNotReplay as error:
                discarded["failed replay check"] += 1
                stopped = f"game {index} of seed {seed} does not replay: {error}"
            else:
                about |= {"source": SOURCE, "seed": seed, "game_index": index, **program_version()}
                # The writer has a check of its own. It refuses, for example, games of less than 5 steps.
                if record_completed_game(
                    database, first, last, moves, metadata=about, game_id=game_id, store_history_entries=False
                ):
                    saved += 1
                else:
                    discarded["refused by the writer"] += 1
    counts = {"started": started, "saved": saved, "discarded": dict(discarded), "cpu_seconds": round(limit.used(), 1)}
    return counts if stopped is None else counts | {"stopped": stopped}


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
    parser.add_argument("--games", required=True, type=_above_zero(int), help="Start at most this many games")
    parser.add_argument("--cpu-seconds", required=True, type=_above_zero(float),
                        help="Stop after this much CPU time; a game that is not over is thrown away")
    parser.add_argument("--seed", required=True, type=int, help="Stored with each game")
    parser.add_argument("--output", required=True, type=Path,
                        help="A new database. Keep it out of the data folders until its games are approved: "
                             "other programs pick up every database there")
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
    return 1 if "stopped" in counts else 0


if __name__ == "__main__":
    raise SystemExit(main())
