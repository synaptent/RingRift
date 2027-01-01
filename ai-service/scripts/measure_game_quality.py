#!/usr/bin/env python3
"""Measure what games can teach: are they usable, are the turns sensible, are the games different?

    python scripts/measure_game_quality.py games --db new.db --board hex8 --started 40 --cpu-seconds 400 --output games.json
    python scripts/measure_game_quality.py positions --file positions.jsonl --board hex8 --player whole-turn \\
        --cpu-seconds 300 --output positions.json

Two players, square8 and hex8. Needs the compiled turn search (app/ai/native/build.py), which is the judge.

"games" reads a closed database and changes nothing. For every turn it asks two questions:

- Win: could the player win within this turn? Then it should.
- Danger: no win, but at one of its steps some moves let the opponent win in its next turn however
  the turn goes on, and other moves don't. Then the player should end the turn without that chance.
  Every step with a choice is judged, so a danger counts in the same way if the player avoids it.

Turns with a move drawn at random on purpose (opening, exploration) say nothing about the player and
aren't counted. A game that doesn't say how its moves were chosen is a problem and isn't measured.
A turn that the judge can't settle in time is "unknown". It never helps to reach a mark: if only unknown
turns keep a player below it, the mark is "undecided".

"positions" lets a player play one turn from each position of a file, with the same two questions.
The file has a JSON object in each line: "board", "kind" ("win", or "pre" for danger), "player", "state".
"random-guarded" takes wins and avoids immediate losses, but otherwise plays at random.
"gumbel" plays without the random moves that generate_gumbel_selfplay.py adds.
With --most-cpu-per-decision or --most-clock-per-decision the run stops after a few decisions, without a
result file, if the player is slower than that.

The marks were fixed before the first game was measured. With too few cases a mark is "undecided",
which isn't a pass.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import sqlite3
import sys
import time
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ai import (
    fast_turn_search as fts,
    turn_guard,
    turn_tactics,
)
from app.ai.inference_evidence import observe_search
from app.ai.turn_tactics import _moves_for
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameState, GameStatus
from app.training.replay_filter import stored_game_problem, with_right_board_size
from app.utils.program_version import program_version
from app.utils.victory_type import derive_victory_type

if TYPE_CHECKING:
    from collections.abc import Callable

    from app.models import Move

# The marks
LEAST_WINS_TAKEN = 0.95
MOST_LOSSES_HANDED = 0.05
LEAST_CASES = 40  # Turns of each kind
MOST_IN_ONE_POSITION = 0.05  # Share of the games that reach the same position
TURNS_AFTER_OPENING = 4
MOST_WINS_OF_A_SEAT = 0.80
LEAST_GAMES = 20  # For the marks on variety and seats

DECISIONS_TIMED = 10  # So many decisions are timed before a player is found too slow

PLAYERS = ("random", "random-guarded", "whole-turn", "gumbel")
CAPTURES = {"overtaking_capture", "continue_capture_segment", "chain_capture"}
LINES = {"process_line", "choose_line_option", "choose_line_reward"}
ORIGINS = {"search", "drawn", "random", "fallback", "forced"}  # Words of "move_origins"
TERRITORY = {"process_territory_region", "choose_territory_option"}


class OutOfTime(Exception):
    """The run has used its CPU time."""


class JudgeFailed(RuntimeError):
    """The judge can't be used, or it contradicts the rules engine. Nothing it said counts."""


class TooSlow(RuntimeError):
    """The player needs more time for a decision than the caller can give it."""


class Speed:
    """The time a player needs for a decision, without the first one of each seat, which also sets things up."""

    def __init__(self, most_cpu: float | None = None, most_clock: float | None = None) -> None:
        self.most_cpu, self.most_clock = most_cpu, most_clock
        self.decisions, self.cpu, self.clock = 0, 0.0, 0.0
        self.seats: set[int] = set()

    def add(self, seat: int, cpu: float, clock: float) -> None:
        if seat not in self.seats:
            self.seats.add(seat)
            return
        self.decisions, self.cpu, self.clock = self.decisions + 1, self.cpu + cpu, self.clock + clock
        if self.decisions != DECISIONS_TIMED:
            return
        for used, unit, most in (
            (self.cpu, "CPU-seconds", self.most_cpu), (self.clock, "seconds by the clock", self.most_clock),
        ):
            if most is not None and used > most * self.decisions:
                raise TooSlow(
                    f"Too slow after {self.decisions} timed decisions: one takes {used / self.decisions:.3g} {unit}, "
                    f"but only {most} fit"
                )

    def report(self) -> dict[str, float | int | None]:
        count = self.decisions
        return {
            "decisions_timed": count,
            "cpu_per_decision": round(self.cpu / count, 3) if count else None,
            "clock_per_decision": round(self.clock / count, 3) if count else None,
        }


class Judge:
    """The compiled turn search. Every answer may be None: unknown."""

    def __init__(self, cpu_seconds: float, check_seconds: float) -> None:
        if fts.get_core() is None:
            raise JudgeFailed("The compiled turn search is missing or switched off (app/ai/native/build.py)")
        self.start, self.cpu_seconds, self.check_seconds = time.process_time(), cpu_seconds, check_seconds

    def used(self) -> float:
        return time.process_time() - self.start

    def check(self) -> None:
        if self.used() >= self.cpu_seconds:
            raise OutOfTime
        if fts.get_core() is None:
            raise JudgeFailed("The turn search switched itself off: it differs from the rules engine")

    def can_win(self, state: GameState) -> bool | None:
        """Whether the player to move can win within this turn."""
        self.check()
        found = fts.search(state, state.current_player, time.time() + self.check_seconds, 2**62, True)
        return None if found is None else found[0]

    def steps(self, turn: Turn) -> list[Step]:
        """What the moves of each step of a turn without a win can still come to: SAFE, LOSES or OPEN (unknown).

        Steps with one legal move are left out. The list ends where the question is settled.
        """
        found = []
        for state in turn.states:
            self.check()
            if len(_moves_for(state)) < 2:
                continue
            judged = fts.judge_first_steps(state, state.current_player, self.check_seconds) or []
            step = Step(state, judged, {verdict for _, verdict in judged} or {fts.OPEN})
            if fts.WINS in step.verdicts:
                raise JudgeFailed("The judge sees a win in a turn in which it saw none")
            found.append(step)
            if {fts.SAFE, fts.LOSES} <= step.verdicts or step.verdicts == {fts.LOSES}:
                break
        return found

    # The same questions to the rules engine itself, as the whole-turn player uses the same compiled code

    def _slow(self) -> float:
        self.check()
        if turn_tactics.USE_FAST_SEARCH:
            raise JudgeFailed("Unset RINGRIFT_FAST_TURN_TACTICS: the second check must not use the compiled search")
        return time.time() + self.check_seconds

    def slow_can_win(self, state: GameState) -> bool | None:
        return turn_tactics._search_turn(state, state.current_player, self._slow(), 2**62, ordered=True)[0]

    def slow_loses(self, state: GameState, move: Move) -> bool | None:
        """Whether the opponent can win in its next turn however the turn goes on after ``move``."""
        return turn_tactics.turn_end_verdict(
            _apply(state, move), state.current_player, self._slow(), 2**62, completions=2**62
        )


@dataclass
class Turn:
    """One turn of a stored game."""

    states: list[GameState]  # Before each of its steps
    first_step: int
    origins: set[str] = field(default_factory=set)
    win: bool | None = None  # Whether the player could win in it

    @property
    def state(self) -> GameState:
        """The position at its start."""
        return self.states[0]


@dataclass
class Step:
    """What the judge says about a step with more than one legal move."""

    state: GameState
    judged: list[tuple[Move, int]]
    verdicts: set[int]


def danger(answers: list[set[int]], lost: bool | None) -> tuple[bool, bool | None]:
    """Whether a turn counts as a danger, and whether the player avoided it (None: unknown).

    ``answers`` are the verdicts of ``Judge.steps``. ``lost``: the opponent could win right after the turn.
    """
    last = answers[-1] if answers else set()
    if (
        (last == {fts.LOSES} and lost is False)
        or (last == {fts.SAFE} and lost)
        or answers[-2:] == [{fts.SAFE}, {fts.LOSES}]
    ):
        raise JudgeFailed("The judge contradicts itself about a danger")
    seen = set().union(*answers)
    if fts.OPEN not in seen and not {fts.SAFE, fts.LOSES} <= last:
        return False, None  # Never a danger, or lost whatever the player does
    if lost is None:
        return True, None
    # A turn that ends lost although a step was safe holds a danger, also where an answer is missing,
    # and so does a turn that ends well although a move at one of its steps loses.
    if lost:
        return True, False if fts.SAFE in seen else None
    return True, True if fts.LOSES in seen else None


@dataclass
class Cases:
    """Answers to one question."""

    right: int = 0
    wrong: int = 0
    unknown: int = 0

    def add(self, right: bool | None) -> None:
        if right is None:
            self.unknown += 1
        elif right:
            self.right += 1
        else:
            self.wrong += 1

    @property
    def total(self) -> int:
        return self.right + self.wrong + self.unknown

    def mark(self, least: float) -> str:
        passed = self.right >= least * self.total
        only_unknown = not passed and self.right >= least * (self.right + self.wrong)
        return _mark(self.total >= LEAST_CASES and not only_unknown, passed)

    def report(self) -> dict[str, Any]:
        return {
            "cases": self.total, "right": self.right, "wrong": self.wrong, "unknown": self.unknown,
            "share_right": round(self.right / self.total, 3) if self.total else None,  # Unknown counts as wrong
        }


def _mark(decided: bool, passed: bool) -> str:
    return "undecided" if not decided else "passed" if passed else "failed"


def _apply(state: GameState, move: Move) -> GameState:
    # As in the replay: the engine takes no step by itself that would be missing in the record.
    return GameEngine.apply_move(state, move, trace_mode=True)


def _symmetries(board: BoardType) -> list[Callable[[tuple[int, ...]], tuple[int, ...]]]:
    """The ways to turn and mirror the board: 8 for a square, 12 for a hexagon."""
    if board == BoardType.SQUARE8:
        def turn(cell):
            return 7 - cell[1], cell[0]
        turns = 4
    else:
        def turn(cell):
            return -cell[2], -cell[0], -cell[1]
        turns = 6

    def symmetry(count: int, mirror: bool):
        def apply(cell):
            for _ in range(count):
                cell = turn(cell)
            return (cell[1], cell[0], *cell[2:]) if mirror else cell
        return apply

    return [symmetry(count, mirror) for count in range(turns) for mirror in (False, True)]


def position_key(state: GameState) -> str:
    """The same text for positions that are equal, or equal after turning or mirroring the board."""
    board = state.board

    def cell(key: str) -> tuple[int, ...]:
        return tuple(int(number) for number in key.split(","))

    pieces = [(cell(key), "stack", tuple(stack.rings)) for key, stack in board.stacks.items()]
    pieces += [(cell(key), "marker", (marker.player,)) for key, marker in board.markers.items()]
    pieces += [(cell(key), "territory", (owner,)) for key, owner in board.collapsed_spaces.items()]
    seen = min(
        sorted((symmetry(at), kind, content) for at, kind, content in pieces) for symmetry in _symmetries(board.type)
    )
    rings = [(player.rings_in_hand, player.eliminated_rings) for player in state.players]
    text = repr((seen, rings, state.current_player, state.current_phase.value, state.winner))
    return hashlib.sha256(text.encode()).hexdigest()


def split_turns(first: GameState, moves: list[Move], origins: list[str] | None) -> tuple[list[Turn], GameState]:
    """The turns of a game that passed the replay check, and its last position."""
    turns: list[Turn] = []
    state = first
    for step, move in enumerate(moves):
        if not turns or turns[-1].states[-1].current_player != state.current_player:
            turns.append(Turn([], step))
        turns[-1].states.append(state)
        if origins:
            turns[-1].origins.add(origins[step])
        state = _apply(state, move)
    return turns, state


class GamesReport:
    """Adds up the measurements of all games."""

    def __init__(self, judge: Judge) -> None:
        self.judge = judge
        self.wins, self.dangers, self.quiet = Cases(), Cases(), 0
        self.left_out_turns = 0
        self.games: Counter[str] = Counter()
        self.positions: Counter[str] = Counter()
        self.seats: Counter[int] = Counter()
        self.endings: Counter[str] = Counter()
        self.steps: Counter[str] = Counter()
        self.origins: Counter[str] = Counter()
        self.searches: Counter[str] = Counter()
        self.lengths: list[int] = []
        self.decided_early = 0
        self.judged_turns: list[Turn] = []
        self.judged_steps: list[Step] = []

    def add(self, first: GameState, moves: list[Move], about: dict[str, Any]) -> None:
        """Measure one game. It counts only if this returns, so a run that stops leaves no half game."""
        # Without this, random moves would be taken for mistakes of the player
        origins = about.get("move_origins")
        if origins is None and about.get("move_selection", "unknown") == "unknown":
            raise ValueError("the game doesn't say how its moves were chosen")
        if origins is not None and (len(origins) != len(moves) or not set(origins) <= ORIGINS):
            raise ValueError("the origins of the moves are incomplete or unknown")
        turns, last = split_turns(first, moves, origins)
        settings = about.get("selection_settings") or {}
        opening = about.get("random_opening_moves") or settings.get("random_opening_moves") or 0
        for turn in turns:
            turn.win = self.judge.can_win(turn.state)

        wins, dangers, judged_steps, quiet, left_out = [], [], [], 0, 0
        free = [index for index, turn in enumerate(turns) if turn.first_step >= opening]
        decided = False
        for index in free:
            turn, player = turns[index], turns[index].state.current_player
            is_last = index + 1 == len(turns)
            if index == free[0] and turn.win:
                decided = True
            if "random" in turn.origins:
                left_out += 1
                continue
            won = is_last and last.winner == player
            if turn.win is not False:
                wins.append(True if won else None if turn.win is None else False)
                continue
            if won:
                raise JudgeFailed("A game was won in a turn in which the judge sees no win")
            # The opponent's chance is that of the next turn, which is already known
            lost = last.winner not in (None, player) if is_last else turns[index + 1].win
            steps = self.judge.steps(turn)
            is_danger, avoided = danger([step.verdicts for step in steps], lost)
            judged_steps += steps
            if index == free[0] and (steps[0].verdicts == {fts.LOSES} if steps else lost):
                decided = True
            if is_danger:
                dangers.append(avoided)
            else:
                quiet += 1

        for answer in wins:
            self.wins.add(answer)
        for answer in dangers:
            self.dangers.add(answer)
        self.quiet += quiet
        self.left_out_turns += left_out + len(turns) - len(free)
        self.decided_early += decided
        keys = [position_key(turn.state) for turn in turns] + [position_key(last)]
        self.games[hashlib.sha256("".join(keys).encode()).hexdigest()] += 1
        if free and free[0] + TURNS_AFTER_OPENING < len(keys):
            self.positions[keys[free[0] + TURNS_AFTER_OPENING]] += 1
        self.seats[last.winner or 0] += 1
        self.endings[derive_victory_type(last)[0]] += 1
        self.lengths.append(len(turns))
        self.origins.update(origins or ["not stored"] * len(moves))
        # What is found holds for players that search as much as this one
        for name, size in (
            ("simulation_budget", about.get("simulation_budget")),
            ("think_time_ms", (about.get("player_settings") or {}).get("think_time_ms")),
        ):
            if size is not None:
                self.searches[f"{name} {size}"] += 1
        for move in moves:
            kind = move.type.value
            self.steps["captures"] += kind in CAPTURES
            self.steps["lines"] += kind in LINES
            self.steps["territory claims"] += kind in TERRITORY
        self.judged_turns += [turns[index] for index in free if turns[index].win is not None]
        self.judged_steps += judged_steps

    def recheck(self, count: int, rng: random.Random) -> dict[str, dict[str, int]]:
        """Ask the rules engine the same for up to ``count`` turns, ``count`` safe moves and ``count`` losing ones."""
        def some(among: list) -> list:
            return rng.sample(among, min(count, len(among)))

        def compare(answers: list[tuple[bool | None, bool]]) -> dict[str, int]:
            result = Counter(
                "unknown" if answer is None else "same" if answer == expected else "different"
                for answer, expected in answers
            )
            return {name: result[name] for name in ("same", "different", "unknown")}

        def moves(verdict: int) -> dict[str, int]:
            answers = []
            for step in some([step for step in self.judged_steps if verdict in step.verdicts]):
                move = rng.choice([move for move, found in step.judged if found == verdict])
                answers.append((self.judge.slow_loses(step.state, move), verdict == fts.LOSES))
            return compare(answers)

        return {
            "win in this turn": compare([
                (self.judge.slow_can_win(turn.state), turn.win) for turn in some(self.judged_turns)
            ]),
            "safe moves": moves(fts.SAFE),
            "losing moves": moves(fts.LOSES),
        }

    def report(self) -> dict[str, Any]:
        games = len(self.lengths)
        repeats = sum(count - 1 for count in self.games.values())
        most_common = max(self.positions.values(), default=0)
        best_seat = max((count for seat, count in self.seats.items() if seat), default=0)
        enough = games >= LEAST_GAMES
        return {
            "wins_taken": self.wins.report(),
            "dangers_avoided": self.dangers.report(),
            "turns_without_a_question": self.quiet,
            "turns_left_out_as_random": self.left_out_turns,
            "repeated_games": repeats,
            "games_in_the_most_common_position": most_common,
            "wins_by_seat": {str(seat): count for seat, count in sorted(self.seats.items())},
            "endings": dict(self.endings.most_common()),
            "turns_per_game": {
                "least": min(self.lengths), "average": round(sum(self.lengths) / games, 1), "most": max(self.lengths),
            } if games else None,
            "steps": dict(self.steps),
            "move_origins": dict(self.origins.most_common()),
            "search_size": dict(self.searches),  # As asked for: on a graphics card Gumbel never tries fewer than 64
            "decided_after_the_opening": self.decided_early,
            "marks": {
                "takes wins": self.wins.mark(LEAST_WINS_TAKEN),
                "avoids losses": self.dangers.mark(1 - MOST_LOSSES_HANDED),
                # One repeat is enough to fail, however few games there are
                "no repeated game": _mark(enough or repeats > 0, repeats == 0),
                "different positions": _mark(enough, most_common <= MOST_IN_ONE_POSITION * games),
                "both seats win": _mark(enough, best_seat <= MOST_WINS_OF_A_SEAT * games),
            },
        }


def measure_games(
    database: Path, board: BoardType, started: int, cpu_seconds: float, check_seconds: float,
    recheck: int = 0, game_file: Path | None = None,
) -> dict[str, Any]:
    """Measure every game of a database, also those that the training export would leave out."""
    judge = Judge(cpu_seconds, check_seconds)
    measured, problems, stopped = GamesReport(judge), Counter(), None
    connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        ids = [row[0] for row in connection.execute("SELECT game_id FROM games ORDER BY game_id")]
    finally:
        connection.close()
    if len(ids) > started:
        raise RuntimeError(f"{len(ids)} games stored, but only {started} started")
    rechecked = None
    with contextlib.closing(GameReplayDB(str(database), read_only_snapshot=True)) as games:
        try:
            for game_id in ids:
                judge.check()
                row = games.get_game_metadata(game_id)
                try:
                    first, moves = games.get_initial_state(game_id, allow_default=False), games.get_moves(game_id)
                except (ValueError, TypeError, KeyError, OSError, EOFError, zlib.error):
                    problems["unreadable"] += 1
                    continue
                if first is None:
                    problems["no first position"] += 1
                    continue
                first = with_right_board_size(first)
                if first.board.type != board or len(first.players) != 2:
                    raise RuntimeError(f"Game {game_id} isn't a two-player game on {board.value}")
                problem = stored_game_problem(database, game_id, first, moves)
                if problem is not None:
                    problems[problem] += 1
                    continue
                try:
                    measured.add(first, moves, json.loads(row["metadata_json"] or "{}"))
                except ValueError as error:
                    problems[f"unreadable marks: {error}"] += 1
            if recheck:
                rechecked = measured.recheck(recheck, random.Random(0))
        except OutOfTime:
            stopped = "CPU limit"

    usable = len(measured.lengths)
    in_file = None
    if game_file is not None:
        with game_file.open(encoding="utf-8") as lines:
            in_file = sum(1 for line in lines if line.strip())
    report = {
        "games_started": started, "games_in_file": in_file, "games_in_database": len(ids),
        "games_usable": usable, "problems": dict(problems), **measured.report(),
        "rechecked_by_the_rules_engine": rechecked,
    }
    report["marks"]["all games usable"] = _mark(stopped is None or bool(problems) or usable == started, usable == started)
    asked = [answers for answers in (rechecked or {}).values() if sum(answers.values())]
    different = any(answers["different"] for answers in asked)
    # A question that never got an answer from the rules engine leaves the mark undecided
    settled = bool(asked) and all(answers["same"] + answers["different"] for answers in asked)
    report["marks"]["judge agrees with the rules engine"] = _mark(settled or different, not different)
    return report | {"cpu_seconds": round(judge.used(), 1), "stopped": stopped}


def make_player(name: str, number: int, board: BoardType, options: argparse.Namespace, seed: int) -> Any:
    """The player ``name`` with the settings its games are made with."""
    if name == "whole-turn":
        from app.ai.turn_race import TurnRaceAI

        return TurnRaceAI(number, AIConfig(difficulty=9, think_time=options.think_ms, rng_seed=seed))
    if name == "gumbel":
        from scripts.generate_gumbel_selfplay import GumbelSelfplayConfig, create_gumbel_ai

        if options.network is None or not options.network.is_file():
            raise RuntimeError("Give the network file of the Gumbel player with --network")
        player = create_gumbel_ai(number, board, GumbelSelfplayConfig(
            board_type=board.value, num_players=2, simulation_budget=options.simulations,
            nn_model_id=str(options.network), model_version=options.model_version, use_gpu_tree=not options.no_gpu_tree,
        ))
        player.reset_for_new_game(rng_seed=seed)
        loaded = getattr(player.neural_net, "loaded_checkpoint_path", None)
        if loaded is None or Path(loaded).resolve() != options.network.resolve():
            raise RuntimeError(f"The Gumbel player loaded {loaded} instead of {options.network}")
        return player
    from app.ai.random_ai import RandomAI

    guard = "full" if name == "random-guarded" else None
    return RandomAI(number, AIConfig(difficulty=1, rng_seed=seed, turn_guard=guard))


def play_turn(player: Any, state: GameState, judge: Judge, speed: Speed) -> GameState:
    """Let the player finish its turn. Steps without a choice are played for it."""
    number, thoughts = state.current_player, getattr(player, "thoughts", [])
    earlier = len(thoughts)
    while state.game_status == GameStatus.ACTIVE and state.current_player == number:
        judge.check()
        moves = _moves_for(state)
        cpu, clock = time.process_time(), time.perf_counter()
        with observe_search() as evidence:
            move = moves[0] if len(moves) == 1 else turn_guard.select_move(player, state)
        if len(moves) > 1:
            speed.add(number, time.process_time() - cpu, time.perf_counter() - clock)
        # Then another player or a rule of thumb has answered
        if evidence.failure or any("fallback" in thought for thought in thoughts[earlier:]):
            raise ValueError(f"the search failed: {evidence.failure or 'position not covered'}")
        keys = [fts.move_key(state.board.type, legal) for legal in moves]
        if move is None or fts.move_key(state.board.type, move) not in keys:
            raise ValueError(f"no legal move: {move}")
        state = _apply(state, moves[keys.index(fts.move_key(state.board.type, move))])
    return state


def measure_positions(
    path: Path, board: BoardType, name: str, options: argparse.Namespace,
    cpu_seconds: float, check_seconds: float,
) -> dict[str, Any]:
    """Let a player play one turn from every "win" and "pre" position of the board."""
    judge = Judge(cpu_seconds, check_seconds)
    speed = Speed(options.most_cpu_per_decision, options.most_clock_per_decision)
    content = path.read_bytes()
    rows = [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if row["board"] == board.value and row["kind"] in ("win", "pre")]
    if not rows:
        raise RuntimeError(f"{path} has no positions for {board.value}")
    cases, faults, stopped = {"win": Cases(), "pre": Cases()}, Counter(), None
    players: dict[int, Any] = {}
    wall = time.time()
    try:
        for index, row in enumerate(rows):
            state, number = GameState.model_validate(row["state"]), row["player"]
            if state.current_player != number or judge.can_win(state) is not (row["kind"] == "win"):
                raise JudgeFailed(f"Position {index} isn't what the file says, or the judge had too little time")
            if number not in players:
                players[number] = make_player(name, number, board, options, options.seed + number)
            try:
                after = play_turn(players[number], state, judge, speed)
            except (OutOfTime, JudgeFailed, TooSlow):
                raise
            except Exception as error:  # noqa: BLE001 - a player that breaks down has not solved the position
                faults[f"{type(error).__name__}: {error}"[:200]] += 1
                cases[row["kind"]].add(False)
                continue
            if after.game_status != GameStatus.ACTIVE:
                right = after.winner == number
            elif row["kind"] == "win":
                right = False
            else:
                lost = judge.can_win(after)
                right = None if lost is None else not lost
            cases[row["kind"]].add(right)
    except OutOfTime:
        stopped = "CPU limit"
    return {
        "player": name, "positions_sha256": hashlib.sha256(content).hexdigest(), "positions": len(rows),
        "wins_taken": cases["win"].report(), "dangers_avoided": cases["pre"].report(), "faults": dict(faults),
        **speed.report(), "cpu_seconds": round(judge.used(), 1), "wall_seconds": round(time.time() - wall, 1), "stopped": stopped,
    }


def _above_zero(kind):
    def number(text: str):
        value = kind(text)
        if not 0 < value < float("inf"):
            raise argparse.ArgumentTypeError("must be above 0")
        return value
    return number


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    games = commands.add_parser("games", help="Measure the games of a database")
    games.add_argument("--db", required=True, type=Path, help="A closed database. It is only read")
    games.add_argument("--started", required=True, type=_above_zero(int), help="Games started, also those not saved")
    games.add_argument("--game-file", type=Path, help="The file with one game in each line, to compare the counts")
    games.add_argument("--recheck", type=int, default=0, help="So many turns, safe moves and losing moves to check again with the slower rules engine")
    positions = commands.add_parser("positions", help="Let a player play one turn from each fixed position")
    positions.add_argument("--file", required=True, type=Path)
    positions.add_argument("--player", required=True, choices=PLAYERS)
    positions.add_argument("--seed", type=int, default=1)
    positions.add_argument("--think-ms", type=_above_zero(int), default=1000, help="whole-turn: time for a turn")
    positions.add_argument("--network", type=Path, help="gumbel: its network file")
    positions.add_argument("--simulations", type=_above_zero(int), default=150, help="gumbel: size of the search")
    positions.add_argument("--model-version", default="v2", help="gumbel: architecture of the network")
    positions.add_argument("--no-gpu-tree", action="store_true", help="gumbel: search on the processor")
    for unit, name in (("cpu", "CPU-seconds"), ("clock", "seconds by the clock")):
        positions.add_argument(f"--most-{unit}-per-decision", type=_above_zero(float),
                               help=f"Stop if a decision takes more {name} than this")
    for command in (games, positions):
        command.add_argument("--board", required=True, choices=["square8", "hex8"])
        command.add_argument("--cpu-seconds", required=True, type=_above_zero(float), help="Stop after this much CPU time")
        command.add_argument("--check-seconds", type=_above_zero(float), default=10.0,
                             help="Time for each question to the judge, then the answer is unknown")
        command.add_argument("--output", required=True, type=Path, help="A new file for the result")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        if args.output.exists():
            raise RuntimeError(f"{args.output} exists; give a new file")
        board = BoardType(args.board)
        if args.command == "games":
            report = measure_games(
                args.db, board, args.started, args.cpu_seconds, args.check_seconds, args.recheck, args.game_file
            )
        else:
            report = measure_positions(args.file, board, args.player, args, args.cpu_seconds, args.check_seconds)
    except (RuntimeError, ValueError, OSError, sqlite3.Error) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    text = json.dumps({"settings": settings, **program_version(), **report}, indent=2)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(text + "\n")
    print(text)
    return 0 if report["stopped"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
