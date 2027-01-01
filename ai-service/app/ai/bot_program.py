"""A player that is a program of its own: it reads a position and answers with a whole turn.

The strongest bots of the rule studies are such programs (a tree search and six
styles of play). One run plays one turn: the program gets a line

    P1 a1:12,c3:1 b2 - - - 22,23 0,0 | 0,0

(player to move, stacks with their rings from the bottom, markers and land of
each player, rings in hand, rings removed | points) and answers with the
position after the turn, the points and the steps, as in
"... | 0,2 | place c3 x1 ; move c3-c5 ; cap c5xc6-c7". Columns are letters and rows
count from 1; on hex8 both are the axial coordinates moved by four.

The steps are looked up among the moves GameEngine allows, so a program cannot
make an illegal move. A turn that is not found, a program that fails or takes
too long, and settings it was not made for leave the move to the caller, as
with TurnRaceAI. A program sees no history: it does not know how many turns
the other player has been without a real move, except in games that count
these (rulesOptions.realMoves), where the line ends with "| real 1 2 3":
player 1 was the last without a real move (3: both were), and only player 2
has made any, on their last three turns. Where a stack may leave a ring behind
(rulesOptions.leaveRing), the line then ends with "| leave either" or "| leave
jumps", and a step can be "move c3-c5 leaves top" or "cap c5xc6-c7 leaves bottom".
"""

from __future__ import annotations

import subprocess
import time
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

from ..config.ladder_config import LadderTierConfig
from ..models import AIConfig, BoardType, GamePhase, GameState, GameStatus, Move
from ..rules.multiplier_scoring import points_of
from ..rules.real_moves import counts_real_moves
from ..utils.paths import MODELS_DIR
from . import fast_turn_search as fts
from .easy_turn import EASY, EasyTurnAI
from .turn_budget import active_deadline, check_search_cancelled, search_cancelled
from .turn_race import DEFAULT_THINK_MS, TurnRaceAI, _encode, logger, position
from .turn_tactics import _moves_for

_SHIFT = {BoardType.SQUARE8: 0, BoardType.HEX8: 4}
_BOTS = Path(__file__).resolve().parent / "native" / "bots"  # built by native/build_bots.py
# Name in the programs, and the points to win for each ``rulesOptions.leaveRing`` they play there. The judgement of
# the tree program was fitted to the games without it; its weights file for the others is a copy (native/bots/weights).
_BOARD = {BoardType.SQUARE8: ("s8", {None: 48, "either": 72}), BoardType.HEX8: ("h4", {None: 60, "jumps": 96})}
# Numbers of the styles in styles.cpp: balanced, low risk, builder, breaker, camper, lander.
STYLES = (0, 1, 5, 6, 12, 14)
BOTS, BOARDS = ("tree", "tree_8", "tree_4", "greedy", "styles"), frozenset(_BOARD)
# The tree program: 30,000, 8 or 4 trial games a turn, or the best whole turn by its judgement alone.
_TREE_SETTINGS = {"tree": "w30000,0.3,2,8,4", "tree_8": "w8,0.3,2,8,4", "tree_4": "w4,0.3,2,8,4", "greedy": "h100"}
_MOST_TRIES = 5000  # positions looked at while the steps of one turn are looked up


class BotProgramAI(TurnRaceAI):
    """``command(seed)`` is the program with its arguments, ``rules`` the rules options it plays."""

    def __init__(
        self, player_number: int, config: AIConfig, *, command: Callable[[int], Sequence[str]], rules: dict,
        cwd: str | None = None, header: Callable[[int], str] | None = None,
    ) -> None:
        super().__init__(player_number, config)
        self.command, self.rules, self.cwd, self.header = command, rules, cwd, header

    def _needs_whole_turn(self, state: GameState, encoded: fts.RtState) -> bool:
        """At the start of a turn, also when the host played its empty steps: nothing to place, to move or to line up."""
        if state.current_phase in (GamePhase.RING_PLACEMENT, GamePhase.MOVEMENT):
            return state.current_phase == GamePhase.RING_PLACEMENT or encoded.must_move < 0
        for move in reversed(state.move_history):
            if move.player != state.current_player or move.type == "no_placement_action":
                return move.player == state.current_player
            if move.type not in ("no_movement_action", "no_line_action"):
                break
        return False

    def _new_plan(self, state: GameState, encoded: fts.RtState) -> list[tuple[tuple, tuple]]:
        options = state.rules_options or {}
        if not self._needs_whole_turn(state, encoded) or any(options.get(k) != v for k, v in self.rules.items()):
            raise fts.Unsupported
        started, seed = time.monotonic(), self.rng.getrandbits(31)
        text = (self.header(seed) if self.header else "") + position_line(state) + "\n"
        answer = self._run(list(self.command(seed)), text)
        try:
            after, points, steps = (part.strip() for part in answer.strip().split("\n")[-1].split("|"))
            plan = _Turn(state, after, points, steps).plan()
        except (ValueError, IndexError):
            plan = None
        if plan is None:
            logger.warning("Game %s: no turn of the rules fits the bot program's answer %r", state.id, answer[-300:])
            raise fts.Unsupported
        self.thoughts.append({"steps": len(plan), "seconds": round(time.monotonic() - started, 2)})
        return plan

    def _run(self, command: list[str], text: str | None) -> str:
        deadline = time.monotonic() + (self.config.think_time or DEFAULT_THINK_MS) / 1000
        if active_deadline() is not None:
            deadline = min(deadline, active_deadline())
        try:
            program = subprocess.Popen(command, cwd=self.cwd, text=True, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError as error:
            logger.warning("The bot program does not start: %r", error)
            raise fts.Unsupported from error
        with program:
            while True:
                try:
                    answer = program.communicate(text, timeout=0.05)[0]
                    break
                except subprocess.TimeoutExpired:
                    text = None  # it is on its way
                    if search_cancelled() or time.monotonic() >= deadline:
                        program.kill()
                        program.communicate()
                        check_search_cancelled()
                        logger.warning("The bot program found no turn in time")
                        raise fts.Unsupported from None
        if program.returncode:
            logger.warning("The bot program failed with code %d", program.returncode)
            raise fts.Unsupported
        return answer


def program_of(name: str) -> Path:
    """The file that plays the bot ``name``."""
    return _BOTS / ("_style_turn" if name == "styles" else "_tree")


def bot_player(name: str, player_number: int, config: AIConfig, state: GameState) -> BotProgramAI:
    """The bot ``name`` (one of ``BOTS``) for this game, at the settings it was measured with. A board it does not know: KeyError.

    Its strength is measured only in games where stacks leave just markers.
    """
    board, targets = _BOARD[state.board.type]
    ring = (state.rules_options or {}).get("leaveRing")
    if ring not in targets:
        ring = None  # other rules than its own, which it does not play
    target = targets[ring]
    seconds = (config.think_time or DEFAULT_THINK_MS) / 1000
    clock = str(0.6 * seconds)  # then it answers with the best turn it has; the rest is for a slow start and its last step
    if name in _TREE_SETTINGS:
        def command(seed: int) -> list[str]:
            return [str(program_of(name)), "turn", board, "2", "24", str(target), "3", _TREE_SETTINGS[name], str(seed), clock]
    elif name == "styles":  # one style for the whole game, drawn by its name
        busy = str(0.4 * seconds)  # processor time for its looks ahead, as in the games it was measured in
        style = STYLES[zlib.crc32(str(state.id).encode()) % len(STYLES)]

        def command(seed: int) -> list[str]:
            return [str(program_of(name)), board, str(target), str(style), "5", str(seed), busy, clock]
    else:
        raise ValueError(f"no bot program {name!r}")
    rules = {"scoring": "multiplier", "pointsTarget": target, "ringsPerPlayer": 24, "territoryClaim": "keep-a-stack",
             "leaveRing": ring, "leftRings": "safe" if ring else None}
    return BotProgramAI(player_number, config, command=command, rules=rules, cwd=str(_BOTS))


def takes_turn(tier: LadderTierConfig, state: GameState) -> bool:
    """Whether the whole-turn player of a level plays this turn. All steps of a turn, and a repeated request, get the same answer."""
    if tier.whole_turn_share >= 1:
        return True
    others = (m for m in reversed(state.move_history) if m.player != state.current_player)
    last = next(others, None)  # the step before this turn
    return zlib.crc32(f"{state.id}|{last and last.move_number}|{last and last.id}".encode()) % 1000 < 1000 * tier.whole_turn_share


def level_player(tier: LadderTierConfig, player_number: int, state: GameState) -> TurnRaceAI | None:
    """The whole-turn player of a level: its bot program or its search. None where the program knows no such board."""
    config = AIConfig(difficulty=tier.difficulty, think_time=tier.whole_turn_ms, randomness=0.0, num_players=2)
    if tier.whole_turn_bot in EASY:
        return EasyTurnAI(player_number, config, tier.whole_turn_bot)
    if tier.whole_turn_bot:
        return bot_player(tier.whole_turn_bot, player_number, config, state) if state.board.type in BOARDS else None
    nets = {state.board.type: MODELS_DIR / tier.whole_turn_net} if tier.whole_turn_net else None
    return TurnRaceAI(player_number, config, style=tier.whole_turn_style, net=nets)


def _cell(kind: BoardType, x: int, y: int) -> str:
    shift = _SHIFT[kind]
    return chr(ord("a") + x + shift) + str(y + 1 + shift)


def _board_text(state: GameState) -> str:
    board = state.board

    def name(key: str) -> str:
        x, y, *_ = key.split(",")
        return _cell(board.type, int(x), int(y))

    def cells(keys) -> str:
        return ",".join(sorted(map(name, keys))) or "-"

    stacks = ",".join(sorted(f"{name(k)}:{''.join(map(str, s.rings))}" for k, s in board.stacks.items())) or "-"
    markers = [cells(k for k, m in board.markers.items() if m.player == p) for p in (1, 2)]
    land = [cells(k for k, owner in board.collapsed_spaces.items() if owner == p) for p in (1, 2)]
    hand = ",".join(str(p.rings_in_hand) for p in state.players)
    removed = ",".join(str(p.eliminated_rings) for p in state.players)
    return " ".join([stacks, *markers, *land, hand, removed])


def _points_text(state: GameState) -> str:
    return ",".join(map(str, points_of(state)))


def position_line(state: GameState) -> str:
    line, count = f"P{state.current_player} {_board_text(state)} | {_points_text(state)}", state.real_moves
    if counts_real_moves(state):
        line += f" | real {sum(count.idle)} {count.solo} {count.solo_turns}" if count else " | real 0 0 0"
    ring = (state.rules_options or {}).get("leaveRing")
    return f"{line} | leave {ring}" if ring else line


def _sorted_cells(text: str) -> list[str]:
    """Hands and rings removed are the last two parts, in order of players; the others are lists in any order."""
    parts = text.split()
    return [",".join(sorted(p.split(","))) if i < 5 else p for i, p in enumerate(parts)]


class _Turn:
    """Looks up the steps of one answer among the moves of the rules."""

    def __init__(self, state: GameState, after: str, points: str, steps: str) -> None:
        who, board = after.split(" ", 1)
        self.state, self.points = state, points
        self.winner = int(who[1:]) if who[0] == "W" else None
        self.board = _sorted_cells(board)
        self.steps = [step.split() for step in steps.split(" ; ")]
        self.tries = 0
        self.stacks = [part.split(":") for part in self.board[0].split(",") if ":" in part]
        self.land = [set(cells.split(",")) for cells in self.board[3:5]]
        self.dead: set[tuple] = set()  # positions, with the steps still to come, that lead nowhere

    def plan(self) -> list[tuple[tuple, tuple]] | None:
        placed = self.state.current_phase != GamePhase.RING_PLACEMENT and self.steps[0] == ["skip"]
        return self._from(self.state, int(placed), [])

    def _ends_here(self, state: GameState) -> bool:
        if self.winner is not None:
            return state.game_status != GameStatus.ACTIVE and state.winner == self.winner
        # The rules may end a game for the last player where the program goes on: the same board and points count.
        return _sorted_cells(_board_text(state)) == self.board and _points_text(state) == self.points

    def _from(self, state: GameState, i: int, plan: list) -> list[tuple[tuple, tuple]] | None:
        from app.game_engine import GameEngine

        self.tries += 1
        if self.tries > _MOST_TRIES:
            return None
        if plan and (state.game_status != GameStatus.ACTIVE or state.current_phase == GamePhase.RING_PLACEMENT):
            return plan if self._ends_here(state) else None
        check_search_cancelled()
        here = (state.id, state.board.type, position(_encode(state)))
        # Claims can be made in many orders that meet in the same positions, and land taken is never given back.
        if (i, here) in self.dead or (self.winner is None and not self._can_still_fit(state)):
            return None
        for move in _moves_for(state):
            used = self._uses(move, self.steps[i] if i < len(self.steps) else [])
            if used is None:
                continue
            step = (here, fts.move_key(state.board.type, move))
            found = self._from(GameEngine.apply_move(state, move), i + used, [*plan, step])
            if found is not None:
                return found
        self.dead.add((i, here))
        return None

    def _can_still_fit(self, state: GameState) -> bool:
        """Land taken so far must be land in the answer; after the movement, stacks only lose rings (a recovery takes a buried one)."""
        kind, stacks = state.board.type, state.board.stacks

        def name(key: str) -> str:
            return _cell(kind, *map(int, key.split(",")[:2]))

        if any(name(key) not in self.land[owner - 1] for key, owner in state.board.collapsed_spaces.items()):
            return False
        if state.current_phase not in (GamePhase.LINE_PROCESSING, GamePhase.TERRITORY_PROCESSING):
            return True
        now = {name(key): iter("".join(map(str, stack.rings))) for key, stack in stacks.items()}
        # ``in`` moves the iterator on: the answer's rings must be there in the same order.
        return all(cell in now and all(ring in now[cell] for ring in rings) for cell, rings in self.stacks)

    def _uses(self, move: Move, step: list[str]) -> int | None:
        """How many steps of the answer this move plays (0 for choices it does not name), or None if it does not fit."""
        kind, word = move.type.value, step[0] if step else ""

        def at(p) -> str:
            return _cell(self.state.board.type, p.x, p.y)

        left = ["leaves", move.leaves] if move.leaves else []
        if kind == "place_ring":
            return 1 if step == ["place", at(move.to), f"x{move.placement_count or 1}"] else None
        if kind in ("skip_placement", "no_placement_action"):
            return None if word == "place" else int(word == "skip")
        if kind == "move_stack":
            return 1 if step == ["move", f"{at(move.from_pos)}-{at(move.to)}", *left] else None
        if move.capture_target is not None:
            path = f"{at(move.from_pos)}x{at(move.capture_target)}-{at(move.to)}"
            if not step and self.winner is not None and kind == "continue_capture_segment":
                return 0  # the program stops at the jump that wins, the rules only when no jump is left
            return 1 if step == ["cap", path, *left] else None
        if kind == "recovery_slide":
            return 0 if word in ("slide", "strike") and step[1] == f"{at(move.from_pos)}-{at(move.to)}" else None
        if (kind == "skip_capture" and word == "cap") or (kind == "skip_recovery" and word in ("slide", "strike")):
            return None
        return 0
