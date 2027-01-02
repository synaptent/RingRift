"""Compiled version of ``turn_tactics._search_turn`` (square8 and hex8, two players).

``search`` answers "can the player to move win before the turn passes?" with
the C++ core in ``native/turn_search.cpp``. The core is a second copy of the
rules, so it is held to the Python GameEngine three ways:

- it is only used for states whose every relevant field it models; anything
  else returns None here and the caller runs the Python search;
- a win is replayed move by move through GameEngine before it is returned. If
  the replay disagrees, the core is switched off for the rest of the process;
- tests/unit/ai/test_fast_turn_search.py compares moves and resulting states
  with GameEngine at every node of many turns.

A change to the Python rules must be made in turn_search.cpp as well, or
``encode`` must decline the states it affects.

The library is built by ``native/build.py`` (the service Dockerfile runs it).
If it is missing, does not load, or was built from another version of the
source, everything uses the Python search. RINGRIFT_FAST_TURN_SEARCH=0 turns
it off.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import threading
import time
from pathlib import Path

from ..models import BoardType, GamePhase, GameState, GameStatus, Move, MoveType

logger = logging.getLogger(__name__)

NATIVE = Path(__file__).resolve().parent / "native"
LIBRARY = NATIVE / "_turn_search.so"
SOURCE = NATIVE / "turn_search.cpp"

_NONE = 255
_MAX_ROWS = 12
_MAX_LINE = 400
_MAX_HEIGHT = 60


class Unsupported(Exception):
    """The core does not model this state."""


class RtMove(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint8) for name in
                ("type", "player", "from_cell", "to", "target", "count", "mode", "option")] + [
        ("cells", ctypes.c_uint64), ("collapse", ctypes.c_uint64)]


_INTS = ("completed", "winner", "must_move", "chain_at", "pending_line", "last_type", "last_player",
         "last_to", "streak_player", "streak_recovery", "streak_change", "last_actor", "swap_enabled",
         "p1_moved", "p2_moved", "swapped", "lps_round", "lps_first", "lps_present", "lps_real",
         "lps_completed", "lps_count", "lps_player", "victory_threshold", "territory_minimum",
         "ring_cap", "lps_required", "explicit_v2", "stack_strike",
         "points_target", "keep_stack")


class RtLps(ctypes.Structure):
    _fields_ = [("seat", ctypes.c_uint8), ("player", ctypes.c_uint8), ("spent", ctypes.c_uint8),
                ("n", ctypes.c_uint8), ("turns", (ctypes.c_uint8 * 2) * 8), ("rounds", ctypes.c_int32)]


class RtState(ctypes.Structure):
    _fields_ = [
        ("stack_rings", ctypes.c_uint64 * 64), ("collapsed", ctypes.c_uint64 * 2),
        ("pending_region", ctypes.c_uint64),
        ("stack_cell", ctypes.c_uint8 * 64), ("stack_height", ctypes.c_uint8 * 64),
        ("marker_cell", ctypes.c_uint8 * 64), ("marker_owner", ctypes.c_uint8 * 64),
        ("board", ctypes.c_int32), ("n_stacks", ctypes.c_int32), ("n_markers", ctypes.c_int32),
        ("hand", ctypes.c_int32 * 2), ("eliminated", ctypes.c_int32 * 2), ("territory", ctypes.c_int32 * 2),
        ("phase", ctypes.c_int32), ("player", ctypes.c_int32),
        *[(name, ctypes.c_int32) for name in _INTS],
        ("points", ctypes.c_int32 * 2), ("ring_start", ctypes.c_int32), ("n_rows", ctypes.c_int32),
        ("rows", (ctypes.c_int32 * 6) * _MAX_ROWS),
        ("n_lps", ctypes.c_int32), ("lps", RtLps * 2),
        *[(name, ctypes.c_int32) for name in ("real_moves", "real_idle", "real_solo", "real_solo_turns", "real_turn",
                                              "leave_ring", "left_safe")],
        ("left", ctypes.c_uint64),
    ]


class RtTurn(ctypes.Structure):
    _fields_ = [("key", ctypes.c_uint64), ("rings", ctypes.c_int32), ("territory", ctypes.c_int32),
                ("completed", ctypes.c_int32), ("winner", ctypes.c_int32), ("at", ctypes.c_int32),
                ("length", ctypes.c_int32), ("value", ctypes.c_float)]


class RtThink(ctypes.Structure):
    """What a whole-turn search did; ``value`` is in log-odds for the player to move, +-1000 less turns is exact."""

    _fields_ = [("value", ctypes.c_float), ("exact", ctypes.c_int32), ("expansions", ctypes.c_int32),
                ("plan_turns", ctypes.c_int32), ("deepest", ctypes.c_int32), ("root_turns", ctypes.c_int32),
                ("root_complete", ctypes.c_int32), ("judged", ctypes.c_int32), ("safe", ctypes.c_int32),
                ("nodes", ctypes.c_int64), ("bytes", ctypes.c_int64), ("rated", ctypes.c_int64)]


THINK_STYLES = ("best_first", "monte_carlo", "descent", "alpha_beta", "gumbel")  # Order of Player::Style in the core
TERMS = 24  # 8 for the ring race, then the 16 of points_value.py; weights left out are 0
_Weights = ctypes.c_float * TERMS


# Order of the C++ enums.
PHASES = (GamePhase.RING_PLACEMENT, GamePhase.MOVEMENT, GamePhase.CAPTURE, GamePhase.CHAIN_CAPTURE,
          GamePhase.LINE_PROCESSING, GamePhase.TERRITORY_PROCESSING, GamePhase.FORCED_ELIMINATION,
          GamePhase.GAME_OVER)
TYPES = (MoveType.PLACE_RING, MoveType.SKIP_PLACEMENT, MoveType.NO_PLACEMENT_ACTION, MoveType.MOVE_STACK,
         MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT, MoveType.SKIP_CAPTURE,
         MoveType.NO_MOVEMENT_ACTION, MoveType.RECOVERY_SLIDE, MoveType.SKIP_RECOVERY,
         MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION, MoveType.NO_LINE_ACTION,
         MoveType.ELIMINATE_RINGS_FROM_STACK, MoveType.CHOOSE_TERRITORY_OPTION,
         MoveType.SKIP_TERRITORY_PROCESSING, MoveType.NO_TERRITORY_ACTION, MoveType.FORCED_ELIMINATION)
_PHASE_CODE = {phase: i for i, phase in enumerate(PHASES)}
_TYPE_CODE = {kind: i for i, kind in enumerate(TYPES)}
_TYPE_CODE[MoveType.PROCESS_TERRITORY_REGION] = _TYPE_CODE[MoveType.CHOOSE_TERRITORY_OPTION]
_OTHER_TYPE = len(TYPES)
REAL_TURNS = (None, "real", "recovery", "forced", "lost", "lost-by-choice")  # RealMoveCount.turn, as TurnKind in the core
_CONTEXTS = {"line": 1, "territory": 2, "recovery": 3}
_RECOVERY_MODES = {"line": 1, "fallback": 2, "stack_strike": 3}
LEAVES = (None, "top", "bottom")  # Move.leaves, as Leaves in the core
_LEAVE_RING = {None: 0, "jumps": 1, "either": 2}

_BOARDS = {
    BoardType.SQUARE8: (0, 8, [(x, y, None) for y in range(8) for x in range(8)]),
    BoardType.HEX8: (1, 9, [(x, y, -x - y) for x in range(-4, 5) for y in range(-4, 5) if abs(x + y) <= 4]),
}
_CELLS = {board: {xyz: i for i, xyz in enumerate(cells)} for board, (_, _, cells) in _BOARDS.items()}
KEYS = {board: [",".join(str(v) for v in xyz if v is not None) for xyz in cells]
        for board, (_, _, cells) in _BOARDS.items()}
_KEY_CELLS = {board: {key: i for i, key in enumerate(keys)} for board, keys in KEYS.items()}

# rulesOptions entries whose effect the core models.
_KNOWN_OPTIONS = {"swapRuleEnabled", "turnProtocol", "lpsRoundsRequired", "ringsPerPlayer", "scoring", "pointsTarget",
                  "territoryClaim", "realMoves", "leaveRing", "leftRings"}


def _need(condition: object) -> None:
    if not condition:
        raise Unsupported


def _engine_is_standard() -> bool:
    """The engine's process-wide switches are at the values the core copies."""
    from app import (
        _game_engine_legacy as engine,
        board_manager,
    )
    from app.rules.core import get_effective_line_length

    return (
        board_manager.USE_FAST_TERRITORY
        and not engine.SKIP_PHASE_INVARIANT
        and not engine.STRICT_NO_MOVE_INVARIANT
        and all(get_effective_line_length(board, 2) == 4 for board in _BOARDS)
    )


def lps_counts(state: GameState) -> list[tuple]:
    """(seat, turns, rounds, player, spent) of each last-player-standing count, in the engine's order.

    A state saved before counts were kept per seat gets the one the engine would give it.
    """
    counts, first = state.lps_counts, state.lps_current_round_first_player
    if not counts and first is not None:
        counts = {first: (tuple(state.lps_current_round_actor_mask.items()), state.lps_consecutive_exclusive_rounds,
                          state.lps_consecutive_exclusive_player, False)}
    return [(seat, tuple((p, bool(real)) for p, real in turns), rounds, player, bool(spent))
            for seat, (turns, rounds, player, spent) in counts.items()]


def encode(state: GameState) -> RtState:
    """``state`` in the core's form. Raises Unsupported for anything not modelled."""
    from app.game_engine import GameEngine
    from app.rules.core import get_state_territory_victory_minimum
    from app.rules.leave_ring import rings_stay_safe
    from app.rules.multiplier_scoring import keeps_stack, points_of, points_target, uses_multiplier_scoring
    from app.rules.phase_machine import _NO_BOARD_STATE_CHANGE_MOVES
    from app.rules.real_moves import counts_real_moves
    from app.rules.turn_history import _TURN_OPENING
    from app.utils.victory_type import STALEMATE_TURN_ACTIONS

    board = state.board
    kind = board.type
    _need(kind in _BOARDS and state.board_type == kind and _engine_is_standard())
    code, size, _ = _BOARDS[kind]
    cells, keys = _CELLS[kind], _KEY_CELLS[kind]
    _need(board.size == size and [p.player_number for p in state.players] == [1, 2])
    options = state.rules_options or {}
    _need(_KNOWN_OPTIONS.issuperset(options))
    _need(state.current_player in (1, 2) and state.current_phase in _PHASE_CODE)

    def cell(position) -> int:
        found = cells.get((position.x, position.y, position.z))
        _need(found is not None)
        return found

    out = RtState()
    out.board = code
    out.phase = _PHASE_CODE[state.current_phase]
    out.player = state.current_player
    out.completed = state.game_status != GameStatus.ACTIVE
    out.winner = state.winner or 0
    _need(state.game_status in (GameStatus.ACTIVE, GameStatus.COMPLETED))

    for i, (key, stack) in enumerate(board.stacks.items()):
        rings = stack.rings
        height = len(rings)
        _need(key in keys and cell(stack.position) == keys[key] and 0 < height <= _MAX_HEIGHT)
        _need(set(rings) <= {1, 2} and stack.stack_height == height and stack.controlling_player == rings[-1])
        cap = 1
        while cap < height and rings[-1 - cap] == rings[-1]:
            cap += 1
        _need(stack.cap_height == cap)
        out.stack_cell[i] = keys[key]
        out.stack_height[i] = height
        out.stack_rings[i] = sum(1 << j for j, ring in enumerate(rings) if ring == 2)
    out.n_stacks = len(board.stacks)
    for i, (key, marker) in enumerate(board.markers.items()):
        _need(key in keys and cell(marker.position) == keys[key] and marker.player in (1, 2))
        out.marker_cell[i] = keys[key]
        out.marker_owner[i] = marker.player
    out.n_markers = len(board.markers)
    for key, owner in board.collapsed_spaces.items():
        _need(key in keys and owner in (1, 2))
        out.collapsed[owner - 1] |= 1 << keys[key]
    for i, player in enumerate(state.players):
        _need(0 <= player.rings_in_hand <= 1000 and 0 <= player.eliminated_rings <= 1000)
        out.hand[i] = player.rings_in_hand
        out.eliminated[i] = player.eliminated_rings
        out.territory[i] = player.territory_spaces

    phase = state.current_phase
    must = state.must_move_from_stack_key
    out.must_move = -1
    if must is not None:
        _need(must in keys and phase in (GamePhase.MOVEMENT, GamePhase.CAPTURE, GamePhase.CHAIN_CAPTURE))
        out.must_move = keys[must]
    chain = state.chain_capture_state
    out.chain_at = -1
    _need((chain is not None) == (phase == GamePhase.CHAIN_CAPTURE))
    if chain is not None:
        _need(chain.player_number == state.current_player)
        out.chain_at = cell(chain.current_position)
    _need(not state.pending_line_reward_elimination or phase == GamePhase.LINE_PROCESSING)
    out.pending_line = state.pending_line_reward_elimination

    # What the rules read back from the move history.
    history = state.move_history
    out.last_type, out.last_to = _OTHER_TYPE, -1
    if history:
        last = history[-1]
        out.last_type = _TYPE_CODE.get(last.type, _OTHER_TYPE)
        out.last_player = last.player if last.player in (1, 2) else 0
        if phase == GamePhase.CAPTURE:
            _need(last.type == MoveType.MOVE_STACK and last.player == state.current_player and last.to is not None)
            out.last_to = cell(last.to)
        regions = last.disconnected_regions
        if phase == GamePhase.TERRITORY_PROCESSING and out.last_type == _TYPE_CODE[MoveType.CHOOSE_TERRITORY_OPTION] \
                and regions:
            for position in regions[0].spaces:
                out.pending_region |= 1 << cell(position)
            _need(out.pending_region)
        out.streak_player = out.last_player
        for move in reversed(history):
            if move.player != last.player:
                break
            out.streak_recovery |= move.type == MoveType.RECOVERY_SLIDE
            out.streak_change |= move.type not in _NO_BOARD_STATE_CHANGE_MOVES
            if move.type in _TURN_OPENING:
                break
        out.last_actor = next((m.player for m in reversed(history)
                               if m.player in (1, 2) and m.type.value in STALEMATE_TURN_ACTIONS), 0)
    else:
        _need(phase != GamePhase.CAPTURE)
    out.swap_enabled = bool(options.get("swapRuleEnabled", False))
    if out.swap_enabled:
        out.p1_moved = any(m.player == 1 for m in history)
        out.p2_moved = any(m.player == 2 and m.type != MoveType.SWAP_SIDES for m in history)
        out.swapped = any(m.type == MoveType.SWAP_SIDES for m in history)

    mask = state.lps_current_round_actor_mask
    first, exclusive = state.lps_current_round_first_player, state.lps_exclusive_player_for_completed_round
    consecutive = state.lps_consecutive_exclusive_player
    _need(set(mask) <= {1, 2} and {first, exclusive, consecutive} <= {None, 1, 2})
    out.lps_round = state.lps_round_index
    out.lps_first = first or 0
    out.lps_present = sum(player for player in mask)
    out.lps_real = sum(player for player, real in mask.items() if real)
    out.lps_completed = exclusive or 0
    out.lps_count = state.lps_consecutive_exclusive_rounds
    out.lps_player = consecutive or 0
    counts = lps_counts(state)
    out.n_lps = len(counts)
    for i, (seat, turns, rounds, player, spent) in enumerate(counts):
        _need(seat in (1, 2) and player in (None, 1, 2) and len(turns) <= 4 and {p for p, _ in turns} <= {1, 2})
        out.lps[i].seat, out.lps[i].rounds, out.lps[i].player, out.lps[i].spent = seat, rounds, player or 0, spent
        out.lps[i].n = len(turns)
        for k, turn in enumerate(turns):
            out.lps[i].turns[k][:] = turn
    out.lps_required = state.lps_rounds_required
    out.victory_threshold = state.victory_threshold
    out.territory_minimum = get_state_territory_victory_minimum(state)
    out.ring_cap = GameEngine._estimate_rings_per_player(state)
    _need(options.get("territoryClaim") in (None, "keep-a-stack"))
    out.keep_stack = keeps_stack(state)
    if uses_multiplier_scoring(state):
        out.points_target = points_target(state)
        out.points[:] = points_of(state)
        turn = state.turn_points
        out.ring_start = turn.rings_at_turn_start if turn else out.eliminated[state.current_player - 1]
    out.real_moves = counts_real_moves(state)
    count = state.real_moves
    if count:
        _need(set(count.idle) <= {1, 2} and count.solo in (0, 1, 2))
        out.real_idle, out.real_solo, out.real_solo_turns = sum(count.idle), count.solo, count.solo_turns
        out.real_turn = REAL_TURNS.index(count.turn)
    _need(options.get("leaveRing") in _LEAVE_RING and options.get("leftRings") in (None, "safe"))
    out.leave_ring, out.left_safe = _LEAVE_RING[options.get("leaveRing")], rings_stay_safe(options)
    for key in board.left_rings or ():
        _need(key in board.stacks and phase in (GamePhase.CAPTURE, GamePhase.CHAIN_CAPTURE))
        out.left |= 1 << keys[key]
    out.stack_strike = os.getenv("RINGRIFT_RECOVERY_STACK_STRIKE_V1", "1").lower() in {"1", "true"}

    protocol = options.get("turnProtocol")
    _need(protocol in (None, "explicit-v2"))
    if protocol:
        rows = state.turn_evidence or []
        _need(rows or not history)
        _need(1 <= state.lps_rounds_required <= (_MAX_ROWS - 2) // 2)
        rows = rows[-(2 * state.lps_rounds_required + 1):]
        out.explicit_v2 = 1
        out.n_rows = len(rows)
        for i, row in enumerate(rows):
            out.rows[i][:] = row
    return out


def _bits(kind: BoardType, positions) -> int:
    cells = _CELLS[kind]
    return sum(1 << c for c in {cells[(p.x, p.y, p.z)] for p in positions})


def move_key(kind: BoardType, move: Move) -> tuple:
    """What a GameEngine move does, in the form ``core_key`` gives a core move."""
    cells = _CELLS[kind]

    def cell(p) -> int:
        return cells[(p.x, p.y, p.z)]

    t = move.type
    head = (_TYPE_CODE[t], move.player)
    if t == MoveType.PLACE_RING:
        return (*head, cell(move.to), move.placement_count or 1)
    if t == MoveType.MOVE_STACK:
        return (*head, cell(move.from_pos), cell(move.to), LEAVES.index(move.leaves))
    if t in (MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT):
        return (*head, cell(move.from_pos), cell(move.capture_target), cell(move.to), LEAVES.index(move.leaves))
    if t in (MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION):
        line = move.formed_lines[0].positions
        return (*head, _bits(kind, line), _bits(kind, move.collapsed_markers or line))
    if t == MoveType.ELIMINATE_RINGS_FROM_STACK:
        return (*head, cell(move.to), _CONTEXTS[move.elimination_context])
    if t == MoveType.FORCED_ELIMINATION:
        return (*head, cell(move.to))
    if t == MoveType.CHOOSE_TERRITORY_OPTION:
        return (*head, _bits(kind, move.disconnected_regions[0].spaces))
    if t == MoveType.RECOVERY_SLIDE:
        pay = move.extraction_stacks or ()
        return (*head, cell(move.from_pos), cell(move.to), _RECOVERY_MODES[move.recovery_mode],
                move.recovery_option or 0, _bits(kind, move.collapse_positions or ()) if move.recovery_option == 2 else 0,
                _KEY_CELLS[kind][pay[0]] if pay else _NONE)
    return head


def core_key(move: RtMove) -> tuple:
    t = TYPES[move.type]
    head = (move.type, move.player)
    if t == MoveType.PLACE_RING:
        return (*head, move.to, move.count)
    if t == MoveType.MOVE_STACK:
        return (*head, move.from_cell, move.to, move.mode)
    if t in (MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT):
        return (*head, move.from_cell, move.target, move.to, move.mode)
    if t in (MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION):
        return (*head, move.cells, move.collapse)
    if t == MoveType.ELIMINATE_RINGS_FROM_STACK:
        return (*head, move.to, move.mode)
    if t == MoveType.FORCED_ELIMINATION:
        return (*head, move.to)
    if t == MoveType.CHOOSE_TERRITORY_OPTION:
        return (*head, move.cells)
    if t == MoveType.RECOVERY_SLIDE:
        return (*head, move.from_cell, move.to, move.mode, move.option, move.collapse, move.target)
    return head


class Core:
    """The loaded library. Calls release the GIL and share no state."""

    ROOM = 20000

    def __init__(self, path: Path = LIBRARY) -> None:
        lib = ctypes.CDLL(str(path))
        lib.rt_source.restype = ctypes.c_char_p
        if lib.rt_source().decode() != hashlib.sha256(SOURCE.read_bytes()).hexdigest():
            raise OSError(f"{path} was built from another version of {SOURCE.name}")
        if (lib.rt_state_size(), lib.rt_move_size()) != (ctypes.sizeof(RtState), ctypes.sizeof(RtMove)):
            raise OSError(f"{path} has another data layout")
        state, move = ctypes.POINTER(RtState), ctypes.POINTER(RtMove)
        lib.rt_generate.argtypes = [state, move, ctypes.c_int]
        lib.rt_apply.argtypes = [state, move, state]
        lib.rt_search.argtypes = [state, ctypes.c_int, ctypes.c_double, ctypes.c_int64, ctypes.c_int,
                                  move, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64)]
        lib.rt_guard.argtypes = [state, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_int64)]
        weights = ctypes.POINTER(ctypes.c_float)
        lib.rt_turns.argtypes = [state, ctypes.c_double, ctypes.c_int64, ctypes.c_uint64, weights,
                                 ctypes.POINTER(RtTurn), ctypes.c_int, move, ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64)]
        lib.rt_terms.argtypes = [state, weights]
        lib.rt_think.argtypes = [state, ctypes.c_double, ctypes.c_int, ctypes.c_uint64, weights, ctypes.c_double,
                                 ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, move, ctypes.c_int,
                                 ctypes.POINTER(RtThink), state, ctypes.POINTER(ctypes.c_int),
                                 ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.rt_net_load.argtypes, lib.rt_net_load.restype = [ctypes.c_char_p], ctypes.c_void_p
        lib.rt_net_rate.argtypes = [ctypes.c_void_p, state, ctypes.c_int, weights]
        self._nets: dict[str, int] = {}  # by path; a loaded network stays
        self._lib = lib

    def generate(self, state: RtState) -> list[RtMove]:
        moves = (RtMove * self.ROOM)()
        n = self._lib.rt_generate(ctypes.byref(state), moves, self.ROOM)
        _need(n >= 0)
        return moves[:n]

    def apply(self, state: RtState, move: RtMove) -> RtState:
        out = RtState()
        _need(self._lib.rt_apply(ctypes.byref(state), ctypes.byref(move), ctypes.byref(out)) == 0)
        return out

    def search(
        self, state: RtState, player: int, seconds: float, node_limit: int, ordered: bool
    ) -> tuple[bool | None, list[RtMove], int]:
        line = (RtMove * _MAX_LINE)()
        length, nodes = ctypes.c_int(), ctypes.c_int64()
        found = self._lib.rt_search(ctypes.byref(state), player, seconds, node_limit, ordered,
                                    line, _MAX_LINE, ctypes.byref(length), ctypes.byref(nodes))
        _need(found in (0, 1, 2))
        return {0: False, 1: True, 2: None}[found], line[:length.value], nodes.value

    def guard(self, state: RtState, player: int, seconds: float) -> tuple[list[int], int]:
        verdicts, nodes = (ctypes.c_uint8 * self.ROOM)(), ctypes.c_int64()
        n = self._lib.rt_guard(ctypes.byref(state), player, seconds, verdicts, self.ROOM, ctypes.byref(nodes))
        _need(n >= 0)
        return verdicts[:n], nodes.value

    def turns(
        self, state: RtState, seconds: float = 1e6, node_limit: int = 2**62, seed: int = 0, weights=(0.0,) * TERMS,
        room: int = 300_000,
    ) -> tuple[list[tuple[RtTurn, list[RtMove]]], bool]:
        """The distinct end-of-turn positions of the player to move, each with a line to it, and whether all are there."""
        ends, line = (RtTurn * room)(), (RtMove * (room * 20))()
        complete, nodes = ctypes.c_int(), ctypes.c_int64()
        n = self._lib.rt_turns(ctypes.byref(state), seconds, node_limit, seed, _Weights(*weights), ends, room,
                               line, room * 20, ctypes.byref(complete), ctypes.byref(nodes))
        _need(n >= 0)
        return [(end, line[end.at:end.at + end.length]) for end in ends[:n]], bool(complete.value)

    def terms(self, state: RtState) -> list[float]:
        out = _Weights()
        _need(self._lib.rt_terms(ctypes.byref(state), out) == TERMS)
        return list(out)

    def net(self, path: str | Path) -> int:
        """The small network in this file, for ``think`` and ``rate``. ValueError when the file is not one."""
        key = str(Path(path).resolve())
        with _net_lock:
            if key not in self._nets:
                handle = self._lib.rt_net_load(key.encode())
                if not handle:
                    raise ValueError(f"{path} is not a network of the whole-turn search")
                self._nets[key] = handle
            return self._nets[key]

    def rate(self, path: str | Path, states: list[RtState]) -> list[float]:
        """What the network says of positions of one board at the start of a turn, in log-odds for the player to move."""
        out = (ctypes.c_float * len(states))()
        _need(self._lib.rt_net_rate(self.net(path), (RtState * len(states))(*states), len(states), out) == len(states))
        return list(out)

    def think(
        self, state: RtState, seconds: float, weights, seed: int = 0, max_expansions: int = 2**31 - 1,
        explore: float = 0.1, inner_nodes: int = 3000, root_width: int = 40, width: int = 12,
        style: str = "best_first", net: str | Path | None = None, net_root: int = 1000, net_inner: int = 24,
        cancelled: ctypes.c_int | None = None,
    ) -> tuple[list[RtMove], RtThink, RtState]:
        """A whole turn for the player to move, what the search found, and the position the turn ends in.

        ``net``: the file of a network that judges the best turns of each list, for games with points.
        It must be one for this board: the file does not say.
        Once another thread sets ``cancelled`` the search ends, and what it returns is of no use.
        """
        line, found, after = (RtMove * _MAX_LINE)(), RtThink(), RtState()
        n = self._lib.rt_think(ctypes.byref(state), seconds, max_expansions, seed, _Weights(*weights), explore,
                               inner_nodes, root_width, width, THINK_STYLES.index(style), line, _MAX_LINE, ctypes.byref(found), ctypes.byref(after),
                               None if cancelled is None else ctypes.byref(cancelled),
                               None if net is None else self.net(net), net_root, net_inner)
        _need(n > 0)
        return line[:n], found, after


_core: Core | None = None
_why_not: str | None = None
_tried = False
_lock = threading.Lock()
_net_lock = threading.Lock()


def get_core() -> Core | None:
    """The library, loaded once, or None when it cannot be used."""
    global _core, _tried, _why_not
    if os.getenv("RINGRIFT_FAST_TURN_SEARCH", "1").lower() in {"0", "false", "no", "off"}:
        return None
    if not _tried:
        with _lock:
            if not _tried:
                try:
                    _core = Core(LIBRARY)
                except (OSError, AttributeError) as error:
                    _why_not = str(error) if LIBRARY.exists() else "not built (app/ai/native/build.py)"
                    logger.info("Compiled turn search not used: %s", error)
                _tried = True
    return _core


def status() -> dict[str, bool | str]:
    """Whether the library is in use and, if not, why (for the health answer)."""
    if get_core() is not None:
        return {"in_use": True}
    return {"in_use": False, "reason": _why_not or "switched off by RINGRIFT_FAST_TURN_SEARCH"}


def _switch_off(reason: str) -> None:
    global _core, _why_not
    _core, _why_not = None, "switched off after a difference from GameEngine, see the log"
    logger.error("Compiled turn search switched off, using the Python search: %s", reason)


def _replay(state: GameState, player: int, line: list[RtMove]) -> list[Move] | None:
    """The GameEngine moves of ``line`` if GameEngine agrees that it wins, else None."""
    from app.game_engine import GameEngine

    from .turn_tactics import _moves_for

    kind, moves = state.board.type, []
    for step in line:
        if state.game_status != GameStatus.ACTIVE or state.current_player != player:
            return None
        key = core_key(step)
        move = next((m for m in _moves_for(state) if move_key(kind, m) == key), None)
        if move is None:
            return None
        moves.append(move)
        state = GameEngine.apply_move(state, move)
    return moves if state.game_status != GameStatus.ACTIVE and state.winner == player else None


def search(
    state: GameState,
    player: int,
    deadline: float,
    node_limit: int,
    ordered: bool = False,
) -> tuple[bool | None, list[Move], int] | None:
    """``turn_tactics._search_turn`` plus the node count, or None to use the Python search.

    (True, line, n): a win, confirmed by GameEngine. (False, [], n): the whole
    turn was searched and holds none. (None, [], n): time or nodes ran out.
    """
    core = get_core()
    if core is None:
        return None
    if state.game_status != GameStatus.ACTIVE or state.current_player != player:
        return False, [], 0
    try:
        encoded = encode(state)
        seconds = deadline - time.time()
        if seconds <= 0:
            return None, [], 0
        found, line, nodes = core.search(encoded, player, seconds, node_limit, ordered)
    except Unsupported:
        return None
    except Exception as error:  # noqa: BLE001 - a state of an unexpected shape is not modelled either
        logger.warning("Compiled turn search could not read a state: %r", error)
        return None
    if not found:
        return found, [], nodes
    try:
        moves = _replay(state, player, line)
    except Exception as error:  # noqa: BLE001 - the engine refused a move: a disagreement like any other
        _switch_off(f"GameEngine raised {error!r} on a claimed win in game {state.id}")
        return None
    if moves is None:
        _switch_off(f"GameEngine does not confirm a claimed win in game {state.id}")
        return None
    return True, moves, nodes


LOSES, SAFE, OPEN, WINS = 0, 1, 2, 3


def judge_first_steps(state: GameState, player: int, seconds: float) -> list[tuple[Move, int]] | None:
    """Every legal move of ``player``, who is to move, with what its turn can still come to.

    LOSES: however the turn is finished, the opponent can win in its next
    turn. SAFE: a way to finish it exists after which the opponent cannot.
    OPEN: not settled in ``seconds``. WINS: the turn can still win. None when
    the core is missing or does not model the state.
    """
    from .turn_tactics import _moves_for

    core = get_core()
    if core is None or state.game_status != GameStatus.ACTIVE or state.current_player != player:
        return None
    try:
        encoded = encode(state)
        verdicts, _ = core.guard(encoded, player, seconds)
        listed = {core_key(step): verdict for step, verdict in zip(core.generate(encoded), verdicts, strict=True)}
        moves = _moves_for(state)
        keys = [move_key(state.board.type, move) for move in moves]
    except Unsupported:
        return None
    except Exception as error:  # noqa: BLE001 - see search
        logger.warning("Compiled turn search could not read a state: %r", error)
        return None
    if set(keys) != set(listed):
        _switch_off(f"the legal moves differ in game {state.id}")
        return None
    return [(move, listed[key]) for move, key in zip(moves, keys, strict=True)]
