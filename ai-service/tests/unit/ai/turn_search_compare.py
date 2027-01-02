"""Compare the compiled turn search with GameEngine, node by node.

Used by test_fast_turn_search.py (a short run) and as a tool for long runs:

    python -m tests.unit.ai.turn_search_compare games --board square8 --seeds 0:200
    python -m tests.unit.ai.turn_search_compare file states.jsonl --walks 20
    python -m tests.unit.ai.turn_search_compare verdicts states.jsonl

``Comparison.node`` checks one position: the exact move list, in order, and for
chosen moves every field of the resulting state. The core's state is compared
with GameEngine's own fields, not through ``encode``, so an encoding slip shows
up too; ``encode`` of the resulting state is then compared with the core's
result, which covers what the rules read from the move history.
"""

from __future__ import annotations

import argparse
import json
import random
import resource
import sys
import time
from collections import Counter

from app.ai import fast_turn_search as fts
from app.ai.turn_tactics import _moves_for
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameState, GameStatus, MoveType, RealMoveCount, TurnPoints
from app.rules.lps_counts import LpsCount
from app.rules.multiplier_scoring import points_of, won_by_rings
from app.rules.real_moves import ended_without_real_move
from app.training.initial_state import create_initial_state

_HISTORY_FIELDS = ("last_type", "last_player", "streak_player", "streak_recovery", "streak_change",
                   "last_actor", "pending_region", "must_move", "chain_at")


def ring_game(board: BoardType):
    """Two players, 24 rings, and stacks that leave rings behind: the most the compiled search and the bot programs know.

    The levels of a new game (app/rules/standard_rules.py) have rules that they do not know.
    """
    state = create_initial_state(board, 2, rings_per_player_override=24)
    ring, points = {BoardType.SQUARE8: ("either", 72), BoardType.HEX8: ("jumps", 96)}[board]
    state.rules_options = {
        "swapRuleEnabled": False, "ringsPerPlayer": 24, "scoring": "multiplier", "pointsTarget": points,
        "territoryClaim": "keep-a-stack", "realMoves": "played", "leaveRing": ring, "leftRings": "safe",
    }
    return state


def engine_view(state: GameState) -> dict:
    """The rules-relevant fields of a GameEngine state."""
    done, count = state.game_status != GameStatus.ACTIVE, state.real_moves
    view = {
        "stacks": [(k, tuple(s.rings), s.stack_height, s.cap_height, s.controlling_player)
                   for k, s in state.board.stacks.items()],
        "markers": [(k, m.player) for k, m in state.board.markers.items()],
        "collapsed": dict(state.board.collapsed_spaces),
        "hand": [p.rings_in_hand for p in state.players],
        "eliminated": [p.eliminated_rings for p in state.players],
        "territory": [p.territory_spaces for p in state.players],
        "phase": state.current_phase,
        "player": state.current_player,
        "done": done,
        "winner": state.winner,
        "lps": (state.lps_round_index, state.lps_current_round_first_player,
                {p: bool(r) for p, r in state.lps_current_round_actor_mask.items()},
                state.lps_exclusive_player_for_completed_round, state.lps_consecutive_exclusive_rounds,
                state.lps_consecutive_exclusive_player),
        "lps counts": fts.lps_counts(state),
        "evidence": [tuple(r) for r in state.turn_evidence or []],
        "points": (points_of(state), state.turn_points.rings_at_turn_start if state.turn_points else 0),
        "left rings": set(state.board.left_rings or ()),
        "real moves": (count.idle, count.solo, count.solo_turns, count.turn) if count else ((), 0, 0, None),
    }
    if not done:
        chain = state.chain_capture_state
        view["must"] = state.must_move_from_stack_key
        view["chain"] = chain.current_position.to_key() if chain else None
        view["pending_line"] = state.pending_line_reward_elimination
    return view


def core_view(kind: BoardType, s: fts.RtState) -> dict:
    keys = fts.KEYS[kind]
    stacks = []
    for i in range(s.n_stacks):
        rings = tuple(2 if s.stack_rings[i] >> j & 1 else 1 for j in range(s.stack_height[i]))
        cap = next((n for n, r in enumerate(reversed(rings)) if r != rings[-1]), len(rings))
        stacks.append((keys[s.stack_cell[i]], rings, len(rings), cap, rings[-1]))
    view = {
        "stacks": stacks,
        "markers": [(keys[s.marker_cell[i]], s.marker_owner[i]) for i in range(s.n_markers)],
        "collapsed": {key: p + 1 for p in (0, 1) for i, key in enumerate(keys) if s.collapsed[p] >> i & 1},
        "hand": list(s.hand),
        "eliminated": list(s.eliminated),
        "territory": list(s.territory),
        "phase": fts.PHASES[s.phase],
        "player": s.player,
        "done": bool(s.completed),
        "winner": s.winner or None,
        "lps": (s.lps_round, s.lps_first or None,
                {p: bool(s.lps_real & p) for p in (1, 2) if s.lps_present & p},
                s.lps_completed or None, s.lps_count, s.lps_player or None),
        "lps counts": [(c.seat, tuple((p, bool(real)) for p, real in c.turns[:c.n]), c.rounds, c.player or None,
                        bool(c.spent)) for c in s.lps[:s.n_lps]],
        "evidence": [tuple(s.rows[i]) for i in range(s.n_rows)],
        "points": (tuple(s.points), s.ring_start),
        "left rings": {key for i, key in enumerate(keys) if s.left >> i & 1},
        "real moves": (tuple(p for p in (1, 2) if s.real_idle & p), s.real_solo, s.real_solo_turns,
                       fts.REAL_TURNS[s.real_turn]),
    }
    if not s.completed:
        view["must"] = keys[s.must_move] if s.must_move >= 0 else None
        view["chain"] = keys[s.chain_at] if s.chain_at >= 0 else None
        view["pending_line"] = bool(s.pending_line)
    return view


def move_details(kind: BoardType, move) -> tuple:
    """Fields of a GameEngine move that ``move_key`` leaves out."""
    if move.type == MoveType.ELIMINATE_RINGS_FROM_STACK:
        return tuple(e["count"] for e in move.eliminated_rings)
    if move.type == MoveType.CHOOSE_TERRITORY_OPTION:
        return (move.disconnected_regions[0].controlling_player,)
    if move.type == MoveType.PLACE_RING:
        return (bool(move.placed_on_stack),)
    return ()


def core_details(move: fts.RtMove) -> tuple:
    kind = fts.TYPES[move.type]
    if kind == MoveType.ELIMINATE_RINGS_FROM_STACK:
        return (move.count,)
    if kind == MoveType.CHOOSE_TERRITORY_OPTION:
        return (move.mode,)
    if kind == MoveType.PLACE_RING:
        return (bool(move.option),)
    return ()


def how_it_ended(before: GameState, after: GameState) -> str:
    if won_by_rings(after, after.winner):
        return "points" if after.turn_points else "elimination"
    from app.rules.core import get_state_territory_victory_minimum

    land = Counter(after.board.collapsed_spaces.values())
    if land[after.winner] >= get_state_territory_victory_minimum(after) and land[after.winner] > land[3 - after.winner]:
        return "territory"
    if ended_without_real_move(after):
        return "round without a real move"
    if after.board.stacks:
        other = 3 - after.winner
        if not GameEngine._player_has_any_rings(after, other):
            return "sole survivor"
        return "last player standing"
    hands = any(p.rings_in_hand for p in after.players)
    scores = [
        (land[p.player_number], p.eliminated_rings + (p.rings_in_hand if hands else 0),
         sum(m.player == p.player_number for m in after.board.markers.values()))
        for p in after.players
    ]
    step = next((name for name, a, b in zip(("territory", "eliminated", "markers"), *scores, strict=True) if a != b), "last actor")
    return f"stalemate {'with' if hands else 'without'} hands: {step}"


class Comparison:
    def __init__(self, core: fts.Core) -> None:
        self.core = core
        self.count: Counter[str] = Counter()
        self.differences: list[dict] = []

    def differ(self, kind: str, state: GameState, **detail) -> None:
        self.count[f"DIFFERENCE {kind}"] += 1
        if len(self.differences) < 50:
            self.differences.append({"kind": kind, **{k: repr(v)[:1500] for k, v in detail.items()},
                                     "state": state.model_dump(mode="json", by_alias=True)})

    def node(self, state: GameState, pick=None) -> tuple[list, dict]:
        """Compare one position. ``pick(moves)`` chooses which moves to apply (default all).

        Returns GameEngine's moves and {index: resulting GameEngine state}.
        """
        kind, count = state.board.type, self.count
        count["nodes"] += 1
        count[f"phase {state.current_phase.value}"] += 1
        try:
            moves = _moves_for(state)
            failed = None
        except Exception as error:  # noqa: BLE001 - a refusal is a result here
            moves, failed = [], error
        indices = list(range(len(moves))) if pick is None else pick(moves)
        nexts: dict[int, GameState] = {}
        try:
            encoded = fts.encode(state)
            mine = self.core.generate(encoded)
        except fts.Unsupported:
            reason = "GameEngine raises" if failed is not None else "GameEngine goes on"
            count[f"unsupported node in {state.current_phase.value} ({reason})"] += 1
            for i in indices:
                try:
                    nexts[i] = GameEngine.apply_move(state, moves[i])
                except Exception:  # noqa: BLE001 - a refusal is a result here
                    count["GameEngine raised at an unsupported node"] += 1
            return moves, nexts
        if failed is not None:
            self.differ("GameEngine raised when listing moves", state, error=failed)
            return moves, nexts
        theirs = [(fts.move_key(kind, m), move_details(kind, m)) for m in moves]
        ours = [(fts.core_key(m), core_details(m)) for m in mine]
        count["moves listed"] += len(theirs)
        if theirs != ours:
            if sorted(theirs) != sorted(ours):
                self.differ("moves", state, engine=sorted(set(theirs) - set(ours)), core=sorted(set(ours) - set(theirs)))
                for i in indices:
                    nexts[i] = GameEngine.apply_move(state, moves[i])
                return moves, nexts
            count["same moves in another order"] += 1
        by_key = {key: m for (key, _), m in zip(ours, mine, strict=True)}
        if len(by_key) != len(mine):
            self.differ("two moves with one key", state)
        for i in indices:
            move = moves[i]
            count[f"move {move.type.value}"] += 1
            if move.leaves:
                count[f"{move.type.value} leaves {move.leaves}"] += 1
                if state.board.left_rings:
                    count["a second ring left in one turn"] += 1
            if move.type == MoveType.RECOVERY_SLIDE:
                count[f"recovery {move.recovery_mode} option {move.recovery_option}"] += 1
            if move.type == MoveType.ELIMINATE_RINGS_FROM_STACK:
                count[f"elimination for {move.elimination_context}"] += 1
            if move.type == MoveType.CHOOSE_TERRITORY_OPTION:
                n = sum(m.type == MoveType.CHOOSE_TERRITORY_OPTION for m in moves)
                count["territory choice among several regions" if n > 1 else "territory choice, one region"] += 1
            try:
                after = GameEngine.apply_move(state, move)
            except Exception as error:  # noqa: BLE001 - a refusal is a result here
                after = None
                failed = error
            try:
                result = self.core.apply(encoded, by_key[theirs[i][0]])
            except fts.Unsupported:
                reason = "GameEngine raises" if after is None else "GameEngine goes on"
                count[f"unsupported apply of {move.type.value} ({reason})"] += 1
                if after is not None:
                    nexts[i] = after
                continue
            if after is None:
                self.differ("GameEngine raised when applying", state, move=theirs[i], error=failed)
                continue
            nexts[i] = after
            count["moves applied"] += 1
            want, got = engine_view(after), core_view(kind, result)
            if want != got:
                # A finished game has fewer fields, so either side may lack some.
                fields = [k for k in {**want, **got} if want.get(k) != got.get(k)]
                self.differ(f"state after {move.type.value}: {', '.join(fields)}", state, move=theirs[i],
                            engine={k: want.get(k) for k in fields}, core={k: got.get(k) for k in fields})
                continue
            delta = after.total_rings_eliminated - state.total_rings_eliminated
            credited = sum(got["eliminated"]) - sum(p.eliminated_rings for p in state.players)
            if delta != credited:
                self.differ("total rings eliminated", state, move=theirs[i], engine=delta, core=credited)
            turn = after.real_moves.turn if after.real_moves else None
            if turn in ("lost", "lost-by-choice"):
                count[f"a ring {turn.replace('-', ' ')}"] += 1
            if move.leaves and after.board.stacks.get(move.to.to_key()) \
                    and after.board.stacks[move.to.to_key()].controlling_player != move.player:
                count["the other player's stack after leaving a ring"] += 1
            if after.game_status != GameStatus.ACTIVE:
                count[f"ended by {how_it_ended(state, after)}"] += 1
                continue
            if after.current_player == move.player and after.current_phase == GamePhase.RING_PLACEMENT:
                count["same player moves again"] += 1
            try:
                again = fts.encode(after)
            except fts.Unsupported:
                count[f"unsupported state after {move.type.value}"] += 1
                continue
            for name in _HISTORY_FIELDS:
                if name == "pending_region" and after.current_phase != GamePhase.TERRITORY_PROCESSING:
                    continue
                if getattr(again, name) != getattr(result, name):
                    self.differ(f"history field {name}", state, move=theirs[i],
                                engine=getattr(again, name), core=getattr(result, name))
        return moves, nexts

    def verdict(self, state: GameState, node_limit: int, ordered: bool, seconds: float = 1e6) -> tuple | None:
        """Compare a whole-turn search with the Python search."""
        import app.ai.turn_tactics as tt

        player = state.current_player
        try:
            found, line, nodes = self.core.search(fts.encode(state), player, seconds, node_limit, ordered)
        except fts.Unsupported:
            self.count["unsupported verdict"] += 1
            return None
        applied = 0
        real = GameEngine.apply_move

        def counted(s, m, *args, **kwargs):
            nonlocal applied
            applied += 1
            return real(s, m, *args, **kwargs)

        fast = fts.search
        fts.search = lambda *a, **k: None
        GameEngine.apply_move = staticmethod(counted)
        try:
            began = time.time()
            want, moves = tt._search_turn(state, player, time.time() + seconds, node_limit, ordered)
            took = time.time() - began
        finally:
            fts.search = fast
            GameEngine.apply_move = staticmethod(real)
        self.count[f"verdict {want}"] += 1
        self.count["verdict nodes"] += applied
        kind = state.board.type
        keys = [fts.move_key(kind, m) for m in moves]
        if want != found or keys != [fts.core_key(m) for m in line]:
            self.differ("verdict", state, engine=(want, keys), core=(found, [fts.core_key(m) for m in line]))
        elif want is not None and applied != nodes:
            self.differ("verdict node count", state, engine=applied, core=nodes)
        return want, applied, took


# ------------------------------------------------------------------ positions

def start(board: BoardType, rng: random.Random | None = None, explicit: bool = False, points: bool = False,
          real: bool = False, ring: str | None = None) -> GameState:
    """An opening position. With ``rng``, sometimes a short game that reaches endings sooner.

    ``points``: multiplier scoring, and by chance the claim rule and other ring counts.
    ``real``: rounds counted by the real moves players made.
    ``ring``: ``rulesOptions.leaveRing``, mostly with rings that are safe for the rest of the turn.
    """
    from app.training.initial_state import create_initial_state

    state = create_initial_state(board, 2)
    options = {"swapRuleEnabled": False}
    if explicit:
        options.update(turnProtocol="explicit-v2", lpsRoundsRequired=state.lps_rounds_required)
    if points:
        chance = rng or random.Random(0)
        options.update(scoring="multiplier", pointsTarget=chance.choice([6, 12, 36, 48]))
        if chance.random() < 0.6:
            options["territoryClaim"] = "keep-a-stack"
        if chance.random() < 0.5:
            options["ringsPerPlayer"] = 24
            for player in state.players:
                player.rings_in_hand = 24
    if real:
        options["realMoves"] = "played"
    if ring:
        options["leaveRing"] = ring
        if (rng or random.Random(0)).random() < 0.8:
            options["leftRings"] = "safe"
    state.rules_options = options
    if rng is not None and rng.random() < 0.6:
        hands = rng.choice([(2, 2), (3, 3), (4, 4), (6, 6), (2, 6), (6, 2), (1, 4), (9, 9)])
        for player, hand in zip(state.players, hands, strict=True):
            player.rings_in_hand = hand
        state.victory_threshold = rng.choice([4, 9, 18, 40])
        if rng.random() < 0.5:
            state.territory_victory_minimum = rng.choice([8, 60])
    return state


def random_board(board: BoardType, rng: random.Random, explicit: bool = False, points: bool = False,
          real: bool = False, ring: str | None = None) -> GameState:
    """A made-up position, not necessarily reachable, aimed at the rules random play rarely meets."""
    from app.models import ChainCaptureState, MarkerInfo, Move, Position, RingStack

    state = start(board, rng if points or ring else None, explicit, points, real, ring)
    cells = [Position(x=x, y=y, z=z) for x, y, z in fts._BOARDS[board][2]]
    at = {(p.x, p.y): p for p in cells}
    aim = rng.choice(["any", "recovery", "lines", "bare", "stuck", "territory", "last player", "tie"])
    mover = rng.choice([1, 2])
    other = 3 - mover
    markers: dict[Position, int] = {}
    collapsed: dict[Position, int] = {}
    stacks: dict[Position, list[int]] = {}

    def steps() -> list[tuple[int, int]]:
        return [(1, 0), (0, 1), (1, -1)] + ([(1, 1)] if board == BoardType.SQUARE8 else [])

    if aim in ("lines", "recovery") or rng.random() < 0.2:
        for _ in range(rng.choice([1, 1, 2, 3])):
            p, (dx, dy), owner = rng.choice(cells), rng.choice(steps()), rng.choice([mover, mover, mover, other])
            run = [at.get((p.x + dx * k, p.y + dy * k)) for k in range(rng.choice([3, 4, 5, 6, 7]))]
            run = [q for q in run if q is not None]
            if aim == "recovery" and run:  # leave a gap, with a marker beside it
                gap = rng.choice(run)
                run.remove(gap)
                beside = [at.get((gap.x + a * k, gap.y + b * k)) for a, b in steps() for k in (1, -1)]
                run.append(rng.choice([q for q in beside if q is not None]))
            markers.update((q, owner) for q in run)
    free = [p for p in cells if p not in markers]
    rng.shuffle(free)
    share = {"any": (.15, .15), "recovery": (.05, .15), "lines": (.05, .05), "bare": (.15, .7),
             "stuck": (.1, .75), "tie": (0, 0), "territory": (.25, .3), "last player": (.1, .45)}[aim]
    for p in free:
        x = rng.random()
        if x < share[0] and p not in markers:
            markers[p] = rng.choice([1, 2])
        elif x < share[0] + share[1]:
            collapsed[p] = rng.choice([1, 2])
    free = [p for p in free if p not in markers and p not in collapsed]
    count = {"bare": rng.choice([0, 1, 1, 2]), "stuck": rng.choice([1, 2, 3])}.get(aim, rng.randint(1, 9))
    for p in free[:count]:
        rings = [rng.choice([1, 2]) for _ in range(rng.choice([1, 1, 2, 3, 4, 5, 7, 7, 25]))]
        if aim == "recovery":
            rings.append(other)
        if aim == "last player" and rng.random() < 0.7:
            rings = [mover] * len(rings)
        stacks[p] = rings
    if aim == "tie":
        # One ring next to a marker on a full board: landing there leaves a bare
        # board with most tie-break steps level.
        p = rng.choice(cells)
        landing = rng.choice([q for a, b in steps() for k in (1, -1) if (q := at.get((p.x + a * k, p.y + b * k)))])
        rest = [q for q in cells if q not in (p, landing)]
        rng.shuffle(rest)
        spare = rng.choice([1, 1, 2, 3])
        stacks = {p: [mover]}
        walled_in = rng.random() < 0.4
        if walled_in:
            rest.append(landing)
            rest.sort(key=lambda q: max(abs(q.x - p.x), abs(q.y - p.y)) < 2)
            spare = rng.choice([0, 2, 2, 3])
        markers = {q: [mover, other][i % 2] if walled_in else rng.choice([mover, other, other])
                   for i, q in enumerate(rest[:spare])}
        if not walled_in:
            markers[landing] = rng.choice([1, 2])
        collapsed = {q: 1 + i % 2 for i, q in enumerate(rest[spare + rng.choice([0, 0, 1]):])}
    for p, rings in stacks.items():
        cap = next((n for n, r in enumerate(reversed(rings)) if r != rings[-1]), len(rings))
        state.board.stacks[p.to_key()] = RingStack(position=p, rings=rings, stackHeight=len(rings), capHeight=cap,
                                                   controllingPlayer=rings[-1])
    for p, owner in markers.items():
        state.board.markers[p.to_key()] = MarkerInfo(player=owner, position=p, type="regular")
    for p, owner in collapsed.items():
        state.board.collapsed_spaces[p.to_key()] = owner
    for player in state.players:
        player.rings_in_hand = 0 if aim == "recovery" else rng.choice([0, 0, 0, 1, 2, 3, 12, 18])
        player.eliminated_rings = rng.choice([0, 1, 1, 2, 3])
        player.territory_spaces = sum(owner == player.player_number for owner in collapsed.values())
    if aim == "tie":
        hand, gone = rng.choice([0, 0, 2]), rng.randint(0, 2)
        for player in state.players:
            player.rings_in_hand = hand + (hand > 0 and rng.choice([0, 0, 1, 3]))
            player.eliminated_rings = gone + (player.player_number == other and rng.random() < 0.7)
    if aim in ("bare", "stuck") and rng.random() < 0.6:  # level the first tie-breaks
        owners = list(collapsed)
        for i, p in enumerate(owners):
            state.board.collapsed_spaces[p.to_key()] = 1 + i % 2
    state.current_player = mover
    controlled = [p for p, rings in stacks.items() if rings[-1] == mover]
    phases = [GamePhase.RING_PLACEMENT] * 3 + [GamePhase.MOVEMENT] * 4 + [
        GamePhase.LINE_PROCESSING, GamePhase.TERRITORY_PROCESSING, GamePhase.FORCED_ELIMINATION, GamePhase.CHAIN_CAPTURE]
    phase = GamePhase.RING_PLACEMENT if explicit else rng.choice(phases)
    if phase == GamePhase.CHAIN_CAPTURE and not controlled:
        phase = GamePhase.MOVEMENT
    state.current_phase = phase
    if phase == GamePhase.CHAIN_CAPTURE:
        p = rng.choice(controlled)
        state.chain_capture_state = ChainCaptureState(playerNumber=mover, startPosition=p, currentPosition=p,
                                                      segments=[], availableMoves=[], visitedPositions=[])
    if phase == GamePhase.MOVEMENT and controlled and rng.random() < 0.4:
        state.must_move_from_stack_key = rng.choice(controlled).to_key()
    if phase == GamePhase.LINE_PROCESSING and rng.random() < 0.3:
        state.pending_line_reward_elimination = True
    history = rng.choice([[], [other], [mover, other], [other, mover], [mover]])
    for i, player in enumerate(history):
        kind = rng.choice([MoveType.PLACE_RING, MoveType.NO_PLACEMENT_ACTION, MoveType.SKIP_PLACEMENT, MoveType.MOVE_STACK])
        state.move_history.append(Move(id=str(i), type=kind, player=player, to=rng.choice(cells),
                                       timestamp=state.last_move_at, thinkTime=0, moveNumber=i + 1))
    if explicit:
        if history:
            required = state.lps_rounds_required
            state.turn_evidence = []
            rotation, available = _evidence_masks(state)
            row_mover = rotation & (1 << (other - 1)) and other
            if row_mover:
                acted = int(bool(available & (1 << (other - 1))))
                state.turn_evidence = [(other, rotation, available, acted, rotation, available)]
                if rotation == 3 and available in (1, 2) and rng.random() < 0.8:
                    # Exclusive rounds just short of the requirement.
                    n = 2 * required - rng.choice([1, 2, 3])
                    seats = [other if k % 2 == 0 else mover for k in range(n)][::-1]
                    state.turn_evidence = [(p, rotation, available, int(bool(available & (1 << (p - 1)))), rotation, available)
                                           for p in seats]
            else:
                state.move_history = []
                state.turn_evidence = None
    else:
        if rng.random() < 0.7:
            # One count per seat; without them the engine starts from the single values below.
            state.lps_counts = {
                seat: LpsCount(tuple((p, rng.random() < 0.6) for p in (seat, 3 - seat)[:rng.randint(0, 2)]),
                               rng.choice([0, 1, 2, 2, 3]), rng.choice([None, 1, 2]), rng.random() < 0.15)
                for seat in rng.choice([(1,), (2,), (1, 2), (2, 1), (1, 2), (2, 1)])
            }
        state.lps_round_index = rng.randint(0, 9)
        state.lps_current_round_first_player = rng.choice([None, 1, 2])
        state.lps_current_round_actor_mask = {p: rng.random() < 0.5 for p in (1, 2) if rng.random() < 0.6}
        state.lps_consecutive_exclusive_rounds = rng.choice([0, 1, 2, 2, 3])
        state.lps_consecutive_exclusive_player = rng.choice([None, 1, 2])
        state.lps_exclusive_player_for_completed_round = rng.choice([None, 1, 2])
    state.victory_threshold = rng.choice([4, 6, 18, 40])
    state.territory_victory_minimum = rng.choice([None, 20, 60])
    if points and rng.random() < 0.9:  # without them the engine starts from none
        out = next(p.eliminated_rings for p in state.players if p.player_number == mover)
        state.turn_points = TurnPoints(
            points=tuple(rng.randrange(state.rules_options["pointsTarget"]) for _ in state.players),
            ringsAtTurnStart=0 if phase == GamePhase.RING_PLACEMENT and out == 0 else rng.randint(0, out),
        )
    if real and rng.random() < 0.8:
        solo = rng.choice([0, 1, 2])
        turns = (None, "real", "recovery", "forced", "lost", "lost-by-choice")
        state.real_moves = RealMoveCount(
            idle=rng.choice([(), (1,), (2,), (other,), (other,)]), solo=solo, soloTurns=solo and rng.choice([1, 2, 2, 3]),
            turn=None if phase == GamePhase.RING_PLACEMENT else rng.choice(turns),
        )
    state.zobrist_hash = None
    # Through JSON, as the service receives it.
    return GameState.model_validate(state.model_dump(mode="json", by_alias=True))


def _evidence_masks(state: GameState) -> tuple[int, int]:
    from app.rules.completed_turns import _masks

    return _masks(state)


STYLES = ("random", "capture", "few placements", "territory", "skip", "recovery")


def choose(rng: random.Random, style: str, state: GameState, moves: list) -> int:
    """Index of the move a random player of this style makes."""
    def some(test):
        return [i for i, m in enumerate(moves) if test(m)]

    prefer: list[int] = []
    if rng.random() < 0.8:
        if style == "capture":
            prefer = some(lambda m: "capture" in m.type.value and not m.type.value.startswith("skip"))
        elif style == "few placements":
            prefer = some(lambda m: m.type == MoveType.PLACE_RING and m.placement_count == 1
                          and not m.placed_on_stack) or some(lambda m: m.type == MoveType.SKIP_PLACEMENT)
        elif style == "territory":
            prefer = some(lambda m: m.type in (MoveType.CHOOSE_TERRITORY_OPTION, MoveType.PROCESS_LINE,
                                               MoveType.CHOOSE_LINE_OPTION)) or some(lambda m: m.type == MoveType.MOVE_STACK)
        elif style == "skip":
            prefer = some(lambda m: m.type.value.startswith("skip"))
        elif style == "recovery":
            prefer = some(lambda m: m.type == MoveType.RECOVERY_SLIDE) or some(
                lambda m: "capture" in m.type.value and not m.type.value.startswith("skip")) or some(
                lambda m: m.type == MoveType.PLACE_RING and m.placed_on_stack)
    return rng.choice(prefer or range(len(moves)))


def some_of(rng: random.Random, limit: int, must: int):
    def pick(moves):
        rest = [i for i in range(len(moves)) if i != must]
        # One of every kind first, then a random sample.
        rng.shuffle(rest)
        seen, first, later = set(), [], []
        for i in rest:
            m = moves[i]
            tag = (m.type, m.recovery_mode, m.recovery_option, m.leaves)
            (later if tag in seen else first).append(i)
            seen.add(tag)
        return [must, *(first + later)[: limit - 1]]
    return pick


def play(compare: Comparison, state: GameState, rng: random.Random, limit: int, steps: int, one_turn: bool = False) -> None:
    """Random play from ``state``, comparing up to ``limit`` moves at every position."""
    styles = {1: rng.choice(STYLES), 2: rng.choice(STYLES)}
    player = state.current_player
    for _ in range(steps):
        if state.game_status != GameStatus.ACTIVE or (one_turn and state.current_player != player):
            return
        chosen: list[int] = []

        def pick(moves, now=state, chosen=chosen):
            if not moves:
                return []
            chosen.append(choose(rng, styles[now.current_player], now, moves))
            return some_of(rng, limit, chosen[0])(moves)

        _, nexts = compare.node(state, pick)
        if not chosen or chosen[0] not in nexts:
            compare.count["play stopped early"] += 1
            return
        state = nexts[chosen[0]]


def parse_seeds(text: str) -> range:
    first, _, last = text.partition(":")
    return range(int(first), int(last or int(first) + 1))


def main() -> None:
    import logging

    logging.disable(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["games", "boards", "file", "verdicts"])
    parser.add_argument("path", nargs="?")
    parser.add_argument("--board", default="square8")
    parser.add_argument("--seeds", type=parse_seeds, default=range(20))
    parser.add_argument("--limit", type=int, default=12, help="moves applied at each position")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--walks", type=int, default=5)
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--node-limit", type=int, default=20000)
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument("--explicit", action="store_true")
    parser.add_argument("--points", action="store_true", help="multiplier scoring and the claim rule")
    parser.add_argument("--library", default=str(fts.LIBRARY))
    parser.add_argument("--out")
    args = parser.parse_args()
    compare = Comparison(fts.Core(args.library))
    timings = []
    part, parts = map(int, args.part.split("/"))
    if args.mode == "games":
        for seed in args.seeds:
            rng = random.Random(f"{args.board}-{seed}")
            compare.count["games"] += 1
            play(compare, start(BoardType(args.board), rng, args.explicit, args.points), rng, args.limit, args.steps)
    elif args.mode == "boards":
        for seed in args.seeds:
            rng = random.Random(f"{args.board}-board-{seed}-{args.explicit}")
            compare.count["made-up positions"] += 1
            play(compare, random_board(BoardType(args.board), rng, args.explicit, args.points), rng, args.limit, min(args.steps, 30))
    else:
        with open(args.path) as lines:
            for i, text in enumerate(lines):
                if i % parts != part:
                    continue
                state = GameState.model_validate(json.loads(text)["state"])
                compare.count["positions"] += 1
                if args.mode == "file":
                    rng = random.Random(i)
                    compare.node(state)
                    for _ in range(args.walks):
                        play(compare, state, rng, args.limit, args.steps, one_turn=True)
                else:
                    got = compare.verdict(state, args.node_limit, args.ordered)
                    if got:
                        timings.append([i, *got])
    used = resource.getrusage(resource.RUSAGE_SELF)
    report = {"args": sys.argv[1:], "count": dict(sorted(compare.count.items())), "differences": compare.differences,
              "timings": timings, "cpu": round(used.ru_utime + used.ru_stime, 1)}
    if args.out:
        with open(args.out, "w") as out:
            json.dump(report, out)
    print(json.dumps({"count": report["count"], "cpu": report["cpu"]}, indent=1))
    for d in compare.differences[:5]:
        print({k: v for k, v in d.items() if k != "state"})


if __name__ == "__main__":
    main()
