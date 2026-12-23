#!/usr/bin/env python
"""Differential check of MutableGameState make/unmake against the rules engine.

Plays seeded random games with ``RulesEngine.get_valid_moves`` /
``RulesEngine.apply_move`` (the path legacy minimax search uses) and, along
the same game, keeps one ``MutableGameState`` advanced with ``make_move``.
After every action it compares the two states field by field, compares the
legal-move sets, and checks that ``unmake_move`` restores the state and its
zobrist hash exactly. A diverged mutable state is rebuilt from the engine
state so that each action is checked from a correct starting point.

Usage (from ai-service/):
    python scripts/mutable_state_parity.py --games 20 --out out.json
    python scripts/mutable_state_parity.py --configs square8:2,hex8:2 --games 5
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from app.ai.mcts_tree import _move_key  # noqa: E402
from app.models import BoardType, GameStatus  # noqa: E402
from app.rules.factory import get_rules_engine  # noqa: E402
from app.rules.mutable_state import MutableGameState  # noqa: E402
from app.training.initial_state import create_initial_state  # noqa: E402

DEFAULT_CONFIGS = "square8:2,hex8:2,square8:3,hex8:4"


def _val(x):
    return getattr(x, "value", x)


def project(state) -> dict:
    """Comparable view of every rules-relevant field of a GameState."""
    b = state.board
    ccs = state.chain_capture_state
    return {
        "phase": _val(state.current_phase),
        "player": state.current_player,
        "status": _val(state.game_status),
        "winner": state.winner,
        "stacks": {
            k: (tuple(s.rings), s.stack_height, s.cap_height, s.controlling_player)
            for k, s in b.stacks.items()
        },
        "markers": {k: m.player for k, m in b.markers.items()},
        "collapsed": dict(b.collapsed_spaces),
        "board_eliminated": {str(k): v for k, v in b.eliminated_rings.items() if v},
        "players": tuple(
            (p.player_number, p.rings_in_hand, p.eliminated_rings, p.territory_spaces)
            for p in sorted(state.players, key=lambda p: p.player_number)
        ),
        "total_eliminated": state.total_rings_eliminated,
        "chain_capture": None if ccs is None else ccs.model_dump(mode="json"),
        "must_move": state.must_move_from_stack_key,
        "pending_line_elim": bool(state.pending_line_reward_elimination),
        "lps": (
            state.lps_round_index,
            tuple(sorted((int(k), bool(v)) for k, v in state.lps_current_round_actor_mask.items())),
            state.lps_current_round_first_player,
            state.lps_exclusive_player_for_completed_round,
            state.lps_consecutive_exclusive_rounds,
            state.lps_consecutive_exclusive_player,
        ),
        "history_len": len(state.move_history),
        "zobrist": state.zobrist_hash,
    }


def diff_fields(a: dict, b: dict) -> list[str]:
    return [k for k in a if a[k] != b[k]]


def legal_keys(engine, state) -> frozenset:
    if _val(state.game_status) != "active":
        return frozenset()
    return frozenset(_move_key(m) for m in engine.get_valid_moves(state, state.current_player))


def view_state(m: MutableGameState):
    """GameState rebuilt from the view's own fields (not a cached engine state)."""
    build = getattr(m, "_build_immutable", None)
    return build() if build is not None else m.to_immutable()


def mutable_terminal(m: MutableGameState) -> tuple[bool, int | None]:
    return bool(m.is_game_over()), m.get_winner()


class Tally:
    def __init__(self) -> None:
        self.actions = 0
        self.diverged_actions = 0
        self.by_field: collections.Counter = collections.Counter()
        self.by_cause: collections.Counter = collections.Counter()
        self.examples: dict[str, dict] = {}
        self.unmake_failures = 0
        self.exceptions: collections.Counter = collections.Counter()
        self.games = 0
        self.games_finished = 0
        self.end_kinds: collections.Counter = collections.Counter()
        self.per_config: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    def note(self, cfg: str, cause: str, example: dict) -> None:
        self.by_cause[cause] += 1
        self.per_config[cfg][cause] += 1
        self.examples.setdefault(cause, example)


def play_game(engine, bt: BoardType, n: int, seed: int, max_plies: int, tally: Tally,
              check_legal: bool) -> None:
    cfg = f"{bt.value}:{n}p"
    rng = random.Random(seed)
    state = create_initial_state(bt, n)
    m = MutableGameState.from_immutable(state)
    tally.games += 1
    for ply in range(max_plies):
        if _val(state.game_status) != "active":
            tally.games_finished += 1
            p1 = {p.player_number: p for p in state.players}
            if state.board.stacks:
                kind = "ended_with_stacks"
            elif any(p.rings_in_hand for p in state.players):
                kind = "bare_board_rings_in_hand"
            else:
                kind = "bare_board_no_rings"
            win = p1.get(state.winner)
            if win is not None and win.eliminated_rings >= state.victory_threshold:
                kind += ":ring_threshold"
            tally.end_kinds[kind] += 1
            break
        moves = engine.get_valid_moves(state, state.current_player)
        if not moves:
            tally.note(cfg, "engine:no_moves_while_active", {"seed": seed, "ply": ply})
            break
        move = rng.choice(moves)
        mtype = _val(move.type)
        tally.actions += 1
        nxt = engine.apply_move(state, move)
        want = project(nxt)

        before = project(view_state(m))
        h_before = m.zobrist_hash
        try:
            undo = m.make_move(move)
        except Exception as exc:  # noqa: BLE001 - classify every failure
            tally.diverged_actions += 1
            tally.exceptions[f"{mtype}:{type(exc).__name__}"] += 1
            tally.note(cfg, f"{mtype}->exception:{type(exc).__name__}",
                       {"seed": seed, "ply": ply, "error": str(exc)[:200]})
            m = MutableGameState.from_immutable(nxt)
            state = nxt
            continue

        got = project(view_state(m))
        fields = diff_fields(want, got)
        over, winner = mutable_terminal(m)
        want_over = _val(nxt.game_status) != "active"
        if over != want_over:
            fields.append("is_game_over")
        elif want_over and winner != nxt.winner:
            fields.append("get_winner")
        if m.current_player != nxt.current_player and "player" not in fields:
            fields.append("player_property")
        cached = m.to_immutable()
        if cached is not view_state(m) and project(cached) != got:
            fields.append("to_immutable_vs_view")

        legal_diff = False
        if check_legal and not fields:
            try:
                legal_diff = legal_keys(engine, view_state(m)) != legal_keys(engine, nxt)
            except Exception:  # noqa: BLE001
                legal_diff = True
            if legal_diff:
                fields.append("legal_moves")

        if fields:
            tally.diverged_actions += 1
            for f in fields:
                tally.by_field[f] += 1
            # Cause = the move type plus the most upstream field that differs.
            order = ["status", "winner", "is_game_over", "get_winner", "phase", "player",
                     "stacks", "markers", "collapsed", "players", "board_eliminated",
                     "total_eliminated", "chain_capture", "must_move", "pending_line_elim",
                     "lps", "history_len", "legal_moves", "zobrist", "player_property",
                     "to_immutable_vs_view"]
            primary = next(f for f in order if f in fields)
            detail = {"seed": seed, "ply": ply, "fields": fields,
                      "phase_before": before["phase"]}
            if primary in ("phase", "player", "status", "winner"):
                detail["want"] = {k: want[k] for k in ("phase", "player", "status", "winner")}
                detail["got"] = {k: got[k] for k in ("phase", "player", "status", "winner")}
            tally.note(cfg, f"{mtype}->{primary}", detail)

        # unmake must restore exactly, including the hash.
        try:
            m.unmake_move(undo)
            restored = project(view_state(m))
            if restored != before or m.zobrist_hash != h_before:
                tally.unmake_failures += 1
                tally.note(cfg, f"{mtype}->unmake:" + ",".join(diff_fields(before, restored) or ["zobrist"]),
                           {"seed": seed, "ply": ply})
                m = MutableGameState.from_immutable(state)
            m.make_move(move)
        except Exception as exc:  # noqa: BLE001
            tally.unmake_failures += 1
            tally.note(cfg, f"{mtype}->unmake_exception:{type(exc).__name__}",
                       {"seed": seed, "ply": ply, "error": str(exc)[:200]})

        if fields:
            m = MutableGameState.from_immutable(nxt)
        state = nxt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=DEFAULT_CONFIGS)
    ap.add_argument("--games", type=int, default=10, help="games per config")
    ap.add_argument("--seed", type=int, default=1221)
    ap.add_argument("--max-plies", type=int, default=600)
    ap.add_argument("--no-legal", action="store_true", help="skip legal-move set comparison")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    engine = get_rules_engine()
    tally = Tally()
    t0 = time.process_time()
    for spec in a.configs.split(","):
        bt_s, n_s = spec.split(":")
        bt, n = BoardType(bt_s), int(n_s)
        for g in range(a.games):
            play_game(engine, bt, n, a.seed * 1000 + g * 7 + n, a.max_plies, tally,
                      check_legal=not a.no_legal)
        print(f"{spec}: games={a.games} cumulative actions={tally.actions} "
              f"diverged={tally.diverged_actions} cpu={time.process_time() - t0:.0f}s", flush=True)

    report = {
        "configs": a.configs, "games_per_config": a.games, "seed": a.seed,
        "games": tally.games, "games_finished": tally.games_finished,
        "actions": tally.actions, "diverged_actions": tally.diverged_actions,
        "unmake_failures": tally.unmake_failures,
        "end_kinds": dict(tally.end_kinds.most_common()),
        "by_cause": dict(tally.by_cause.most_common()),
        "by_field": dict(tally.by_field.most_common()),
        "per_config": {k: dict(v.most_common()) for k, v in tally.per_config.items()},
        "examples": tally.examples,
        "cpu_s": round(time.process_time() - t0, 1),
    }
    text = json.dumps(report, indent=1, default=str)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(json.dumps({k: report[k] for k in ("games", "games_finished", "actions", "diverged_actions",
                                             "unmake_failures", "end_kinds", "cpu_s")}))
    print(json.dumps(report["by_cause"], indent=1))
    return 0 if tally.diverged_actions == 0 and tally.unmake_failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
