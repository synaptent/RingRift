"""Local, two-seat search experiments. No ratings, training or model installation."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter
from statistics import mean

from app.ai.mcts_tree import _move_key
from app.ai.turn_budget import DECISION_FRACTIONS, EXPLICIT_FRACTIONS, TurnBudget, decision_allowance
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, Move, MoveType
from app.rules.core import hash_game_state
from app.training.initial_state import create_initial_state


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def legal(state):
    options = GameEngine.get_valid_moves(state, state.current_player)
    if options:
        return options
    requirement = GameEngine.get_phase_requirement(state, state.current_player)
    require(requirement, "no legal action or phase requirement")
    return [GameEngine.synthesize_bookkeeping_move(requirement, state)]


def _choice_key(move):
    """The move's key. A region is known by its squares, whichever of them ``to`` names."""
    if move.type == MoveType.CHOOSE_TERRITORY_OPTION and any(
        move.to in region.spaces for region in move.disconnected_regions or ()
    ):
        # Moves name the first square the region scan lists, and that order has changed before.
        move = move.model_copy(update={"to": None})
    return _move_key(move)


def canonical(options, move):
    key = _choice_key(move)
    for option in options:
        if _choice_key(option) == key:
            return option
    raise ValueError("illegal move")


def fingerprint(state):
    """Use the recorded-playback fingerprint, including pending turn evidence."""
    return hashlib.sha256(hash_game_state(state).encode()).hexdigest()[:16]


def position(plan, opening):
    GameEngine.clear_cache()
    versioned = plan.get("format") == 4
    options = {"swapRuleEnabled": plan["swap"]}
    if versioned:
        require(plan.get("turn_protocol") == "explicit-v2", "unknown turn protocol")
        options["turnProtocol"] = "explicit-v2"
        require(isinstance(opening.get("fingerprints"), list)
                and len(opening["fingerprints"]) == len(opening["moves"]), "missing opening fingerprints")
    else:
        require("turn_protocol" not in plan and "fingerprints" not in opening, "turn protocol mismatch")
    state = create_initial_state(BoardType(plan["board"]), 2).model_copy(
        update={"id": digest([plan, opening]), "rules_options": options}
    )
    for index, record in enumerate(opening["moves"]):
        require(state.game_status == GameStatus.ACTIVE, "trailing opening move")
        recorded = Move.model_validate(record)
        if versioned:
            require(recorded.move_number == index + 1, "opening sequence mismatch")
            require(record.get("phase", state.current_phase.value) == state.current_phase.value, "opening phase mismatch")
        move = canonical(legal(state), recorded)
        require(move.type != MoveType.SWAP_SIDES, "opening fixes the swap decision")
        state = GameEngine.apply_move(state, move)
        if versioned:
            require(opening["fingerprints"][index] == fingerprint(state), "opening fingerprint mismatch")
    require(state.game_status == GameStatus.ACTIVE, "terminal opening")
    return state


def seat_map(initial):
    return {initial: "candidate", 3 - initial: "incumbent"}


def apply(state, move, seats):
    after = GameEngine.apply_move(state, move)
    if move.type == MoveType.SWAP_SIDES:
        seats[1], seats[2] = seats[2], seats[1]
    return after


def finish(state, seats):
    require(state.game_status == GameStatus.COMPLETED, "unfinished")
    require(state.winner in (None, 1, 2), "invalid winner")
    return {
        "winner": state.winner,
        "outcome": seats[state.winner] if state.winner else "draw",
        "hash": hash_game_state(state),
    }


def play_leg(plan, opening, initial, build, *, max_actions=1800, now=time.monotonic):
    """Create both controllers before the clock. Failure stays in the denominator."""
    row = {
        "candidate_seat": initial,
        "opening": digest(opening),
        "plan": digest(plan),
        "seed": opening["seed"],
        "steps": [],
        "error": None,
    }
    try:
        seats = seat_map(initial)
        state = position(plan, opening)
        cold = now()
        engines = {
            (arm, seat): build(arm, seat, opening["seed"])
            for arm in seats.values()
            for seat in (1, 2)
            if plan["swap"] or seats[seat] == arm
        }
        row["setup_ms"] = (now() - cold) * 1000
        clock = None
        while state.game_status == GameStatus.ACTIVE:
            require(len(row["steps"]) < max_actions, "action cap")
            seat = state.current_player
            arm = seats[seat]
            if clock is None or clock.owner != (state.id, seat):
                clock = TurnBudget(state, plan["turn_ms"], now=now)
            options = legal(state)
            step = {"seat": seat, "arm": arm, "legal": len(options), "phase": state.current_phase.value}
            row["steps"].append(step)
            if len(options) == 1:
                move = options[0]
            else:
                player = engines[arm, seat]
                start = now()
                with clock.decision(state, player.config):
                    step["remaining_ms"] = clock.remaining_at_decision_ms
                    step["allowance_ms"] = player.config.think_time
                    move, step["work"] = player.choose(state)
                    step["search_ms"] = (now() - start) * 1000
                move = canonical(options, move)
            step["move"] = move.model_dump(by_alias=True, mode="json", exclude_none=True)
            state = apply(state, move, seats)
            step["hash"] = hash_game_state(state)
            step["turn_ms"] = (now() - clock.start) * 1000
            clock.check()
        row.update(finish(state, seats))
    except Exception as exc:  # noqa: BLE001 - retain failed leg in the report
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _valid_time(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _histogram(counts, total):
    result = {}
    for key, count in counts.items():
        # Before serialization, bucket keys are integers. JSON uses decimal strings.
        require(
            (type(key) is int or (type(key) is str and key == str(int(key))))
            and int(key) >= 0 and int(key) not in result
            and type(count) is int and count > 0, "invalid histogram",
        )
        result[int(key)] = count
    require(sum(result.values()) == total, "invalid simulations")
    return result


def validate_work(spec, work, move, legal_count):
    require(
        work["sha256"] == spec["sha256"]
        and work["engine"] == spec["engine"]
        and work["eval"] == spec["eval"]
        and work["fallback"] is None,
        "identity or fallback",
    )
    calls, positions = work["inference_calls"], work["inference_positions"]
    require(
        type(calls) is int and type(positions) is int and 0 <= calls <= positions
        and bool(calls) == bool(positions) and (spec["sha256"] or not calls),
        "invalid inference accounting",
    )
    if move.type == MoveType.SWAP_SIDES:
        require(work["search_mode"] == "swap", "invalid swap evidence")
        return
    require(work["search_mode"] == spec["mode"], "wrong search mode")
    sims = work["total_simulations"]
    require(type(sims) is int and sims > 0, "invalid simulations")
    depths = _histogram(work["depth_counts"], sims)
    turns = _histogram(work["opponent_turn_counts"], sims)
    # Every completed opposing turn consumes at least one recorded tree step.
    for threshold in turns:
        require(
            sum(n for d, n in depths.items() if d >= threshold)
            >= sum(n for t, n in turns.items() if t >= threshold), "impossible path counts",
        )
    candidates = work["candidates_visited"]
    require(type(candidates) is int and 0 < candidates <= legal_count, "invalid coverage")
    require(type(work["nodes_expanded"]) is int and work["nodes_expanded"] >= 0, "invalid nodes")
    if spec["sha256"]:
        require(work["inference_calls"] > 0, "no observed network inference")


def replay(plan, opening, leg, initial):
    if plan.get("format") in (3, 4):
        fractions = EXPLICIT_FRACTIONS if plan["format"] == 4 else DECISION_FRACTIONS
        require(plan["fractions"] == fractions, "unknown clock policy")
    require(leg["error"] is None, str(leg["error"]))
    require(_valid_time(leg["setup_ms"]), "invalid setup duration")
    require(
        leg["candidate_seat"] == initial
        and leg["opening"] == digest(opening)
        and leg["plan"] == digest(plan)
        and leg["seed"] == opening["seed"],
        "manifest mismatch",
    )
    seats = seat_map(initial)
    state = position(plan, opening)
    previous, elapsed = None, 0
    searched = set()
    for step in leg["steps"]:
        seat = state.current_player
        arm = seats[seat]
        require(
            state.game_status == GameStatus.ACTIVE
            and step["seat"] == seat
            and step["arm"] == arm
            and step["phase"] == state.current_phase.value,
            "turn mismatch",
        )
        if seat != previous:
            previous, elapsed = seat, 0
        options = legal(state)
        recorded = Move.model_validate(step["move"])
        move = canonical(options, recorded)
        require(type(step["legal"]) is int and len(options) == step["legal"], "legal count mismatch")
        require(
            _valid_time(step["turn_ms"]) and elapsed <= step["turn_ms"] < plan["turn_ms"],
            "deadline",
        )
        if len(options) > 1:
            remaining = step["remaining_ms"]
            require(
                type(remaining) is int and 0 < remaining <= plan["turn_ms"] - elapsed + 0.001
                and remaining + 1 >= plan["turn_ms"] - step["turn_ms"] - 0.001
                and type(step["allowance_ms"]) is int
                and step["allowance_ms"] == decision_allowance(
                    step["phase"], remaining, legacy=plan.get("format") == 2, explicit=plan.get("format") == 4
                )
                and _valid_time(step["search_ms"])
                and step["search_ms"] <= step["turn_ms"] - elapsed + 0.001,
                "invalid time",
            )
            validate_work(plan[arm], step["work"], move, len(options))
            if move.type != MoveType.SWAP_SIDES:
                searched.add(arm)
        else:
            require(
                not {"work", "search_ms", "allowance_ms", "remaining_ms"}.intersection(step),
                "forced step claims a search",
            )
        elapsed = step["turn_ms"]
        state = apply(state, move, seats)
        require(hash_game_state(state) == step["hash"], "replay mismatch")
    result = finish(state, seats)
    require(all(leg[k] == v for k, v in result.items()), "result mismatch")
    require(len(searched) == 2, "no observed search for both opponents")
    return result["outcome"]


def validate_openings(openings):
    """Reject duplicate starts even if only the IDs or clocks were changed."""
    require(isinstance(openings, list) and openings, "empty openings")
    keys, seeds, starts = set(), set(), set()
    for opening in openings:
        seed = opening["seed"]
        require(type(seed) is int and 0 <= seed < 2**32 and seed not in seeds, "invalid or duplicate seed")
        seeds.add(seed)
        require(isinstance(opening["moves"], list), "invalid opening")
        key = digest([_move_key(Move.model_validate(m)) for m in opening["moves"]])
        require(key not in keys, "duplicate opening")
        keys.add(key)
        if opening.get("fingerprints"):
            start = opening["fingerprints"][-1]
            require(start not in starts, "duplicate opening position")
            starts.add(start)


def _accumulate_work(summary, leg):
    for step in leg["steps"]:
        if "work" not in step:
            continue
        totals = summary.setdefault(step["arm"], Counter())
        w = step["work"]
        if w["search_mode"] == "swap":
            totals["swaps"] += 1
            continue
        totals.update(
            decisions=1, search_ms=step["search_ms"], simulations=w["total_simulations"],
            nodes_expanded=w["nodes_expanded"], inference_calls=w["inference_calls"],
            inference_positions=w["inference_positions"],
            paths_with_opponent_turn=sum(n for k, n in w["opponent_turn_counts"].items() if int(k)),
            low_mass_decisions=int(w.get("prior_source") == "low_mass"),
        )


def summarize(plan, openings, pairs):
    """Reject extra records. A missing or corrupt leg excludes its entire opening."""
    validate_openings(openings)
    work = {}
    require(all(type(i) is int and 0 <= i < len(openings) for i in pairs), "unknown opening")
    scores, excluded = [], []
    results = {1: Counter(), 2: Counter()}
    for index, opening in enumerate(openings):
        order = (1, 2) if index % 2 == 0 else (2, 1)
        legs = pairs.get(index, [])
        if len(legs) != 2:
            excluded.append({"index": index, "reason": "missing or duplicate legs"})
            continue
        outcomes, errors = {}, []
        for seat, leg in zip(order, legs, strict=True):
            try:
                outcomes[seat] = replay(plan, opening, leg, seat)
            except Exception as exc:  # noqa: BLE001 - retain failed leg in the report
                errors.append({"seat": seat, "reason": str(exc)})
        if errors:
            excluded.append({"index": index, "errors": errors})
            continue
        for leg in legs:
            _accumulate_work(work, leg)
        for seat, outcome in outcomes.items():
            results[seat][outcome] += 1
        scores.append(mean({"candidate": 1, "draw": 0.5, "incumbent": 0}[o] for o in outcomes.values()))
    interval = None
    if len(scores) >= 2:
        rng = random.Random(1215)
        samples = sorted(mean(rng.choices(scores, k=len(scores))) for _ in range(4000))
        interval = [samples[99], samples[3899]]
    return {
        "expected_pairs": len(openings),
        "attempted_legs": sum(map(len, pairs.values())),
        "complete": len(scores) == len(openings),
        "work_by_arm": work,
        "valid_pairs": len(scores),
        "excluded_pairs": excluded,
        "by_initial_candidate_seat": results,
        "score": mean(scores) if scores else None,
        "paired_bootstrap_95": interval,
        "replay": "Python only",
        "promotion": False,
    }
