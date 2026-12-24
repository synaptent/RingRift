"""Probe one private opponent or run ONE pair from a frozen list. Never installs weights.

Run with PYTHONPATH=. from ai-service. Only controlled, matched randomness and
CPU execution are supported. Pair results are experimental until TS validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

# Service imports emit diagnostics. Keep stdout a single JSON document.
with redirect_stdout(sys.stderr):
    from app.ai.heuristic_weights import HEURISTIC_WEIGHT_PROFILES
    from app.ai.inference_evidence import observe_search
    from app.ai.mcts_work import observe_mcts
    from app.ai.serving_checkpoint import QUARANTINED, checkpoint_digest, checksum_matches, serving_path
    from app.ai.turn_budget import DECISION_FRACTIONS, EXPLICIT_FRACTIONS, TurnBudget
    from app.evaluation.search_pairs import (
        canonical,
        digest,
        legal,
        play_leg,
        position,
        require,
        summarize,
        validate_openings,
        validate_work,
    )
    from app.main import _create_ai_instance, get_ladder_tier_config
    from app.models import AIConfig, AIType, BoardType, MoveType

ROOT = Path(__file__).resolve().parents[2]
# "level7" is what the other arms are compared with: the engine and network that
# the level table gives level 7 today, but without its turn guard. The others are
# private experiments and keep their own engine whatever the table says.
ARMS = {
    "level7": (7, "legacy"),
    "neural-mcts": (8, "legacy"),
    "hybrid-reply": (9, "reply"),
    "hybrid-tree": (9, "tree"),
    "neural-reply": (10, "reply"),
    "neural-tree": (10, "tree"),
}


def resolve(board, name, path, expected):
    level, mode = ARMS[name]
    require(board in ("square8", "hex8"), "unsupported board")
    tier = get_ladder_tier_config(level, BoardType(board), 2)
    live = get_ladder_tier_config(7, BoardType(board), 2)
    if name == "level7":
        engine, neural = live.ai_type, live.use_neural_net
        # Only MCTS reports the work that validate_work asks of this arm.
        require(engine == AIType.MCTS, f"{board} level 7 plays {engine.value}, which this script cannot measure")
    else:
        engine, neural = AIType.MCTS if mode == "legacy" else AIType.GUMBEL_MCTS, True
        require(
            name != "neural-mcts" or (live.ai_type, live.use_neural_net) != (AIType.MCTS, True),
            f"{board} level 7 is already neural MCTS",
        )
    sha = None
    if neural:
        require(path and expected, "explicit experimental file and SHA-256 required")
        requested = path
        path = path.resolve(strict=True)
        # Use the service resolver with an explicit private alias. Never search
        # other directories if the requested experimental bytes are absent.
        # Look up as this arm's engine, not the live one: minimax loads other files.
        arm = replace(tier, ai_type=engine, use_neural_net=True, model_id=path.name)
        actual = serving_path(path.parent, arm)
        require(actual and actual.resolve() == path, "unresolved checkpoint")
        sha = checkpoint_digest(actual)
        require(sha and sha == expected and sha not in QUARANTINED, "wrong or quarantined checkpoint")
        require(checksum_matches(requested, sha), "checkpoint checksum mismatch")
    return {
        "name": name,
        "level": level,
        "engine": engine.value,
        "mode": mode,
        "sha256": sha,
        "eval": "heuristic" if not neural else ("hybrid" if level == 9 else "nn"),
        "profile": tier.heuristic_profile_id,
        "randomness": 0.0,
    }


# Include overrides that change work, priors, or evaluation. Never export
# arbitrary environment values into shareable match receipts.
SEARCH_SETTINGS = {
    "RINGRIFT_BATCH_EVAL_THRESHOLD",
    "RINGRIFT_DISABLE_MPS",
    "RINGRIFT_DISABLE_NEURAL_NET",
    "RINGRIFT_EARLY_TERM_MIN_MOVES",
    "RINGRIFT_EARLY_TERM_THRESHOLD",
    "RINGRIFT_FORCE_CPU",
    "RINGRIFT_GPU_GUMBEL_DISABLE",
    "RINGRIFT_GPU_GUMBEL_SHADOW_VALIDATE",
    "RINGRIFT_GPU_MCTS_DISABLE",
    "RINGRIFT_GPU_MCTS_SHADOW_VALIDATE",
    "RINGRIFT_GPU_TREE_SHADOW_RATE",
    "RINGRIFT_GUMBEL_FILL_TIME",
    "RINGRIFT_GUMBEL_HEURISTIC",
    "RINGRIFT_GUMBEL_MAX_SIMS",
    "RINGRIFT_GUMBEL_RANK_NOISE",
    "RINGRIFT_GUMBEL_ROOT_MIN_SIMS",
    "RINGRIFT_GUMBEL_ROOT_WIDTH",
    "RINGRIFT_GUMBEL_SIGMA",
    "RINGRIFT_GUMBEL_TREE_CPUCT",
    "RINGRIFT_GUMBEL_TREE_PRIOR",
    "RINGRIFT_GUMBEL_TREE_SEARCH",
    "RINGRIFT_GUMBEL_TREE_WAVE",
    "RINGRIFT_MCTS_ASYNC_NN_EVAL",
    "RINGRIFT_MCTS_HEURISTIC_VALUE_SCALE",
    "RINGRIFT_MCTS_LEAF_BATCH_SIZE",
    "RINGRIFT_MIN_LEGAL_POLICY_MASS",
    "RINGRIFT_NN_ARCHITECTURE",
    "RINGRIFT_NN_EVAL_BATCH_TIMEOUT_MS",
    "RINGRIFT_NN_EVAL_MAX_BATCH",
    "RINGRIFT_NN_EVAL_QUEUE",
    "RINGRIFT_NN_MEMORY_TIER",
    "RINGRIFT_NN_RESOLVE_MAX_PROBE",
    "RINGRIFT_PARALLEL_MIN_MOVES",
    "RINGRIFT_PARALLEL_WORKERS",
    "RINGRIFT_REQUIRE_NEURAL_NET",
    "RINGRIFT_USE_BATCH_EVAL",
    "RINGRIFT_USE_FAST_TERRITORY",
    "RINGRIFT_USE_MAKE_UNMAKE",
    "RINGRIFT_USE_MOVE_CACHE",
    "RINGRIFT_USE_PARALLEL_EVAL",
    "RINGRIFT_VECTOR_VALUE_HEAD",
}


def source_hash():
    # Read content, including local changes. Avoid Git subprocesses or writes.
    sources = [Path(__file__).resolve(), ROOT / "RULES_CANONICAL_SPEC.md"]
    # Both package shims execute code kept under archive/deprecated_ai.
    # An edit there changes play even with identical app/ files.
    for folder, pattern in (
        ("ai-service/app", "*.py"),
        ("ai-service/archive/deprecated_ai", "*.py"),
        ("src/shared/engine", "*.ts"),
        ("src/shared/types", "*.ts"),
    ):
        sources.extend((ROOT / folder).rglob(pattern))
    return digest([(str(p.relative_to(ROOT)), hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(sources)])


def manifest(args, openings):
    versioned = getattr(args, "explicit_turns", False)
    return {
        "format": 4 if versioned else 3,
        **({"turn_protocol": "explicit-v2"} if versioned else {}),
        "fractions": (EXPLICIT_FRACTIONS if versioned else DECISION_FRACTIONS).copy(),
        "board": args.board,
        "players": 2,
        "swap": args.swap,
        "turn_ms": args.turn_ms or (9600 if args.board == "square8" else 10000),
        "incumbent": resolve(args.board, "level7", args.model, args.sha256),
        "candidate": resolve(args.board, args.arm, args.model, args.sha256),
        "source": source_hash(),
        "heuristic_profiles": digest(HEURISTIC_WEIGHT_PROFILES),
        "rules": checkpoint_digest(ROOT / "RULES_CANONICAL_SPEC.md"),
        "openings": digest(openings),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "workers": 1,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "os": platform.platform(),
        "search_env": {
            k: v
            for k, v in os.environ.items()
            if k in SEARCH_SETTINGS
        },
    }


class Controller:
    def __init__(self, plan, arm, seat, seed, model):
        spec = self.spec = plan[arm]
        self.requested = model if spec["sha256"] else None
        self.path = model.resolve(strict=True) if spec["sha256"] else None
        gumbel = spec["mode"] != "legacy"
        turn_ms = plan["turn_ms"]
        budget = 64 if turn_ms <= 5000 else 128 if turn_ms <= 10000 else 200 if turn_ms <= 20000 else 400
        self.config = AIConfig(
            difficulty=spec["level"],
            randomness=0.0,
            rngSeed=seed,
            think_time=turn_ms,
            heuristic_profile_id=spec["profile"],
            num_players=2,
            board_type=plan["board"],
            use_neural_net=bool(self.path),
            nn_model_id=str(self.path) if self.path else None,
            allow_fresh_weights=False,
            use_nnue_policy_priors=False,
            use_incremental_search=False,
            use_gpu_tree=gumbel,
            gpu_tree_eval_mode=spec["eval"] if gumbel else "hybrid",
            gumbel_simulation_budget=budget,
        )
        self.ai = _create_ai_instance(AIType(spec["engine"]), seat, self.config, board_type=BoardType(plan["board"]))
        self.config = self.ai.config
        if gumbel:
            self.ai._gpu_tree_search_mode = spec["mode"]
        self.calls = self.positions = 0
        if self.path:
            net = self.ai.neural_net
            require(net and net.model is not None, "network not loaded")
            require(str(next(net.model.parameters()).device) == "cpu", "unexpected model device")
            if not gumbel and plan["board"] == "hex8":
                require(self.ai.hex_model is net.model, "unverified hex model")
        self.verify()

    def verify(self):
        net = self.ai.neural_net
        if self.path:
            path = getattr(net, "loaded_checkpoint_path", None)
            require(
                path and Path(path).resolve() == self.path
                and getattr(net, "loaded_checkpoint_sha256", None) == self.spec["sha256"]
                and self.requested.resolve(strict=True) == self.path
                and checkpoint_digest(self.path) == self.spec["sha256"]
                and checksum_matches(self.requested, self.spec["sha256"]),
                "model identity mismatch",
            )
        else:
            require(net is None and not getattr(self.ai, "nnue_policy_model", None), "unexpected neural model")

    def _count_forward(self, module, inputs, output):
        self.calls += 1
        self.positions += len(inputs[0])

    def choose(self, state):
        self.calls = self.positions = 0
        hook = self.ai.neural_net.model.register_forward_hook(self._count_forward) if self.path else None
        try:
            with observe_search() as evidence, observe_mcts() as work:
                move = self.ai.select_move(state)
        finally:
            if hook is not None:
                hook.remove()
        require(not evidence.failure, f"fallback: {evidence.failure}")
        self.verify()
        require(move is not None, "missing move")
        report = {k: self.spec[k] for k in ("sha256", "engine", "eval")}
        report.update(fallback=evidence.failure, inference_calls=self.calls, inference_positions=self.positions)
        if move.type == MoveType.SWAP_SIDES:
            report.update(search_mode="swap")
        elif self.spec["mode"] == "legacy":
            report.update(
                search_mode=work.search_mode,
                nodes_expanded=work.nodes_expanded,
                total_simulations=work.total_simulations,
                candidates_visited=work.candidates_visited,
                depth_counts=dict(work.depth_counts),
                opponent_turn_counts=dict(work.opponent_turn_counts),
            )
        else:
            stats = self.ai.get_search_stats()
            require(stats and self.ai._gpu_gumbel_mcts.config.eval_mode == self.spec["eval"], "wrong evaluator")
            require(
                str(self.ai._gpu_gumbel_mcts.config.device) == "cpu" and not self.ai._gpu_available,
                "unexpected search device",
            )
            report.update(
                {
                    k: stats[k]
                    for k in (
                        "search_mode",
                        "total_simulations",
                        "depth_counts",
                        "opponent_turn_counts",
                        "legal_policy_mass",
                        "ordinary_policy_mass",
                        "prior_source",
                    )
                }
            )
            report.update(
                nodes_expanded=stats["nodes_explored"] - 1,
                candidates_visited=sum(n > 0 for n in stats["visit_counts"].values()),
            )
        return move, report


def reset(seed):
    from app.ai.gumbel_mcts_ai import GumbelMCTSAI

    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    GumbelMCTSAI._SECONDS_PER_SIM.clear()


def probe(plan, model, opening):
    reset(opening["seed"])
    state = position(plan, opening)
    options = legal(state)
    start = time.monotonic()
    player = Controller(plan, "candidate", state.current_player, opening["seed"], model)
    clock = TurnBudget(state, plan["turn_ms"])
    with clock.decision(state, player.config):
        move, work = player.choose(state)
    canonical(options, move)
    validate_work(plan["candidate"], work, move, len(options))
    return {
        "plan": plan,
        "opening": opening,
        "action": move.type.value,
        "legal": len(options),
        "setup_ms": (clock.start - start) * 1000,
        "allowance_ms": clock.allowances[0],
        "search_ms": (time.monotonic() - clock.start) * 1000,
        "work": work,
    }


def run_pair(plan, model, openings, index):
    require(0 <= index < len(openings), "opening index out of range")
    opening = openings[index]
    legs = []
    for seat in (1, 2) if index % 2 == 0 else (2, 1):
        reset(opening["seed"])
        legs.append(play_leg(plan, opening, seat, lambda arm, s, seed: Controller(plan, arm, s, seed, model)))
    require(plan["source"] == source_hash(), "search source changed during pair")
    require(plan["heuristic_profiles"] == digest(HEURISTIC_WEIGHT_PROFILES),
            "heuristic profiles changed during pair")
    return {"plan": plan, "index": index, "legs": legs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, choices=("square8", "hex8"))
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--turn-ms", type=int)
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--explicit-turns", action="store_true", help="Require versioned, fingerprinted openings")
    parser.add_argument("--openings", type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--probe", action="store_true")
    actions.add_argument("--pair", type=int)
    actions.add_argument("--score", nargs="+", type=Path)
    args = parser.parse_args()
    require(args.turn_ms is None or 0 < args.turn_ms <= 60000, "invalid budget")
    require(args.probe or args.openings, "a frozen opening list is required")
    require(not args.probe or not args.openings, "probe always uses the initial position")
    require(
        os.getenv("RINGRIFT_USE_PARALLEL_EVAL") == "false"
        and os.getenv("RINGRIFT_FORCE_CPU") == "1"
        and os.getenv("RINGRIFT_GPU_MCTS_DISABLE") == "1"
        and os.getenv("RINGRIFT_GPU_GUMBEL_DISABLE") == "1"
        and not torch.cuda.is_available(),
        "single-process CPU environment required",
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    openings = json.loads(args.openings.read_text()) if args.openings else [{"seed": 1215, "moves": []}]
    if args.explicit_turns and args.probe:
        openings[0]["fingerprints"] = []
    validate_openings(openings)
    plan = manifest(args, openings)
    if args.probe:
        return probe(plan, args.model, openings[0]), True
    if args.pair is not None:
        pair = run_pair(plan, args.model, openings, args.pair)
        check = summarize(plan, openings, {args.pair: pair["legs"]})
        return pair, check["valid_pairs"] == 1
    pairs = {}
    for path in args.score:
        pair = json.loads(path.read_text())
        index = pair["index"]
        require(pair["plan"] == plan and index not in pairs, "mixed plan or duplicate pair")
        pairs[index] = pair["legs"]
    report = summarize(plan, openings, pairs)
    return report, not report["excluded_pairs"]


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        output, ok = main()
    print(json.dumps(output, indent=2, allow_nan=False), file=sys.__stdout__)
    raise SystemExit(0 if ok else 1)
