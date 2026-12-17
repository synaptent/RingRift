"""Audit one pinned experimental hex8 checkpoint without installing it.

From ai-service, use the same single-process CPU environment as qualify_search.
The sampled line is random, deterministic and independent of both policies.
This is a wiring and collapse diagnostic, never a strength or admission test.
"""
import argparse
import json
import os
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

with redirect_stdout(sys.stderr):
    from app.ai.canonical_move_encoding import get_encoder_for_board
    from app.ai.inference_evidence import observe_search
    from app.ai.mcts_tree import MCTSNode
    from app.ai.neural_net.hex_encoding import ActionEncoderHex
    from app.evaluation.search_pairs import legal, require
    from app.game_engine import GameEngine
    from app.training.initial_state import create_initial_state
    from app.models import BoardType
    from scripts.qualify_search import Controller, resolve, source_hash


def audit(model, sha256):
    spec = resolve("hex8", "level7", model, sha256)
    plan = {"incumbent": spec, "board": "hex8", "turn_ms": 10000}
    controller = Controller(plan, "incumbent", 1, 7, model)
    ai = controller.ai
    rng = random.Random(7)
    enc = get_encoder_for_board(BoardType.HEX8)
    previous = ActionEncoderHex()
    state = create_initial_state(BoardType.HEX8, 2)
    rows = []
    for ply in range(24):
        choices = legal(state)
        indices = {enc.encode_move(m, state.board) for m in choices}
        require(all(0 <= i < enc.policy_size for i in indices), "unrepresentable legal move")
        ordinary = indices - {enc.special_base}
        with observe_search() as observed:
            _, [policy] = ai._evaluate_hex_batch([state])
            node = MCTSNode(state)
            ai._update_node_policy_legacy(node, state, policy, True)
        require(observed.failure is None, f"inference failure at {ply}")
        require(np.isfinite(policy).all() and np.isclose(policy.sum(), 1), "invalid distribution")
        require(len(node.policy_map) == len(choices), "legal move coverage mismatch")
        require(np.isclose(sum(node.policy_map.values()), 1), "invalid normalized priors")
        rows.append({
            "ply": ply,
            "phase": state.current_phase.value,
            "choices": len(choices),
            "old_in_range": sum(0 <= previous.encode_move(m, state.board) < len(policy) for m in choices),
            "ordinary_legal_mass": sum(float(policy[i]) for i in sorted(ordinary)),
            "special_is_legal": enc.special_base in indices,
            "special_mass": float(policy[enc.special_base]),
            "uniform_priors": np.ptp(list(node.policy_map.values())).item() == 0,
        })
        state = GameEngine.apply_move(state, rng.choice(choices))
    controller.verify()
    return {
        "checkpoint": spec["sha256"], "source": source_hash(), "device": "cpu",
        "board": "hex8", "players": 2, "seed": 7, "policy_width": enc.policy_size,
        "special_index": enc.special_base, "positions": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    require(
        os.environ.get("RINGRIFT_FORCE_CPU") == "1"
        and os.environ.get("RINGRIFT_USE_PARALLEL_EVAL") == "false"
        and os.environ.get("RINGRIFT_GPU_MCTS_DISABLE") == "1"
        and not torch.cuda.is_available(), "single-process CPU environment required",
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with redirect_stdout(sys.stderr):
        result = audit(args.model, args.sha256)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
