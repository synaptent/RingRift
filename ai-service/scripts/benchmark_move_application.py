#!/usr/bin/env python3
"""Measure how fast the GPU simulator applies placements, movements and captures.

Works on made-up positions and plays no games. Runs on CUDA, MPS or the CPU.

    python scripts/benchmark_move_application.py --board-size 8 --batch-size 64 --iterations 50
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

from app.ai.gpu_batch import get_device
from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_move_application import (
    apply_capture_moves_batch_vectorized,
    apply_movement_moves_batch_vectorized,
    apply_placement_moves_batch_vectorized,
)
from app.ai.gpu_move_generation import (
    generate_capture_moves_batch_vectorized,
    generate_movement_moves_batch,
    generate_placement_moves_batch,
)
from scripts.lib.logging_config import setup_script_logging

logger = setup_script_logging("benchmark_move_application")

# Kind of move: how to find the moves, how to apply them
MOVE_KINDS = {
    "placement": (generate_placement_moves_batch, apply_placement_moves_batch_vectorized),
    "movement": (generate_movement_moves_batch, apply_movement_moves_batch_vectorized),
    "capture": (generate_capture_moves_batch_vectorized, apply_capture_moves_batch_vectorized),
}


def setup_state(kind: str, batch_size: int, board_size: int, device: torch.device, seed: int = 42) -> BatchGameState:
    """Create positions with moves of this kind: empty boards for placements, else random stacks."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    state = BatchGameState.create_batch(
        batch_size=batch_size,
        board_size=board_size,
        num_players=2,
        device=device,
    )
    if kind == "placement":
        return state

    for g in range(batch_size):
        for player in [1, 2]:
            for _ in range(np.random.randint(3, 6)):
                y = np.random.randint(0, board_size)
                x = np.random.randint(0, board_size)
                if state.stack_owner[g, y, x].item() != 0:
                    continue
                height = np.random.randint(1, 4)
                state.stack_owner[g, y, x] = player
                state.stack_height[g, y, x] = height
                state.cap_height[g, y, x] = np.random.randint(1, height + 1)

        state.current_player[g] = np.random.choice([1, 2])
        state.rings_in_hand[g, :] = 0

    return state


def first_move_of_each_game(moves) -> torch.Tensor:
    """Choose move 0 in each game that has one, else -1. The numbers count within a game."""
    return torch.where(moves.moves_per_game > 0, 0, -1)


def _wait_for(device: torch.device) -> None:
    """Wait until the device has finished its work, so the time is right."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark(kind: str, args: argparse.Namespace, device: torch.device) -> float | None:
    """Return the average time in milliseconds to apply one batch, or None without any moves."""
    generate, apply = MOVE_KINDS[kind]
    times = []
    applied = 0

    # One extra round first: it warms up and isn't counted.
    for i in range(-1, args.iterations):
        state = setup_state(kind, args.batch_size, args.board_size, device, seed=args.seed + max(i, 0))
        moves = generate(state, state.get_active_mask())
        if moves.total_moves == 0:
            continue
        chosen = first_move_of_each_game(moves)

        _wait_for(device)
        start = time.perf_counter()
        apply(state, chosen, moves)
        _wait_for(device)
        if i >= 0:
            times.append(time.perf_counter() - start)
            applied += int((chosen >= 0).sum().item())

    if not times:
        logger.warning(f"{kind.capitalize()}: no moves found, nothing measured")
        return None

    average_ms = float(np.mean(times)) * 1000
    logger.info(f"{kind.capitalize()}: {average_ms:.3f} ms per batch, {applied / sum(times):,.0f} moves per second")
    return average_ms


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark move application functions")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--board-size", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = get_device()
    logger.info(f"Device: {device}, batch size: {args.batch_size}, iterations: {args.iterations}")

    results = [benchmark(kind, args, device) for kind in MOVE_KINDS]
    return 0 if all(result is not None for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
