"""The two tools that check and measure the GPU simulator's moves start and do their job.

They work on made-up positions on the CPU; no games are played.
"""

import argparse

import pytest
import torch

from scripts import (
    benchmark_move_application as bench,
    check_vectorized_movement as check,
)

CPU = torch.device("cpu")


@pytest.mark.parametrize("kind", list(bench.MOVE_KINDS))
def test_benchmark_moves_every_game_that_has_a_move(kind):
    generate, apply = bench.MOVE_KINDS[kind]
    state = bench.setup_state(kind, batch_size=8, board_size=8, device=CPU)
    moves = generate(state, state.get_active_mask())
    has_move = moves.moves_per_game > 0
    assert has_move.sum() > 1
    before = state.stack_height.clone()

    apply(state, bench.first_move_of_each_game(moves), moves)

    changed = (state.stack_height != before).flatten(1).any(dim=1)
    assert torch.equal(changed, has_move)


def test_benchmark_measures_each_kind_of_move():
    args = argparse.Namespace(batch_size=4, board_size=8, iterations=2, seed=42)
    for kind in bench.MOVE_KINDS:
        assert bench.benchmark(kind, args, CPU) > 0


@pytest.mark.parametrize("move_type", ["movement", "capture"])
def test_check_finds_no_difference_and_reports_one(monkeypatch, move_type):
    monkeypatch.setattr(check, "get_device", lambda: CPU)
    args = argparse.Namespace(rounds=3, batch_size=8, board_size=8, seed=42)
    assert check.run_parity_tests(args, move_type)

    name = f"generate_{move_type}_moves_batch_vectorized"
    real = getattr(check, name)
    monkeypatch.setattr(check, name, lambda state, mask: real(state, torch.zeros_like(mask)))
    assert not check.run_parity_tests(args, move_type)
