"""Simulated stacks must always agree with the rings they contain.

The top ring's owner controls a stack, the cap is the run of that colour from
the top, and every ring under the cap is buried (RR-CANON-R022). These tests
play whole games with two, three and four players and check that after every step.
"""

from __future__ import annotations

import pytest
import torch

from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_game_types import GamePhase
from app.ai.gpu_line_detection import _eliminate_one_ring_from_any_stack
from app.ai.gpu_move_generation import apply_single_chain_capture
from app.ai.gpu_parallel_games import ParallelGameRunner
from app.ai.gpu_territory import compute_territory_batch

CPU = torch.device("cpu")


def _expected(rings: list[int]) -> tuple[int, int, int]:
    """Owner, cap height and the ring under the cap, worked out one ring at a time."""
    cap = 1
    while cap < len(rings) and rings[-1 - cap] == rings[-1]:
        cap += 1
    return rings[-1], cap, rings[-1 - cap] if cap < len(rings) else 0


def _state(num_players: int, stacks: dict[tuple[int, int], list[int]]) -> BatchGameState:
    """One square8 game holding ``stacks``: (row, column) -> rings, bottom to top."""
    state = BatchGameState.create_batch(batch_size=1, board_size=8, num_players=num_players, device=CPU)
    for (y, x), rings in stacks.items():
        owner, cap, under = _expected(rings)
        state.stack_owner[0, y, x] = owner
        state.stack_height[0, y, x] = len(rings)
        state.cap_height[0, y, x] = cap
        state.ring_under_cap[0, y, x] = under
        for level, ring in enumerate(rings):
            state.ring_stack[0, y, x, level] = ring
            if level < len(rings) - cap:
                state.buried_at[0, ring, y, x] += 1
                state.buried_rings[0, ring] += 1
    return state


def _problems(state: BatchGameState, game: int) -> list[str]:
    """Every way the recorded control of this game's stacks disagrees with their rings."""
    found = []
    buried = [0] * (state.num_players + 1)
    for y, x in (state.stack_height[game] > 0).nonzero().tolist():
        height = int(state.stack_height[game, y, x])
        if height > state.ring_stack.shape[-1]:
            return []  # Taller than the rings the simulator keeps
        rings = state.ring_stack[game, y, x, :height].tolist()
        recorded = (
            int(state.stack_owner[game, y, x]),
            int(state.cap_height[game, y, x]),
            int(state.ring_under_cap[game, y, x]),
        )
        if 0 in rings or recorded != _expected(rings):
            found.append(f"stack at {(y, x)} holds {rings} but owner, cap, under-cap = {recorded}")
        for ring in rings[: height - _expected(rings)[1]] if 0 not in rings else []:
            buried[ring] += 1
    if not found and state.buried_rings[game].tolist() != buried:
        found.append(f"buried rings {state.buried_rings[game].tolist()}, stacks hold {buried}")
    return found


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_stacks_agree_with_their_rings_after_every_step(num_players: int) -> None:
    torch.manual_seed(12)
    games = 24
    runner = ParallelGameRunner(
        batch_size=games, board_size=8, num_players=num_players, device=CPU, swap_enabled=False
    )
    ring_total = int(runner.state.rings_in_hand[0].sum())
    step = runner._step_games
    problems: dict[int, str] = {}
    steps = 0

    def checked_step(weights=None) -> None:
        nonlocal steps
        step(weights)
        steps += 1
        state = runner.state  # run_games starts from a fresh state
        on_board = state.stack_height.long().flatten(1).sum(1)
        total = state.rings_in_hand.sum(1) + on_board + state.rings_caused_eliminated.sum(1)
        for game in range(games):
            if game in problems:
                continue
            found = _problems(state, game)
            if int(total[game]) != ring_total:
                found.append(f"{int(total[game])} rings in play, expected {ring_total}")
            if found:
                problems[game] = f"move {int(state.move_count[game])}: {found[0]}"

    runner._step_games = checked_step
    runner.run_games(emit_events=False)

    assert steps > 100 and int(runner.state.move_count.min()) > 0
    assert not problems, f"{len(problems)} of {games} games: {problems}"


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_chain_capture_hands_the_stack_to_its_new_top_ring(num_players: int) -> None:
    """Landing on a marker costs the attacker's only cap ring, uncovering another player's."""
    under = num_players
    state = _state(num_players, {(0, 0): [2, under, 1], (0, 2): [2]})
    state.current_player[0] = 1
    state.marker_owner[0, 0, 4] = 2

    apply_single_chain_capture(state, 0, 0, 0, 0, 4)

    assert state.ring_stack[0, 0, 4, :3].tolist() == [2, 2, under]
    assert int(state.stack_owner[0, 0, 4]) == under
    assert _problems(state, 0) == []


def test_line_payment_uncovers_every_ring_of_the_new_cap() -> None:
    state = _state(3, {(3, 3): [2, 3, 3, 1]})

    assert _eliminate_one_ring_from_any_stack(state, 0, 1)[0]

    assert int(state.stack_owner[0, 3, 3]) == 3
    assert int(state.cap_height[0, 3, 3]) == 2
    assert state.buried_rings[0].tolist() == [0, 0, 1, 0]


def test_territory_payment_hands_the_stack_to_its_new_top_ring() -> None:
    """Player 1 claims an empty corner and pays with the cap of a stack holding 3 over 2."""
    state = _state(3, {(4, 4): [1, 2, 3, 1], (6, 6): [2]})
    state.current_player[0] = 1
    for y, x in ((0, 1), (1, 0)):
        state.marker_owner[0, y, x] = 1

    compute_territory_batch(state, torch.tensor([True]), current_player_only=True)

    assert int(state.territory_count[0, 1]) == 3
    assert state.ring_stack[0, 4, 4, :3].tolist() == [1, 2, 3]
    assert int(state.stack_owner[0, 4, 4]) == 3
    assert _problems(state, 0) == []


@pytest.mark.parametrize("rings_caused, winner", [(18, 1), (0, 0)])
def test_running_out_of_rings_ends_the_game_only_at_the_threshold(rings_caused: int, winner: int) -> None:
    """A player who pays with a last ring and so reaches the threshold has won (RR-CANON-R170).

    Otherwise the game goes on: the rules have no win for having the only rings left.
    """
    runner = ParallelGameRunner(batch_size=1, board_size=8, num_players=2, device=CPU, swap_enabled=False)
    state = runner.state
    state.rings_in_hand[0, :] = 0
    state.stack_owner[0, 2, 2] = 2
    state.stack_height[0, 2, 2] = 1
    state.cap_height[0, 2, 2] = 1
    state.ring_stack[0, 2, 2, 0] = 2
    state.rings_caused_eliminated[0, 1] = rings_caused

    state.current_phase[0] = GamePhase.TERRITORY_PROCESSING

    runner._step_territory_phase(torch.tensor([True]))

    assert int(state.winner[0]) == winner
