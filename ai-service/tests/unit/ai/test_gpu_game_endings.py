"""When a simulated game ends by last player standing (RR-CANON-R172).

A player wins at the start of their turn after three full rounds in which only they
had a real action. The rounds may start at any seat, and nothing else ends a game
early: a player who is the only one left with rings still needs the three rounds.
"""

from __future__ import annotations

import random

import pytest
import torch

from app.ai.gpu_game_types import GamePhase, GameStatus
from app.ai.gpu_parallel_games import ParallelGameRunner

CPU = torch.device("cpu")
CORNERS = {1: (0, 0), 2: (0, 7), 3: (7, 0), 4: (7, 7)}


def _runner(num_players: int, batch_size: int = 1) -> ParallelGameRunner:
    """Games in which a player has a real action exactly while ``rings_in_hand`` is above zero.

    Each player also controls a corner stack of eight rings, which is too tall to move on this board.
    """
    runner = ParallelGameRunner(
        batch_size=batch_size, board_size=8, num_players=num_players, device=CPU, swap_enabled=False
    )
    runner.state.rings_in_hand[:, 1:] = 1
    for player in range(1, num_players + 1):
        y, x = CORNERS[player]
        runner.state.stack_owner[:, y, x] = player
        runner.state.stack_height[:, y, x] = 8
        runner.state.cap_height[:, y, x] = 8
        runner.state.ring_stack[:, y, x, :8] = player
    return runner


def _eliminate(runner: ParallelGameRunner, player: int, game: int = 0) -> None:
    """Take every ring of ``player`` out of the game."""
    y, x = CORNERS[player]
    runner.state.rings_in_hand[game, player] = 0
    runner.state.stack_owner[game, y, x] = 0
    runner.state.stack_height[game, y, x] = 0
    runner.state.cap_height[game, y, x] = 0
    runner.state.ring_stack[game, y, x] = 0


def _start_turn(runner: ParallelGameRunner, player: int, real_action: bool) -> int:
    """Start ``player``'s turn and return the winner, 0 while the game goes on."""
    runner.state.current_player[0] = player
    runner.state.rings_in_hand[0, player] = int(real_action)
    runner._update_lps_round_tracking_for_current_player(torch.tensor([True]))
    assert (int(runner.state.game_status[0]) == GameStatus.COMPLETED) == (int(runner.state.winner[0]) > 0)
    return int(runner.state.winner[0])


@pytest.mark.parametrize(
    "num_players, survivor", [(n, survivor) for n in (2, 3, 4) for survivor in range(1, n + 1)]
)
def test_survivor_in_any_seat_wins_after_exactly_three_rounds(num_players: int, survivor: int) -> None:
    runner = _runner(num_players)
    seats = list(range(1, num_players + 1))
    for player in seats + seats[: survivor - 1]:
        assert _start_turn(runner, player, True) == 0

    # The survivor's turn opens the first round; everyone else is blocked from here on.
    order = seats[survivor - 1 :] + seats[: survivor - 1]
    for player in order * 3:
        assert _start_turn(runner, player, player == survivor) == 0
    assert _start_turn(runner, survivor, True) == survivor
    assert runner.state.derive_victory_type(0, max_moves=500)[0] == "lps"


@pytest.mark.parametrize("survivor", [1, 2])
def test_opponent_with_a_real_action_restarts_the_count(survivor: int) -> None:
    runner = _runner(2)
    other = 3 - survivor
    for player in (1, 2) if survivor == 1 else (1, 2, 1):
        _start_turn(runner, player, True)
    for blocked in (True, True, False, True, True, True):
        assert _start_turn(runner, survivor, True) == 0
        assert _start_turn(runner, other, not blocked) == 0
    assert _start_turn(runner, survivor, True) == survivor


def test_opponent_who_can_act_again_at_the_last_moment_prevents_the_win() -> None:
    runner = _runner(2)
    for player, real_action in ((1, True), (2, True), (1, True), (2, False), (1, True), (2, False), (1, True), (2, False)):
        assert _start_turn(runner, player, real_action) == 0
    runner.state.rings_in_hand[0, 2] = 1
    assert _start_turn(runner, 1, True) == 0


def test_real_action_of_a_player_eliminated_later_in_the_round_still_counts() -> None:
    runner = _runner(3)
    for player in (1, 2, 3):
        _start_turn(runner, player, True)
    _start_turn(runner, 1, True)
    _start_turn(runner, 2, False)
    _start_turn(runner, 3, True)
    _eliminate(runner, 3)

    for player in (1, 2) * 3:
        assert _start_turn(runner, player, player == 1) == 0
    assert _start_turn(runner, 1, True) == 1


def test_seat_that_opened_the_round_may_leave_the_game() -> None:
    """Player 1, blocked, drops out in the middle of player 2's three rounds."""
    runner = _runner(3)
    for player in (1, 2, 3):
        _start_turn(runner, player, True)
    for player in (1, 2, 3, 1):
        assert _start_turn(runner, player, player == 2) == 0
    _eliminate(runner, 1)
    for player in (2, 3, 2, 3):
        assert _start_turn(runner, player, player == 2) == 0
    assert _start_turn(runner, 2, True) == 2


def test_completed_rounds_survive_the_exit_of_the_seat_that_opened_them() -> None:
    """Three rounds from player 3's seat end with player 2's turn. Player 3 then acts and drops out."""
    runner = _runner(3)
    _start_turn(runner, 1, True)
    _start_turn(runner, 2, False)
    for player in (3, 1, 2) * 3:
        assert _start_turn(runner, player, player == 2) == 0
    assert _start_turn(runner, 3, True) == 0
    _eliminate(runner, 3)
    assert _start_turn(runner, 1, False) == 0
    assert _start_turn(runner, 2, True) == 2


def _wins_by_the_rule(turns: list[tuple[int, bool, frozenset[int]]], player: int, num_players: int) -> bool:
    """RR-CANON-R172 read literally, for ``player`` about to start a turn.

    ``turns`` lists (player, had a real action, players in the game after the turn).
    """
    for start in range(len(turns)):
        rounds = 0
        owed = turns[start - 1][2] if start else frozenset(range(1, num_players + 1))
        actors: set[int] = set()
        for i in range(start, len(turns)):
            actor, real_action, remaining = turns[i]
            actors |= {actor} if real_action else set()
            owed = (owed & remaining) - {actor}
            if owed:
                continue
            if actors != {player}:
                break
            rounds, actors, owed = rounds + 1, set(), remaining
            if rounds >= 3 and all(turn[0] != player for turn in turns[i + 1 :]):
                return True
    return False


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_random_games_end_when_the_rule_says(num_players: int) -> None:
    """Players lose and regain their real actions and drop out at random."""
    rng = random.Random(num_players)
    games = 300
    runner = _runner(num_players, games)
    state = runner.state
    alive = [set(range(1, num_players + 1)) for _ in range(games)]
    real = [dict.fromkeys(alive[0], True) for _ in range(games)]
    keeper = [rng.randint(1, num_players) for _ in range(games)]  # rarely runs out of real actions
    turns: list[list[tuple[int, bool, frozenset[int]]]] = [[] for _ in range(games)]
    expected = [0] * games
    current = [1] * games

    for _ in range(12 * num_players):
        for g in range(games):
            state.current_player[g] = current[g]
            for p in range(1, num_players + 1):
                state.rings_in_hand[g, p] = int(p in alive[g] and real[g][p])
            player = current[g]
            others = any(real[g][p] for p in alive[g] if p != player)
            if not expected[g] and real[g][player] and not others and _wins_by_the_rule(turns[g], player, num_players):
                expected[g] = player
        runner._update_lps_round_tracking_for_current_player(torch.ones(games, dtype=torch.bool))
        assert state.winner.tolist() == expected

        for g in range(games):
            player, acted = current[g], real[g][current[g]]
            if len(alive[g]) > 1 and rng.random() < 0.05:
                leaver = rng.choice(sorted(alive[g] - {player}))
                alive[g].discard(leaver)
                _eliminate(runner, leaver, g)
            for p in alive[g]:
                lose, regain = (0.02, 0.6) if p == keeper[g] else (0.35, 0.06)
                real[g][p] = rng.random() >= lose if real[g][p] else rng.random() < regain
            turns[g].append((player, acted, frozenset(alive[g])))
            current[g] = next(q for i in range(1, 5) if (q := (player - 1 + i) % num_players + 1) in alive[g])

    # The games must reach both outcomes, and winners other than player 1.
    assert expected.count(0) > 10
    assert all(expected.count(p) > 10 for p in range(1, num_players + 1))


@pytest.mark.parametrize("num_players, survivor", [(2, 1), (2, 2), (3, 2), (4, 4)])
def test_only_player_left_with_rings_still_needs_three_rounds(num_players: int, survivor: int) -> None:
    """Section 13 of the rules: there is no other way for a game to end."""
    runner = ParallelGameRunner(
        batch_size=1, board_size=8, num_players=num_players, device=CPU, swap_enabled=False
    )
    state = runner.state
    state.rings_in_hand[0, :] = 0
    state.rings_in_hand[0, survivor] = 9
    state.stack_owner[0, 2, 2] = survivor
    state.stack_height[0, 2, 2] = 1
    state.cap_height[0, 2, 2] = 1
    state.ring_stack[0, 2, 2, 0] = survivor
    state.current_player[0] = survivor
    state.current_phase[0] = GamePhase.RING_PLACEMENT

    turns = 0
    while int(state.game_status[0]) == GameStatus.ACTIVE and turns < 10:
        turns += int(state.current_phase[0]) == GamePhase.RING_PLACEMENT
        assert int(state.current_player[0]) == survivor
        runner._step_games()

    assert int(state.winner[0]) == survivor
    assert turns == 4  # three full turns, then the win at the start of the fourth
    assert state.derive_victory_type(0, max_moves=500)[0] == "lps"
