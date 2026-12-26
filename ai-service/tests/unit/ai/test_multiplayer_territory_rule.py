"""AIConfig.multiplayer_territory_rule: how near a player is to a Territory win (off by default).

RR-CANON-R062: a player wins by Territory with at least
floor(totalSpaces / numPlayers) + 1 spaces AND more than all opponents together.
"""

import random
from concurrent.futures import Future

import pytest

from app.ai import heuristic_ai as mod
from app.ai.evaluators import StrategicEvaluator
from app.ai.heuristic_ai import HeuristicAI
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus, Position, RingStack
from app.rules.core import BOARD_CONFIGS, territory_needed_to_win
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state

SMALL = (BoardType.SQUARE8, BoardType.HEX8)


def with_territory(board, *spaces):
    """A position in which player i + 1 owns spaces[i] collapsed spaces."""
    state = create_initial_state(board, len(spaces))
    size = state.board.size
    if board in (BoardType.SQUARE8, BoardType.SQUARE19):
        keys = [f"{x},{y}" for x in range(size) for y in range(size)]
    else:
        r = {BoardType.HEX8: 4, BoardType.HEXAGONAL: 12}[board]
        keys = [f"{x},{y},{-x - y}" for x in range(-r, r + 1) for y in range(-r, r + 1) if abs(x + y) <= r]
    assert len(keys) == BOARD_CONFIGS[board].total_spaces
    assert sum(spaces) < len(keys)
    # One ring stays on the last space: a bare board can end as a stalemate.
    at = [int(v) for v in keys[-1].split(",")]
    state.board.stacks[keys[-1]] = RingStack(
        position=Position(x=at[0], y=at[1], z=at[2] if len(at) == 3 else None),
        rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1,
    )
    keys = iter(keys)
    for player, count in zip(state.players, spaces, strict=True):
        player.territory_spaces = count
        for _ in range(count):
            state.board.collapsed_spaces[next(keys)] = player.player_number
    return state


def bonus(state, number, on=True):
    """Whether the hand evaluation counts this player as having won."""
    ev = StrategicEvaluator(multiplayer_territory_rule=on)
    player = next(p for p in state.players if p.player_number == number)
    return ev._victory_proximity_base_for_player(state, player) == ev.weights.victory_threshold_bonus


def games(board, players, count=60, seed=7):
    rng, state = random.Random(seed), create_initial_state(board, players)
    for _ in range(count):
        moves = GameEngine.get_valid_moves(state, state.current_player)
        if not moves:
            requirement = GameEngine.get_phase_requirement(state, state.current_player)
            moves = [GameEngine.synthesize_bookkeeping_move(requirement, state)]
        state = GameEngine.apply_move(state, rng.choice(moves))
        if state.game_status != GameStatus.ACTIVE:
            return
        yield state


def test_it_is_off_unless_asked_for():
    assert AIConfig(difficulty=5).multiplayer_territory_rule is False


@pytest.mark.parametrize(
    ("board", "players", "minimum"),
    [
        (BoardType.SQUARE8, 3, 22), (BoardType.SQUARE8, 4, 17),
        (BoardType.HEX8, 3, 21), (BoardType.HEX8, 4, 16),
        (BoardType.SQUARE19, 3, 121), (BoardType.SQUARE19, 4, 91),
        (BoardType.HEXAGONAL, 3, 157), (BoardType.HEXAGONAL, 4, 118),
    ],
)
def test_the_minimum_depends_on_the_number_of_players(board, players, minimum):
    none = [0] * (players - 1)
    state = with_territory(board, minimum - 1, *none)
    assert territory_needed_to_win(state, state.players[0]) == 1
    assert not bonus(state, 1)
    state = with_territory(board, minimum, *none)
    assert bonus(state, 1)
    assert not bonus(state, 1, on=False), "off: half the board, as before"


def test_the_minimum_alone_is_not_a_win():
    level = with_territory(BoardType.SQUARE8, 22, 11, 11)
    assert territory_needed_to_win(level, level.players[0]) == 1
    assert not bonus(level, 1)
    assert bonus(with_territory(BoardType.SQUARE8, 23, 11, 11), 1)


@pytest.mark.parametrize("board", tuple(BOARD_CONFIGS))
@pytest.mark.parametrize("players", (2, 3, 4))
def test_it_agrees_with_the_games_own_victory_check(board, players):
    rng, total, won = random.Random(players), BOARD_CONFIGS[board].total_spaces - 1, 0
    for _ in range(60):
        cuts = sorted(rng.randint(0, total) for _ in range(players))
        spaces = [b - a for a, b in zip([0, *cuts], cuts, strict=False)]
        rng.shuffle(spaces)
        state = with_territory(board, *spaces)
        game = MutableGameState.from_immutable(state)
        winner = game._winner if game._check_victory_conditions() else None
        ready = [p.player_number for p in state.players if territory_needed_to_win(state, p) <= 0]
        assert ready == ([winner] if winner else []), spaces
        won += bool(winner)
    assert 0 < won < 60


@pytest.mark.parametrize("board", SMALL)
def test_two_player_values_do_not_change(board):
    off, on = (HeuristicAI(1, AIConfig(difficulty=5, multiplayer_territory_rule=x)) for x in (False, True))
    seen = 0
    for state in games(board, 2):
        assert off.evaluate_position(state) == on.evaluate_position(state)
        seen += 1
    assert seen > 20
    for mine, theirs in ((0, 30), (30, 10), (32, 1)):
        state = with_territory(board, mine, theirs if board == BoardType.SQUARE8 else min(theirs, 28))
        assert off.evaluate_position(state) == on.evaluate_position(state)


@pytest.mark.parametrize("board", SMALL)
@pytest.mark.parametrize("players", (3, 4))
def test_a_player_reads_the_setting(board, players):
    off, on = (HeuristicAI(1, AIConfig(difficulty=5, multiplayer_territory_rule=x)) for x in (False, True))
    state = with_territory(board, 14, *[0] * (players - 1))
    assert on.evaluate_position(state) > off.evaluate_position(state)


def test_parallel_workers_get_the_setting(monkeypatch):
    class Inline:
        def submit(self, fn, args):
            future = Future()
            future.set_result(fn(args))
            return future

    seen = []
    monkeypatch.setattr(mod, "_get_parallel_executor", Inline)
    monkeypatch.setattr(
        HeuristicAI, "_score_move",
        lambda self, state, move: seen.append(self.config.multiplayer_territory_rule) or 0.0,
    )
    state = create_initial_state(BoardType.SQUARE8, 3)
    ai = HeuristicAI(1, AIConfig(difficulty=5, multiplayer_territory_rule=True))
    moves = ai.get_valid_moves(state)[:3]
    assert len(ai._evaluate_moves_parallel(state, moves)) == len(moves)
    assert seen == [True] * len(moves)
