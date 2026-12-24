"""When the rules engine ends a game by last player standing (RR-CANON-R172).

A player wins at the start of their turn after three full rounds in which only they
had a real action. The rounds may start at any seat, and nothing else ends a game
early: a player who is the only one left with rings still needs the three rounds.
``tests/unit/lpsTracking.rounds.test.ts`` checks the TypeScript engine the same way.
"""

from __future__ import annotations

import random

import pytest

import app._game_engine_legacy as legacy
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameState, GameStatus, MoveType, Position, RingStack
from app.rules.mutable_state import MutableGameState
from app.rules.serialization import deserialize_game_state, serialize_game_state
from app.testing.fixtures import create_game_state


class Table:
    """A game in which the test decides who has rings and who has a real action."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, num_players: int) -> None:
        self.alive = set(range(1, num_players + 1))
        self.real = dict.fromkeys(self.alive, True)
        monkeypatch.setattr(
            GameEngine, "_has_real_action_for_player", staticmethod(lambda _, player: self.real[player])
        )
        monkeypatch.setattr(GameEngine, "_player_has_any_rings", staticmethod(lambda _, player: player in self.alive))
        monkeypatch.setattr(legacy, "count_rings_in_play_for_player", lambda _, player: int(player in self.alive))
        self.state = create_game_state(board_type=BoardType.SQUARE8, num_players=num_players)

    def start_turn(self, player: int, real_action: bool | None = None) -> int:
        """Start ``player``'s turn and return the winner, 0 while the game goes on."""
        if real_action is not None:
            self.real[player] = real_action
        self.state.current_player = player
        self.state.current_phase = GamePhase.RING_PLACEMENT
        GameEngine._update_lps_round_tracking_for_current_player(self.state)
        GameEngine._maybe_apply_lps_victory_at_turn_start(self.state)
        assert (self.state.game_status == GameStatus.COMPLETED) == (self.state.winner is not None)
        return self.state.winner or 0


@pytest.mark.parametrize("num_players, survivor", [(n, survivor) for n in (2, 3, 4) for survivor in range(1, n + 1)])
def test_survivor_in_any_seat_wins_after_exactly_three_rounds(monkeypatch, num_players: int, survivor: int) -> None:
    table = Table(monkeypatch, num_players)
    seats = list(range(1, num_players + 1))
    # The engine first counts at the first handover: the opening turn starts no count.
    for player in seats[1:] + seats[:survivor]:
        assert table.start_turn(player, player == survivor or player < survivor) == 0

    order = seats[survivor:] + seats[:survivor]
    for player in order * 2 + order[:-1]:
        assert table.start_turn(player, player == survivor) == 0
    assert table.start_turn(survivor, True) == survivor


def test_first_blocked_opponent_turn_may_open_the_rounds(monkeypatch) -> None:
    """Player 1 acts, player 2 is blocked, three times over. The rounds start with player 2."""
    table = Table(monkeypatch, 2)
    for _ in range(3):
        assert table.start_turn(2, False) == 0
        winner = table.start_turn(1, True)
    assert winner == 0  # the third round ends with this turn
    assert table.start_turn(2, False) == 0
    assert table.start_turn(1, True) == 1


@pytest.mark.parametrize("survivor", [1, 2])
def test_opponent_with_a_real_action_restarts_the_count(monkeypatch, survivor: int) -> None:
    table = Table(monkeypatch, 2)
    other = 3 - survivor
    for player in (2, 1) if survivor == 2 else (2,):
        table.start_turn(player, True)
    for blocked in (True, True, False, True, True, True):
        assert table.start_turn(survivor, True) == 0
        assert table.start_turn(other, not blocked) == 0
    assert table.start_turn(survivor, True) == survivor


def test_opponent_who_can_act_again_at_the_last_moment_prevents_the_win(monkeypatch) -> None:
    table = Table(monkeypatch, 2)
    for player in (1, 2) * 3:
        assert table.start_turn(player, player == 1) == 0
    table.real[2] = True
    assert table.start_turn(1, True) == 0


def test_real_action_of_a_player_eliminated_later_in_the_round_still_counts(monkeypatch) -> None:
    table = Table(monkeypatch, 3)
    for player, real_action in ((1, True), (2, False), (3, True)):
        table.start_turn(player, real_action)
    table.alive.discard(3)
    for player in (1, 2) * 3:
        assert table.start_turn(player, player == 1) == 0
    assert table.start_turn(1, True) == 1


def test_completed_rounds_survive_the_exit_of_the_seat_that_opened_them(monkeypatch) -> None:
    """Three rounds from player 3's seat end with player 2's turn. Player 3 then acts and drops out."""
    table = Table(monkeypatch, 3)
    table.start_turn(1, True)
    table.start_turn(2, False)
    for player in (3, 1, 2) * 3:
        assert table.start_turn(player, player == 2) == 0
    assert table.start_turn(3, True) == 0
    table.alive.discard(3)
    assert table.start_turn(1, False) == 0
    assert table.start_turn(2, True) == 2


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
def test_random_games_end_when_the_rule_says(monkeypatch, num_players: int) -> None:
    """Players lose and regain their real actions and drop out at random."""
    rng = random.Random(num_players)
    winners = []
    for _ in range(300):
        table = Table(monkeypatch, num_players)
        keeper = rng.randint(1, num_players)  # rarely runs out of real actions
        turns: list[tuple[int, bool, frozenset[int]]] = []
        player = winner = 0
        for _ in range(12 * num_players):
            player = next(q for i in range(1, 5) if (q := (player - 1 + i) % num_players + 1) in table.alive)
            others = any(table.real[p] for p in table.alive if p != player)
            due = table.real[player] and not others and _wins_by_the_rule(turns, player, num_players)
            winner = table.start_turn(player)
            assert winner == (player if due else 0)
            if winner:
                break
            acted = table.real[player]
            if len(table.alive) > 1 and rng.random() < 0.05:
                table.alive.discard(rng.choice(sorted(table.alive - {player})))
            for p in table.alive:
                lose, regain = (0.02, 0.6) if p == keeper else (0.35, 0.06)
                table.real[p] = rng.random() >= lose if table.real[p] else rng.random() < regain
            turns.append((player, acted, frozenset(table.alive)))
        winners.append(winner)

    # The games must reach both outcomes, and every seat must win some.
    assert all(winners.count(p) > 10 for p in range(num_players + 1))


def _only_one_player_with_rings(num_players: int, survivor: int) -> GameState:
    state = create_game_state(board_type=BoardType.SQUARE8, num_players=num_players)
    for player in state.players:
        player.rings_in_hand = 9 if player.player_number == survivor else 0
    position = Position(x=2, y=2)
    state.board.stacks[position.to_key()] = RingStack(
        position=position, rings=[survivor], stackHeight=1, capHeight=1, controllingPlayer=survivor
    )
    state.current_player = survivor
    state.current_phase = GamePhase.RING_PLACEMENT
    return state


def _next_action(state: GameState):
    moves = GameEngine.get_valid_moves(state, state.current_player)
    if moves:
        return next((m for m in moves if m.type != MoveType.SKIP_PLACEMENT), moves[0])
    requirement = GameEngine.get_phase_requirement(state, state.current_player)
    return GameEngine.synthesize_bookkeeping_move(requirement, state)


@pytest.mark.parametrize("num_players, survivor", [(2, 1), (2, 2), (3, 2), (4, 4)])
def test_only_player_left_with_rings_still_needs_three_rounds(num_players: int, survivor: int) -> None:
    """Section 13 of the rules: there is no other way for a game to end."""
    state = _only_one_player_with_rings(num_players, survivor)
    turns = 0
    for _ in range(60):
        turns += state.current_phase == GamePhase.RING_PLACEMENT
        assert state.current_player == survivor
        state = GameEngine.apply_move(state, _next_action(state))
        if state.game_status != GameStatus.ACTIVE:
            break
    # Tracking starts at the first handover, so the three rounds are turns two to four.
    assert (state.game_status, state.winner, turns) == (GameStatus.COMPLETED, survivor, 4)


def test_blocked_last_player_with_rings_pays_every_turn_until_the_game_ends() -> None:
    """Each solo turn is a turn of its own, so forced elimination applies again (R100)."""
    state = create_game_state(board_type=BoardType.SQUARE8, num_players=2)
    # Player 1's two stacks fill the only spaces that are not collapsed.
    owners = {f"{x},{y}": 1 if y < 4 else 2 for x in range(8) for y in range(8) if (x, y) not in ((0, 0), (1, 0))}
    state.board.collapsed_spaces.update(owners)
    for player in state.players:
        player.rings_in_hand = 0
        player.territory_spaces = list(owners.values()).count(player.player_number)
    for x, height in ((0, 2), (1, 1)):
        state.board.stacks[f"{x},0"] = RingStack(
            position=Position(x=x, y=0), rings=[1] * height, stackHeight=height, capHeight=height, controllingPlayer=1
        )
    state.current_player = 1
    turn = [
        MoveType.NO_PLACEMENT_ACTION, MoveType.NO_MOVEMENT_ACTION,
        MoveType.NO_LINE_ACTION, MoveType.FORCED_ELIMINATION,
    ]
    played = []
    while state.game_status == GameStatus.ACTIVE and len(played) < 30:
        action = _next_action(state)
        if action.type == MoveType.FORCED_ELIMINATION and "1,0" in state.board.stacks:
            # Keep the taller stack, which cannot move to the space this frees.
            moves = GameEngine.get_valid_moves(state, 1)
            action = next(m for m in moves if m.to.to_key() == "1,0")
        played.append(action.type)
        state = GameEngine.apply_move(state, action, trace_mode=True)
    assert played == turn * 2
    # The tie-break then goes by territory (R173).
    assert (state.game_status, state.winner) == (GameStatus.COMPLETED, 2)


def test_search_view_does_not_end_the_game_for_the_last_player_with_rings() -> None:
    view = MutableGameState.from_immutable(_only_one_player_with_rings(2, 1))
    assert not view.is_game_over()
    assert not view._check_victory_conditions()
    assert view.get_winner() is None


def test_counts_survive_saving_and_do_not_leak_into_the_input() -> None:
    state = _only_one_player_with_rings(2, 1)
    while not any(count.rounds for count in state.lps_counts.values()):
        before = dict(state.lps_counts)
        after = GameEngine.apply_move(state, _next_action(state))
        assert state.lps_counts == before
        state = after
    assert deserialize_game_state(serialize_game_state(state)).lps_counts == state.lps_counts
    assert GameState.model_validate_json(state.model_dump_json(by_alias=True)).lps_counts == state.lps_counts
