"""The others play on when someone leaves a game of three or four (RR-CANON-R185)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.db.game_replay import _simple_hash
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameState, GameStatus, Move, MoveType, Position, RingStack
from app.rules.core import hash_game_state
from app.rules.default_engine import DefaultRulesEngine
from app.rules.final_ranking import final_ranking
from app.rules.mutable_state import MutableGameState
from app.rules.serialization import deserialize_game_state, serialize_game_state
from app.training.initial_state import create_initial_state

GAMES = json.loads(
    (Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "departure-games.json").read_text()
)


def fresh(count: int = 3, rings: int = 18, board: str = "square8") -> GameState:
    state = create_initial_state(BoardType(board), count, rings_per_player_override=rings)
    rules = {"ringsPerPlayer": rings, "departureProtocol": "play-on-v1"}
    return state.model_copy(update={"rules_options": rules})


def leave(state: GameState, seat: int, kind: MoveType = MoveType.RESIGN) -> Move:
    number = len(state.move_history) + 1
    return Move(
        id=str(number),
        type=kind,
        player=seat,
        to=Position(x=0, y=0),
        timestamp=datetime(2026, 12, 23, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=number,
    )


def put(state: GameState, x: int, y: int, *bottom_to_top: int) -> None:
    rings = list(bottom_to_top)
    top = rings[-1]
    cap = next((i for i, seat in enumerate(reversed(rings)) if seat != top), len(rings))
    position = Position(x=x, y=y)
    state.board.stacks[position.to_key()] = RingStack(
        position=position, rings=rings, stack_height=len(rings), cap_height=cap, controlling_player=top
    )


@pytest.mark.parametrize("game", GAMES, ids=lambda g: f"{g['board']}-{g['players']}p-{g['seed']}")
def test_shared_games(game):
    state = fresh(game["players"], game["ringsPerPlayer"], game["board"])
    for number, payload in enumerate(game["moves"], 1):
        move = Move.model_validate(
            {"to": {"x": 0, "y": 0}, **payload, "id": str(number), "timestamp": "2026-12-23T00:00:00Z", "thinkTime": 0}
        )
        state = GameEngine.apply_move(state, move, trace_mode=True)
        assert _simple_hash(hash_game_state(state)) == game["hashes"][number - 1], number
    assert state.game_status == GameStatus.COMPLETED and state.winner == game["winner"]
    assert state.winner not in game["left"]
    ranking = final_ranking(state)
    assert [ranking.ranks[seat] for seat in range(1, game["players"] + 1)] == game["ranks"]
    # Below everyone who stayed, and the first to leave is last.
    assert [ranking.ranks[seat] for seat in game["left"]] == list(
        range(game["players"], game["players"] - len(game["left"]), -1)
    )


def test_rings_come_off_without_credit_and_the_next_player_starts():
    state = fresh()
    put(state, 2, 2, 2, 1, 1)
    put(state, 4, 4, 1)
    put(state, 5, 5, 1, 3)
    before = [p.eliminated_rings for p in state.players]
    after = GameEngine.apply_move(state, leave(state, 1))
    assert {k: s.rings for k, s in after.board.stacks.items()} == {"2,2": [2], "5,5": [3]}
    top = after.board.stacks["2,2"]
    assert (top.controlling_player, top.stack_height, top.cap_height) == (2, 1, 1)
    assert after.players[0].rings_in_hand == 0
    assert [p.eliminated_rings for p in after.players] == before
    assert after.total_rings_eliminated == state.total_rings_eliminated
    assert (after.current_player, after.current_phase) == (2, GamePhase.RING_PLACEMENT)
    assert after.game_status == GameStatus.ACTIVE and after.victory_threshold == state.victory_threshold
    # The given position is not changed.
    assert state.board.stacks["2,2"].rings == [2, 1, 1]


def test_between_turns_somebody_else_may_leave_but_not_during_a_turn():
    state = fresh()
    after = GameEngine.apply_move(state, leave(state, 3))
    assert after.current_player == 1 and after.game_status == GameStatus.ACTIVE
    placed = GameEngine.apply_move(state, GameEngine.get_valid_moves(state, 1)[0])
    assert not DefaultRulesEngine().validate_move(placed, leave(placed, 3))
    with pytest.raises(ValueError, match="premature"):
        GameEngine.apply_move(placed, leave(placed, 3))
    # The player to move may leave at any moment.
    assert GameEngine.apply_move(placed, leave(placed, 1)).current_player == 2


def test_last_one_who_did_not_leave_wins_and_nobody_leaves_twice():
    state = fresh(4)
    for seat in (2, 1, 3):
        state = GameEngine.apply_move(state, leave(state, seat, MoveType.TIMEOUT))
        if seat != 3:
            assert state.game_status == GameStatus.ACTIVE
            with pytest.raises(ValueError, match="departure"):
                GameEngine.apply_move(state, leave(state, seat))
    assert state.game_status == GameStatus.COMPLETED and state.winner == 4
    ranking = final_ranking(state)
    assert ranking.ranks == {4: 1, 3: 2, 1: 3, 2: 4}


def test_someone_without_rings_who_stayed_keeps_the_game_going():
    state = fresh()
    state.players[1].rings_in_hand = 0
    after = GameEngine.apply_move(state, leave(state, 3))
    assert after.game_status == GameStatus.ACTIVE and after.winner is None
    assert after.lps_consecutive_exclusive_rounds == 0


def test_older_games_and_two_player_games_do_not_play_on():
    for state in (create_initial_state(num_players=3), fresh(2)):
        with pytest.raises((ValueError, RuntimeError)):
            GameEngine.apply_move(state, leave(state, 1))


def test_saved_position_and_search_state_remember_who_left():
    state = GameEngine.apply_move(fresh(), leave(fresh(), 1))
    restored = deserialize_game_state(json.loads(json.dumps(serialize_game_state(state))))
    assert hash_game_state(restored) == hash_game_state(state)
    with pytest.raises(ValueError, match="departure"):
        GameEngine.apply_move(restored, leave(restored, 1))
    # Enough territory for player 1, who left: they cannot win any more.
    for i in range(40):
        restored.board.collapsed_spaces[f"{i % 8},{i // 8}"] = 1
    GameEngine._check_victory(restored)
    assert restored.game_status == GameStatus.ACTIVE
    search = MutableGameState.from_immutable(restored)
    assert not search.is_game_over()
