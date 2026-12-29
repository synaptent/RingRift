"""The three rules decided on 29 December 2026, as the TypeScript engine plays them.

The land target alone (RR-CANON-R064), claims with one player's stacks (R147) and a round
without a real move (R174). Each is an option of a game, and no new game has them yet.

tests/fixtures/decided-rules-games.json holds games of the shared engine, half of them beginning on nearly
full boards. It is written by ``scripts/check_optional_rules_parity.py --decided
--games 2 --seed 22 --only "8 " --save FILE``, which also compares any number of fresh games.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.game_engine import GameEngine
from app.models import (
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    MarkerInfo,
    Move,
    MoveType,
    Position,
    QuietTurns,
    RingStack,
    SoloTurns,
    Territory,
)
from app.rules.core import get_territory_victory_minimum, hash_game_state, territory_winner
from app.rules.default_engine import DefaultRulesEngine
from app.rules.exact_mutable_state import ExactMutableGameState
from app.rules.final_ranking import _hand_rings_count_as_eliminated
from app.rules.generators.territory import TerritoryGenerator
from app.rules.mutable_state import MutableGameState
from app.rules.mutators.territory import TerritoryMutator
from app.rules.quiet_turns import (
    after_turn,
    decided_ending,
    has_real_move_available,
    kind_of_turn,
    quiet_turns_ending,
)
from app.rules.serialization import deserialize_game_state, serialize_game_state
from app.rules.standard_rules import RULES_CHOICES, rules_for_new_game
from app.training.initial_state import create_initial_state
from app.utils.victory_type import derive_victory_type
from scripts.check_optional_rules_parity import DECIDED, replay, start

GAMES = json.loads(
    (Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "decided-rules-games.json").read_text()
)
LAND = {
    BoardType.SQUARE8: (33, 26, 22),
    BoardType.HEX8: (31, 25, 21),
    BoardType.SQUARE19: (181, 145, 121),
    BoardType.HEXAGONAL: (235, 188, 157),
}


def _name(game: dict) -> str:
    return f"{game['board']}-{game['players']}p-{game['seed']}"


def _moves(game: dict) -> list[Move]:
    extra = {"timestamp": "2026-01-01T00:00:00Z", "thinkTime": 0}
    return [Move.model_validate({**step["move"], "id": str(i), **extra}) for i, step in enumerate(game["steps"], 1)]


def _state(players: int, rules: dict | None = None, **fields) -> GameState:
    state = create_initial_state(BoardType.SQUARE8, players)
    rules = DECIDED if rules is None else rules
    minimum = get_territory_victory_minimum(BoardType.SQUARE8, players, rules)
    wire = {**state.model_dump(by_alias=True), "rulesOptions": rules, "territoryVictoryMinimum": minimum, **fields}
    return GameState.model_validate(wire)


def _cell(at: str) -> Position:
    return Position(x="abcdefgh".index(at[0]), y=int(at[1]) - 1)


def _put(state: GameState, at: str, *rings: int) -> None:
    """Rings from the bottom up."""
    cap = next((i for i, ring in enumerate(reversed(rings)) if ring != rings[-1]), len(rings))
    state.board.stacks[_cell(at).to_key()] = RingStack(
        position=_cell(at), rings=rings, stackHeight=len(rings), capHeight=cap, controllingPlayer=rings[-1]
    )


def _mark(state: GameState, at: str, player: int) -> None:
    state.board.markers[_cell(at).to_key()] = MarkerInfo(player=player, position=_cell(at), type="regular")


@pytest.mark.parametrize("trace_mode", [False, True])
@pytest.mark.parametrize("game", GAMES, ids=_name)
def test_games_of_the_shared_engine(game, trace_mode):
    assert replay(game, trace_mode=trace_mode) is None


@pytest.mark.parametrize("option", list(DECIDED))
def test_without_the_option_the_same_games_differ(option):
    assert any(replay(game, drop=option) for game in GAMES if option in game["rules"])


@pytest.mark.parametrize("game", GAMES, ids=_name)
def test_other_ways_to_apply_a_move_agree(game):
    """The mutator path, the exact search state (with undo) and a round trip as JSON."""
    engine = DefaultRulesEngine()
    state = start(game)
    exact = ExactMutableGameState.from_immutable(state)
    before, undo = [], []
    for move in _moves(game):
        after = GameEngine.apply_move(state, move)
        before.append(hash_game_state(exact.to_immutable()))
        undo.append(exact.make_move(move))
        for other in (engine.apply_move(state, move), exact.to_immutable()):
            assert (hash_game_state(other), other.quiet_turns) == (hash_game_state(after), after.quiet_turns)
        wire = json.loads(json.dumps(serialize_game_state(after)))
        assert deserialize_game_state(wire).quiet_turns == after.quiet_turns
        assert MutableGameState.from_immutable(after).to_immutable().quiet_turns == after.quiet_turns
        state = after
    assert state.game_status == GameStatus.COMPLETED
    for token, expected in zip(reversed(undo), reversed(before), strict=True):
        exact.unmake_move(token)
        assert hash_game_state(exact.to_immutable()) == expected


def test_the_simplified_search_state_counts_and_ends_too():
    """MutableGameState ends a turn after one action, so compare it only where a turn has one."""
    compared = ended = 0
    for game in GAMES:
        if "quietRound" not in game["rules"]:
            continue
        state = start(game)
        for move in _moves(game):
            after = GameEngine.apply_move(state, move)
            mutable = MutableGameState.from_immutable(state)
            token = mutable.make_move(move)
            same_board = mutable.to_immutable().board.stacks == after.board.stacks
            if same_board and after.current_phase == GamePhase.RING_PLACEMENT and mutable.current_player == after.current_player:
                assert mutable.quiet_turns == after.quiet_turns
                compared += 1
            if same_board and mutable.is_game_over() and after.game_status == GameStatus.COMPLETED:
                assert mutable.get_winner() == after.winner
                ended += 1
            mutable.unmake_move(token)
            assert mutable.quiet_turns == state.quiet_turns
            state = after
    assert compared and ended


def test_the_saved_games_end_in_every_way():
    endings = {quiet_turns_ending(final) for final in map(_final, GAMES)}
    assert endings == {None, "structural", "last_player_standing"}


def _final(game: dict) -> GameState:
    state = start(game)
    for move in _moves(game):
        state = GameEngine.apply_move(state, move)
    names = {"structural": "stalemate", "last_player_standing": "lps"}
    ending = quiet_turns_ending(state)
    if "landTarget" in game["rules"] and game["reason"] == "territory_control" and territory_winner(state):
        assert decided_ending(state) == "territory"
    if ending:
        assert decided_ending(state) == ending
        assert derive_victory_type(state)[0] == names[ending]
    if ending == "structural":
        assert _hand_rings_count_as_eliminated(state)
        assert derive_victory_type(state)[1] != "unknown"
    return state


def test_no_new_game_has_one_of_the_rules():
    for board in LAND:
        for players in (2, 3, 4):
            for rules in RULES_CHOICES:
                assert not DECIDED.keys() & rules_for_new_game(board, players, rules).keys()


def test_without_the_option_nothing_is_counted():
    state = _state(3, {})
    move = next(m for m in GameEngine.get_valid_moves(state, 1) if m.type == MoveType.PLACE_RING)
    after = GameEngine.apply_move(state, move)
    assert after.quiet_turns is None
    assert "quietTurns" not in serialize_game_state(after)
    assert "quiet" not in hash_game_state(after)


@pytest.mark.parametrize(
    "rules",
    [
        {"landTarget": "both"},
        {"claimStacks": True},
        {"quietRound": "yes"},
        {"quietRound": "ends-game", "turnProtocol": "explicit-v2"},
    ],
)
def test_unknown_rules_are_refused(rules):
    with pytest.raises(ValidationError):
        _state(2, rules)


# RR-CANON-R064, the land target alone


@pytest.mark.parametrize("board", list(LAND), ids=lambda board: board.value)
@pytest.mark.parametrize("players", [2, 3, 4])
def test_land_targets(board, players):
    spaces = {BoardType.SQUARE8: 64, BoardType.HEX8: 61, BoardType.SQUARE19: 361, BoardType.HEXAGONAL: 469}[board]
    assert get_territory_victory_minimum(board, players, DECIDED) == LAND[board][players - 2]
    assert get_territory_victory_minimum(board, players) == spaces // players + 1


@pytest.mark.parametrize(("players", "needed"), [(2, 33), (3, 26), (4, 22)])
def test_the_target_wins_and_one_less_does_not(players, needed):
    def winner(own: int, rules: dict) -> int | None:
        state = _state(players, rules)
        cells = [f"{x},{y}" for y in range(8) for x in range(8)][:63]
        state.board.collapsed_spaces.update(
            {key: 1 if i < own else 2 + i % (players - 1) for i, key in enumerate(cells)}
        )
        found = territory_winner(state)
        assert MutableGameState.from_immutable(state)._territory_winner() == found
        return found

    assert winner(needed, DECIDED) == 1
    assert winner(needed - 1, DECIDED) is None
    # Before, more than all opponents together was needed as well.
    assert winner(needed, {}) == (1 if players == 2 else None)


# RR-CANON-R147, stacks of at most one player in a claim


@pytest.mark.parametrize(
    ("players", "inside", "before", "now"),
    [
        (3, [], True, True),
        (3, [1], True, True),
        (3, [2], True, True),
        (3, [2, 2], True, True),
        (3, [1, 2], True, False),
        (3, [2, 3], True, False),
        (4, [], True, True),
        (4, [4], True, True),
        (4, [1, 4], True, False),
        (4, [2, 3], True, False),
        # Two players: a region with stacks of both was never open to a claim.
        (2, [], True, True),
        (2, [1], True, True),
        (2, [2], True, True),
        (2, [1, 2], False, False),
    ],
)
def test_claims(players, inside, before, now):
    def claims(rules: dict) -> bool:
        state = _state(players, rules, currentPhase="territory_processing")
        for at in ("c1", "c2", "a3", "b3"):
            _mark(state, at, 1)
        _put(state, "f1", 1)
        _put(state, "h1", 2, 1)
        for player in range(2, players + 1):
            _put(state, f"{'defgh'[player]}8", player)
        for player, at in zip(inside, ("a1", "b2"), strict=False):
            _put(state, at, player)
        return any(m.type == MoveType.CHOOSE_TERRITORY_OPTION for m in GameEngine.get_valid_moves(state, 1))

    assert (claims({}), claims({"claimStacks": "one-player"})) == (before, now)


def test_claims_ignore_markers_and_buried_rings_and_include_recoveries():
    region = Territory(spaces=[_cell(at) for at in ("a1", "a2", "b1", "b2")], controllingPlayer=2, isDisconnected=True)
    for rules, stacks, allowed in (
        (DECIDED, {"a1": (1, 3, 1)}, True),
        (DECIDED, {"a1": (1,), "b2": (3,)}, False),
        ({}, {"a1": (1,), "b2": (3,)}, True),
    ):
        state = _state(3, rules)
        _put(state, "h1", 2, 1)  # player 2 is buried here, for the payment in a recovery
        _mark(state, "b1", 3)
        for at, rings in stacks.items():
            _put(state, at, *rings)
        assert TerritoryGenerator()._can_process_region(state, region, 2, did_recovery=True) is allowed
        state.move_history.append(
            Move(id="r", type=MoveType.RECOVERY_SLIDE, player=2, to=_cell("h8"), timestamp=state.last_move_at,
                 thinkTime=0, moveNumber=1)
        )
        assert TerritoryMutator()._can_process_region(state, region, 2) is allowed


# RR-CANON-R174, a round without a real move


def _only_rings_to_lose(players: int, rules: dict | None = None, open_cells: tuple = ("a1", "b1")) -> GameState:
    """Only a1 and b1 are open, and b1 has a marker: a ring can only be placed and lost."""
    state = _state(players, rules)
    free = {_cell(at).to_key() for at in open_cells}
    cells = [f"{x},{y}" for x in range(8) for y in range(8)]
    closed = [key for key in cells if key not in free]
    state.board.collapsed_spaces.update({key: 1 + i % players for i, key in enumerate(closed)})
    _mark(state, "b1", 1)
    for player, rings in zip(state.players, (2, 3, 5, 5), strict=False):
        player.rings_in_hand = rings
    return state


def _lose_one_ring(state: GameState) -> GameState:
    """The current player places one ring and moves it onto a marker."""
    player, turns = state.current_player, 0
    while state.game_status == GameStatus.ACTIVE and (state.current_player == player or not turns):
        if turns and state.current_phase == GamePhase.RING_PLACEMENT:
            break
        turns += 1
        moves = GameEngine.get_valid_moves(state, player)
        wanted = [
            m for m in moves
            if (m.type == MoveType.PLACE_RING and m.placement_count == 1 and m.to.to_key() not in state.board.stacks)
            or (m.type == MoveType.MOVE_STACK and m.to.to_key() in state.board.markers)
        ]
        move = (wanted or moves or [None])[0] or GameEngine.synthesize_bookkeeping_move(
            GameEngine.get_phase_requirement(state, player), state
        )
        state = GameEngine.apply_move(state, move)
    return state


@pytest.mark.parametrize("players", [2, 3, 4])
def test_a_quiet_round_ends_the_game(players):
    state = _only_rings_to_lose(players)
    assert not has_real_move_available(state, 1)
    for player in range(1, players):
        state = _lose_one_ring(state)
        assert (state.game_status, state.current_player) == (GameStatus.ACTIVE, player + 1)
        assert state.quiet_turns == QuietTurns(idle=tuple(range(1, player + 1)))
    state = _lose_one_ring(state)
    # Players 1 and 2 have the most land. Player 2 has more rings, only with those in hand.
    assert (state.game_status, state.winner, state.current_phase) == (GameStatus.COMPLETED, 2, GamePhase.GAME_OVER)
    assert derive_victory_type(state) == ("stalemate", "eliminated_rings")


def test_without_the_option_the_game_goes_on():
    state = _only_rings_to_lose(3, {})
    for _ in range(4):
        state = _lose_one_ring(state)
    assert state.game_status == GameStatus.ACTIVE


@pytest.mark.parametrize("players", [2, 3, 4])
def test_a_ring_lost_by_choice_does_not_count(players):
    state = _only_rings_to_lose(players, open_cells=("a1", "b1", "c1", "d1"))
    for _ in range(players + 1):
        assert has_real_move_available(state, state.current_player)
        state = _lose_one_ring(state)
        assert state.game_status == GameStatus.ACTIVE
        assert state.quiet_turns == QuietTurns()


@pytest.mark.parametrize(
    ("turn", "kind", "expected"),
    [
        (None, MoveType.OVERTAKING_CAPTURE, "real"),
        (None, MoveType.CHOOSE_TERRITORY_OPTION, "real"),
        (None, MoveType.PROCESS_LINE, None),
        (None, MoveType.RECOVERY_SLIDE, "recovery"),
        ("recovery", MoveType.CHOOSE_TERRITORY_OPTION, "recovery"),
        ("lost", MoveType.PROCESS_LINE, "real"),
        ("declined", MoveType.CHOOSE_TERRITORY_OPTION, "real"),
        ("lost", MoveType.NO_TERRITORY_ACTION, "lost"),
        (None, MoveType.FORCED_ELIMINATION, "forced"),
        ("real", MoveType.FORCED_ELIMINATION, "real"),
    ],
)
def test_what_a_turn_counts_as(turn, kind, expected):
    move = Move(id="m", type=kind, player=1, to=Position(x=0, y=0), timestamp="2026-01-01T00:00:00Z", thinkTime=0,
                moveNumber=1)
    assert kind_of_turn({}, {}, move, turn, lambda: pytest.fail("not needed")) == expected


def test_the_count_after_a_turn():
    known = QuietTurns(idle=(3,), solo=SoloTurns(player=1, turns=2))
    assert after_turn(known, 1, "real") == QuietTurns(solo=SoloTurns(player=1, turns=3))
    assert after_turn(known, 2, "real") == QuietTurns(solo=SoloTurns(player=2, turns=1))
    assert after_turn(known, 2, "lost") == QuietTurns(idle=(3, 2), solo=known.solo)
    assert after_turn(known, 1, None) == QuietTurns(idle=(3, 1))
    assert after_turn(known, 2, "declined") == QuietTurns(solo=known.solo)


# Engines that do not know the rules say so.


@pytest.mark.parametrize("option", list(DECIDED))
def test_the_gpu_engine_refuses(option):
    pytest.importorskip("torch")
    from app.ai.gpu_batch_state import BatchGameState

    with pytest.raises(ValueError, match=option):
        BatchGameState.from_game_states([_state(2, {option: DECIDED[option]})], device="cpu")


@pytest.mark.parametrize("option", list(DECIDED))
def test_the_fast_search_leaves_these_games_to_the_engine(option):
    search = pytest.importorskip("app.ai.fast_turn_search")
    with pytest.raises(search.Unsupported):
        search.encode(_state(2, {option: DECIDED[option]}))
