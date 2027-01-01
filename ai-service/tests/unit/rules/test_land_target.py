"""The land target (RR-CANON-R064) and the claim rule for 3 and 4 players (RR-CANON-R147).

The numbers and positions are those of tests/unit/landTarget.test.ts.
"""

from __future__ import annotations

import pytest

from app.ai.game_state_utils import victory_progress_for_player
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameState, GameStatus, MarkerInfo, Position, RingStack
from app.rules.core import get_state_territory_victory_minimum, get_territory_victory_minimum, territory_winner
from app.rules.generators.territory import TerritoryGenerator
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state

LAND = {"landTarget": "alone"}
CLAIMS = {"claimStacks": "one-player"}
BOTH = {**LAND, **CLAIMS}
OLD = {"territoryRules": "land-target"}  # the older name for both
BOARDS = [BoardType.SQUARE8, BoardType.HEX8, BoardType.SQUARE19, BoardType.HEXAGONAL]


def _start(players: int, rules: dict | None = None) -> GameState:
    state = create_initial_state(BoardType.SQUARE8, players)
    minimum = get_territory_victory_minimum(BoardType.SQUARE8, players, rules)
    return GameState.model_validate(
        {**state.model_dump(by_alias=True), "rulesOptions": rules or {}, "territoryVictoryMinimum": minimum}
    )


def _with_land(spaces: list[int], rules: dict | None = None) -> GameState:
    state = _start(len(spaces), rules)
    cells = iter(f"{n % 8},{n // 8}" for n in range(64))
    for player, count in enumerate(spaces, 1):
        state.board.collapsed_spaces.update({next(cells): player for _ in range(count)})
    return state


def _stack(state: GameState, x: int, y: int, *rings: int) -> None:
    """Rings from the top down, as TypeScript writes them."""
    cap = next((i for i, ring in enumerate(rings) if ring != rings[0]), len(rings))
    state.board.stacks[f"{x},{y}"] = RingStack(
        position=Position(x=x, y=y),
        rings=list(reversed(rings)),
        stackHeight=len(rings),
        capHeight=cap,
        controllingPlayer=rings[0],
    )


def test_the_numbers():
    def table(rules):
        return [[get_territory_victory_minimum(board, n, rules) for n in (2, 3, 4)] for board in BOARDS]

    assert table(LAND) == [[33, 26, 22], [31, 25, 21], [181, 145, 121], [235, 188, 157]]
    assert table(None) == [[33, 22, 17], [31, 21, 16], [181, 121, 91], [235, 157, 118]]
    own = {"landSpaces": 21}
    assert get_territory_victory_minimum(BoardType.HEX8, 3, {**LAND, **own}) == 21
    assert get_territory_victory_minimum(BoardType.HEX8, 4, own) == 16  # not without the land target


@pytest.mark.parametrize("players, spaces, before", [(3, 23, 25), (4, 19, 21)])
def test_hex8_has_its_own_number_in_new_games(players, spaces, before):
    state = create_initial_state(BoardType.HEX8, players, rules="standard")
    assert state.rules_options["landSpaces"] == state.territory_victory_minimum == spaces
    older = {key: value for key, value in state.rules_options.items() if key != "landSpaces"}
    assert get_territory_victory_minimum(BoardType.HEX8, players, older) == before
    cells = [f"{x},{y},{-x - y}" for x in range(-4, 5) for y in range(max(-4, -4 - x), min(4, 4 - x) + 1)]
    for own in (spaces - 1, spaces):  # player 2 owns them, and the others together own more
        land = [2] * own + [1] * 14 + [3] * 10
        state.board.collapsed_spaces = dict(zip(cells, land, strict=False))
        assert territory_winner(state) == (2 if own == spaces else None)


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize(
    "spaces, winner",
    [([26, 20, 10], 1), ([25, 0, 0], None), ([10, 28, 26], 2), ([21, 20, 1, 21], None), ([21, 1, 20, 22], 4),
     ([33, 31], 1), ([32, 0], None)],
)
def test_who_wins(spaces, winner, saved):
    state = _with_land(spaces, LAND)
    if not saved:
        state = state.model_copy(update={"territory_victory_minimum": None})
    assert get_state_territory_victory_minimum(state) == {2: 33, 3: 26, 4: 22}[len(spaces)]
    assert territory_winner(state) == winner
    assert MutableGameState.from_immutable(state)._territory_winner() == winner
    if winner:
        GameEngine._check_victory(state)
        assert (state.game_status, state.winner) == (GameStatus.COMPLETED, winner)
        if len(spaces) > 2:  # with two players it reads the counters, which are not set here
            assert victory_progress_for_player(state, winner) == 1


def test_without_the_option_a_player_needs_more_than_the_others_together():
    assert territory_winner(_with_land([26, 20, 10])) is None
    assert territory_winner(_with_land([22, 11, 10])) == 1
    assert territory_winner(_with_land([22, 11, 10], LAND)) is None


def test_progress_does_not_count_the_others():
    land, usual = (_with_land([13, 20, 20], rules) for rules in (LAND, None))
    assert victory_progress_for_player(land, 1) == 0.5
    assert victory_progress_for_player(usual, 1) == pytest.approx(13 / 41)


def _claims(inside: list[tuple[int, ...]], rules: dict | None = None, players: int = 4) -> int:
    """Player 1's markers cut the spaces a1, b1, a2 off; player 1 pays with a stack elsewhere."""
    state = _start(players, rules)
    for x, y in ((0, 2), (1, 1), (2, 0)):
        at = Position(x=x, y=y)
        state.board.markers[at.to_key()] = MarkerInfo(player=1, position=at, type="regular")
    for at, rings in zip(((0, 0), (0, 1)), inside, strict=False):
        _stack(state, *at, *rings)
    _stack(state, 5, 5, 1, 1)
    _stack(state, 7, 5, 1)
    for player in range(2, players + 1):
        _stack(state, 7, player - 2, player)
    state.current_phase = GamePhase.TERRITORY_PROCESSING
    return sum(m.type.value == "choose_territory_option" for m in TerritoryGenerator().generate(state, 1))


@pytest.mark.parametrize("players", [3, 4])
def test_a_claimed_region_has_stacks_of_one_player_at_most(players):
    assert _claims([], CLAIMS, players) == _claims([], None, players)
    assert _claims([(2,)], CLAIMS, players) == 1
    assert _claims([(2,), (2, 2)], CLAIMS, players) == 1
    assert _claims([(2,), (3,)], None, players) == 1
    assert _claims([(2,), (3,)], CLAIMS, players) == 0
    assert _claims([(2,), (1,)], None, players) == 1
    assert _claims([(2,), (1,)], CLAIMS, players) == 0


def test_buried_rings_do_not_count():
    assert _claims([(2, 3, 1), (2,)], CLAIMS) == 1
    assert _claims([(2, 3), (3, 2)], CLAIMS) == 0


@pytest.mark.parametrize("rules, land, claims", [({}, False, False), (LAND, True, False), (CLAIMS, False, True),
                                                 (BOTH, True, True), (OLD, True, True)])
@pytest.mark.parametrize("players", [3, 4])
def test_each_rule_has_its_own_option(rules, land, claims, players):
    spaces = [26, 20, 10, 0][:players]
    assert territory_winner(_with_land(spaces, rules)) == (1 if land else None)
    assert _claims([(2,), (3,)], rules, players) == (0 if claims else 1)
