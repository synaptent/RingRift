"""Python gives a new game the same rules as TypeScript, on every board."""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import pytest

from app.db.game_replay import _deserialize_state, _serialize_state
from app.models import BoardType, GameStatus
from app.rules.core import get_territory_victory_minimum
from app.rules.standard_rules import DEFAULT_LEVEL, RULES_LEVELS, rules_for_new_game
from app.training.env import TrainingEnvConfig, make_env
from app.training.initial_state import create_initial_state

ROOT = Path(__file__).parents[4]
BOARDS = [(board, players) for board in BoardType for players in (2, 3, 4)]


def test_every_new_game_has_the_rules_of_typescript():
    """All boards, players and choices, as scripts/optional-rules-games.ts writes them."""
    levels = {BoardType.SQUARE8, BoardType.HEX8}
    wanted = [
        (board, players, rules)
        for board, players in BOARDS
        for rules in ("classic", "standard", *(RULES_LEVELS if board in levels else ("sudden-death",)))
    ]
    plans = [{"board": board.value, "players": players, "rules": rules} for board, players, rules in wanted]
    done = subprocess.run(
        ["npx", "tsx", "scripts/optional-rules-games.ts", "--rules-only"], cwd=ROOT, check=True, text=True,
        input="\n".join(map(json.dumps, plans)), capture_output=True,
    )
    typescript = [json.loads(line) for line in done.stdout.splitlines()]
    assert typescript == [rules_for_new_game(*choice) for choice in wanted]


def test_the_numbers_of_the_small_boards():
    numbers = {
        (board, level): [
            (rules["pointsTarget"], rules["ringsPerPlayer"], get_territory_victory_minimum(board, players, rules))
            for players in (2, 3, 4)
            for rules in [rules_for_new_game(board, players, level)]
        ]
        for board in (BoardType.SQUARE8, BoardType.HEX8)
        for level in RULES_LEVELS
    }
    square, hexagon = BoardType.SQUARE8, BoardType.HEX8
    assert numbers == {
        (square, "simple"): [(36, 24, 32), (30, 24, 24), (24, 24, 20)],
        (square, "skilled"): [(60, 24, 32), (42, 24, 24), (36, 24, 20)],
        (square, "expert"): [(72, 24, 32), (54, 24, 24), (48, 24, 20)],
        (hexagon, "simple"): [(60, 24, 31), (27, 15, 23), (30, 15, 19)],
        (hexagon, "skilled"): [(96, 24, 31), (48, 15, 23), (48, 15, 19)],
        (hexagon, "expert"): [(120, 24, 31), (60, 15, 23), (60, 15, 19)],
    }
    for board in (square, hexagon):
        assert rules_for_new_game(board, 2) == rules_for_new_game(board, 2, DEFAULT_LEVEL)


def test_the_claim_rule_can_be_changed_with_three_and_four_players():
    claims = {"claimStacks": "one-player"}
    for name in BoardType:
        usual = name != BoardType.HEXAGONAL
        assert "claimStacks" not in rules_for_new_game(name, 2, claim_stacks=True)
        assert "claimStacks" not in rules_for_new_game(name, 3, "classic", claim_stacks=True)
        for players in (3, 4):
            loose = rules_for_new_game(name, players, claim_stacks=False)
            assert "claimStacks" not in loose
            assert rules_for_new_game(name, players, claim_stacks=True) == {**loose, **claims}
            assert rules_for_new_game(name, players) == ({**loose, **claims} if usual else loose)


@pytest.mark.parametrize("board, rules, message", [
    (BoardType.SQUARE8, "new", "rules must be"),
    (BoardType.SQUARE8, "sudden-death", "square8 has no sudden-death rules"),
    (BoardType.SQUARE19, "expert", "square19 has no expert rules"),
])
def test_rules_that_do_not_exist_are_refused(board, rules, message):
    with pytest.raises(ValueError, match=message):
        rules_for_new_game(board, 2, rules)


@pytest.mark.parametrize("rules", ["standard", "simple", "expert"])
@pytest.mark.parametrize("board, players", BOARDS)
def test_a_new_game_has_the_rules_and_keeps_them_when_saved(board, players, rules):
    if rules != "standard" and board not in (BoardType.SQUARE8, BoardType.HEX8):
        rules = "sudden-death"
    state = create_initial_state(board, players, rules=rules)
    expected = rules_for_new_game(board, players, rules)
    assert {key: state.rules_options[key] for key in expected} == expected
    assert [player.rings_in_hand for player in state.players] == [expected["ringsPerPlayer"]] * players
    assert _deserialize_state(_serialize_state(state)).rules_options == state.rules_options


@pytest.mark.parametrize("board, players", BOARDS)
def test_a_game_without_a_choice_stays_classic(board, players):
    state = create_initial_state(board, players)
    assert "scoring" not in (state.rules_options or {})
    assert state == create_initial_state(board, players, rules="classic").model_copy(
        update={"created_at": state.created_at, "last_move_at": state.last_move_at}
    )


def test_the_training_environment_plays_a_game_by_points():
    env = make_env(TrainingEnvConfig(board_type=BoardType.SQUARE8, num_players=2, rules="standard"))
    state = env.reset(seed=1)
    assert state.rules_options["scoring"] == "multiplier"
    choose = random.Random(1)
    done = False
    while not done:
        state, _, done, info = env.step(choose.choice(env.legal_moves()))
    assert state.game_status == GameStatus.COMPLETED
    assert info["winner"] in (1, 2)


def test_the_environment_leaves_time_for_the_rings_of_the_rules():
    classic, standard = (
        make_env(TrainingEnvConfig(board_type=BoardType.SQUARE8, num_players=2, rules=rules)).max_moves
        for rules in ("classic", "standard")
    )
    assert standard > classic
