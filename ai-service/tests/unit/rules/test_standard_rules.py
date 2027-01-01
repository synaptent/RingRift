"""Python gives a new game the same rules as TypeScript, on every board."""

from __future__ import annotations

import random
import re
from pathlib import Path

import pytest

from app.db.game_replay import _deserialize_state, _serialize_state
from app.models import BoardType, GameStatus
from app.rules.standard_rules import _STANDARD, rules_for_new_game
from app.training.env import TrainingEnvConfig, make_env
from app.training.initial_state import create_initial_state

TYPESCRIPT = Path(__file__).parents[4] / "src/shared/engine/standardRules.ts"
BOARDS = [(board, players) for board in BoardType for players in (2, 3, 4)]


def test_rings_and_targets_are_those_of_typescript():
    rows = re.findall(r"(\w+): \{ 2: \[(.+?)\], 3: \[(.+?)\], 4: \[(.+?)\] \}", TYPESCRIPT.read_text())
    numbers = {BoardType(board): tuple(tuple(map(int, cell.split(", "))) for cell in row) for board, *row in rows}
    assert numbers == _STANDARD


def test_the_rules_are_written_as_typescript_writes_them():
    two = {"swapRuleEnabled": False}
    more = {"departureProtocol": "play-on-v1"}
    points = {"ringsPerPlayer": 24, "scoring": "multiplier"}
    since = {"landTarget": "alone", "claimStacks": "one-player", "realMoves": "played"}
    keep = {"territoryClaim": "keep-a-stack"}
    board = BoardType.SQUARE8
    ring = {"leaveRing": "either", "leftRings": "safe", "realMoves": "played"}
    assert rules_for_new_game(board, 2) == {**two, **points, **keep, **ring, "pointsTarget": 72}
    starter = {**two, **points, **keep, "pointsTarget": 48}
    assert rules_for_new_game(board, 2, leave_ring=False) == starter
    assert rules_for_new_game(BoardType.HEX8, 2) == {
        **two, **points, **keep, **ring, "leaveRing": "jumps", "pointsTarget": 96
    }
    assert rules_for_new_game(BoardType.HEX8, 2, leave_ring=False) == {**starter, "pointsTarget": 60}
    assert rules_for_new_game(BoardType.HEXAGONAL, 2) == {
        **two, **points, **keep, "ringsPerPlayer": 120, "pointsTarget": 720, "realMoves": "played"
    }
    assert rules_for_new_game(board, 2, "sudden-death") == {**two, **points, "pointsTarget": 48}
    assert rules_for_new_game(board, 4) == {**more, **points, **keep, **since, "pointsTarget": 27}
    assert rules_for_new_game(BoardType.HEX8, 3, "sudden-death") == {
        **more, **points, **since, "ringsPerPlayer": 15, "pointsTarget": 30, "landSpaces": 23
    }
    assert rules_for_new_game(board, 2, "classic") == two
    assert rules_for_new_game(board, 3, "classic") == more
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
    for players in (2, 3, 4):
        assert rules_for_new_game(board, players, real_moves=True) == {
            **rules_for_new_game(board, players), "realMoves": "played"
        }
    assert rules_for_new_game(board, 2, "classic", real_moves=True) == two
    assert rules_for_new_game(board, 2, leave_ring=True) == rules_for_new_game(board, 2)
    for other, players in ((board, 3), (BoardType.SQUARE19, 2), (BoardType.HEXAGONAL, 2)):  # not tested there
        for choice in (True, False):
            assert rules_for_new_game(other, players, leave_ring=choice) == rules_for_new_game(other, players)
    with pytest.raises(ValueError, match="rules must be"):
        rules_for_new_game(board, 2, "new")


@pytest.mark.parametrize("rules", ["standard", "sudden-death"])
@pytest.mark.parametrize("board, players", BOARDS)
def test_a_new_game_has_the_rules_and_keeps_them_when_saved(board, players, rules):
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
