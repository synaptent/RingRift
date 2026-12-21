"""create_for_tournament("level_N"/"difficulty_N") board/seat forwarding.

Forwarding is opt-in behind RINGRIFT_TOURNAMENT_ALIAS_FORWARD=1 (default off);
with the flag unset the alias path is unchanged.
"""

from unittest.mock import patch

import pytest

from app.ai.factory import AIFactory

FLAG = "RINGRIFT_TOURNAMENT_ALIAS_FORWARD"


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setenv(FLAG, "1")


@pytest.fixture
def flag_off(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)


@pytest.mark.parametrize("alias", ["level_5", "difficulty_5", "level-5"])
@pytest.mark.parametrize(
    "board,n,expected",
    [
        ("hex8", 3, "hex8"),
        ("hexagonal", 4, "hexagonal"),
        ("square19", 2, "square19"),
        ("square8", 2, "square8"),
    ],
)
def test_alias_forwards_board_and_players(flag_on, alias, board, n, expected):
    with patch.object(AIFactory, "create_from_difficulty", return_value=object()) as m:
        AIFactory.create_for_tournament(alias, 1, board_type=board, num_players=n, rng_seed=3)
    m.assert_called_once()
    args, kwargs = m.call_args
    assert args == (5, 1)
    assert kwargs["num_players"] == n
    assert kwargs["board_type"] == expected
    assert kwargs["rng_seed"] == 3


def test_alias_default_board_is_square8_2p(flag_on):
    with patch.object(AIFactory, "create_from_difficulty", return_value=object()) as m:
        AIFactory.create_for_tournament("level_7", 2)
    assert m.call_args.kwargs["num_players"] == 2
    assert m.call_args.kwargs["board_type"] == "square8"


def test_alias_multiplayer_builds_multiplayer_class(flag_on):
    ai = AIFactory.create_for_tournament(
        "level_4", 1, board_type="square8", num_players=4, rng_seed=1
    )
    ref = AIFactory.create_from_difficulty(4, 1, num_players=4, board_type="square8", rng_seed=1)
    assert type(ai) is type(ref)


# --- flag unset (default): behaviour identical to pre-forwarding HEAD ---


@pytest.mark.parametrize("alias", ["level_5", "difficulty_5", "level-5"])
@pytest.mark.parametrize("board,n", [("hex8", 3), ("hexagonal", 4), ("square19", 2)])
def test_flag_off_does_not_forward_board_or_players(flag_off, alias, board, n):
    with patch.object(AIFactory, "create_from_difficulty", return_value=object()) as m:
        AIFactory.create_for_tournament(alias, 1, board_type=board, num_players=n, rng_seed=3)
    m.assert_called_once()
    args, kwargs = m.call_args
    assert args == (5, 1)
    assert "num_players" not in kwargs
    assert "board_type" not in kwargs
    assert kwargs["rng_seed"] == 3


@pytest.mark.parametrize("value", ["0", "", "true", "2"])
def test_flag_only_exact_one_enables(monkeypatch, value):
    monkeypatch.setenv(FLAG, value)
    with patch.object(AIFactory, "create_from_difficulty", return_value=object()) as m:
        AIFactory.create_for_tournament("level_4", 1, board_type="hex8", num_players=3)
    assert "num_players" not in m.call_args.kwargs


def test_flag_off_multiplayer_level_matches_unforwarded_class(flag_off):
    ai = AIFactory.create_for_tournament(
        "level_4", 1, board_type="square8", num_players=4, rng_seed=1
    )
    ref = AIFactory.create_from_difficulty(4, 1, rng_seed=1)
    assert type(ai) is type(ref)
