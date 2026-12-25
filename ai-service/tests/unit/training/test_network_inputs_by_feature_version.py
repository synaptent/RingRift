"""The inputs of existing networks stay the same, number for number.

With 3 or 4 players an encoder describes one opponent, the most dangerous one.
Existing networks were trained with a choice that measured Territory by half the
board. The digests below were made with main before that choice was corrected.
Only feature version 4 uses the corrected choice.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from app.ai.game_state_utils import select_threat_opponent, select_threat_opponent_half_board_goal
from app.ai.neural_net import NeuralNetAI
from app.models import BoardType, GamePhase, MarkerInfo, Position, RingStack
from app.rules.core import get_territory_victory_minimum
from app.training.encoding import HexStateEncoder, SquareStateEncoder, get_encoder_for_board_type
from app.training.initial_state import create_initial_state

SQUARE = (BoardType.SQUARE8, BoardType.SQUARE19)
HEX = (BoardType.HEX8, BoardType.HEXAGONAL)

# Encoder, board and feature version: digests for 2, 3 and 4 players
INPUTS_BEFORE = {
    ("main export", "square8", 1): "42557b5e94c2 50b44dd71d8c ab3d581dc987",
    ("main export", "square8", 2): "42557b5e94c2 50b44dd71d8c ab3d581dc987",
    ("main export", "square8", 3): "42557b5e94c2 50b44dd71d8c ab3d581dc987",
    ("main export", "square19", 1): "92b788db6e38 3f501b9ee5ec cb8681ee5354",
    ("main export", "square19", 2): "92b788db6e38 3f501b9ee5ec cb8681ee5354",
    ("main export", "square19", 3): "92b788db6e38 3f501b9ee5ec cb8681ee5354",
    ("square", "square8", 1): "8eb5a3e3cc69 834783311a73 c4455da8ace5",
    ("square", "square8", 2): "8eb5a3e3cc69 834783311a73 c4455da8ace5",
    ("square", "square8", 3): "8eb5a3e3cc69 834783311a73 c4455da8ace5",
    ("square", "square19", 1): "07872063a465 99f0be42c990 fc7e1a201cbf",
    ("square", "square19", 2): "07872063a465 99f0be42c990 fc7e1a201cbf",
    ("square", "square19", 3): "07872063a465 99f0be42c990 fc7e1a201cbf",
    ("hex v2", "hex8", 1): "e6c5abbc0cfa 572865f9060e caeea267fd85",
    ("hex v2", "hex8", 2): "e6c5abbc0cfa 572865f9060e caeea267fd85",
    ("hex v2", "hex8", 3): "e6c5abbc0cfa 572865f9060e caeea267fd85",
    ("hex v2", "hexagonal", 1): "6d2b64db7f8f eb5239f97725 c14e38f30817",
    ("hex v2", "hexagonal", 2): "6d2b64db7f8f eb5239f97725 c14e38f30817",
    ("hex v2", "hexagonal", 3): "6d2b64db7f8f eb5239f97725 c14e38f30817",
    ("hex v3", "hex8", 1): "4b6390fcec4b f1a3c2a6e263 a76971c0aead",
    ("hex v3", "hex8", 2): "4b6390fcec4b f1a3c2a6e263 a76971c0aead",
    ("hex v3", "hex8", 3): "793ec5418c61 18cb5d5db7b2 624045e34265",
    ("hex v3", "hexagonal", 1): "6672469adb90 dfdb79422850 0cb9704a6be7",
    ("hex v3", "hexagonal", 2): "6672469adb90 dfdb79422850 0cb9704a6be7",
    ("hex v3", "hexagonal", 3): "1bbb4a73fa49 2d4e7fda7d56 78a4a19f871d",
}


def spaces(board: BoardType) -> list[Position]:
    if board in SQUARE:
        size = 8 if board == BoardType.SQUARE8 else 19
        return [Position(x=x, y=y) for y in range(size) for x in range(size)]
    radius = 4 if board == BoardType.HEX8 else 12
    return [
        Position(x=q, y=r, z=-q - r)
        for r in range(-radius, radius + 1)
        for q in range(-radius, radius + 1)
        if abs(q + r) <= radius
    ]


def position(board: BoardType, num_players: int):
    """Player 2 is one space from a Territory win. Player 3 has 80% of the rings needed."""
    state = create_initial_state(board, num_players=num_players)
    state.current_player, state.current_phase = 1, GamePhase.MOVEMENT
    free = iter(spaces(board))
    for owner, count in ((2, get_territory_victory_minimum(board, num_players) - 1), (1, 3), (num_players, 2)):
        for _ in range(count):
            state.board.collapsed_spaces[next(free).to_key()] = owner
            state.players[owner - 1].territory_spaces += 1
    for player in state.players:
        number = player.player_number
        player.rings_in_hand = 10 - number
        player.eliminated_rings = number
        for _ in range(number):
            space = next(free)
            state.board.stacks[space.to_key()] = RingStack(
                position=space, rings=[number] * (number + 1), stackHeight=number + 1, capHeight=number + 1,
                controllingPlayer=number)
        for _ in range(number + 1):
            space = next(free)
            state.board.markers[space.to_key()] = MarkerInfo(player=number, position=space, type="regular")
    if num_players > 2:
        state.players[2].eliminated_rings = -(-state.victory_threshold * 4 // 5)
    return state


def inputs(name: str, board: BoardType, version: int, num_players: int) -> tuple[np.ndarray, np.ndarray]:
    state = position(board, num_players)
    if name == "main export":  # The square-board inputs of NeuralNetAI, without loading a network
        encoder = object.__new__(NeuralNetAI)
        encoder._hex_encoder = None
        encoder.feature_version = version
        return encoder._extract_features(state)
    encoder = get_encoder_for_board_type(board, "v3" if name == "hex v3" else "v2", version)
    assert isinstance(encoder, SquareStateEncoder) == (name == "square")
    assert isinstance(encoder, HexStateEncoder) == (name == "hex v2")
    return encoder.encode_state(state)


def digest(arrays: tuple[np.ndarray, np.ndarray]) -> str:
    return hashlib.sha256(b"".join(np.ascontiguousarray(a, dtype="<f4").tobytes() for a in arrays)).hexdigest()[:12]


CASES = [
    (name, board, version)
    for names, boards in ((("main export", "square"), SQUARE), (("hex v2", "hex v3"), HEX))
    for name in names for board in boards for version in (1, 2, 3)
]


@pytest.mark.parametrize("board", [*SQUARE, *HEX])
@pytest.mark.parametrize("num_players", [3, 4])
def test_the_two_choices_differ_in_these_positions(board, num_players):
    state = position(board, num_players)
    assert select_threat_opponent(state, 1) == 2
    assert select_threat_opponent_half_board_goal(state, 1) == 3


@pytest.mark.parametrize("name, board, version", CASES)
def test_inputs_of_existing_versions_are_as_before(name, board, version):
    now = " ".join(digest(inputs(name, board, version, num_players)) for num_players in (2, 3, 4))
    assert now == INPUTS_BEFORE[name, board.value, version]


@pytest.mark.parametrize("name, board", sorted({(name, board) for name, board, _ in CASES}))
@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_version_4_changes_only_what_describes_the_opponent(name, board, num_players):
    (planes, numbers), (new_planes, new_numbers) = (inputs(name, board, v, num_players) for v in (3, 4))
    np.testing.assert_array_equal(new_planes, planes)
    # The opponent's rings in hand and eliminated rings; "square" also has their territory, markers and stacks
    changed = [] if num_players == 2 else [6, 8, 13, 15, 17] if name == "square" else [6, 8]
    assert np.flatnonzero(new_numbers != numbers).tolist() == changed


@pytest.mark.parametrize("name, board", [("main export", BoardType.SQUARE8), ("hex v3", BoardType.HEX8)])
def test_an_unknown_version_is_refused(name, board):
    with pytest.raises(ValueError, match="Feature version 5 is not known"):
        inputs(name, board, 5, 3)
