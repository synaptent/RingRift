"""/ai/choice/* decisions that depend on the position.

- line_reward_option: Option 1 (its elimination counts toward ring
  victory) when it wins the game or the player leads in eliminations.
- capture_direction: ties broken by distance to the real board centre
  (the "centre" used to be option 0's own landing square).
- region_order: hex distance is the cube distance, not |dx|+|dy|+|dz|.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime

from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.main import app
from app.models import (
    BoardState,
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    Player,
    Position,
    RingStack,
    TimeControl,
)

client = TestClient(app)

OPTION_1 = "option_1_collapse_all_and_eliminate"
OPTION_2 = "option_2_min_collapse_no_elimination"


def _state(
    board: BoardType = BoardType.SQUARE8,
    eliminated: tuple[int, ...] = (0, 0),
    victory_threshold: int = 18,
    stacks: dict | None = None,
) -> dict:
    size = {BoardType.SQUARE8: 8, BoardType.HEX8: 9, BoardType.SQUARE19: 19}[board]
    players = [
        Player(
            id=f"p{i}",
            username=f"P{i}",
            type="ai",
            playerNumber=i,
            isReady=True,
            timeRemaining=600,
            ringsInHand=0,
            eliminatedRings=e,
            territorySpaces=0,
            aiDifficulty=5,
        )
        for i, e in enumerate(eliminated, start=1)
    ]
    state = GameState(
        id="choice-test",
        boardType=board,
        board=BoardState(type=board, size=size, stacks=stacks or {}),
        players=players,
        currentPhase=GamePhase.LINE_PROCESSING,
        currentPlayer=1,
        moveHistory=[],
        timeControl=TimeControl(initialTime=600, increment=0, type="blitz"),
        spectators=[],
        gameStatus=GameStatus.ACTIVE,
        createdAt=datetime.now(),
        lastMoveAt=datetime.now(),
        isRated=False,
        maxPlayers=len(players),
        totalRingsInPlay=36,
        totalRingsEliminated=sum(eliminated),
        victoryThreshold=victory_threshold,
        territoryVictoryThreshold=33,
    )
    return jsonable_encoder(state, by_alias=True)


def _line_reward(game_state: dict | None) -> str:
    payload = {
        "playerNumber": 1,
        "difficulty": 5,
        "options": [OPTION_1, OPTION_2],
    }
    if game_state is not None:
        payload["gameState"] = game_state
    response = client.post("/ai/choice/line_reward_option", json=payload)
    assert response.status_code == 200, response.text
    return response.json()["selectedOption"]


# --- line reward -----------------------------------------------------------


def test_line_reward_takes_winning_elimination() -> None:
    assert _line_reward(_state(eliminated=(17, 17), victory_threshold=18)) == OPTION_1


def test_line_reward_takes_elimination_when_leading() -> None:
    assert _line_reward(_state(eliminated=(6, 2, 3))) == OPTION_1


def test_line_reward_keeps_rings_when_not_leading() -> None:
    assert _line_reward(_state(eliminated=(2, 2))) == OPTION_2
    assert _line_reward(_state(eliminated=(1, 4))) == OPTION_2


def test_line_reward_without_state_keeps_old_behaviour() -> None:
    assert _line_reward(None) == OPTION_2


# --- capture direction -----------------------------------------------------


def _capture(options: list[dict], game_state: dict | None = None) -> dict:
    payload = {"playerNumber": 1, "difficulty": 5, "options": options}
    if game_state is not None:
        payload["gameState"] = game_state
    response = client.post("/ai/choice/capture_direction", json=payload)
    assert response.status_code == 200, response.text
    return response.json()["selectedOption"]


def _cap_opt(landing: dict, cap: int = 1) -> dict:
    return {
        "targetPosition": landing,
        "landingPosition": landing,
        "capturedCapHeight": cap,
    }


def test_capture_direction_tie_goes_to_square_centre() -> None:
    corner = _cap_opt({"x": 0, "y": 0})
    central = _cap_opt({"x": 3, "y": 4})
    for options in ([corner, central], [central, corner]):
        assert _capture(options)["landingPosition"] == {"x": 3, "y": 4, "z": None}
        assert _capture(options, _state())["landingPosition"]["x"] == 3


def test_capture_direction_tie_goes_to_hex_centre() -> None:
    edge = _cap_opt({"x": 4, "y": -4, "z": 0})
    central = _cap_opt({"x": 1, "y": 0, "z": -1})
    for options in ([edge, central], [central, edge]):
        assert _capture(options)["landingPosition"] == {"x": 1, "y": 0, "z": -1}


def test_capture_direction_cap_height_still_dominates() -> None:
    corner_big = _cap_opt({"x": 0, "y": 0}, cap=3)
    central = _cap_opt({"x": 3, "y": 4}, cap=1)
    assert _capture([central, corner_big])["capturedCapHeight"] == 3


# --- region order ----------------------------------------------------------


def test_region_order_uses_true_hex_distance() -> None:
    """An enemy stack 3 hex steps away is inside the radius-3 bonus.

    |dx|+|dy|+|dz| = 6 put it outside, so both regions scored by size
    alone and the tie went to the first option.
    """
    enemy = Position(x=3, y=-3, z=0)
    stacks = {
        enemy.to_key(): RingStack(
            position=enemy,
            rings=[2],
            stackHeight=1,
            capHeight=1,
            controllingPlayer=2,
        )
    }
    state = _state(BoardType.HEX8, stacks=stacks)
    far = {"regionId": "far", "size": 2, "representativePosition": {"x": -4, "y": 4, "z": 0}}
    near = {"regionId": "near", "size": 2, "representativePosition": {"x": 0, "y": 0, "z": 0}}
    payload = {
        "gameState": state,
        "playerNumber": 1,
        "difficulty": 5,
        "options": [far, near],
    }
    response = client.post("/ai/choice/region_order", json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["selectedOption"]["regionId"] == "near"
