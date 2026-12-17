"""The TS server sends a mid-chain position as ``chainCapturePosition``.

The GameState model dropped that field, so on /ai/move the chain_capture
phase listed every capture on the board instead of continuations from the
chain's stack; the AI proposed captures the server then rejected. The
position below is from a hosted square8 4-player game (chain at (3,3)).
"""

import json

from app.game_engine import GameEngine
from app.models import GameState

WIRE_STATE = json.loads(r'''{"id":"replay4p","boardType":"square8","board":{"stacks":{"0,2":{"position":{"x":0,"y":2},"rings":[2,2,3,3,1],"stackHeight":5,"capHeight":2,"controllingPlayer":2},"3,0":{"position":{"x":3,"y":0},"rings":[2,1],"stackHeight":2,"capHeight":1,"controllingPlayer":2},"1,2":{"position":{"x":1,"y":2},"rings":[2,2,2,1],"stackHeight":4,"capHeight":3,"controllingPlayer":2},"2,7":{"position":{"x":2,"y":7},"rings":[2,2],"stackHeight":2,"capHeight":2,"controllingPlayer":2},"6,5":{"position":{"x":6,"y":5},"rings":[3,3,2],"stackHeight":3,"capHeight":2,"controllingPlayer":3},"3,4":{"position":{"x":3,"y":4},"rings":[2],"stackHeight":1,"capHeight":1,"controllingPlayer":2},"5,7":{"position":{"x":5,"y":7},"rings":[3,3,4,4],"stackHeight":4,"capHeight":2,"controllingPlayer":3},"5,0":{"position":{"x":5,"y":0},"rings":[2,2,2],"stackHeight":3,"capHeight":3,"controllingPlayer":2},"5,5":{"position":{"x":5,"y":5},"rings":[1],"stackHeight":1,"capHeight":1,"controllingPlayer":1},"6,2":{"position":{"x":6,"y":2},"rings":[3,3],"stackHeight":2,"capHeight":2,"controllingPlayer":3},"0,6":{"position":{"x":0,"y":6},"rings":[4,3,1],"stackHeight":3,"capHeight":1,"controllingPlayer":4},"6,0":{"position":{"x":6,"y":0},"rings":[2,4,4],"stackHeight":3,"capHeight":1,"controllingPlayer":2},"3,3":{"position":{"x":3,"y":3},"rings":[3,4],"stackHeight":2,"capHeight":1,"controllingPlayer":3},"4,3":{"position":{"x":4,"y":3},"rings":[3],"stackHeight":1,"capHeight":1,"controllingPlayer":3}},"markers":{"0,5":{"player":1,"position":{"x":0,"y":5},"type":"regular"},"1,4":{"player":3,"position":{"x":1,"y":4,"z":null},"type":"regular"},"1,7":{"player":3,"position":{"x":1,"y":7},"type":"regular"},"2,4":{"player":2,"position":{"x":2,"y":4,"z":null},"type":"regular"},"1,3":{"player":4,"position":{"x":1,"y":3,"z":null},"type":"regular"},"7,4":{"player":1,"position":{"x":7,"y":4},"type":"regular"},"6,6":{"player":4,"position":{"x":6,"y":6},"type":"regular"},"7,5":{"player":1,"position":{"x":7,"y":5},"type":"regular"},"1,6":{"player":3,"position":{"x":1,"y":6},"type":"regular"},"2,3":{"player":2,"position":{"x":2,"y":3,"z":null},"type":"regular"},"6,7":{"player":3,"position":{"x":6,"y":7,"z":null},"type":"regular"},"5,2":{"player":4,"position":{"x":5,"y":2},"type":"regular"},"3,7":{"player":3,"position":{"x":3,"y":7},"type":"regular"},"4,5":{"player":4,"position":{"x":4,"y":5},"type":"regular"},"7,2":{"player":4,"position":{"x":7,"y":2},"type":"regular"},"4,2":{"player":2,"position":{"x":4,"y":2},"type":"regular"},"4,7":{"player":1,"position":{"x":4,"y":7},"type":"regular"},"1,5":{"player":2,"position":{"x":1,"y":5},"type":"regular"},"6,3":{"player":3,"position":{"x":6,"y":3},"type":"regular"}},"collapsedSpaces":{"4,4":2,"3,2":4,"2,2":3,"3,5":2,"2,5":3,"2,1":4,"2,0":4,"0,1":4,"1,1":4,"3,1":4,"4,1":4,"0,0":4,"1,0":4,"5,6":4,"5,4":4},"territories":{},"formedLines":[],"eliminatedRings":{"1":4,"2":4,"3":4,"4":16},"size":8,"type":"square8"},"players":[{"id":"p1","username":"P1","type":"human","playerNumber":1,"isReady":true,"timeRemaining":3600000,"ringsInHand":8,"eliminatedRings":4,"territorySpaces":0},{"id":"p2","username":"P2","type":"human","playerNumber":2,"isReady":true,"timeRemaining":3600000,"ringsInHand":0,"eliminatedRings":4,"territorySpaces":2},{"id":"p3","username":"P3","type":"human","playerNumber":3,"isReady":true,"timeRemaining":3600000,"ringsInHand":0,"eliminatedRings":4,"territorySpaces":2},{"id":"p4","username":"P4","type":"human","playerNumber":4,"isReady":true,"timeRemaining":3600000,"ringsInHand":0,"eliminatedRings":16,"territorySpaces":11}],"currentPhase":"chain_capture","currentPlayer":3,"moveHistory":[],"history":[],"timeControl":{"initialTime":3600,"increment":0,"type":"rapid"},"spectators":[],"gameStatus":"active","createdAt":"2026-12-15T13:54:48.962Z","lastMoveAt":"2026-12-15T13:54:49.071Z","isRated":false,"maxPlayers":4,"totalRingsInPlay":72,"totalRingsEliminated":28,"victoryThreshold":30,"territoryVictoryThreshold":33,"territoryVictoryMinimum":17,"lpsRoundsRequired":3,"chainCapturePosition":{"x":3,"y":3},"lpsTracking":{"roundIndex":10,"consecutiveExclusiveRounds":0,"consecutiveExclusivePlayer":null}}''')


def _pos(p):
    return (p.x, p.y) if p is not None else None


def test_chain_capture_continues_from_the_wire_position():
    state = GameState.model_validate(WIRE_STATE)
    assert state.chain_capture_state is not None
    assert _pos(state.chain_capture_state.current_position) == (3, 3)
    moves = GameEngine.get_valid_moves(state, state.current_player)
    assert moves
    assert {_pos(m.from_pos) for m in moves} == {(3, 3)}
    assert sorted(_pos(m.to) for m in moves) == [(5, 3), (6, 3), (7, 3)]


def test_explicit_chain_state_is_kept():
    data = dict(WIRE_STATE)
    data["chainCaptureState"] = {
        "playerNumber": 3,
        "startPosition": {"x": 6, "y": 3},
        "currentPosition": {"x": 3, "y": 3},
        "segments": [],
        "availableMoves": [],
        "visitedPositions": ["6,3"],
    }
    state = GameState.model_validate(data)
    assert _pos(state.chain_capture_state.start_position) == (6, 3)
    assert state.chain_capture_state.visited_positions == ["6,3"]
