"""apply_move must never change the state it was given.

Search calls apply_move on the live game state and discards the result. The
LPS round mask and chain-capture state used to be shared between input and
output, so search rewrote the real game's last-player-standing bookkeeping
and games ended by LPS after a single blocked turn.
"""

from __future__ import annotations

import os
import random
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.training.env import RingRiftEnv


def _snapshot(state):
    ccs = state.chain_capture_state
    return (
        dict(state.lps_current_round_actor_mask),
        state.lps_consecutive_exclusive_rounds,
        state.lps_round_index,
        None if ccs is None else ccs.model_dump_json(),
        len(state.move_history),
    )


@pytest.mark.parametrize("board", [BoardType.HEX8, BoardType.SQUARE8])
def test_probing_every_legal_move_leaves_the_live_state_unchanged(board) -> None:
    rng = random.Random(11)
    checked = 0
    for seed in range(4):
        env = RingRiftEnv(board_type=board, num_players=2, default_seed=seed)
        state = env.reset(seed=seed)
        for _ in range(160):
            if state.game_status != GameStatus.ACTIVE:
                break
            moves = env.legal_moves()
            if not moves:
                break
            before = _snapshot(state)
            for mv in moves[:12]:
                GameEngine.apply_move(state, mv)
                assert _snapshot(state) == before, f"apply_move({mv.type}) changed its input"
                checked += 1
            state, *_ = env.step(rng.choice(moves))
    assert checked > 500


def test_no_moves_after_the_game_has_ended() -> None:
    env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2, default_seed=3)
    state = env.reset(seed=3)
    move = env.legal_moves()[0]
    finished = state.model_copy(update={"game_status": GameStatus.COMPLETED})
    with pytest.raises(ValueError, match="after the game ended"):
        GameEngine.apply_move(finished, move)
