"""End-to-end tests for NNUE feature extraction and caching in unified_recording."""

from __future__ import annotations

import numpy as np
import pytest

from app.db.game_replay import GameReplayDB
from app.db.unified_recording import (
    cache_nnue_features_batch,
    cache_nnue_features_for_game,
    record_completed_game,
    record_completed_game_with_nnue_cache,
)
from app.game_engine import GameEngine
from app.models import BoardType, GameState, GameStatus, Move
from app.training.initial_state import create_initial_state


def _play_short_real_game(num_moves: int = 5) -> tuple[GameState, GameState, list[Move]]:
    """Play a deterministic legal sequence on square8 2p and mark player 1 winner."""
    initial_state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    state = initial_state
    moves: list[Move] = []

    for _ in range(num_moves):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            assert req is not None, f"Expected legal move or bookkeeping requirement in {state.current_phase}"
            move = GameEngine.synthesize_bookkeeping_move(req, state)
        state = GameEngine.apply_move(state, move, trace_mode=True)
        moves.append(move)

    final_state = state.model_copy(
        update={
            "game_status": GameStatus.COMPLETED,
            "winner": 1,
        }
    )
    return initial_state, final_state, moves


def test_cache_nnue_features_for_game_replays_and_stores_features(tmp_path) -> None:
    db = GameReplayDB(str(tmp_path / "replay.db"), enforce_canonical_history=False)
    initial_state, final_state, moves = _play_short_real_game(num_moves=6)

    game_id = record_completed_game(
        db=db,
        initial_state=initial_state,
        final_state=final_state,
        moves=moves,
        game_id="nnue-cache-game-1",
        skip_quality_check=True,
    )
    assert game_id == "nnue-cache-game-1"

    cached = cache_nnue_features_for_game(
        db,
        game_id,
        sample_every_n_moves=1,
        skip_if_cached=False,
    )
    assert cached > 0
    assert db.has_nnue_features(game_id)

    stored = db.get_nnue_features(game_id)
    assert len(stored) == cached

    by_move_and_player = {(m_num, p): (feats, val) for m_num, p, feats, val in stored}
    # Both perspectives recorded with correct value labels (+1 winner, -1 loser).
    assert by_move_and_player[(0, 1)][1] == pytest.approx(1.0)
    assert by_move_and_player[(0, 2)][1] == pytest.approx(-1.0)
    # State actually advanced across moves (move 3 features differ from move 0).
    assert (3, 1) in by_move_and_player
    assert not np.array_equal(by_move_and_player[(0, 1)][0], by_move_and_player[(3, 1)][0])

    # Subsequent call with skip_if_cached=True is a no-op.
    assert cache_nnue_features_for_game(db, game_id, skip_if_cached=True) == 0


def test_cache_nnue_features_for_game_missing_game_raises(tmp_path) -> None:
    db = GameReplayDB(str(tmp_path / "replay.db"), enforce_canonical_history=False)
    with pytest.raises(ValueError, match="not found"):
        cache_nnue_features_for_game(db, "does-not-exist", skip_if_cached=False)


def test_cache_nnue_features_batch_queries_and_caches_games(tmp_path) -> None:
    db = GameReplayDB(str(tmp_path / "replay_batch.db"), enforce_canonical_history=False)
    initial_state, final_state, moves = _play_short_real_game(num_moves=6)

    for idx in range(2):
        record_completed_game(
            db=db,
            initial_state=initial_state,
            final_state=final_state,
            moves=moves,
            game_id=f"batch-game-{idx}",
            skip_quality_check=True,
        )

    games_processed, total_features = cache_nnue_features_batch(
        db,
        board_type="square8",
        num_players=2,
        sample_every_n_moves=1,
        skip_if_cached=False,
    )
    assert games_processed == 2
    assert total_features > 0
    assert db.has_nnue_features("batch-game-0")
    assert db.has_nnue_features("batch-game-1")


def test_record_completed_game_with_nnue_cache_populates_features(tmp_path) -> None:
    db = GameReplayDB(str(tmp_path / "replay_combined.db"), enforce_canonical_history=False)
    initial_state, final_state, moves = _play_short_real_game(num_moves=6)

    gid = record_completed_game_with_nnue_cache(
        db=db,
        initial_state=initial_state,
        final_state=final_state,
        moves=moves,
        game_id="combined-nnue-1",
        cache_nnue_features=True,
        skip_quality_check=True,
    )
    assert gid == "combined-nnue-1"
    assert db.has_nnue_features(gid)
