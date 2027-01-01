"""End-to-end tests for NNUE feature extraction and caching in unified_recording."""

from __future__ import annotations

import numpy as np
import pytest

from app.db.game_replay import GameReplayDB
from app.db.parity_validator import ParityDivergence, ParityValidationError
from app.db.unified_recording import (
    cache_nnue_features_batch,
    cache_nnue_features_for_game,
    record_completed_game,
    record_completed_game_with_nnue_cache,
    record_completed_game_with_parity_check,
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


def test_record_completed_game_with_parity_check_deletes_divergent_game_and_reraises(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = GameReplayDB(str(tmp_path / "parity_cleanup.db"), enforce_canonical_history=False)
    initial_state, final_state, moves = _play_short_real_game(num_moves=6)

    def _raise_parity(db_path_str: str, game_id: str, **_kwargs):
        divergence = ParityDivergence(
            game_id=game_id,
            db_path=db_path_str,
            diverged_at=2,
            mismatch_kinds=["state_hash"],
            mismatch_context="post_move",
            total_moves_python=6,
            total_moves_ts=6,
            python_summary=None,
            ts_summary=None,
        )
        raise ParityValidationError(divergence, message="parity divergence at move 2")

    monkeypatch.setattr("app.db.parity_validator.validate_game_parity", _raise_parity)

    with pytest.raises(ParityValidationError, match="parity divergence at move 2"):
        record_completed_game_with_parity_check(
            db=db,
            initial_state=initial_state,
            final_state=final_state,
            moves=moves,
            game_id="divergent-game-1",
            parity_mode="strict",
            skip_quality_check=True,
        )

    assert db.get_game_metadata("divergent-game-1") is None


@pytest.mark.parametrize(
    "case_name, mismatch_kinds, total_moves_ts",
    [
        ("ts_not_run", ["structure_error"], -1),
        ("ts_no_moves", ["move_count"], 0),
    ],
)
def test_record_completed_game_with_parity_check_keeps_game_when_ts_check_inconclusive(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    mismatch_kinds: list[str],
    total_moves_ts: int,
) -> None:
    db = GameReplayDB(str(tmp_path / f"parity_{case_name}.db"), enforce_canonical_history=False)
    initial_state, final_state, moves = _play_short_real_game(num_moves=6)

    def _raise_inconclusive(db_path_str: str, game_id: str, **_kwargs):
        divergence = ParityDivergence(
            game_id=game_id,
            db_path=db_path_str,
            diverged_at=-1 if total_moves_ts < 0 else 0,
            mismatch_kinds=mismatch_kinds,
            mismatch_context="ts_replay_error" if total_moves_ts < 0 else "global",
            total_moves_python=6,
            total_moves_ts=total_moves_ts,
            python_summary=None,
            ts_summary=None,
        )
        raise ParityValidationError(divergence, message=f"inconclusive: {case_name}")

    monkeypatch.setattr("app.db.parity_validator.validate_game_parity", _raise_inconclusive)

    game_id = f"keep-game-{case_name}"
    with pytest.raises(ParityValidationError, match=case_name):
        record_completed_game_with_parity_check(
            db=db,
            initial_state=initial_state,
            final_state=final_state,
            moves=moves,
            game_id=game_id,
            parity_mode="strict",
            skip_quality_check=True,
        )

    assert db.get_game_metadata(game_id) is not None


def test_cache_nnue_features_for_game_discards_partial_features_on_replay_failure(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = GameReplayDB(str(tmp_path / "replay_fail.db"), enforce_canonical_history=False)
    initial_state, final_state, moves = _play_short_real_game(num_moves=6)

    game_id = record_completed_game(
        db=db,
        initial_state=initial_state,
        final_state=final_state,
        moves=moves,
        game_id="corrupt-replay-1",
        skip_quality_check=True,
    )
    assert game_id == "corrupt-replay-1"

    real_apply = GameEngine.apply_move
    calls = {"count": 0}

    def _failing_apply(state, move, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 3:
            raise ValueError("simulated move divergence mid-game")
        return real_apply(state, move, *args, **kwargs)

    monkeypatch.setattr(GameEngine, "apply_move", _failing_apply)

    cached = cache_nnue_features_for_game(
        db,
        game_id,
        sample_every_n_moves=1,
        skip_if_cached=False,
    )
    assert cached == 0
    assert not db.has_nnue_features(game_id)
    assert db.get_nnue_features(game_id) == []


@pytest.mark.parametrize("bad_winner", [3, -1])
def test_cache_nnue_features_for_game_rejects_out_of_range_winner(
    tmp_path, bad_winner: int
) -> None:
    db = GameReplayDB(str(tmp_path / f"bad_winner_{bad_winner}.db"), enforce_canonical_history=False)
    initial_state, final_state, moves = _play_short_real_game(num_moves=6)

    game_id = record_completed_game(
        db=db,
        initial_state=initial_state,
        final_state=final_state,
        moves=moves,
        game_id="bad-winner-game",
        skip_quality_check=True,
    )
    assert game_id == "bad-winner-game"

    with db._get_conn() as conn:
        conn.execute("UPDATE games SET winner = ? WHERE game_id = ?", (bad_winner, game_id))

    cached = cache_nnue_features_for_game(
        db,
        game_id,
        sample_every_n_moves=1,
        skip_if_cached=False,
    )
    assert cached == 0
    assert not db.has_nnue_features(game_id)


def test_cache_nnue_features_for_game_recache_clears_stale_stride_rows(tmp_path) -> None:
    db = GameReplayDB(str(tmp_path / "recache_stride.db"), enforce_canonical_history=False)
    initial_state, final_state, moves = _play_short_real_game(num_moves=6)

    game_id = record_completed_game(
        db=db,
        initial_state=initial_state,
        final_state=final_state,
        moves=moves,
        game_id="stride-recache-1",
        skip_quality_check=True,
    )
    assert game_id == "stride-recache-1"

    first_count = cache_nnue_features_for_game(
        db, game_id, sample_every_n_moves=1, skip_if_cached=False
    )
    assert first_count > 0
    initial_moves = {m_num for m_num, _, _, _ in db.get_nnue_features(game_id)}
    assert len(initial_moves) > 2

    second_count = cache_nnue_features_for_game(
        db, game_id, sample_every_n_moves=3, skip_if_cached=False
    )
    assert second_count > 0
    stored_after = db.get_nnue_features(game_id)
    assert len(stored_after) == second_count
    assert {m_num for m_num, _, _, _ in stored_after} <= {0, 3}
