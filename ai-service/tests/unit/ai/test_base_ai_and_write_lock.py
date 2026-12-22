"""Regression tests for base.py and db/write_lock.py."""

from __future__ import annotations

import os
import time

import pytest

from app.ai.base import BaseAI, derive_training_seed
from app.db.write_lock import DatabaseWriteLock, is_database_safe_to_sync
from app.models import AIConfig, Move, MoveType


class _DummyAI(BaseAI):
    def select_move(self, game_state):
        return None

    def evaluate_position(self, game_state):
        return 0.0


class TestBaseAICorrectness:
    def test_derive_training_seed_respects_explicit_rng_seed_and_game_id(self):
        """Explicit config.rng_seed must produce deterministic seeds across calls."""
        cfg = AIConfig(difficulty=5, rng_seed=12345)
        s1 = derive_training_seed(cfg, player_number=1, game_id="game-A")
        time.sleep(0.002)
        s2 = derive_training_seed(cfg, player_number=1, game_id="game-A")
        s3 = derive_training_seed(cfg, player_number=2, game_id="game-A")
        s4 = derive_training_seed(cfg, player_number=1, game_id="game-B")

        assert s1 == s2
        assert s1 != s3
        assert s1 != s4

    def test_should_pick_random_move_guards_negative_and_nan_without_consuming_rng(self):
        cfg = AIConfig(difficulty=3, randomness=0.0, rng_seed=42)
        ai = _DummyAI(1, cfg)
        ai.config = AIConfig.model_construct(difficulty=3, randomness=-0.5, rng_seed=42)
        before_state = ai.rng.getstate()
        assert ai.should_pick_random_move() is False
        assert ai.rng.getstate() == before_state

        ai.config = AIConfig.model_construct(difficulty=3, randomness=float("nan"), rng_seed=42)
        assert ai.should_pick_random_move() is False
        assert ai.rng.getstate() == before_state

    def test_maybe_select_swap_move_handles_none_swap_threshold(self):
        from app.models import BoardType
        from app.training.initial_state import create_initial_state

        state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        cfg = AIConfig.model_construct(difficulty=5, rng_seed=7, swap_threshold=None)
        ai = _DummyAI(2, cfg)
        swap_move = Move(
            id="swap-1",
            type=MoveType.SWAP_SIDES,
            player=2,
            timestamp=state.created_at,
            thinkTime=0,
            moveNumber=2,
        )
        # Must not crash with TypeError: float() argument must be a string or a real number, not 'NoneType'
        res = ai.maybe_select_swap_move(state, [swap_move])
        assert res is None or res.type == MoveType.SWAP_SIDES


class TestDatabaseWriteLockSafety:
    def test_concurrent_or_nested_lock_does_not_clobber_active_holders_lock_file(self, tmp_path):
        """A second lock entering while an active lock is held must NOT unlink the first holder's lock."""
        db_path = tmp_path / "selfplay.db"
        db_path.write_bytes(b"sqlite")

        with DatabaseWriteLock(db_path) as outer:
            assert is_database_safe_to_sync(db_path) is False
            with DatabaseWriteLock(db_path):
                assert is_database_safe_to_sync(db_path) is False
            # Outer writer is STILL active — DB must STILL be locked!
            assert is_database_safe_to_sync(db_path) is False
            assert outer.lock_path.exists()

        # Now outer exited — DB is safe to sync!
        assert is_database_safe_to_sync(db_path) is True

    def test_stale_lock_is_reclaimed_and_released_cleanly(self, tmp_path):
        db_path = tmp_path / "stale.db"
        db_path.write_bytes(b"sqlite")
        lock_path = tmp_path / "stale.db.writing"
        lock_path.write_text("0.0")
        old = time.time() - 600
        os.utime(lock_path, (old, old))

        assert is_database_safe_to_sync(db_path, stale_timeout=300.0) is True
        with DatabaseWriteLock(db_path, stale_timeout=300.0):
            assert is_database_safe_to_sync(db_path, stale_timeout=300.0) is False
        assert is_database_safe_to_sync(db_path, stale_timeout=300.0) is True
