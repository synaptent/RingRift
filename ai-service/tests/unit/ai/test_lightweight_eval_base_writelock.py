"""Regression tests for lightweight_eval.py, base.py, and db/write_lock.py."""

from __future__ import annotations

import os
import time

import pytest

from app.ai.base import BaseAI, derive_training_seed
from app.ai.lightweight_eval import (
    evaluate_center_control_light,
    evaluate_mobility_light,
    evaluate_stack_control_light,
)
from app.ai.lightweight_state import (
    LightweightBoardType,
    LightweightPlayer,
    LightweightStack,
    LightweightState,
)
from app.db.write_lock import DatabaseWriteLock, is_database_safe_to_sync
from app.models import AIConfig, Move, MoveType


class _DummyAI(BaseAI):
    def select_move(self, game_state):
        return None

    def evaluate_position(self, game_state):
        return 0.0


class TestLightweightEvalCorrectness:
    def test_hex_center_control_recognizes_3d_cube_keys(self):
        """Hex stacks use 3D cube keys ('0,0,0', '1,0,-1'); center control must not return 0."""
        state = LightweightState()
        state.board_type = LightweightBoardType.HEX8
        state.board_size = 9
        state.players = {
            1: LightweightPlayer(1, 16, 0, 0),
            2: LightweightPlayer(2, 18, 0, 0),
        }
        state.stacks["0,0,0"] = LightweightStack("0,0,0", [1], 1)
        state.stacks["1,0,-1"] = LightweightStack("1,0,-1", [1], 1)

        score = evaluate_center_control_light(state, player_number=1, weight_center_control=8.0)
        assert score == pytest.approx(16.0)

    def test_hex_mobility_uses_6_axial_neighbors_and_signed_cube_bounds(self):
        """Hex stacks at negative coordinates like (-2,-1,3) must have valid 6-direction mobility."""
        state = LightweightState()
        state.board_type = LightweightBoardType.HEX8
        state.board_size = 9  # radius = 4
        state.players = {
            1: LightweightPlayer(1, 17, 0, 0),
            2: LightweightPlayer(2, 18, 0, 0),
        }
        # Interior hex cell at negative coordinates (-2,-1,3): max(|q|,|r|,|z|) = 3 <= 4,
        # all 6 hex neighbors are valid and empty -> mobility = 6.0.
        state.stacks["-2,-1,3"] = LightweightStack("-2,-1,3", [1], 1)
        score = evaluate_mobility_light(state, player_number=1, weight_mobility=5.0, board_size=9)
        assert score == pytest.approx(6.0 * 5.0)

        # Blocking one neighbor with a 3D collapsed space must reduce mobility by 1.
        state.collapsed_spaces["-1,-1,2"] = True
        score_blocked = evaluate_mobility_light(
            state, player_number=1, weight_mobility=5.0, board_size=9
        )
        assert score_blocked == pytest.approx(5.0 * 5.0)

    def test_square_mobility_treats_collapsed_and_territory_cells_as_occupied(self):
        """Collapsed spaces and territories block movement and must not count as free neighbors."""
        state = LightweightState()
        state.board_type = LightweightBoardType.SQUARE8
        state.board_size = 8
        state.players = {
            1: LightweightPlayer(1, 17, 0, 0),
            2: LightweightPlayer(2, 18, 0, 0),
        }
        state.stacks["0,0"] = LightweightStack("0,0", [1], 1)
        # Corner (0,0) has 3 adjacent cells: (0,1), (1,0), (1,1).
        state.collapsed_spaces["0,1"] = True
        state.territories["1,0"] = 2

        score = evaluate_mobility_light(state, player_number=1, weight_mobility=5.0, board_size=8)
        assert score == pytest.approx(1.0 * 5.0)

    def test_stack_control_ignores_malformed_position_keys_without_crashing(self):
        state = LightweightState()
        state.players = {
            1: LightweightPlayer(1, 16, 0, 0),
            2: LightweightPlayer(2, 18, 0, 0),
        }
        state.stacks["bad,key"] = LightweightStack("bad,key", [1], 1)
        state.stacks["0,0"] = LightweightStack("0,0", [1], 1)
        score = evaluate_stack_control_light(state, 1, 10.0, -50.0, -10.0, 5.0)
        assert isinstance(score, float)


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
