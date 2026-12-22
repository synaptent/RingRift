"""Regression tests for elo_reporting_mixin.py and env.py parity/integrity fixes."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.models import BoardType, GameStatus, Move, MoveType
from app.training import elo_reporting_mixin as erm
from app.training.elo_service import EloService
from app.training.env import (
    DEFAULT_TRAINING_EVAL_CONFIG,
    TRAINING_HEURISTIC_EVAL_MODE_BY_BOARD,
    TWO_PLAYER_TRAINING_PRESET,
    RingRiftEnv,
    TrainingEnvConfig,
    build_training_eval_kwargs,
    get_theoretical_max_moves,
    get_two_player_training_kwargs,
)


@pytest.fixture
def elo_service(tmp_path: Path) -> EloService:
    """Create an isolated temporary EloService."""
    return EloService(db_path=tmp_path / "elo_test.db", enforce_single_writer=False)


class TestEloReportingMixinParityFixes:
    """Regression tests covering live bugs in app/training/elo_reporting_mixin.py."""

    def test_get_unevaluated_models_parses_player_count_regex(
        self, elo_service: EloService, tmp_path: Path
    ) -> None:
        """get_unevaluated_models must parse 2p/3p/4p filenames (broken r'(\\d)p' bug)."""
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        uneval_a = models_dir / "canonical_hex8_2p.pth"
        uneval_b = models_dir / "canonical_square8_4p.pth"
        eval_c = models_dir / "canonical_square19_3p.pth"
        for p in (uneval_a, uneval_b, eval_c):
            p.write_bytes(b"weights")

        # Mark eval_c as already evaluated with games_played > 0
        elo_service.register_model(
            model_id="eval_c",
            board_type="square19",
            num_players=3,
            model_path=str(eval_c),
        )
        with elo_service._transaction() as conn:
            conn.execute(
                """
                UPDATE elo_ratings SET games_played = 12, rating = 1620.0
                WHERE participant_id = 'eval_c' AND board_type = 'square19' AND num_players = 3
                """
            )

        unevaluated = elo_service.get_unevaluated_models(models_directory=models_dir)
        found_paths = {item["model_path"]: (item["board_type"], item["num_players"]) for item in unevaluated}

        assert str(uneval_a) in found_paths
        assert found_paths[str(uneval_a)] == ("hex8", 2)
        assert str(uneval_b) in found_paths
        assert found_paths[str(uneval_b)] == ("square8", 4)
        assert str(eval_c) not in found_paths

    def test_get_win_rate_vs_baseline_exact_participant_membership(
        self, elo_service: EloService
    ) -> None:
        """get_win_rate_vs_baseline must match exact participant IDs, not SQL LIKE substrings."""
        for pid in ("model_1", "model_10", "baseline"):
            elo_service.register_participant(pid, pid, "neural_net")
            elo_service.get_rating(pid, "square8", 2)

        # model_1 loses 2 games to baseline -> true win rate is 0.0 over 2 games
        elo_service.record_match("model_1", "baseline", "baseline", "square8", 2)
        elo_service.record_match("model_1", "baseline", "baseline", "square8", 2)

        # model_10 beats baseline 5 times -> must NOT contaminate model_1 via LIKE '%model_1%'
        for _ in range(5):
            elo_service.record_match("model_10", "baseline", "model_10", "square8", 2)

        win_rate, total = elo_service.get_win_rate_vs_baseline(
            "model_1", "baseline", "square8", 2
        )
        assert total == 2
        assert win_rate == pytest.approx(0.0)

    def test_get_nn_rankings_best_algorithm_respects_min_games(
        self, elo_service: EloService
    ) -> None:
        """best_algorithm in get_nn_rankings must satisfy the same min_games filter as best_elo."""
        with elo_service._transaction() as conn:
            conn.execute(
                """
                INSERT INTO participants (participant_id, ai_type, nn_model_id, ai_algorithm)
                VALUES ('nn_mcts', 'neural_net', 'model_alpha', 'gumbel_mcts'),
                       ('nn_fluke', 'neural_net', 'model_alpha', 'fluke_algo')
                """
            )
            conn.execute(
                """
                INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played, wins, losses, draws)
                VALUES ('nn_mcts', 'square8', 2, 1650.0, 25, 18, 7, 0),
                       ('nn_fluke', 'square8', 2, 1950.0, 2, 2, 0, 0)
                """
            )

        rankings = elo_service.get_nn_rankings("square8", 2, min_games=10)
        assert len(rankings) == 1
        assert rankings[0]["best_elo"] == pytest.approx(1650.0)
        assert rankings[0]["best_algorithm"] == "gumbel_mcts"

    def test_get_training_feedback_handles_zero_best_elo_and_null_iteration_snapshots(
        self, elo_service: EloService
    ) -> None:
        """best_elo == 0.0 must be preserved, NULL-iteration snapshots ignored when iteration rows exist, and lookback > 0."""
        elo_service.register_participant("zero_elo", "Zero", "neural_net")
        with elo_service._transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO elo_ratings
                (participant_id, board_type, num_players, rating, games_played, wins, losses, draws)
                VALUES ('zero_elo', 'hex8', 2, 0.0, 5, 0, 5, 0)
                """
            )
            # Insert iteration history (iter 1: 1500 -> iter 2: 1550, delta = +50)
            # plus an unrelated NULL-iteration snapshot at 1200.
            conn.execute(
                """
                INSERT INTO elo_history (participant_id, board_type, num_players, rating, timestamp, iteration)
                VALUES ('zero_elo', 'hex8', 2, 1500.0, 100.0, 1),
                       ('zero_elo', 'hex8', 2, 1550.0, 200.0, 2),
                       ('zero_elo', 'hex8', 2, 1200.0, 150.0, NULL)
                """
            )

        fb = elo_service.get_training_feedback("hex8", 2, lookback_iterations=5)
        assert fb.best_elo == pytest.approx(0.0)
        assert fb.recent_elo_delta == pytest.approx(50.0)

        with pytest.raises(ValueError, match="lookback_iterations"):
            elo_service.get_training_feedback("hex8", 2, lookback_iterations=0)

    def test_leaderboard_validates_limits_and_handles_corrupted_timestamp(
        self, elo_service: EloService
    ) -> None:
        """Negative limit/min_games raise ValueError; huge last_update timestamp must not crash."""
        with pytest.raises(ValueError, match="limit"):
            elo_service.get_leaderboard("square8", 2, limit=-1)
        with pytest.raises(ValueError, match="min_games"):
            elo_service.get_leaderboard("square8", 2, min_games=-5)
        with pytest.raises(ValueError, match="limit"):
            elo_service.get_composite_leaderboard("square8", 2, limit=-1)

        elo_service.register_participant("bad_ts", "BadTS", "neural_net")
        with elo_service._transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO elo_ratings
                (participant_id, board_type, num_players, rating, games_played, wins, losses, draws, last_update)
                VALUES ('bad_ts', 'square8', 2, 1520.0, 3, 2, 1, 0, 1e20)
                """
            )

        entries = elo_service.get_leaderboard("square8", 2)
        assert len(entries) == 1
        assert isinstance(entries[0].last_active, str)

    def test_rankings_skip_null_ratings_without_type_error(
        self, elo_service: EloService
    ) -> None:
        """Rows with NULL rating in elo_ratings must not crash get_algorithm_rankings."""
        with elo_service._transaction() as conn:
            conn.execute(
                """
                INSERT INTO participants (participant_id, ai_type, nn_model_id, ai_algorithm)
                VALUES ('null_p', 'neural_net', 'm_null', 'mcts')
                """
            )
            conn.execute(
                """
                INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played, wins, losses, draws)
                VALUES ('null_p', 'square8', 2, NULL, 20, 10, 10, 0)
                """
            )

        rankings = elo_service.get_algorithm_rankings("square8", 2, min_games=10)
        assert rankings == []

    def test_record_training_feedback_and_baseline_reject_non_finite_values(
        self, elo_service: EloService
    ) -> None:
        """Non-finite Elo metrics must raise ValueError instead of writing NULL to SQLite."""
        with pytest.raises(ValueError, match="finite"):
            elo_service.record_training_feedback(
                board_type="square8",
                num_players=2,
                iteration=1,
                best_elo=float("nan"),
                elo_delta=0.0,
            )
        with pytest.raises(ValueError, match="finite"):
            elo_service.update_algorithm_baseline(
                ai_algorithm="gumbel_mcts",
                board_type="square8",
                num_players=2,
                baseline_elo=float("inf"),
                games_played=10,
            )

    def test_register_feedback_callback_deduplicates_and_emit_guards_nan(
        self, elo_service: EloService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Duplicate feedback callback registration is ignored; NaN/Inf velocity events are skipped."""
        calls: list[object] = []

        def cb(fb: object) -> None:
            calls.append(fb)

        elo_service.register_feedback_callback(cb)
        elo_service.register_feedback_callback(cb)
        elo_service.get_training_feedback("square8", 2)
        assert len(calls) == 1

        # Verify _emit_elo_events does not emit when duration_sec is NaN/Inf or DataEventType is None
        emitted: list[object] = []

        async def fake_emit(**kwargs: object) -> None:
            emitted.append(kwargs)

        monkeypatch.setattr(erm, "HAS_ELO_EVENTS", False)
        monkeypatch.setattr(erm, "HAS_COMPOSITE_EVENTS", False)
        monkeypatch.setattr(erm, "HAS_ELO_VELOCITY_EVENTS", True)
        monkeypatch.setattr(erm, "emit_data_event", fake_emit)
        monkeypatch.setattr(erm, "DataEventType", None)

        elo_service._emit_elo_events(
            participant_a="a",
            participant_b="b",
            elo_before={"a": 1500.0, "b": 1500.0},
            elo_after={"a": 1550.0, "b": 1450.0},
            elo_changes={"a": 50.0, "b": -50.0},
            board_type="square8",
            num_players=2,
            duration_sec=float("nan"),
        )
        assert emitted == []


class TestTrainingEnvParityFixes:
    """Regression tests covering live bugs in app/training/env.py."""

    def test_eval_kwargs_helpers_do_not_alias_global_boards_list(self) -> None:
        """Mutating returned eval kwargs['boards'] must not corrupt global presets."""
        orig_default = list(DEFAULT_TRAINING_EVAL_CONFIG["boards"])
        orig_two_p = list(TWO_PLAYER_TRAINING_PRESET["boards"])

        try:
            kw1 = build_training_eval_kwargs()
            kw1["boards"].append(BoardType.HEX8)
            assert DEFAULT_TRAINING_EVAL_CONFIG["boards"] == orig_default
            assert TWO_PLAYER_TRAINING_PRESET["boards"] == orig_two_p

            kw2 = get_two_player_training_kwargs(games_per_eval=8, seed=1)
            kw2["boards"].clear()
            assert TWO_PLAYER_TRAINING_PRESET["boards"] == orig_two_p
            assert DEFAULT_TRAINING_EVAL_CONFIG["boards"] == orig_default
        finally:
            DEFAULT_TRAINING_EVAL_CONFIG["boards"][:] = orig_default
            TWO_PLAYER_TRAINING_PRESET["boards"][:] = orig_two_p

    def test_training_heuristic_eval_mode_includes_hex8(self) -> None:
        """TRAINING_HEURISTIC_EVAL_MODE_BY_BOARD must include BoardType.HEX8."""
        assert BoardType.HEX8 in TRAINING_HEURISTIC_EVAL_MODE_BY_BOARD
        assert TRAINING_HEURISTIC_EVAL_MODE_BY_BOARD[BoardType.HEX8] == "full"

    def test_get_theoretical_max_moves_rejects_non_positive_players(self) -> None:
        """get_theoretical_max_moves must reject num_players < 1 instead of returning <= 0."""
        with pytest.raises(ValueError, match="num_players"):
            get_theoretical_max_moves(BoardType.SQUARE8, 0)
        with pytest.raises(ValueError, match="num_players"):
            get_theoretical_max_moves(BoardType.SQUARE8, -2)

    def test_training_env_config_and_env_validate_arguments(self) -> None:
        """TrainingEnvConfig and RingRiftEnv must reject invalid player counts, budgets, and modes."""
        with pytest.raises(ValueError, match="num_players"):
            TrainingEnvConfig(num_players=1)
        with pytest.raises(ValueError, match="num_players"):
            TrainingEnvConfig(num_players=5)
        with pytest.raises(ValueError, match="max_moves"):
            TrainingEnvConfig(max_moves=0)
        with pytest.raises(ValueError, match="reward_mode"):
            TrainingEnvConfig(reward_mode="bogus")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="rings_per_player"):
            TrainingEnvConfig(rings_per_player=0)
        with pytest.raises(ValueError, match="lps_rounds_required"):
            TrainingEnvConfig(lps_rounds_required=0)

        with pytest.raises(ValueError, match="num_players"):
            RingRiftEnv(num_players=0)
        with pytest.raises(ValueError, match="max_moves"):
            RingRiftEnv(max_moves=-1)
        with pytest.raises(ValueError, match="reward_on"):
            RingRiftEnv(reward_on="bogus")
        with pytest.raises(ValueError, match="rings_per_player"):
            RingRiftEnv(rings_per_player=-3)
        with pytest.raises(ValueError, match="lps_rounds_required"):
            RingRiftEnv(lps_rounds_required=0)

    def test_step_rejects_already_terminated_episode_without_mutating_move_count(self) -> None:
        """Calling step() after game_status != ACTIVE must raise RuntimeError and preserve _move_count."""
        env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2)
        state = env.reset()
        moves = env.legal_moves()
        assert moves
        valid_move = moves[0]

        # Simulate already-terminated game
        state.game_status = GameStatus.COMPLETED
        state.winner = 1
        before_count = env._move_count

        with pytest.raises(RuntimeError, match="terminated"):
            env.step(valid_move)

        assert env._move_count == before_count
        assert math.isfinite(float(env._move_count))

    def test_step_wrong_player_does_not_mutate_fsm_state(self) -> None:
        """A rejected wrong-player move must raise ValueError BEFORE invoking FSM.validate_and_send."""
        env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2)
        state = env.reset()
        mock_fsm = MagicMock()
        env._fsm = mock_fsm

        wrong_player = (state.current_player % env.num_players) + 1
        wrong_move = Move(
            id="wrong-player-move",
            player=wrong_player,
            type=MoveType.PLACE_RING,
            to=None,
        )

        with pytest.raises(ValueError, match="does not match current player"):
            env.step(wrong_move)

        mock_fsm.validate_and_send.assert_not_called()
