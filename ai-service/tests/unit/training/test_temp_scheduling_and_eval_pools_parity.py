"""Regression tests for temperature_scheduling.py and eval_pools.py (Wave 38)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.models import BoardType, GameState, GameStatus
from app.training import eval_pools
from app.training.eval_pools import (
    _compute_margins,
    load_state_pool,
    run_heuristic_tier_eval,
)
from app.training.initial_state import create_initial_state
from app.training.temperature_scheduling import (
    AlphaZeroTemperature,
    ConstantSchedule,
    CosineAnnealingSchedule,
    CurriculumSchedule,
    DirichletNoiseTemperature,
    EloAdaptiveSchedule,
    MixedSchedule,
    ScheduleType,
    TemperatureConfig,
    TemperatureScheduler,
    wire_exploration_boost,
)

# =============================================================================
# temperature_scheduling.py regression tests
# =============================================================================


class TestTemperatureSchedulingRegressions:
    """Regression tests for bugs in app.training.temperature_scheduling."""

    def test_clip_and_scheduler_setters_guard_nan(self):
        """NaN must not silently jump progress to 1.0, boost to 2.0, or clip to max_temp."""
        sched = TemperatureScheduler(TemperatureConfig(min_temp=0.1, max_temp=2.0))
        sched.set_training_progress(0.3)
        sched.set_training_progress(float("nan"))
        assert sched._training_progress == pytest.approx(0.3)

        sched.set_exploration_boost(1.2)
        sched.set_exploration_boost(float("nan"))
        assert sched.get_exploration_boost() == pytest.approx(1.2)

        clipped = sched.schedule.clip_temperature(float("nan"), min_temp=0.1, max_temp=2.0)
        assert math.isfinite(clipped)
        assert 0.1 <= clipped <= 2.0
        assert clipped != pytest.approx(2.0)

    def test_cosine_annealing_guards_small_period_and_invalid_cycles(self):
        """CosineAnnealingSchedule must not ZeroDivisionError when num_cycles > period_moves."""
        sched = CosineAnnealingSchedule(
            initial_temp=1.0,
            final_temp=0.1,
            period_moves=5,
            num_cycles=10,
        )
        temp = sched.get_temperature(3)
        assert math.isfinite(temp)
        assert 0.1 <= temp <= 1.0

        sched_zero = CosineAnnealingSchedule(period_moves=0, num_cycles=0)
        temp_zero = sched_zero.get_temperature(0)
        assert math.isfinite(temp_zero)

    def test_elo_adaptive_guards_nan_elo_and_equal_thresholds(self):
        """NaN Elo must not fall through to very_strong_temp; equal thresholds must not ZeroDivisionError."""
        sched = EloAdaptiveSchedule(model_elo=1400.0, medium_temp=1.0, very_strong_temp=0.5)
        before_temp = sched.get_temperature(5)
        sched.update_elo(float("nan"))
        assert math.isfinite(sched.model_elo)
        assert sched.get_temperature(5) == pytest.approx(before_temp)

        nan_init = EloAdaptiveSchedule(model_elo=float("nan"), medium_temp=1.0, very_strong_temp=0.5)
        assert nan_init.get_temperature(5) == pytest.approx(1.0)

        equal_thresh = EloAdaptiveSchedule(
            model_elo=1300.0,
            elo_weak_threshold=1300.0,
            elo_medium_threshold=1300.0,
            elo_strong_threshold=1300.0,
        )
        assert math.isfinite(equal_thresh.get_temperature(5))

    def test_curriculum_schedule_handles_nan_training_progress(self):
        """CurriculumSchedule must not crash with ValueError on NaN training_progress."""
        sched = CurriculumSchedule(early_temp=1.5, late_temp=0.5)
        temp = sched.get_temperature(5, training_progress=float("nan"))
        assert math.isfinite(temp)
        assert 0.1 <= temp <= 1.5

    def test_mixed_schedule_rejects_empty_and_zero_weight_inputs(self):
        """MixedSchedule must raise ValueError instead of ZeroDivisionError on empty/zero weights."""
        with pytest.raises(ValueError, match="schedule"):
            MixedSchedule([])

        with pytest.raises(ValueError, match="weight"):
            MixedSchedule([(ConstantSchedule(1.0), 0.0)])

    def test_alphazero_sample_move_handles_empty_negative_and_tiny_temp(self):
        """AlphaZeroTemperature.sample_move must reject empty policy, handle tiny/negative temp safely."""
        az = AlphaZeroTemperature(exploration_moves=30, exploration_temp=1e-4)
        with pytest.raises(ValueError, match="empty"):
            az.sample_move([], 0)

        # Tiny positive temp (1e-4) must select argmax deterministically, NOT underflow to random
        policy = [0.1, 0.7, 0.2]
        picks = {az.sample_move(policy, 0) for _ in range(30)}
        assert picks == {1}

        # Negative probabilities or negative temperature must not produce complex numbers or ZeroDivisionError
        az_neg = AlphaZeroTemperature(exploration_moves=30, exploration_temp=-1.0)
        assert az_neg.sample_move([0.0, 0.8, 0.2], 0) == 1

        az_frac = AlphaZeroTemperature(exploration_moves=30, exploration_temp=2.0)
        idx = az_frac.sample_move([-0.5, 0.9, 0.1], 0)
        assert idx in (0, 1, 2)

    def test_dirichlet_noise_temperature_handles_empty_zero_and_tiny_temp(self):
        """DirichletNoiseTemperature must handle empty policy, zero/tiny base_temp, and avoid aliasing."""
        dnt_empty = DirichletNoiseTemperature(base_temp=1.0, exploration_moves=10)
        assert dnt_empty.apply_temperature([], 20) == []
        assert dnt_empty.apply_temperature([], 0) == []

        orig = [0.2, 0.8]
        late = dnt_empty.apply_noise(orig, move_number=20)
        assert late == orig and late is not orig

        # base_temp=0.0 must select greedy argmax without ZeroDivisionError
        dnt_zero = DirichletNoiseTemperature(base_temp=0.0, exploration_moves=10)
        assert dnt_zero.apply_temperature([0.2, 0.8], 0) == [0.0, 1.0]

        # Tiny base_temp=1e-4 must not underflow to [0.0, 0.0]
        dnt_tiny = DirichletNoiseTemperature(base_temp=1e-4, exploration_moves=10)
        dist = dnt_tiny.apply_temperature([0.2, 0.8], 0)
        assert sum(dist) == pytest.approx(1.0)
        assert dist[1] == pytest.approx(1.0)

    def test_wire_exploration_boost_handles_config_fallback_and_non_string_severity(self):
        """Event handlers must handle config/config_key fallback, None severity, and NaN elo/boost."""
        subscribed: dict[object, object] = {}

        class FakeBus:
            def subscribe(self, event_type, handler):
                subscribed[event_type] = handler

        fake_bus = FakeBus()
        sched = TemperatureScheduler(
            TemperatureConfig(schedule_type=ScheduleType.ELO_ADAPTIVE)
        )

        with patch("app.coordination.event_router.get_event_bus", return_value=fake_bus):
            assert wire_exploration_boost(sched, "hex8_2p") is True

        from app.coordination.event_router import DataEventType

        # Promotion failed with 'config' alias (not only 'config_key')
        on_fail = subscribed[DataEventType.PROMOTION_FAILED]
        on_fail(SimpleNamespace(payload={"config": "hex8_2p"}))
        assert sched.get_exploration_boost() > 1.0

        # Regression detected with severity=None must not crash on .upper()
        on_reg = subscribed[DataEventType.REGRESSION_DETECTED]
        on_reg(SimpleNamespace(payload={"config_key": "hex8_2p", "severity": None}))
        assert math.isfinite(sched.get_exploration_boost())

        # EXPLORATION_BOOST with NaN boost_factor must not corrupt boost
        boost_before = sched.get_exploration_boost()
        on_boost = subscribed[DataEventType.EXPLORATION_BOOST]
        on_boost(SimpleNamespace(payload={"config_key": "hex8_2p", "boost_factor": float("nan")}))
        assert sched.get_exploration_boost() == pytest.approx(boost_before)


# =============================================================================
# eval_pools.py regression tests
# =============================================================================


class TestEvalPoolsRegressions:
    """Regression tests for bugs in app.training.eval_pools."""

    def test_run_heuristic_tier_eval_no_moves_does_not_double_count_game(self):
        """True no_moves forfeiture must count exactly once in results, victory_reasons, and margins."""
        spec = SimpleNamespace(
            id="sq8_no_moves_test",
            name="No Moves Regression",
            board_type=BoardType.SQUARE8,
            num_players=2,
            eval_pool_id="v1",
            candidate_profile_id="candidate",
            baseline_profile_id="baseline",
            num_games=1,
        )

        state = create_initial_state(BoardType.SQUARE8, num_players=2)
        assert state.game_status == GameStatus.ACTIVE
        assert state.winner is None

        mock_ai = MagicMock()
        mock_ai.select_move.return_value = None

        with (
            patch("app.training.eval_pools.load_state_pool", return_value=[state]),
            patch("app.training.eval_pools.seed_all"),
            patch("app.rules.factory.get_rules_engine"),
            patch("app.training.eval_pools.HeuristicAI", return_value=mock_ai),
            patch("app.training.eval_pools.GameEngine.get_phase_requirement", return_value=None),
        ):
            report = run_heuristic_tier_eval(spec, rng_seed=123, max_games=1)

        res = report["results"]
        total_outcomes = res["wins"] + res["losses"] + res["draws"]
        assert report["games_played"] == 1
        assert total_outcomes == 1
        assert res["losses"] == 1
        assert res["draws"] == 0
        assert report["victory_reasons"] == {"no_moves": 1}

    def test_run_heuristic_tier_eval_passes_board_type_and_num_players_to_ai_config(self):
        """HeuristicAI configs in run_heuristic_tier_eval must receive board_type and num_players."""
        spec = SimpleNamespace(
            id="sq8_cfg_test",
            name="Config Propagation",
            board_type=BoardType.SQUARE19,
            num_players=2,
            eval_pool_id="v1",
            candidate_profile_id="candidate",
            baseline_profile_id="baseline",
            num_games=1,
        )
        state = create_initial_state(BoardType.SQUARE19, num_players=2)
        seen_configs = []

        class RecordingAI:
            def __init__(self, player_number, config):
                self.player_number = player_number
                seen_configs.append((config.board_type, config.num_players))

            def select_move(self, _state):
                return None

        with (
            patch("app.training.eval_pools.load_state_pool", return_value=[state]),
            patch("app.training.eval_pools.seed_all"),
            patch("app.rules.factory.get_rules_engine"),
            patch("app.training.eval_pools.HeuristicAI", RecordingAI),
            patch("app.training.eval_pools.GameEngine.get_phase_requirement", return_value=None),
        ):
            run_heuristic_tier_eval(spec, rng_seed=7, max_games=1)

        assert seen_configs == [
            (BoardType.SQUARE19, 2),
            (BoardType.SQUARE19, 2),
        ]

    def test_compute_margins_supports_both_str_and_int_eliminated_rings_keys(self):
        """_compute_margins must handle int keys in eliminated_rings in addition to str keys."""
        state = MagicMock(spec=GameState)
        state.board = MagicMock()
        state.board.eliminated_rings = {1: 4, 2: 1}
        p1 = SimpleNamespace(player_number=1, territory_spaces=12)
        p2 = SimpleNamespace(player_number=2, territory_spaces=7)
        state.players = [p1, p2]

        margins = _compute_margins(state, candidate_player=1, opponent_player=2)
        assert margins["ring_margin"] == pytest.approx(3.0)
        assert margins["territory_margin"] == pytest.approx(5.0)

    def test_load_state_pool_resolves_relative_path_from_ai_service_root(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """load_state_pool must resolve relative POOL_PATHS from ai-service root when cwd differs."""
        fake_root = tmp_path / "fake_ai_service"
        pool_dir = fake_root / "data" / "eval_pools" / "custom"
        pool_dir.mkdir(parents=True)
        pool_file = pool_dir / "pool_v1.jsonl"
        state = create_initial_state(BoardType.SQUARE8, num_players=2)
        pool_file.write_text(state.model_dump_json() + "\n", encoding="utf-8")

        other_cwd = tmp_path / "elsewhere"
        other_cwd.mkdir()
        monkeypatch.chdir(other_cwd)

        with (
            patch.dict(
                eval_pools.POOL_PATHS,
                {(BoardType.SQUARE8, "rel_test"): "data/eval_pools/custom/pool_v1.jsonl"},
            ),
            patch.object(eval_pools, "_AI_SERVICE_ROOT", fake_root, create=True),
        ):
            states = load_state_pool(BoardType.SQUARE8, pool_id="rel_test", max_states=1, num_players=2)
        assert len(states) == 1
        assert states[0].board_type == BoardType.SQUARE8
