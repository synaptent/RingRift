"""Regression tests for app.ai.hybrid_gpu and app.training.event_integration."""

from __future__ import annotations

import asyncio
import math
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.ai.hybrid_gpu import (
    AsyncPipelineEvaluator,
    HybridGPUEvaluator,
    HybridNNAI,
    HybridNNValuePlayer,
    HybridSelfPlayRunner,
    benchmark_hybrid_evaluation,
    create_hybrid_evaluator,
)
from app.models import AIConfig, BoardType, GameStatus
from app.training.event_integration import (
    TrainingTopics,
    publish_elo_changed,
    publish_training_started_sync,
    subscribe_to_training_events,
    wire_background_evaluator_events,
    wire_checkpoint_manager_events,
)


def _position(current_player=1, winner=None, finished=False):
    return SimpleNamespace(
        current_player=current_player,
        winner=winner,
        game_status=GameStatus.COMPLETED if finished else GameStatus.ACTIVE,
    )


class _FakeNetwork:
    """Column 0 holds the value for the player to move, as in the production networks.

    With ``per_seat`` each column holds that seat's own value instead.
    """

    def __init__(self, columns, per_seat=False):
        self.columns = columns
        self._per_seat = per_seat
        self.per_player_value_heads_trained = False  # not loaded yet

    def evaluate_batch(self, states, value_head=None):
        self.per_player_value_heads_trained = self._per_seat
        return [self.columns[id(s)][value_head or 0] for s in states], None


def _hybrid_player(network, num_players, player_number):
    with (
        patch("app.ai.hybrid_gpu.create_hybrid_evaluator", return_value=MagicMock()),
        patch("app.ai.neural_net.NeuralNetAI", return_value=network),
    ):
        player = HybridNNValuePlayer(
            board_type="square8",
            num_players=num_players,
            player_number=player_number,
            temperature=0.0,
            prefer_gpu=False,
        )
    player._heuristic = MagicMock()
    player._heuristic.evaluate_position.return_value = 1.0
    return player


def _choice(player, root, next_states):
    with patch("app.game_engine.GameEngine.apply_move", side_effect=lambda _s, m: next_states[m]):
        return player.select_move(root, valid_moves=list(next_states))


class TestHybridNetworkValues:
    """The hybrid player must rank moves by its own value, not the next player's."""

    @pytest.mark.parametrize("player_number", [1, 2])
    def test_two_players_prefers_the_position_that_is_bad_for_the_opponent(self, player_number):
        root = _position(player_number)
        good = _position(3 - player_number)
        bad = _position(3 - player_number)
        net = _FakeNetwork({id(root): [0.0], id(good): [-0.8], id(bad): [0.8]})
        player = _hybrid_player(net, 2, player_number)

        assert _choice(player, root, {"bad": bad, "good": good}) == "good"

    def test_two_players_compares_own_turn_with_opponent_turn(self):
        root, own, opp = _position(1), _position(1), _position(2)
        net = _FakeNetwork({id(root): [0.0], id(own): [0.3], id(opp): [-0.6]})
        player = _hybrid_player(net, 2, 1)

        assert _choice(player, root, {"own": own, "opp": opp}) == "opp"
        assert player.own_values([own, opp], root) == [0.3, 0.6]

    @pytest.mark.parametrize("num_players", [3, 4])
    def test_more_players_reads_the_trained_column(self, num_players):
        """The other columns are untrained and must not decide the move."""
        root, good, bad = _position(2), _position(3), _position(3)
        columns = {
            id(root): [0.2, 0.0, 0.0, 0.0],
            id(good): [-0.4, 0.0, 0.0, 0.0],
            id(bad): [0.8, 0.01, 0.0, 0.0],
        }
        player = _hybrid_player(_FakeNetwork(columns), num_players, 2)

        assert _choice(player, root, {"bad": bad, "good": good}) == "good"
        assert player.own_values([good, bad], root) == pytest.approx([0.3, -0.3])

    def test_more_players_gives_no_bonus_for_passing_the_turn(self):
        """A network that rates every player the same adds nothing to either kind of move."""
        root, own, opp = _position(2), _position(2), _position(3)
        columns = {id(s): [-0.7, 0.0, 0.0, 0.0] for s in (root, own, opp)}
        player = _hybrid_player(_FakeNetwork(columns), 4, 2)

        assert player.own_values([own, opp], root) == pytest.approx([0.0, 0.0])

    def test_network_with_one_value_per_seat_uses_its_own_seat(self):
        root, good, bad = _position(2), _position(3), _position(3)
        columns = {
            id(root): [0.0, 0.0, 0.0],
            id(good): [0.9, 0.6, -0.9],
            id(bad): [-0.9, -0.6, 0.9],
        }
        player = _hybrid_player(_FakeNetwork(columns, per_seat=True), 3, 2)

        assert _choice(player, root, {"bad": bad, "good": good}) == "good"
        assert player.own_values([good, bad], root) == [0.6, -0.6]

    def test_finished_games_score_by_result(self):
        root = _position(1)
        next_states = {
            "loss": _position(1, winner=2, finished=True),
            "open": _position(2),
            "win": _position(2, winner=1, finished=True),
            "draw": _position(2, finished=True),
        }
        net = _FakeNetwork({id(root): [0.0], id(next_states["open"]): [-0.9]})
        player = _hybrid_player(net, 2, 1)

        assert player.own_values(list(next_states.values()), root) == [-1.0, 0.9, 1.0, 0.0]
        assert _choice(player, root, next_states) == "win"

    def test_evaluate_position_is_negative_when_the_opponent_stands_well(self):
        state = _position(2)
        player = _hybrid_player(_FakeNetwork({id(state): [0.8]}), 2, 1)
        with patch("app.ai.hybrid_gpu.HybridNNValuePlayer", return_value=player):
            ai = HybridNNAI(1, AIConfig(difficulty=7))

        assert ai.evaluate_position(state) == pytest.approx(-0.8)


class TestHybridGPURegressions:
    def test_async_pipeline_dispatches_callback_when_all_moves_invalid_and_no_queue_leak(self):
        evaluator = MagicMock()
        evaluator.evaluate_positions.return_value = np.array([], dtype=np.float32)

        rules = MagicMock()
        rules.apply_move.side_effect = ValueError("illegal")

        pipe = AsyncPipelineEvaluator(evaluator, rules, batch_size=4, cpu_workers=1)
        done = threading.Event()
        received: list = []

        def on_done(results):
            received.append(results)
            done.set()

        pipe.start()
        try:
            pipe.submit(SimpleNamespace(), ["m1", "m2"], player_number=1, callback=on_done)
            assert done.wait(timeout=2.0), "callback was never invoked for all-invalid-move batch"
            assert pipe._request_queue.qsize() == 0
        finally:
            pipe.stop()

        assert received == [[("m1", float("-inf")), ("m2", float("-inf"))]]

    def test_benchmark_hybrid_evaluation_handles_small_and_zero_num_positions(self):
        evaluator = MagicMock()
        evaluator.evaluate_positions.side_effect = lambda states, pn: np.zeros(len(states))
        evaluator.get_performance_stats.return_value = {"eval_count": 0}

        state = SimpleNamespace(current_player=1)
        rules = MagicMock()
        rules.create_initial_state.return_value = state
        rules.get_valid_moves.return_value = ["m0"]
        rules.apply_move.return_value = state

        # num_positions=5 previously caused an infinite loop because 5 // 10 == 0!
        stats = benchmark_hybrid_evaluation(evaluator, rules, num_positions=5)
        assert stats["benchmark_positions"] == 5
        assert math.isfinite(stats["positions_per_second"])

        # num_positions=0 must return cleanly without dividing by zero or hanging
        stats_zero = benchmark_hybrid_evaluation(evaluator, rules, num_positions=0)
        assert stats_zero["benchmark_positions"] == 0
        assert stats_zero["positions_per_second"] == 0.0

    def test_hybrid_nn_value_player_handles_non_positive_top_k_and_nan_temp_or_values(self):
        fake_nn = MagicMock()
        fake_nn.evaluate_batch.return_value = (np.array([float("nan"), 0.7]), None)

        with (
            patch("app.ai.hybrid_gpu.create_hybrid_evaluator", return_value=MagicMock()),
            patch("app.ai.neural_net.NeuralNetAI", return_value=fake_nn) as mock_nn_cls,
        ):
            player = HybridNNValuePlayer(
                board_type="hex8",
                num_players=4,
                player_number=2,
                top_k=0,
                temperature=float("nan"),
                prefer_gpu=False,
            )

        # Verify num_players=4 was forwarded to NeuralNetAI's AIConfig
        _, call_args, _ = mock_nn_cls.mock_calls[0]
        assert call_args[1].num_players == 4
        assert player.top_k >= 1

        # Select move with top_k=2 and NaN NN value + NaN temperature must not crash
        player.top_k = 2
        player._heuristic = MagicMock()
        player._heuristic.evaluate_position.return_value = 1.0
        state = _position(current_player=2)
        with patch("app.game_engine.GameEngine.apply_move", side_effect=lambda s, m: s):
            chosen = player.select_move(state, valid_moves=["m1", "m2"])
        assert chosen == "m2"

    def test_hybrid_nn_ai_evaluate_position_falls_back_on_nan_nn_output(self):
        fake_hybrid = MagicMock()
        fake_hybrid.own_values.return_value = [float("nan")]

        with patch("app.ai.hybrid_gpu.HybridNNValuePlayer", return_value=fake_hybrid):
            ai = HybridNNAI(1, AIConfig(difficulty=7))

        ai._heuristic_fallback = MagicMock()
        ai._heuristic_fallback.evaluate_position.return_value = 12.5
        val = ai.evaluate_position(SimpleNamespace())
        assert val == pytest.approx(12.5)

    def test_create_hybrid_evaluator_accepts_board_type_enum_and_whitespace(self):
        with (
            patch("app.ai.hybrid_gpu.get_device", return_value="cpu"),
            patch("app.ai.hybrid_gpu.get_weights_for_board", return_value={}),
            patch("app.ai.hybrid_gpu.HybridGPUEvaluator") as mock_eval,
        ):
            create_hybrid_evaluator(board_type="  HEX8  ", num_players=2, prefer_gpu=False)
            assert mock_eval.call_args.kwargs["board_size"] == 9

            create_hybrid_evaluator(board_type=BoardType.HEXAGONAL, num_players=2, prefer_gpu=False)
            assert mock_eval.call_args.kwargs["board_size"] == 25

    def test_hybrid_selfplay_runner_handles_hex_alias_and_nan_move_scores(self):
        evaluator = MagicMock()
        # First move has NaN score; max() without sanitization would pick "bad_nan"!
        evaluator.evaluate_moves.return_value = [("bad_nan", float("nan")), ("good_move", 0.5)]

        state0 = SimpleNamespace(
            game_status="active",
            current_player=1,
            winner=None,
            model_dump=lambda mode="json": {},
        )
        state1 = SimpleNamespace(
            game_status="completed",
            current_player=1,
            winner=1,
            model_dump=lambda mode="json": {},
        )
        rules = MagicMock()
        rules.get_valid_moves.return_value = ["bad_nan", "good_move"]
        rules.apply_move.return_value = state1

        seen_bt: list[BoardType] = []

        def fake_create(board_type, num_players):
            seen_bt.append(board_type)
            return state0

        runner = HybridSelfPlayRunner(evaluator, rules_engine=rules, board_type="hex", num_players=2)
        runner._create_initial_state = fake_create
        record = runner.run_game(seed=7, max_moves=5)
        assert seen_bt == [BoardType.HEXAGONAL]
        assert record["moves"] == ["good_move"]


class TestEventIntegrationRegressions:
    def test_subscribe_wildcard_pattern_is_anchored_and_escaped(self):
        captured_filters: list = []

        def fake_subscribe(topic_or_filter, priority=0):
            captured_filters.append(topic_or_filter)
            return lambda fn: fn

        with patch("app.training.event_integration.subscribe", side_effect=fake_subscribe):
            @subscribe_to_training_events("training.eval.*")
            def _handler(ev):
                pass

        assert len(captured_filters) == 1
        pat = captured_filters[0].topic_pattern
        assert re.match(pat, "training.eval.completed")
        assert not re.search(pat, "other.training.eval.completed")

    def test_publish_elo_changed_guards_nan_delta(self):
        published: list = []

        async def fake_publish(ev):
            published.append(ev)
            return 1

        with patch("app.training.event_integration.publish", side_effect=fake_publish):
            asyncio.run(publish_elo_changed("hex8_2p", old_elo=1500.0, new_elo=float("nan")))

        assert len(published) == 1
        ev = published[0]
        assert math.isfinite(ev.elo_delta)
        assert ev.elo_delta == 0.0
        assert ev.is_improvement is False
        assert ev.is_drop is False

    def test_wire_background_evaluator_idempotent_and_guards_nan_elo_and_sets_step(self):
        events: list = []
        fake_bus = SimpleNamespace(publish_sync=lambda ev: events.append(ev))

        evaluator = SimpleNamespace(
            _config_key="hex8_2p",
            _process_result=lambda r: None,
        )
        wire_background_evaluator_events(evaluator)
        wire_background_evaluator_events(evaluator)  # Second call must be a no-op!

        with patch("app.training.event_integration._get_or_create_event_bus", return_value=fake_bus):
            # First result has NaN elo_estimate -> must NOT poison _last_published_elo!
            evaluator._process_result(
                SimpleNamespace(
                    step=10,
                    elo_estimate=float("nan"),
                    games_played=20,
                    win_rate=0.5,
                    baseline_results={},
                    passes_baseline_gating=True,
                    failed_baselines=[],
                )
            )
            # Second result sets finite baseline 1500
            evaluator._process_result(
                SimpleNamespace(
                    step=20,
                    elo_estimate=1500.0,
                    games_played=20,
                    win_rate=0.55,
                    baseline_results={},
                    passes_baseline_gating=True,
                    failed_baselines=[],
                )
            )
            # Third result jumps to 1550 -> must emit exactly 1 EloChangedEvent with eval_step=30!
            evaluator._process_result(
                SimpleNamespace(
                    step=30,
                    elo_estimate=1550.0,
                    games_played=20,
                    win_rate=0.65,
                    baseline_results={},
                    passes_baseline_gating=True,
                    failed_baselines=[],
                )
            )

        eval_events = [e for e in events if e.topic == TrainingTopics.EVAL_COMPLETED]
        elo_events = [e for e in events if e.topic == TrainingTopics.ELO_CHANGED]
        assert len(eval_events) == 3  # Not 6 (no double-wiring!)
        assert len(elo_events) == 1
        assert elo_events[0].eval_step == 30
        assert elo_events[0].elo == 1550.0
        assert elo_events[0].old_elo == 1500.0
        assert elo_events[0].new_elo == 1550.0

    def test_wire_checkpoint_manager_idempotent_and_handles_path_return(self, tmp_path):
        saved_events: list = []

        def fake_pub(**kw):
            saved_events.append(kw)
            return 1

        ckpt_file = tmp_path / "ckpt_10.pth"
        manager = SimpleNamespace(save_checkpoint=lambda *a, **kw: ckpt_file)
        wire_checkpoint_manager_events(manager, config_key="hex8_2p")
        wire_checkpoint_manager_events(manager, config_key="hex8_2p")  # Must be idempotent!

        with patch(
            "app.training.event_integration.publish_checkpoint_saved_sync",
            side_effect=fake_pub,
        ):
            out = manager.save_checkpoint()

        assert out == ckpt_file
        assert len(saved_events) == 1
        assert saved_events[0]["checkpoint_path"] == str(ckpt_file)

    def test_publish_training_started_sync_accepts_source_override_without_type_error(self):
        with (
            patch("app.training.event_integration._route_to_unified_sync"),
            patch("app.training.event_integration._publish_sync_legacy_event", return_value=1),
        ):
            count = publish_training_started_sync(
                config_key="hex8_2p",
                job_id="j1",
                source="custom_trainer",
                total_epochs=10,
            )
        assert count == 1
