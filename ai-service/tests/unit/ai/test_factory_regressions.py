"""Regression tests for app.ai.factory (AIFactory & difficulty profile helpers)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.ai.factory import (
    CANONICAL_DIFFICULTY_PROFILES,
    LARGE_BOARD_DIFFICULTY_OVERRIDES,
    MULTIPLAYER_DIFFICULTY_OVERRIDES,
    AIFactory,
    get_all_difficulties,
    get_difficulty_profile,
)
from app.models.core import AIType, BoardType


class TestAIFactoryRegressions:
    def test_get_difficulty_profile_and_get_all_difficulties_return_defensive_copies(self):
        """Mutating returned difficulty profiles must never corrupt global canonical tables."""
        orig_5 = dict(CANONICAL_DIFFICULTY_PROFILES[5])
        orig_mp_5 = dict(MULTIPLAYER_DIFFICULTY_OVERRIDES[5])
        orig_lg_5 = dict(LARGE_BOARD_DIFFICULTY_OVERRIDES[5])

        p = get_difficulty_profile(5)
        p["think_time_ms"] = 1
        assert orig_5 == CANONICAL_DIFFICULTY_PROFILES[5]

        p_mp = get_difficulty_profile(5, num_players=3)
        p_mp["think_time_ms"] = 1
        assert orig_mp_5 == MULTIPLAYER_DIFFICULTY_OVERRIDES[5]

        p_lg = get_difficulty_profile(5, board_type="square19")
        p_lg["think_time_ms"] = 1
        assert orig_lg_5 == LARGE_BOARD_DIFFICULTY_OVERRIDES[5]

        all_diffs = get_all_difficulties()
        all_diffs[5]["think_time_ms"] = 1
        assert orig_5 == CANONICAL_DIFFICULTY_PROFILES[5]

    def test_get_difficulty_profile_accepts_board_type_enum(self):
        """Passing BoardType enum (e.g. BoardType.SQUARE19) must not crash with AttributeError."""
        profile = get_difficulty_profile(5, num_players=2, board_type=BoardType.SQUARE19)  # type: ignore[arg-type]
        assert profile == LARGE_BOARD_DIFFICULTY_OVERRIDES[5]

        profile_hex = get_difficulty_profile(5, num_players=2, board_type=BoardType.HEXAGONAL)  # type: ignore[arg-type]
        assert profile_hex == LARGE_BOARD_DIFFICULTY_OVERRIDES[5]

    def test_create_for_tournament_preserves_case_in_model_paths(self):
        """Tournament IDs embedding model paths must preserve case for case-sensitive filesystems."""
        seen_paths: list[str] = []

        class _FakeGNNAI:
            def __init__(self, _player, _config, model_path=None):
                seen_paths.append(model_path)

        with patch("app.ai.gnn_ai.GNNAI", _FakeGNNAI):
            AIFactory.create_for_tournament("gnn_Models/BestNet_V2.pt", player_number=1)

        assert seen_paths == ["Models/BestNet_V2.pt"]

    def test_create_for_tournament_rejects_non_positive_or_nan_numeric_params(self):
        """policy_nan / policy_-1 / gumbel_0 / mcts_-50 must never pass NaN or <=0 params."""
        captured_configs = []

        class _FakePolicyAI:
            def __init__(self, _player, config, _bt):
                captured_configs.append(config)

        class _FakeGumbelAI:
            def __init__(self, _player, config, _bt):
                captured_configs.append(config)

        with patch("app.ai.policy_only_ai.PolicyOnlyAI", _FakePolicyAI):
            AIFactory.create_for_tournament("policy_nan", player_number=1)
            AIFactory.create_for_tournament("policy_-2.0", player_number=1)
            AIFactory.create_for_tournament("policy_0", player_number=1)

        for cfg in captured_configs:
            assert cfg.policy_temperature == pytest.approx(1.0)

        captured_configs.clear()
        with patch("app.ai.gumbel_mcts_ai.GumbelMCTSAI", _FakeGumbelAI):
            AIFactory.create_for_tournament("gumbel_0", player_number=1)
            AIFactory.create_for_tournament("gumbel_-50", player_number=1)

        for cfg in captured_configs:
            assert cfg.gumbel_simulation_budget == 150

        # mcts_-50 must NOT create an MCTSAI with negative think_time=-500
        with patch.object(AIFactory, "create") as mock_create:
            mock_create.return_value = MagicMock()
            AIFactory.create_for_tournament("mcts_-50", player_number=1)
            for call in mock_create.call_args_list:
                cfg = call.args[2]
                assert cfg.think_time is None or cfg.think_time > 0

    def test_create_for_tournament_strips_whitespace_around_agent_id(self):
        """Leading/trailing whitespace in agent_id (' random ') must still resolve cleanly."""
        with patch.object(AIFactory, "create_from_difficulty") as mock_create:
            mock_create.return_value = MagicMock()
            AIFactory.create_for_tournament("  random  ", player_number=1)
            mock_create.assert_called_once()
            assert mock_create.call_args.args[0] == 1

    def test_create_mcts_validates_positive_numeric_parameters(self):
        """Non-positive simulation_budget / num_sampled_actions / batch_size / top_k / NaN temp must raise ValueError."""
        with pytest.raises(ValueError, match="simulation_budget"):
            AIFactory.create_mcts("square8", simulation_budget=0)
        with pytest.raises(ValueError, match="num_sampled_actions"):
            AIFactory.create_mcts("square8", num_sampled_actions=0)
        with pytest.raises(ValueError, match="batch_size"):
            AIFactory.create_mcts("square8", batch_size=0)
        with pytest.raises(ValueError, match="top_k"):
            AIFactory.create_mcts("square8", top_k=0)
        with pytest.raises(ValueError, match="temperature"):
            AIFactory.create_mcts("square8", temperature=float("nan"))

    def test_register_validates_identifier_and_callable(self):
        """AIFactory.register must reject empty identifiers and non-callable constructors."""
        with pytest.raises(ValueError, match="identifier"):
            AIFactory.register("   ", lambda p, c: MagicMock())
        with pytest.raises(TypeError, match="callable"):
            AIFactory.register("bad_ai", "not_a_callable")  # type: ignore[arg-type]
