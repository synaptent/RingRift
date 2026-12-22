"""Regression tests for model_registry.py and game_gauntlet.py (Wave 36)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.models import BoardType
from app.training import game_gauntlet
from app.training.game_gauntlet import (
    BaselineOpponent,
    GauntletGameResult,
    _estimate_elo_from_results,
    compute_wilson_interval,
    get_adaptive_max_workers,
    play_single_game,
    run_baseline_gauntlet,
    run_model_vs_model,
    verify_model_architecture,
)
from app.training.model_registry import (
    AutoPromoter,
    ModelMetrics,
    ModelRegistry,
    ModelStage,
    ModelType,
    TrainingConfig,
)
from app.training.promotion_controller import PromotionCriteria

# =============================================================================
# model_registry.py regression tests
# =============================================================================


class TestModelRegistryRegressions:
    """Regression tests for bugs in app.training.model_registry."""

    def test_auto_promoter_rejects_nan_and_inf_elo(self, tmp_path: Path):
        """NaN/Inf Elo must never pass staging or production promotion gates."""
        registry = ModelRegistry(registry_dir=tmp_path / "registry")
        model_path = tmp_path / "model.pt"
        model_path.write_bytes(b"weights")

        # Register strong production model
        prod_id, prod_v = registry.register_model(
            name="Prod",
            model_path=model_path,
            metrics=ModelMetrics(elo=2000.0, games_played=200),
        )
        registry.promote(prod_id, prod_v, ModelStage.STAGING)
        registry.promote(prod_id, prod_v, ModelStage.PRODUCTION)

        # NaN Elo in development must not pass staging
        dev_id, dev_v = registry.register_model(
            name="NanDev",
            model_path=model_path,
            metrics=ModelMetrics(elo=float("nan"), games_played=200),
        )
        promoter = AutoPromoter(registry, min_elo_improvement=25.0, min_games=50)
        ok_staging, _ = promoter.evaluate_for_staging(dev_id, dev_v)
        assert ok_staging is False

        # NaN Elo in staging must not beat 2000 Elo production model
        stag_id, stag_v = registry.register_model(
            name="NanStaging",
            model_path=model_path,
            metrics=ModelMetrics(elo=float("nan"), games_played=200),
            initial_stage=ModelStage.STAGING,
        )
        ok_prod, _ = promoter.evaluate_for_production(stag_id, stag_v)
        assert ok_prod is False

        # Inf Elo must also be rejected
        inf_id, inf_v = registry.register_model(
            name="InfStaging",
            model_path=model_path,
            metrics=ModelMetrics(elo=float("inf"), games_played=200),
            initial_stage=ModelStage.STAGING,
        )
        ok_inf, _ = promoter.evaluate_for_production(inf_id, inf_v)
        assert ok_inf is False

    def test_auto_promoter_honors_explicit_overrides_with_criteria(self, tmp_path: Path):
        """Explicit threshold args must override criteria defaults when both are passed."""
        registry = ModelRegistry(registry_dir=tmp_path / "registry")
        criteria = PromotionCriteria()
        promoter = AutoPromoter(
            registry,
            criteria=criteria,
            min_elo_improvement=77.5,
            min_games=12,
            min_win_rate_vs_current=0.68,
        )
        assert promoter.min_elo_improvement == pytest.approx(77.5)
        assert promoter.min_games == 12
        assert promoter.min_win_rate_vs_current == pytest.approx(0.68)

    def test_training_config_from_dict_no_input_mutation_and_handles_none_extra(self):
        """TrainingConfig.from_dict must not mutate caller dict or crash on extra_config=None."""
        caller_extra = {"seed": 42}
        payload = {"learning_rate": 0.01, "extra_config": caller_extra, "custom_flag": True}
        cfg = TrainingConfig.from_dict(payload)
        assert cfg.extra_config == {"seed": 42, "custom_flag": True}
        assert caller_extra == {"seed": 42}

        cfg_none = TrainingConfig.from_dict({"extra_config": None, "custom_flag": 1})
        assert cfg_none.extra_config == {"custom_flag": 1}

    def test_register_model_rejects_empty_and_traversal_model_ids(self, tmp_path: Path):
        """register_model must reject empty sanitized IDs and path-traversal model_ids."""
        registry = ModelRegistry(registry_dir=tmp_path / "registry")
        model_path = tmp_path / "model.pt"
        model_path.write_bytes(b"weights")

        with pytest.raises(ValueError, match="model_id"):
            registry.register_model(name="---!!!", model_path=model_path)

        with pytest.raises(ValueError, match="model_id"):
            registry.register_model(
                name="Evil",
                model_path=model_path,
                model_id="../../escaped",
            )

    def test_export_creates_parent_dirs_and_import_handles_null_metadata_fields(
        self,
        tmp_path: Path,
    ):
        """export_model must create missing parent dirs; import_model must handle null metadata fields."""
        registry = ModelRegistry(registry_dir=tmp_path / "registry")
        model_path = tmp_path / "model.pt"
        model_path.write_bytes(b"weights")

        model_id, version = registry.register_model(name="ExportTest", model_path=model_path)
        nested_dest = tmp_path / "deep" / "nested" / "exported.pt"
        registry.export_model(model_id, version, nested_dest)
        assert nested_dest.exists()

        # Overwrite metadata with explicit null fields and import cleanly
        meta_path = nested_dest.with_suffix(".json")
        meta_path.write_text(
            json.dumps(
                {
                    "name": "NullFieldsModel",
                    "description": None,
                    "tags": None,
                    "model_type": None,
                    "metrics": None,
                    "training_config": None,
                }
            ),
            encoding="utf-8",
        )
        imp_id, imp_v = registry.import_model(nested_dest, model_id="null_fields_import")
        imported = registry.get_model(imp_id, imp_v)
        assert imported is not None
        assert imported.model_type == ModelType.POLICY_VALUE
        assert imported.tags == []

    def test_promote_to_production_scopes_demotion_by_model_type(self, tmp_path: Path):
        """Promoting a POLICY_VALUE model must not archive a HEURISTIC production model."""
        registry = ModelRegistry(registry_dir=tmp_path / "registry")
        model_path = tmp_path / "model.pt"
        model_path.write_bytes(b"weights")

        h_id, h_v = registry.register_model(
            name="HeuristicProd",
            model_path=model_path,
            model_type=ModelType.HEURISTIC,
        )
        registry.promote(h_id, h_v, ModelStage.STAGING)
        registry.promote(h_id, h_v, ModelStage.PRODUCTION)

        pv_id, pv_v = registry.register_model(
            name="PolicyProd",
            model_path=model_path,
            model_type=ModelType.POLICY_VALUE,
        )
        registry.promote(pv_id, pv_v, ModelStage.STAGING)
        registry.promote(pv_id, pv_v, ModelStage.PRODUCTION)

        assert registry.get_model(h_id, h_v).stage == ModelStage.PRODUCTION
        assert registry.get_model(pv_id, pv_v).stage == ModelStage.PRODUCTION


# =============================================================================
# game_gauntlet.py regression tests
# =============================================================================


class TestGameGauntletRegressions:
    """Regression tests for bugs in app.training.game_gauntlet."""

    def test_parallel_evaluate_single_opponent_does_not_count_errored_games(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Errored games in parallel mode must not inflate result['games'] or mark 0-game runs passed."""

        def always_error(*args, **kwargs):
            return {
                "game_num": args[0],
                "candidate_won": False,
                "winner": None,
                "move_count": 0,
                "victory_reason": "error",
                "error": "simulated failure",
            }

        monkeypatch.setattr(game_gauntlet, "_play_single_gauntlet_game", always_error)

        eval_res = game_gauntlet._evaluate_single_opponent(
            baseline=BaselineOpponent.RANDOM,
            model_path="dummy.pth",
            board_type=BoardType.SQUARE8,
            games_per_opponent=4,
            num_players=2,
            verbose=False,
            model_getter=None,
            model_type="cnn",
            early_stopping=False,
            early_stopping_confidence=0.95,
            early_stopping_min_games=10,
            parallel_games=2,
        )

        assert eval_res["games"] == 0
        assert eval_res["wins"] == 0
        assert eval_res["losses"] == 0
        assert eval_res["draws"] == 0

    def test_run_baseline_gauntlet_preserves_draws_in_opponent_results_and_db(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Draws must be preserved in opponent_results and stored as draws (not losses) in DB."""
        stored_calls: list[dict] = []

        class FakeDB:
            def store_result(self, **kwargs):
                stored_calls.append(kwargs)

        def fake_eval(*args, **kwargs):
            return {
                "baseline_name": "random",
                "model_id": "test_model",
                "wins": 2,
                "losses": 1,
                "draws": 3,
                "games": 6,
                "win_rate": 2 / 6,
                "early_stopped": False,
                "games_saved": 0,
            }

        monkeypatch.setattr(game_gauntlet, "verify_model_architecture", lambda *a, **k: (True, ""))
        monkeypatch.setattr(game_gauntlet, "_evaluate_single_opponent", fake_eval)
        monkeypatch.setattr(game_gauntlet, "_emit_gauntlet_result_event", lambda **k: None)

        with patch("app.training.gauntlet_results_db.get_gauntlet_db", return_value=FakeDB()):
            res = run_baseline_gauntlet(
                model_path="test_model.pth",
                board_type=BoardType.SQUARE8,
                opponents=[BaselineOpponent.RANDOM],
                games_per_opponent=6,
                num_players=2,
                store_results=True,
                save_games_for_training=False,
                parallel_opponents=False,
                parallel_games=1,
            )

        assert res.opponent_results["random"]["losses"] == 1
        assert res.opponent_results["random"]["draws"] == 3
        assert len(stored_calls) == 1
        assert stored_calls[0]["wins"] == 2
        assert stored_calls[0]["losses"] == 1
        assert stored_calls[0]["draws"] == 3

    def test_run_baseline_gauntlet_arch_failure_sets_passes_baseline_gating_false(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Architecture verification failure must fail both passed and passes_baseline_gating."""
        monkeypatch.setattr(
            game_gauntlet,
            "verify_model_architecture",
            lambda *a, **k: (False, "value head mismatch"),
        )
        res = run_baseline_gauntlet(
            model_path="bad_arch.pth",
            board_type=BoardType.HEX8,
            opponents=[BaselineOpponent.RANDOM],
            games_per_opponent=2,
            num_players=4,
            save_games_for_training=False,
        )
        assert res.passed is False
        assert res.passes_baseline_gating is False
        assert "mismatch" in res.failure_reason

    def test_compute_wilson_interval_guards_out_of_range_inputs(self):
        """compute_wilson_interval must not crash on wins > total or negative total."""
        lo, hi = compute_wilson_interval(12, 10)
        assert 0.0 <= lo <= hi <= 1.0
        assert math.isfinite(lo) and math.isfinite(hi)

        assert compute_wilson_interval(1, -5) == (0.0, 1.0)
        lo_neg, hi_neg = compute_wilson_interval(-2, 10)
        assert 0.0 <= lo_neg <= hi_neg <= 1.0

    def test_estimate_elo_handles_unknown_baseline_and_nan_win_rate(self):
        """_estimate_elo_from_results must handle unknown opponent names and NaN win rates."""
        elo_unknown = _estimate_elo_from_results(
            {"custom_opponent": {"win_rate": 0.5, "games": 10}}
        )
        assert math.isfinite(elo_unknown)
        assert elo_unknown == pytest.approx(1000.0)

        elo_nan = _estimate_elo_from_results(
            {
                "random": {"win_rate": float("nan"), "games": 10},
                "heuristic": {"win_rate": 0.5, "games": 10},
            }
        )
        assert math.isfinite(elo_nan)
        assert elo_nan == pytest.approx(game_gauntlet.BASELINE_ELO_HEURISTIC)

    def test_get_adaptive_max_workers_never_exceeds_requested_or_returns_zero(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """get_adaptive_max_workers must stay in [1, max(1, requested)] under all loads."""
        import os

        monkeypatch.setattr(os, "cpu_count", lambda: 8)
        monkeypatch.setattr(os, "getloadavg", lambda: (5.0, 5.0, 5.0))  # 0.625 load_ratio

        assert get_adaptive_max_workers(requested=1) == 1
        assert get_adaptive_max_workers(requested=0) == 1

    def test_verify_arch_non_dict_checkpoint_and_play_single_game_recorder_cleanup(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """verify_model_architecture handles non-dict checkpoints; play_single_game closes recorder on error."""
        fake_ckpt = tmp_path / "weird.pth"
        fake_ckpt.write_bytes(b"placeholder")

        with patch("app.utils.torch_utils.safe_load_checkpoint", return_value=["not", "a", "dict"]):
            ok, msg = verify_model_architecture(fake_ckpt, BoardType.SQUARE8, 2)
            assert ok is False
            assert msg

        exited = []

        class FakeRecorder:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                exited.append(True)
                return False

        class CrashingAI:
            def select_move(self, state):
                raise RuntimeError("boom in select_move")

        with (
            patch("app.db.unified_recording.is_recording_enabled", return_value=True),
            patch("app.db.unified_recording.UnifiedGameRecorder", FakeRecorder),
            pytest.raises(RuntimeError, match="boom in select_move"),
        ):
            play_single_game(
                candidate_ai=CrashingAI(),
                opponent_ai=CrashingAI(),
                board_type=BoardType.SQUARE8,
                num_players=2,
                recording_config=SimpleNamespace(db_path=str(tmp_path / "g.db")),
            )
        assert exited == [True]

    def test_create_neural_ai_passes_num_players_and_run_model_vs_model_works(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """create_neural_ai must pass num_players to AIConfig; run_model_vs_model must use valid APIs."""
        ckpt = tmp_path / "model_4p.pth"
        ckpt.write_bytes(b"dummy")

        seen_configs = []

        def fake_gumbel(player, config, board_type=None):
            seen_configs.append((player, config.num_players, board_type))
            return MagicMock()

        game_gauntlet._ensure_game_modules()
        monkeypatch.setattr(game_gauntlet, "GumbelMCTSAI", fake_gumbel)
        monkeypatch.setattr(game_gauntlet, "_detect_model_version_from_checkpoint", lambda p: None)

        game_gauntlet.create_neural_ai(
            player=2,
            board_type=BoardType.HEX8,
            model_path=ckpt,
            num_players=4,
            use_search=True,
        )
        assert seen_configs == [(2, 4, BoardType.HEX8)]

        # run_model_vs_model should play cleanly with 1-indexed players & string board_type
        played_calls = []

        def fake_create_neural_ai(player, board_type, **kwargs):
            return SimpleNamespace(player=player, model_path=kwargs.get("model_path"))

        def fake_play_single_game(candidate_ai, opponent_ai, board_type, num_players, candidate_player, **kwargs):
            played_calls.append((board_type, num_players, candidate_player))
            return GauntletGameResult(
                winner=candidate_player,
                move_count=12,
                victory_reason="territory",
                candidate_player=candidate_player,
                candidate_won=True,
            )

        monkeypatch.setattr(game_gauntlet, "create_neural_ai", fake_create_neural_ai)
        monkeypatch.setattr(game_gauntlet, "play_single_game", fake_play_single_game)

        summary = run_model_vs_model(
            model_a_path=ckpt,
            model_b_path=ckpt,
            board_type="hex8",
            num_players=3,
            num_games=3,
            verbose=False,
        )
        assert summary["games_played"] == 3
        assert summary["wins"] == 3
        assert summary["win_rate"] == pytest.approx(1.0)
        assert [c[2] for c in played_calls] == [1, 2, 3]
        assert all(c[0] == BoardType.HEX8 for c in played_calls)
