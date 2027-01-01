"""Regression tests for reanalysis.py and auto_promotion.py parity/integrity fixes."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.training.auto_promotion import (
    AutoPromotionCriteria,
    AutoPromotionEngine,
    GauntletEvalResults,
)
from app.training.reanalysis import (
    ReanalysisConfig,
    ReanalysisEngine,
    ReanalyzedDataset,
    reanalyze_training_data,
)


class _LogitPolicyValueNet(nn.Module):
    """Minimal model returning value and raw (unnormalized, negative-containing) policy logits."""

    def __init__(self, in_dim: int = 4, num_actions: int = 4) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_actions = num_actions
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = features.shape[0]
        values = torch.full((batch, 1), 0.6, dtype=torch.float32, device=features.device)
        # Raw logits containing negative numbers; softmax -> valid probs summing to 1
        logits = torch.tensor(
            [-3.0, 2.0, -1.0, 0.0], dtype=torch.float32, device=features.device
        ).unsqueeze(0).expand(batch, -1)
        return values, logits


class _NanValuePolicyNet(nn.Module):
    """Model emitting NaN values and Inf logits to test numeric fault isolation."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = features.shape[0]
        values = torch.full((batch, 1), float("nan"), device=features.device)
        logits = torch.full((batch, 4), float("inf"), device=features.device)
        return values, logits


class TestReanalysisParityFixes:
    """Tests covering live bugs in app/training/reanalysis.py."""

    def test_reanalyze_npz_converts_logits_to_probs_and_preserves_dense_2d(
        self, tmp_path: Path
    ) -> None:
        """Raw model logits must be softmaxed before blending and dense 2D policies kept numeric."""
        npz_path = tmp_path / "dense.npz"
        features = np.ones((5, 4), dtype=np.float32)
        values = np.full(5, 0.2, dtype=np.float32)
        policies = np.full((5, 4), 0.25, dtype=np.float32)
        np.savez_compressed(
            npz_path,
            features=features,
            values=values,
            policy_values=policies,
        )

        engine = ReanalysisEngine(
            model=_LogitPolicyValueNet(),
            config=ReanalysisConfig(
                batch_size=4,
                cache_dir=str(tmp_path / "cache"),
                policy_blend_ratio=0.8,
            ),
            device=torch.device("cpu"),
        )
        out_path = engine.reanalyze_npz(npz_path, output_path=tmp_path / "out.npz")

        with np.load(out_path, allow_pickle=False) as out:
            blended_p = out["policy_values"]
            assert blended_p.dtype != object
            assert blended_p.shape == (5, 4)
            assert np.all(np.isfinite(blended_p))
            assert np.all(blended_p >= 0.0)
            np.testing.assert_allclose(blended_p.sum(axis=1), np.ones(5), atol=1e-5)

    def test_reanalyze_npz_handles_empty_npz_str_path_and_atomic_write(
        self, tmp_path: Path
    ) -> None:
        """reanalyze_npz must handle 0-sample NPZ, str paths, and write atomically via os.replace."""
        npz_path = tmp_path / "empty.npz"
        np.savez_compressed(
            npz_path,
            features=np.zeros((0, 4), dtype=np.float32),
            values=np.zeros((0,), dtype=np.float32),
            policy_values=np.zeros((0, 4), dtype=np.float32),
        )

        engine = ReanalysisEngine(
            model=_LogitPolicyValueNet(),
            config=ReanalysisConfig(cache_dir=str(tmp_path / "cache")),
            device=torch.device("cpu"),
        )

        replace_calls: list[tuple[Path, Path]] = []
        real_replace = __import__("os").replace

        def spy_replace(src, dst):
            replace_calls.append((Path(src), Path(dst)))
            return real_replace(src, dst)

        with patch("app.training.reanalysis.os.replace", side_effect=spy_replace):
            out = engine.reanalyze_npz(str(npz_path))

        assert out.exists()
        assert len(replace_calls) == 1
        assert replace_calls[0][1] == out
        assert not replace_calls[0][0].exists()

    def test_reanalyze_npz_handles_batch_tail_one_and_nan_model_output(
        self, tmp_path: Path
    ) -> None:
        """NaN/Inf model outputs must fall back to original values/policies instead of poisoning NPZ."""
        npz_path = tmp_path / "tail.npz"
        orig_values = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        orig_policies = np.full((3, 4), 0.25, dtype=np.float32)
        np.savez_compressed(
            npz_path,
            features=np.ones((3, 4), dtype=np.float32),
            values=orig_values,
            policy_values=orig_policies,
        )

        engine = ReanalysisEngine(
            model=_NanValuePolicyNet(),
            config=ReanalysisConfig(batch_size=2, cache_dir=str(tmp_path / "cache")),
            device=torch.device("cpu"),
        )
        out_path = engine.reanalyze_npz(npz_path, output_path=tmp_path / "nan_safe.npz")

        with np.load(out_path, allow_pickle=False) as out:
            assert np.all(np.isfinite(out["values"]))
            np.testing.assert_allclose(out["values"], orig_values, atol=1e-6)
            assert np.all(np.isfinite(out["policy_values"]))
            np.testing.assert_allclose(out["policy_values"], orig_policies, atol=1e-6)

    def test_reanalyzed_dataset_reanalyzed_only_and_empty_index_error(
        self, tmp_path: Path
    ) -> None:
        """ReanalyzedDataset with only reanalyzed files must not ZeroDivisionError; empty raises IndexError."""
        re_path = tmp_path / "re.npz"
        np.savez_compressed(
            re_path,
            features=np.ones((4, 4), dtype=np.float32),
            globals=np.zeros((4, 8), dtype=np.float32),
            values=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        )

        # Even with reanalyzed_ratio=0.0 and str path, must sample from reanalyzed_data when fresh is empty
        ds = ReanalyzedDataset(
            fresh_npz_paths=[],
            reanalyzed_npz_paths=[str(re_path)],
            reanalyzed_ratio=0.0,
        )
        assert len(ds) == 4
        feat, glob, val = ds[2]
        assert feat.shape == (4,)
        assert glob.shape == (8,)
        assert val.item() == pytest.approx(0.3)

        # Completely empty dataset must raise IndexError (not ZeroDivisionError)
        empty_ds = ReanalyzedDataset(fresh_npz_paths=[], reanalyzed_npz_paths=[])
        with pytest.raises(IndexError):
            _ = empty_ds[0]

    @pytest.mark.parametrize("fresh", [True, False])
    @pytest.mark.parametrize("bad", ["missing_values", "short_values", "short_globals", "scalar_features"])
    def test_bad_shard_cannot_shift_other_positions(self, tmp_path: Path, bad: str, fresh: bool) -> None:
        paths = []
        for n in (1, 2, 3):
            arrays = {
                "features": np.array([[n]]),
                "globals": np.full((1, 8), n * 10),
                "values": np.array([n / 4]),
            }
            if n == 2:
                if bad == "missing_values":
                    del arrays["values"]
                elif bad == "short_values":
                    arrays["values"] = np.zeros(0)
                elif bad == "short_globals":
                    arrays["globals"] = np.zeros((0, 8))
                else:
                    arrays["features"] = np.array(2)
            path = tmp_path / f"experimental_rows_{n}.npz"
            np.savez(path, **arrays)
            paths.append(path)
        data = ReanalyzedDataset(paths if fresh else [], [] if fresh else paths)
        assert len(data) == 2
        for i, original in enumerate((1, 3)):
            features, globals_vec, value = data[i]
            assert (features.item(), globals_vec[0].item(), value.item()) == (
                original, original * 10, original / 4
            )

    def test_old_broadcast_matrix_is_not_a_scalar_target_per_position(self, tmp_path: Path) -> None:
        path = tmp_path / "experimental_cross_product.npz"
        np.savez(path, features=np.ones((3, 4)), values=np.eye(3))
        assert len(ReanalyzedDataset([path], [])) == 0
        engine = ReanalysisEngine(
            _LogitPolicyValueNet(), ReanalysisConfig(cache_dir=str(tmp_path)), torch.device("cpu")
        )
        with pytest.raises(ValueError, match="values"):
            engine.reanalyze_npz(path)

    def test_dataset_mixes_column_and_flat_targets_without_changing_rows(self, tmp_path: Path) -> None:
        first = tmp_path / "experimental_one.npz"
        last = tmp_path / "experimental_two.npz"
        np.savez(first, features=np.array([[1], [2]]), values=np.array([[0.1], [0.2]]))
        np.savez(last, features=np.array([[3]]), values=np.array([0.3]))
        data = ReanalyzedDataset([first, last], [])
        assert len(data) == 3
        for i in range(3):
            features, _, value = data[i]
            assert value.ndim == 0
            assert value.item() == pytest.approx(features.item() / 10)

    def test_reanalysis_blends_each_column_value_only_with_its_position(self, tmp_path: Path) -> None:
        path = tmp_path / "experimental_column.npz"
        np.savez(
            path, features=np.arange(12).reshape(3, 4), values=np.array([[0.2], [-0.2], [1.0]]),
            values_mp=np.eye(3), num_players=np.array(3),
        )
        engine = ReanalysisEngine(
            _LogitPolicyValueNet(),
            ReanalysisConfig(batch_size=2, value_blend_ratio=0.5, cache_dir=str(tmp_path)),
            torch.device("cpu"),
        )
        with np.load(engine.reanalyze_npz(path), allow_pickle=False) as output:
            np.testing.assert_allclose(output["values"], [0.4, 0.2, 0.8], atol=1e-6)
            np.testing.assert_equal(output["globals"], np.zeros((3, 8)))
            np.testing.assert_equal(output["values_mp"], np.eye(3))
            assert output["num_players"].item() == 3

    @pytest.mark.parametrize("field", [
        "values", "globals", "move_numbers", "total_game_moves", "phases", "policy_indices",
        "policy_values", "values_mp", "num_players",
    ])
    def test_reanalysis_rejects_wrong_row_count_before_saving(self, tmp_path: Path, field: str) -> None:
        path = tmp_path / "experimental_short.npz"
        output = tmp_path / "previous.npz"
        arrays = {"features": np.ones((3, 4)), "values": np.zeros(3)}
        arrays[field] = np.zeros((2, 4)) if field in ("policy_indices", "policy_values") else np.zeros(2)
        np.savez(path, **arrays)
        output.write_bytes(b"previous export")
        engine = ReanalysisEngine(
            _LogitPolicyValueNet(), ReanalysisConfig(cache_dir=str(tmp_path)), torch.device("cpu")
        )
        with pytest.raises(ValueError, match=field):
            engine.reanalyze_npz(path, output)
        assert output.read_bytes() == b"previous export"
        assert engine.positions_reanalyzed == 0

    @pytest.mark.parametrize("head", ["values", "policy", "wrong_axis"])
    def test_short_model_batch_cannot_label_other_rows(self, tmp_path: Path, head: str) -> None:
        class ShortBatch(_LogitPolicyValueNet):
            def forward(self, features):
                values, policy = super().forward(features)
                if head == "wrong_axis":
                    return values.reshape(1, -1, 1), policy
                return (values[:1], policy) if head == "values" else (values, policy[:1])

        path = tmp_path / "experimental_batch.npz"
        np.savez(path, features=np.ones((3, 4)), values=np.zeros(3), policy_values=np.eye(3, 4))
        engine = ReanalysisEngine(
            ShortBatch(), ReanalysisConfig(cache_dir=str(tmp_path)), torch.device("cpu")
        )
        with pytest.raises(ValueError, match="batch"):
            engine.reanalyze_npz(path)
        assert not (tmp_path / "experimental_batch_reanalyzed.npz").exists()

    def test_reanalysis_config_validation_and_should_reanalyze_nan_guard(
        self, tmp_path: Path
    ) -> None:
        """ReanalysisConfig validates bounds and should_reanalyze rejects NaN/Inf Elo."""
        with pytest.raises(ValueError, match="batch_size"):
            ReanalysisConfig(batch_size=0)
        with pytest.raises(ValueError, match="value_blend_ratio"):
            ReanalysisConfig(value_blend_ratio=1.5)
        with pytest.raises(ValueError, match="policy_blend_ratio"):
            ReanalysisConfig(policy_blend_ratio=-0.1)

        engine = ReanalysisEngine(
            model=_LogitPolicyValueNet(),
            config=ReanalysisConfig(cache_dir=str(tmp_path / "cache")),
            device=torch.device("cpu"),
        )
        assert engine.should_reanalyze(float("nan"), 1500.0) is False
        assert engine.should_reanalyze(1600.0, float("nan")) is False
        assert engine.should_reanalyze(float("inf"), 1500.0) is False

    @pytest.mark.parametrize("collision", ["same_stem", "later_input", "alias", "missing"])
    def test_batch_keeps_each_shard_separate(self, tmp_path: Path, collision: str) -> None:
        first = tmp_path / "game.npz"
        out = tmp_path / "out"
        out.mkdir()
        usual = out / "game_reanalyzed.npz"
        second = out / "game.npz" if collision == "same_stem" else usual
        sources = [first, second]
        if collision == "alias":
            link = tmp_path / "alias.npz"
            link.symlink_to(second)
            sources[1] = link

        originals = {}
        for i, path in enumerate(sources, start=1):
            if i == 2 and collision == "missing":
                continue
            np.savez_compressed(
                path,
                features=np.full((1, 4), i, dtype=np.float32),
                values=np.zeros(1, dtype=np.float32),
            )
            originals[path] = path.read_bytes()

        with patch("app.training.reanalysis.get_device", return_value=torch.device("cpu")):
            outputs = reanalyze_training_data(_LogitPolicyValueNet(), sources, out)

        assert len(outputs) == len(set(outputs)) == len(originals)
        if collision == "same_stem":
            assert outputs == [usual, out / "game_2_reanalyzed.npz"]
        if collision == "missing":
            assert not usual.exists()
        for i, (path, output) in enumerate(zip(originals, outputs, strict=True), start=1):
            assert path.read_bytes() == originals[path]
            with np.load(output) as data:
                np.testing.assert_array_equal(data["features"], np.full((1, 4), i))
                np.testing.assert_allclose(data["values"], [0.42])

    def test_batch_keeps_previous_outputs_and_skips_broken_links(self, tmp_path: Path) -> None:
        source = tmp_path / "game.npz"
        np.savez_compressed(source, features=np.ones((1, 4)), values=np.zeros(1))
        previous = tmp_path / "game_reanalyzed.npz"
        previous.write_bytes(b"old result")
        dangling = tmp_path / "game_2_reanalyzed.npz"
        dangling.symlink_to(tmp_path / "missing.npz")

        with patch("app.training.reanalysis.get_device", return_value=torch.device("cpu")):
            outputs = reanalyze_training_data(_LogitPolicyValueNet(), [source], tmp_path)

        assert previous.read_bytes() == b"old result"
        assert dangling.is_symlink()
        assert outputs == [tmp_path / "game_3_reanalyzed.npz"]
        assert outputs[0].is_file()

    def test_reanalyze_training_data_accepts_str_paths(self, tmp_path: Path) -> None:
        """reanalyze_training_data must accept string paths in npz_paths."""
        npz_path = tmp_path / "in.npz"
        np.savez_compressed(
            npz_path,
            features=np.ones((2, 4), dtype=np.float32),
            values=np.array([0.2, -0.2], dtype=np.float32),
        )
        out_dir = tmp_path / "out_dir"
        with patch("app.training.reanalysis.get_device", return_value=torch.device("cpu")):
            outputs = reanalyze_training_data(
                _LogitPolicyValueNet(),
                [str(npz_path)],
                str(out_dir),
                batch_size=2,
            )
        assert len(outputs) == 1
        assert outputs[0].exists()

    def test_jsonl_placeholder_does_not_report_completed_games(self, tmp_path: Path, caplog) -> None:
        source = tmp_path / "source.jsonl"
        source.write_text('{"board_type": "hex8", "moves": ["m0", "m1"]}\n')
        engine = ReanalysisEngine(
            model=_LogitPolicyValueNet(),
            config=ReanalysisConfig(min_game_length=1, cache_dir=str(tmp_path / "cache")),
            device=torch.device("cpu"),
        )
        before = engine.get_stats()
        assert engine.reanalyze_jsonl_games(source, tmp_path / "out", object(), "hex8") == []
        assert engine.get_stats() == before
        assert "JSONL" in caplog.text
        assert not list(tmp_path.rglob("*.npz"))

    @pytest.mark.parametrize(
        ("games", "limit", "completed"),
        [
            (["game-1"], None, 1),
            (["bad", "game-1", "bad", "game-2", "bad"], None, 2),
            (["bad"], None, 0),
            (["draw", "last-bad"], None, 1),
            (["game-1"], 0, 0),
        ],
    )
    def test_reanalyze_with_mcts_uses_exact_1_indexed_player_and_guards_zero_policy_sum(
        self, tmp_path: Path, games: list[str], limit: int | None, completed: int
    ) -> None:
        """reanalyze_with_mcts must assign +1/-1 using actual 1-indexed game_state.current_player and guard sum==0."""
        db_path = tmp_path / "games.db"
        db_path.write_bytes(b"placeholder")
        out_path = tmp_path / "mcts_out.npz"

        # 3-move game with 1-indexed RingRift players: P1, P2, P2 (multi-phase turn), winner = 2
        players_sequence = [1, 2, 2]
        moves = ["m0", "m1", "m2"]

        class FakeDB:
            def __init__(self, *_a, **_kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def list_games(self, **_kw):
                return games

            def load_game(self, _gid):
                meta = {"winner": None if _gid == "draw" else 2}
                initial_state = SimpleNamespace(current_player=players_sequence[0], idx=0)
                broken = {"bad": ["m0", "fail", "m2"], "last-bad": ["m0", "m1", "fail"]}
                return meta, initial_state, broken.get(_gid, moves)

        def fake_apply_move(state, _move):
            if _move == "fail":
                raise ValueError("late replay failure")
            next_idx = state.idx + 1
            next_player = players_sequence[next_idx] if next_idx < len(players_sequence) else 1
            return SimpleNamespace(current_player=next_player, idx=next_idx)

        class FakeMCTS:
            def __init__(self, **_kw):
                pass

            def search_with_stats(self, _state, _model):
                # All-zero probabilities must not trigger ZeroDivisionError
                return "m0", {"m0": 0.0, "m1": 0.0}, SimpleNamespace(root_value=0.1, uncertainty=0.05)

        class FakeEncoder:
            def __init__(self, **_kw):
                pass

            def encode(self, _state):
                return np.ones((4,), dtype=np.float32)

            def encode_globals(self, _state, _move_idx, _total):
                return np.zeros((8,), dtype=np.float32)

            def encode_move_index(self, key):
                return {"m0": 0, "m1": 1, "m2": 2}.get(key, -1)

        fake_db_mod = ModuleType("app.db.game_replay")
        fake_db_mod.GameReplayDB = FakeDB
        fake_rules_mod = ModuleType("app.rules.engine")
        fake_rules_mod.create_game = MagicMock()
        fake_rules_mod.apply_move = fake_apply_move
        fake_mcts_mod = ModuleType("app.ai.tensor_gumbel_tree")
        fake_mcts_mod.GPUGumbelMCTS = FakeMCTS
        fake_mcts_mod.SearchStats = object
        fake_enc_mod = ModuleType("app.ai.feature_encoder")
        fake_enc_mod.FeatureEncoder = FakeEncoder

        engine = ReanalysisEngine(
            model=_LogitPolicyValueNet(),
            config=ReanalysisConfig(
                use_mcts=True,
                min_game_length=1,
                max_game_length=10,
                cache_dir=str(tmp_path / "cache"),
            ),
            device=torch.device("cpu"),
        )

        with patch.dict(
            sys.modules,
            {
                "app.db.game_replay": fake_db_mod,
                "app.rules.engine": fake_rules_mod,
                "app.ai.tensor_gumbel_tree": fake_mcts_mod,
                "app.ai.feature_encoder": fake_enc_mod,
            },
        ):
            out_path.write_bytes(b"previous output")
            res = engine.reanalyze_with_mcts(
                db_path, out_path, board_type="hex8", num_players=2, max_games=limit
            )

        assert engine.games_reanalyzed == completed
        assert engine.positions_reanalyzed == 3 * completed
        if not completed:
            assert res is None
            assert out_path.read_bytes() == b"previous output"
            assert engine.last_reanalysis_time == 0.0
            return

        assert res == out_path
        with np.load(out_path, allow_pickle=True) as data:
            # Player 1 lost (-1.0), Player 2 won (+1.0) on moves 1 and 2
            expected = [0.0] * 3 if "draw" in games else [-1.0, 1.0, 1.0] * completed
            np.testing.assert_allclose(data["values"], expected)
            for name in ("features", "globals", "policy_indices", "policy_values", "q_values", "uncertainty"):
                assert len(data[name]) == 3 * completed
            for pv in data["policy_values"]:
                assert np.all(np.isfinite(pv))
                assert pv.sum() == pytest.approx(1.0)


class TestAutoPromotionParityFixes:
    """Tests covering live bugs in app/training/auto_promotion.py."""

    def test_evaluate_criteria_rejects_nan_elo_and_nan_bounds(self) -> None:
        """NaN estimated_elo must NEVER bypass Gate 1 or get promoted."""
        engine = AutoPromotionEngine()
        nan_results = GauntletEvalResults(
            estimated_elo=float("nan"),
            games_vs_random=50,
            wins_vs_random=45,
            win_rate_vs_random=0.90,
            games_vs_heuristic=50,
            wins_vs_heuristic=40,
            win_rate_vs_heuristic=0.80,
            wilson_ci_random=(0.80, 0.96),
            wilson_ci_heuristic=(0.70, 0.89),
        )
        decision = engine._evaluate_criteria(
            results=nan_results,
            heuristic_elo=1400.0,
            num_players=2,
            config_key="hex8_2p",
        )
        assert decision.approved is False
        assert "non-finite" in decision.reason.lower() or "invalid" in decision.reason.lower()

        # NaN heuristic_elo must not approve ELO_PARITY
        valid_low_ci = GauntletEvalResults(
            estimated_elo=1450.0,
            wilson_ci_random=(0.30, 0.50),
            wilson_ci_heuristic=(0.20, 0.40),
        )
        dec2 = engine._evaluate_criteria(
            results=valid_low_ci,
            heuristic_elo=float("nan"),
            num_players=2,
            config_key="hex8_2p",
        )
        assert dec2.approved is False

    @pytest.mark.asyncio
    async def test_evaluate_and_promote_handles_failed_promotion_execution(self) -> None:
        """If _execute_promotion fails (returns None), result.approved must be False and NOT emit MODEL_AUTO_PROMOTED."""
        engine = AutoPromotionEngine()
        emitted: list[str] = []

        good_eval = GauntletEvalResults(
            estimated_elo=1600.0,
            games_vs_random=30,
            wins_vs_random=27,
            win_rate_vs_random=0.90,
            games_vs_heuristic=30,
            wins_vs_heuristic=20,
            win_rate_vs_heuristic=0.67,
            wilson_ci_random=(0.74, 0.97),
            wilson_ci_heuristic=(0.49, 0.81),
        )

        with (
            patch.object(engine, "_emit_promotion_event", side_effect=lambda ev, _r: emitted.append(ev)),
            patch.object(engine, "_run_gauntlet_evaluation", new=AsyncMock(return_value=good_eval)),
            patch.object(engine, "_get_heuristic_elo", new=AsyncMock(return_value=1400.0)),
            patch.object(engine, "_execute_promotion", new=AsyncMock(return_value=None)),
        ):
            res = await engine.evaluate_and_promote(
                model_path="models/missing.pth",
                board_type="hex8",
                num_players=2,
            )

        assert res.approved is False
        assert res.promoted_path is None
        assert "MODEL_AUTO_PROMOTED" not in emitted

    @pytest.mark.asyncio
    async def test_execute_promotion_atomic_replace_and_same_file_safety(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """_execute_promotion must copy atomically via os.replace and handle source == canonical dest."""
        monkeypatch.chdir(tmp_path)
        src = tmp_path / "candidate.pth"
        src.write_bytes(b"weights-v1")

        engine = AutoPromotionEngine()
        replace_calls: list[tuple[Path, Path]] = []
        real_replace = __import__("os").replace

        def spy_replace(a, b):
            replace_calls.append((Path(a), Path(b)))
            return real_replace(a, b)

        with patch("app.training.auto_promotion.os.replace", side_effect=spy_replace):
            promoted = await engine._execute_promotion(
                model_path=str(src),
                board_type="hex8",
                num_players=2,
                sync_to_cluster=False,
            )

        assert promoted is not None
        dest = Path(promoted)
        assert dest.exists()
        assert dest.read_bytes() == b"weights-v1"
        assert len(replace_calls) == 1
        assert replace_calls[0][1].resolve() == dest.resolve()

        # Promoting the canonical file in-place must NOT fail with SameFileError
        same_promoted = await engine._execute_promotion(
            model_path=str(dest),
            board_type="hex8",
            num_players=2,
            sync_to_cluster=False,
        )
        assert same_promoted is not None
        assert Path(same_promoted).read_bytes() == b"weights-v1"

    @pytest.mark.asyncio
    async def test_run_gauntlet_fallback_clamps_wins_and_preserves_odd_total(self) -> None:
        """Aggregate fallback with 100% win rate must clamp wins <= games and keep win_rate <= 1.0."""
        engine = AutoPromotionEngine()

        fake_gauntlet = SimpleNamespace(
            BaselineOpponent=SimpleNamespace(RANDOM="random", HEURISTIC="heuristic"),
            run_baseline_gauntlet=MagicMock(
                return_value=SimpleNamespace(total_games=21, total_wins=21, estimated_elo=1550.0)
            ),
        )
        engine._gauntlet_module = fake_gauntlet

        res = await engine._run_gauntlet_evaluation("m.pth", "hex8", 2, games=10)
        assert res.games_vs_random + res.games_vs_heuristic == 21
        assert res.wins_vs_random <= res.games_vs_random
        assert res.wins_vs_heuristic <= res.games_vs_heuristic
        assert 0.0 <= res.win_rate_vs_random <= 1.0
        assert 0.0 <= res.win_rate_vs_heuristic <= 1.0
        assert all(math.isfinite(x) for x in res.wilson_ci_random)
        assert all(math.isfinite(x) for x in res.wilson_ci_heuristic)

    @pytest.mark.asyncio
    async def test_run_gauntlet_partial_opponent_results_and_zero_elo(self) -> None:
        """Partial opponent_results must not be clobbered by fallback, and estimated_elo=0.0 must be preserved."""
        engine = AutoPromotionEngine()

        raw = SimpleNamespace(
            opponent_results={"heuristic": {"games": 20, "wins": 14}},
            total_games=20,
            total_wins=14,
            estimated_elo=0.0,
        )
        fake_gauntlet = SimpleNamespace(
            BaselineOpponent=SimpleNamespace(RANDOM="random", HEURISTIC="heuristic"),
            run_baseline_gauntlet=MagicMock(return_value=raw),
        )
        engine._gauntlet_module = fake_gauntlet

        res = await engine._run_gauntlet_evaluation("m.pth", "hex8", 2, games=20)
        assert res.games_vs_heuristic == 20
        assert res.wins_vs_heuristic == 14
        assert res.games_vs_random == 0
        assert res.estimated_elo == 0.0

    @pytest.mark.asyncio
    async def test_get_heuristic_elo_calls_sync_elo_service_with_three_args(self) -> None:
        """_get_heuristic_elo must invoke synchronous EloService.get_rating(id, board_type, num_players)."""
        engine = AutoPromotionEngine()
        mock_service = MagicMock()
        mock_service.get_rating.return_value = SimpleNamespace(rating=1345.0)

        with patch("app.training.elo_service.get_elo_service", return_value=mock_service):
            elo = await engine._get_heuristic_elo("hex8", 2)

        assert elo == pytest.approx(1345.0)
        mock_service.get_rating.assert_called_once_with("heuristic:hex8_2p", "hex8", 2)

    def test_auto_promotion_criteria_validates_wilson_confidence(self) -> None:
        """AutoPromotionCriteria must reject invalid wilson_confidence outside (0, 1)."""
        with pytest.raises(ValueError, match="wilson_confidence"):
            AutoPromotionCriteria(wilson_confidence=0.0)
        with pytest.raises(ValueError, match="wilson_confidence"):
            AutoPromotionCriteria(wilson_confidence=1.0)
        with pytest.raises(ValueError, match="wilson_confidence"):
            AutoPromotionCriteria(wilson_confidence=float("nan"))
