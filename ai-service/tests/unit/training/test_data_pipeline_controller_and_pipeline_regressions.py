"""Regression tests for data_pipeline_controller.py and data_pipeline.py."""

from __future__ import annotations

import math
import sqlite3
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from app.training.data_pipeline_controller import (
        DataPipelineController,
        DataSourceConfig,
        DataSourceType,
        PipelineConfig,
        PipelineMode,
        create_pipeline_from_config,
        get_training_data_loader,
    )

from app.models import BoardType
from app.training.data_pipeline import (
    prepare_training_data_pipeline,
    validate_training_data,
)
from app.training.replay_filter import REPLAY_FILTER_VERSION


class TestDataPipelineControllerRegressions:
    def test_hybrid_mode_get_training_batches_does_not_recurse_infinitely(self):
        cfg = PipelineConfig(
            mode=PipelineMode.HYBRID,
            prefetch_count=0,
            enable_quality_filtering=False,
        )
        ctrl = DataPipelineController(config=cfg)
        fake_loader = [("x1", "y1"), ("x2", "y2")]
        with patch.object(ctrl, "_get_batch_loader", return_value=fake_loader):
            batches = list(ctrl.get_training_batches(max_batches=2))
        assert batches == [("x1", "y1"), ("x2", "y2")]

    def test_max_batches_zero_or_negative_yields_nothing(self):
        cfg = PipelineConfig(
            mode=PipelineMode.BATCH,
            prefetch_count=0,
            enable_quality_filtering=False,
        )
        ctrl = DataPipelineController(config=cfg)
        fake_loader = [("x1", "y1"), ("x2", "y2")]
        with patch.object(ctrl, "_get_batch_loader", return_value=fake_loader):
            assert list(ctrl.get_training_batches(max_batches=0)) == []
            assert list(ctrl.get_training_batches(max_batches=-3)) == []

    def test_get_sample_count_closes_sqlite_connection(self, tmp_path):
        db_path = tmp_path / "games.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE games (game_id TEXT, status TEXT)")
        conn.execute("INSERT INTO games VALUES ('g1', 'completed')")
        conn.execute("INSERT INTO games VALUES ('g2', 'completed')")
        conn.commit()
        conn.close()

        closed = {"count": 0}
        real_connect = sqlite3.connect

        class TrackingConn:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

            def cursor(self):
                return self._inner.cursor()

            def close(self):
                closed["count"] += 1
                return self._inner.close()

        cfg = PipelineConfig(enable_quality_filtering=False)
        ctrl = DataPipelineController(db_paths=[str(db_path)], config=cfg)
        with patch("sqlite3.connect", side_effect=lambda *a, **kw: TrackingConn(real_connect(*a, **kw))):
            assert ctrl.get_sample_count() == 2
        assert closed["count"] == 1

    def test_get_high_quality_game_ids_preserves_explicit_zero_thresholds(self):
        cfg = PipelineConfig(
            enable_quality_filtering=False,
            min_quality_score=0.7,
            min_elo_threshold=1600.0,
            prefer_high_elo_games=True,
        )
        ctrl = DataPipelineController(config=cfg)
        manifest = MagicMock()
        manifest.get_high_quality_games.return_value = [
            SimpleNamespace(game_id="g0", avg_player_elo=0.0),
            SimpleNamespace(game_id="g1", avg_player_elo=500.0),
        ]
        ctrl._manifest = manifest

        ids = ctrl.get_high_quality_game_ids(min_quality=0.0, min_elo=0.0, limit=10)
        assert ids == ["g0", "g1"]
        _, kwargs = manifest.get_high_quality_games.call_args
        assert kwargs["min_quality_score"] == 0.0

    def test_get_quality_weights_handles_duplicate_ids_and_nan_scores(self):
        cfg = PipelineConfig(enable_quality_filtering=False, quality_weighted_sampling=True)
        ctrl = DataPipelineController(config=cfg)

        # Uniform branch with duplicates must still sum to 1.0
        uniform = ctrl.get_quality_weights(["g1", "g1", "g2"])
        assert set(uniform.keys()) == {"g1", "g2"}
        assert sum(uniform.values()) == pytest.approx(1.0)

        # Weighted branch with duplicates and NaN quality score must sum to 1.0 and be finite
        ctrl._quality_lookup = {"g1": float("nan"), "g2": 0.9}
        weighted = ctrl.get_quality_weights(["g1", "g1", "g2"])
        assert set(weighted.keys()) == {"g1", "g2"}
        assert all(math.isfinite(w) and w > 0 for w in weighted.values())
        assert sum(weighted.values()) == pytest.approx(1.0)

    def test_data_source_update_quality_guards_non_finite_and_alpha_bounds(self):
        src = DataSourceConfig(
            source_type=DataSourceType.DATABASE,
            path="/tmp/a.db",
            avg_quality_score=0.6,
        )
        src.update_quality(float("nan"), alpha=0.5)
        assert src.avg_quality_score == pytest.approx(0.6)
        assert src.total_games_used == 0

        src.update_quality(1.0, alpha=5.0)  # clamped to 1.0
        assert src.avg_quality_score == pytest.approx(1.0)
        assert src.total_games_used == 1

    def test_close_partial_init_and_factory_rejects_dunder_overrides(self, tmp_path):
        uninit = object.__new__(DataPipelineController)
        uninit.close()  # Must not raise AttributeError

        yaml_file = tmp_path / "empty.yaml"
        yaml_file.write_text("# empty yaml\n", encoding="utf-8")
        ctrl = create_pipeline_from_config(
            str(yaml_file),
            batch_size=64,
            __doc__="injected",
            enable_quality_filtering=False,
        )
        assert ctrl.config.batch_size == 64
        assert ctrl.config.__doc__ != "injected"
        ctrl.close()

        loader = get_training_data_loader(
            [],
            batch_size=32,
            __doc__="injected",
            enable_quality_filtering=False,
        )
        assert loader.config.batch_size == 32
        assert loader.config.__doc__ != "injected"
        loader.close()


class TestDataPipelineRegressions:
    def test_validate_training_data_closes_npz_handle_on_success_and_error(self, tmp_path):
        npz_path = tmp_path / "valid.npz"
        np.savez(
            npz_path,
            features=np.zeros((100, 4, 4, 4), dtype=np.float32),
            values=np.zeros((100,), dtype=np.float32),
            board_type="hex8",
        )
        closed_handles = {"count": 0}
        real_load = np.load

        def tracking_load(*args, **kwargs):
            handle = real_load(*args, **kwargs)
            orig_close = handle.close

            def wrapped_close():
                closed_handles["count"] += 1
                return orig_close()

            handle.close = wrapped_close
            return handle

        with patch("app.training.data_pipeline.np.load", side_effect=tracking_load):
            validate_training_data(npz_path, "hex8", 2)
        assert closed_handles["count"] >= 1

        # Also must close handle when validation raises ValueError (board_type mismatch)
        closed_handles["count"] = 0
        with (
            patch("app.training.data_pipeline.np.load", side_effect=tracking_load),
            pytest.raises(ValueError, match="Board type mismatch"),
        ):
            validate_training_data(npz_path, "square8", 2)
        assert closed_handles["count"] >= 1

    def test_v5_heavy_large_enables_return_heuristics_in_non_streaming_dataset(self, tmp_path):
        npz_path = tmp_path / "train.npz"
        np.savez(
            npz_path,
            features=np.zeros((10, 64, 9, 9), dtype=np.float32),
            globals=np.zeros((10, 20), dtype=np.float32),
            values=np.zeros((10,), dtype=np.float32),
        )
        cfg = SimpleNamespace(
            board_type=BoardType.HEX8,
            num_players=2,
            batch_size=4,
            seed=42,
            history_length=3,
            allow_empty_policies=True,
            val_split_by_game=False,
            per_game_value_weighting=False,
            policy_weight=1.0,
        )

        class DummyDataset(torch.utils.data.Dataset):
            has_multi_player_values = False
            has_policy = True
            spatial_shape = (9, 9)

            def __init__(self, *args, **kwargs):
                self.kwargs = kwargs

            def __len__(self):
                return 10

            def __getitem__(self, idx):
                return torch.zeros(1), torch.zeros(1)

        created: list[DummyDataset] = []

        def fake_ds(*args, **kwargs):
            ds = DummyDataset(*args, **kwargs)
            created.append(ds)
            return ds

        with patch("app.training.data_pipeline.RingRiftDataset", side_effect=fake_ds):
            ctx = prepare_training_data_pipeline(
                config=cfg,
                data_path=str(npz_path),
                data_path_str=str(npz_path),
                data_dir=None,
                augment_hex_symmetry=False,
                use_streaming=False,
                sampling_weights="uniform",
                multi_player=False,
                enable_elo_weighting=False,
                min_quality_score=0.0,
                discover_synced_data=False,
                distributed=False,
                is_main=True,
                policy_size=100,
                use_hex_model=True,
                use_hex_v3=True,
                model_version="v5-heavy-large",
                config_feature_version=1,
                auto_streaming_threshold_bytes=10**12,
                has_data_catalog=False,
                get_data_catalog=None,
            )

        assert ctx is not None
        assert len(created) == 1
        assert created[0].kwargs["return_heuristics"] is True
        assert ctx.total_samples == 10
        assert ctx.num_games is None  # the file doesn't name its games

    def test_all_zero_quality_weights_avoids_nan_report_and_sampler_crash(self, tmp_path):
        npz_path = tmp_path / "low_q.npz"
        np.savez(
            npz_path,
            features=np.zeros((10, 56, 8, 8), dtype=np.float32),
            globals=np.zeros((10, 20), dtype=np.float32),
            values=np.zeros((10,), dtype=np.float32),
            quality_score=np.full((10,), 0.1, dtype=np.float32),
        )
        cfg = SimpleNamespace(
            board_type=BoardType.SQUARE8,
            num_players=2,
            batch_size=4,
            seed=42,
            history_length=3,
            allow_empty_policies=True,
            val_split_by_game=False,
            per_game_value_weighting=False,
            policy_weight=1.0,
        )

        class DummyDataset(torch.utils.data.Dataset):
            has_multi_player_values = False
            has_policy = True
            spatial_shape = (8, 8)

            def __init__(self, *args, **kwargs):
                pass

            def __len__(self):
                return 10

            def __getitem__(self, idx):
                return torch.zeros(1), torch.zeros(1)

        mock_optimizer = MagicMock()
        with (
            patch("app.training.data_pipeline.RingRiftDataset", side_effect=DummyDataset),
            patch(
                "app.training.improvement_optimizer.get_improvement_optimizer",
                return_value=mock_optimizer,
            ),
        ):
            ctx = prepare_training_data_pipeline(
                config=cfg,
                data_path=str(npz_path),
                data_path_str=str(npz_path),
                data_dir=None,
                augment_hex_symmetry=False,
                use_streaming=False,
                sampling_weights="uniform",
                multi_player=False,
                enable_elo_weighting=False,
                min_quality_score=0.9,  # Filters ALL samples to weight 0.0
                discover_synced_data=False,
                distributed=False,
                is_main=True,
                policy_size=100,
                use_hex_model=False,
                use_hex_v3=False,
                model_version="v2",
                config_feature_version=1,
                auto_streaming_threshold_bytes=10**12,
                has_data_catalog=False,
                get_data_catalog=None,
            )

        assert ctx is not None
        assert ctx.train_loader is not None
        # Must not have sent NaN to ImprovementOptimizer
        for call in mock_optimizer.record_data_quality.call_args_list:
            assert math.isfinite(call.kwargs["data_quality_score"])
        # Iterating train_loader must NOT crash WeightedRandomSampler with sum<=0 RuntimeError
        batches = list(ctx.train_loader)
        assert len(batches) > 0

    def test_streaming_board_type_meta_trims_whitespace(self, tmp_path):
        npz_path = tmp_path / "ws_bt.npz"
        np.savez(
            npz_path,
            features=np.zeros((10, 40, 9, 9), dtype=np.float32),
            globals=np.zeros((10, 20), dtype=np.float32),
            values=np.zeros((10,), dtype=np.float32),
            board_type=np.array("  hex8  "),
            replay_filter_version=np.array(REPLAY_FILTER_VERSION),
            history_length=np.array(3),
            feature_version=np.array(1),
        )
        cfg = SimpleNamespace(
            board_type=BoardType.HEX8,
            num_players=2,
            batch_size=4,
            seed=42,
            history_length=3,
            allow_empty_policies=True,
            val_split_by_game=False,
            per_game_value_weighting=False,
            policy_weight=1.0,
        )

        class FakeStreamLoader:
            total_samples = 10
            holdout_by_game = False
            has_multi_player_values = False
            has_policy = True

            def __init__(self, *args, **kwargs):
                pass

        with (
            patch("app.training.data_pipeline.get_sample_count", return_value=10),
            patch("app.training.data_pipeline.StreamingDataLoader", side_effect=FakeStreamLoader),
        ):
            ctx = prepare_training_data_pipeline(
                config=cfg,
                data_path=str(npz_path),
                data_path_str=str(npz_path),
                data_dir=None,
                augment_hex_symmetry=False,
                use_streaming=True,
                sampling_weights="uniform",
                multi_player=False,
                enable_elo_weighting=False,
                min_quality_score=0.0,
                discover_synced_data=False,
                distributed=False,
                is_main=True,
                policy_size=100,
                use_hex_model=True,
                use_hex_v3=False,
                model_version="v2",
                config_feature_version=1,
                auto_streaming_threshold_bytes=10**12,
                has_data_catalog=False,
                get_data_catalog=None,
            )
        assert ctx is not None
        assert ctx.use_streaming is True

    def test_distributed_dataloader_workers_handles_invalid_or_negative_env(
        self, tmp_path, monkeypatch
    ):
        npz_path = tmp_path / "dist.npz"
        np.savez(
            npz_path,
            features=np.zeros((10, 56, 8, 8), dtype=np.float32),
            globals=np.zeros((10, 20), dtype=np.float32),
            values=np.zeros((10,), dtype=np.float32),
        )
        cfg = SimpleNamespace(
            board_type=BoardType.SQUARE8,
            num_players=2,
            batch_size=4,
            seed=42,
            history_length=3,
            allow_empty_policies=True,
            val_split_by_game=False,
            per_game_value_weighting=False,
            policy_weight=1.0,
        )

        class DummyDataset(torch.utils.data.Dataset):
            has_multi_player_values = False
            has_policy = True
            spatial_shape = (8, 8)

            def __init__(self, *args, **kwargs):
                pass

            def __len__(self):
                return 10

            def __getitem__(self, idx):
                return torch.zeros(1), torch.zeros(1)

        for bad_val in ("-3", "not_an_int"):
            monkeypatch.setenv("RINGRIFT_DATALOADER_WORKERS", bad_val)
            with (
                patch("app.training.data_pipeline.RingRiftDataset", side_effect=DummyDataset),
                patch("app.training.data_pipeline.get_distributed_sampler", return_value=None),
            ):
                ctx = prepare_training_data_pipeline(
                    config=cfg,
                    data_path=str(npz_path),
                    data_path_str=str(npz_path),
                    data_dir=None,
                    augment_hex_symmetry=False,
                    use_streaming=False,
                    sampling_weights="uniform",
                    multi_player=False,
                    enable_elo_weighting=False,
                    min_quality_score=0.0,
                    discover_synced_data=False,
                    distributed=True,
                    is_main=True,
                    policy_size=100,
                    use_hex_model=False,
                    use_hex_v3=False,
                    model_version="v2",
                    config_feature_version=1,
                    auto_streaming_threshold_bytes=10**12,
                    has_data_catalog=False,
                    get_data_catalog=None,
                )
            assert ctx is not None
            assert ctx.train_loader is not None
            assert ctx.train_loader.num_workers == 0
