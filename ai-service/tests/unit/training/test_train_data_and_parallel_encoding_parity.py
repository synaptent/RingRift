"""Regression tests for app/training/train_data.py and app/training/parallel_encoding.py."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from app.models import BoardType
from app.training.parallel_encoding import (
    EncodedSample,
    GameEncodingResult,
    ParallelEncoder,
    _compute_multi_player_values,
    _encode_single_game,
    _value_from_final_ranking,
    samples_to_arrays,
)
from app.training.train_data import (
    DataLoaderConfig,
    _try_import_dataset,
    _try_import_distributed,
    _try_import_safe_npz,
    _try_import_streaming_loader,
    _try_import_weighted_dataset,
    _try_import_weighted_streaming_loader,
    create_memory_loaders,
    extract_dataset_metadata,
    get_num_loader_workers,
    get_sample_count,
    load_quality_weights,
)

# =============================================================================
# train_data.py tests
# =============================================================================


class TestTrainDataLiveBugs:
    """Tests for broken lazy imports, NPZ metadata/count/weights, validation, and sampler safety."""

    def test_lazy_imports_resolve_canonical_modules(self) -> None:
        """All 6 lazy import helpers must resolve real canonical modules instead of returning None."""
        assert _try_import_streaming_loader() is not None
        assert _try_import_weighted_streaming_loader() is not None
        assert _try_import_dataset() is not None
        assert _try_import_weighted_dataset() is not None
        assert _try_import_safe_npz() is not None
        sampler_fn, rank_fn, world_fn = _try_import_distributed()
        assert sampler_fn is not None
        assert rank_fn is not None
        assert world_fn is not None

    def test_extract_dataset_metadata_and_sample_count_work_without_mocking(
        self, tmp_path: Path
    ) -> None:
        """Real NPZ metadata extraction and sample counting must work out-of-the-box."""
        npz_path = tmp_path / "sample.npz"
        np.savez(
            npz_path,
            features=np.zeros((12, 64, 9, 9), dtype=np.float32),
            globals=np.zeros((12, 20), dtype=np.float32),
            history_length=np.asarray(3),
            feature_version=np.asarray(2),
            encoder_type=np.asarray("hex_v3"),
            board_type=np.asarray("hex8"),
        )

        assert get_sample_count(str(npz_path)) == 12
        meta = extract_dataset_metadata(str(npz_path))
        assert meta.in_channels == 64
        assert meta.globals_dim == 20
        assert meta.history_length == 3
        assert meta.feature_version == 2
        assert meta.encoder_type == "hex_v3"
        assert meta.board_type == "hex8"

    def test_load_quality_weights_sanitizes_nan_and_negative_scores(
        self, tmp_path: Path
    ) -> None:
        """NaN/Inf/negative quality scores must be clamped to 0.0 instead of poisoning sampler weights."""
        npz_path = tmp_path / "quality.npz"
        np.savez(
            npz_path,
            quality_score=np.array([0.8, float("nan"), -0.5, float("inf"), 0.4], dtype=np.float32),
        )

        weights = load_quality_weights(str(npz_path), min_quality_score=0.0)
        assert weights is not None
        assert np.all(np.isfinite(weights))
        assert np.all(weights >= 0.0)
        np.testing.assert_allclose(weights, [0.8, 0.0, 0.0, 0.0, 0.4], atol=1e-6)

    def test_create_memory_loaders_handles_all_zero_or_nan_weights_and_mismatched_len(
        self,
    ) -> None:
        """All-zero/NaN weights must not crash WeightedRandomSampler; mismatched weight lengths must be handled safely."""

        class TinyDataset(Dataset):
            def __init__(self, *args, **kwargs):
                self._n = 10

            def __len__(self) -> int:
                return self._n

            def __getitem__(self, idx: int):
                return torch.zeros(2), torch.zeros(2), torch.tensor(0.0), torch.zeros(4)

        cfg = DataLoaderConfig(batch_size=4, val_split=0.2, seed=42)
        all_zero_q = np.zeros(10, dtype=np.float32)

        with patch("app.training.train_data._try_import_dataset", return_value=TinyDataset):
            train_loader, val_loader, _, train_size, val_size, _ = create_memory_loaders(
                data_path="dummy.npz",
                config=cfg,
                board_type=BoardType.SQUARE8,
                quality_weights=all_zero_q,
            )
            assert train_size == 8
            assert val_size == 2
            # Iterating train_loader must succeed without multinomial RuntimeError
            batches = list(train_loader)
            assert len(batches) > 0
            assert len(list(val_loader)) > 0

        # Deterministic split for identical seeds
        with patch("app.training.train_data._try_import_dataset", return_value=TinyDataset):
            l1, _, _, _, _, _ = create_memory_loaders(
                data_path="dummy.npz", config=cfg, board_type=BoardType.SQUARE8
            )
            l2, _, _, _, _, _ = create_memory_loaders(
                data_path="dummy.npz", config=cfg, board_type=BoardType.SQUARE8
            )
            assert list(l1.dataset.indices) == list(l2.dataset.indices)

    def test_get_num_loader_workers_handles_invalid_env_var_gracefully(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-integer or negative RINGRIFT_DATALOADER_WORKERS must not crash or return < 0."""
        monkeypatch.setenv("RINGRIFT_DATALOADER_WORKERS", "not_a_number")
        assert get_num_loader_workers(use_streaming=False) >= 0

        monkeypatch.setenv("RINGRIFT_DATALOADER_WORKERS", "-3")
        assert get_num_loader_workers(use_streaming=False) >= 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"batch_size": 0},
            {"batch_size": -8},
            {"val_split": -0.1},
            {"val_split": 1.0},
            {"val_split": float("nan")},
            {"num_workers": -1},
            {"min_quality_score": float("nan")},
            {"policy_size": 0},
        ],
    )
    def test_dataloader_config_validates_bounds(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            DataLoaderConfig(**kwargs)  # type: ignore[arg-type]


# =============================================================================
# parallel_encoding.py tests
# =============================================================================


class TestParallelEncodingLiveBugs:
    """Tests for partial-replay sample preservation, winner ranking parity, 2p winner validation, heuristics, and config."""

    def test_encode_games_batch_preserves_partial_replay_samples(self) -> None:
        """Partial games with both samples AND error='partial:...' must keep their samples."""
        sample = EncodedSample(
            features=np.zeros((10, 8, 8), dtype=np.float32),
            globals=np.zeros(20, dtype=np.float32),
            value=1.0,
            values_mp=np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float32),
            policy_index=5,
            move_number=0,
            total_moves=10,
            phase="movement",
            perspective=1,
            num_players=2,
            game_id="g1",
        )
        partial_result = GameEncodingResult(
            game_id="g1",
            samples=[sample],
            error="partial:5/10",
        )

        fake_executor = MagicMock()
        fake_executor.map.return_value = [partial_result]

        enc = ParallelEncoder(board_type=BoardType.HEX8, num_workers=1)
        enc._executor = fake_executor
        samples, errors = enc.encode_games_batch(
            [{"game_id": "g1"}], num_players=2, show_progress=False
        )

        assert len(samples) == 1
        assert samples[0] is sample
        assert len(errors) == 1

    def test_winner_always_ranks_first_in_mp_and_scalar_values(self) -> None:
        """Actual game winner must ALWAYS get +1.0 even if another player has more eliminated_rings/territory."""
        # Player 2 WON (e.g. via territory/LPS), while Player 1 has more eliminated_rings
        p1 = SimpleNamespace(player_number=1, eliminated_rings=5, territory_spaces=2)
        p2 = SimpleNamespace(player_number=2, eliminated_rings=1, territory_spaces=8)

        # 2-player case
        state_2p = SimpleNamespace(winner=2, players=[p1, p2])
        mp_2p = _compute_multi_player_values(state_2p, num_players=2)
        assert mp_2p[1] == pytest.approx(1.0)
        assert mp_2p[0] == pytest.approx(-1.0)
        assert _value_from_final_ranking(state_2p, perspective=2, num_players=2) == pytest.approx(1.0)
        assert _value_from_final_ranking(state_2p, perspective=1, num_players=2) == pytest.approx(-1.0)

        # 3-player case: player 2 is winner; players 1 and 3 tied in non-winner metrics if equal
        p1_tie = SimpleNamespace(player_number=1, eliminated_rings=4, territory_spaces=2)
        p2_win = SimpleNamespace(player_number=2, eliminated_rings=0, territory_spaces=1)
        p3_tie = SimpleNamespace(player_number=3, eliminated_rings=4, territory_spaces=2)
        state_3p = SimpleNamespace(winner=2, players=[p1_tie, p2_win, p3_tie])

        mp_3p = _compute_multi_player_values(state_3p, num_players=3)
        assert mp_3p[1] == pytest.approx(1.0)
        # Tied non-winners (P1 and P3) get equal averaged value (-0.5), no seat-1 bias
        assert mp_3p[0] == pytest.approx(mp_3p[2])
        assert _value_from_final_ranking(state_3p, perspective=2, num_players=3) == pytest.approx(1.0)
        assert _value_from_final_ranking(state_3p, perspective=1, num_players=3) == pytest.approx(mp_3p[0])
        assert _value_from_final_ranking(state_3p, perspective=3, num_players=3) == pytest.approx(mp_3p[2])

    def test_encode_single_game_rejects_invalid_winner_for_2p_games(self) -> None:
        """Invalid winner (0, 3, 'bad') must be rejected for 2p games too, not only num_players > 2."""
        initial_state = SimpleNamespace(
            board=SimpleNamespace(size=8),
            current_player=1,
            current_phase=SimpleNamespace(value="ring_placement"),
            model_copy=lambda update: SimpleNamespace(
                board=SimpleNamespace(size=8),
                players=[SimpleNamespace(player_number=1, eliminated_rings=0, territory_spaces=0)],
                **update,
            ),
        )
        res = _encode_single_game(
            game_data={
                "game_id": "bad_2p",
                "initial_state": initial_state,
                "moves": [],
                "winner": 3,  # Out of range for 2p!
            },
            board_type_str="square8",
            num_players=2,
            encoder_version="v2",
            feature_version=2,
            history_length=3,
            sample_every=1,
            use_board_aware_encoding=True,
        )
        assert res.samples == []
        assert res.error is not None or res.samples == []

        # Also test with 1 real sample where invalid winner=3 would otherwise produce value=-1 for everyone
        fake_encoder = MagicMock()
        fake_encoder._extract_features.return_value = (
            np.zeros((14, 8, 8), dtype=np.float32),
            np.zeros(20, dtype=np.float32),
        )
        move = SimpleNamespace(type=None)
        with (
            patch("app.training.parallel_encoding._get_neural_net_encoder", return_value=fake_encoder),
            patch("app.ai.neural_net.encode_move_for_board", return_value=5),
            patch("app.game_engine.GameEngine.apply_move", return_value=initial_state),
        ):
            res2 = _encode_single_game(
                game_data={
                    "game_id": "bad_2p_with_move",
                    "initial_state": initial_state,
                    "moves": [move],
                    "winner": 3,
                },
                board_type_str="square8",
                num_players=2,
                encoder_version="v2",
                feature_version=2,
                history_length=0,
                sample_every=1,
                use_board_aware_encoding=True,
            )
            assert res2.samples == []

    def test_samples_to_arrays_keeps_heuristics_even_when_first_sample_has_none(self) -> None:
        """If sample[0].heuristics is None but sample[1].heuristics is present, heuristics must not be dropped."""
        s0 = EncodedSample(
            features=np.zeros((10, 8, 8), dtype=np.float32),
            globals=np.zeros(20, dtype=np.float32),
            value=1.0,
            values_mp=np.zeros(4, dtype=np.float32),
            policy_index=1,
            move_number=0,
            total_moves=2,
            phase="movement",
            perspective=1,
            num_players=2,
            heuristics=None,
        )
        s1 = EncodedSample(
            features=np.zeros((10, 8, 8), dtype=np.float32),
            globals=np.zeros(20, dtype=np.float32),
            value=-1.0,
            values_mp=np.zeros(4, dtype=np.float32),
            policy_index=2,
            move_number=1,
            total_moves=2,
            phase="movement",
            perspective=2,
            num_players=2,
            heuristics=np.ones(21, dtype=np.float32),
        )

        arrays = samples_to_arrays([s0, s1])
        assert "heuristics" in arrays
        assert arrays["heuristics"].shape == (2, 21)
        np.testing.assert_allclose(arrays["heuristics"][0], np.zeros(21, dtype=np.float32))
        np.testing.assert_allclose(arrays["heuristics"][1], np.ones(21, dtype=np.float32))

    def test_parallel_encoder_validates_init_and_chunk_size_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Invalid sample_every/history_length/num_workers must fail fast; bad chunk size env must fallback safely."""
        for bad_kwargs in (
            {"sample_every": 0},
            {"sample_every": -1},
            {"history_length": -1},
            {"num_workers": 0},
        ):
            with pytest.raises(ValueError):
                ParallelEncoder(board_type=BoardType.SQUARE8, **bad_kwargs)  # type: ignore[arg-type]

        monkeypatch.setenv("RINGRIFT_ENCODING_CHUNK_SIZE", "0")
        enc = ParallelEncoder(board_type=BoardType.SQUARE8, num_workers=1)
        fake_exec = MagicMock()
        fake_exec.map.return_value = [GameEncodingResult(game_id="g1", samples=[])]
        enc._executor = fake_exec
        # Must not crash with ValueError: range() arg 3 must not be zero
        samples, errors = enc.encode_games_batch([{"game_id": "g1"}], num_players=2, show_progress=False)
        assert samples == []
        assert errors == []

        with pytest.raises(ValueError):
            list(enc.encode_games_streaming(iter([]), num_players=2, batch_size=0))
