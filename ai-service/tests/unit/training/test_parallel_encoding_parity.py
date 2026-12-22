"""Regression tests for app/training/parallel_encoding.py."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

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
