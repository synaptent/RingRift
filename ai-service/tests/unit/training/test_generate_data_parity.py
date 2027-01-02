"""Regression tests for app/training/generate_data.py correctness, parity, and safety."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.ai.neural_net import INVALID_MOVE_INDEX
from app.models import BoardType, GamePhase, GameStatus, Move, MoveType, Position
from app.training.generate_data import (
    DataQualityTracker,
    _assert_db_is_canonical_if_summary_exists,
    _parse_args,
    calculate_multi_player_outcome,
    extract_mcts_visit_distribution,
    generate_dataset,
    generate_dataset_gpu_parallel,
)
from scripts.generate_final_ranking_cases import build_position


def _make_mock_state(
    winner: int | None = 1,
    collapsed: dict[str, int] | None = None,
    eliminated: dict[str, int] | None = None,
    markers: dict[str, MagicMock] | None = None,
) -> MagicMock:
    state = MagicMock()
    state.winner = winner
    state.board.collapsed_spaces = collapsed or {}
    state.board.eliminated_rings = eliminated or {}
    state.board.markers = markers or {}
    return state


# =============================================================================
# 1. DataQualityTracker summary schema parity
# =============================================================================


class TestDataQualityTrackerSchema:
    """Empty and non-empty summaries must expose identical keys."""

    def test_empty_summary_includes_std_unique_positions(self) -> None:
        tracker = DataQualityTracker()
        summary = tracker.get_summary()

        assert "std_unique_positions" in summary
        assert summary["std_unique_positions"] == 0.0


# =============================================================================
# 2. extract_mcts_visit_distribution NaN/negative/duplicate handling
# =============================================================================


class TestExtractMCTSVisitDistributionEdgeCases:
    """MCTS visit extraction must filter NaN/Inf/negative probs and merge duplicate indices."""

    def test_filters_nan_inf_and_negative_probabilities(self) -> None:
        moves = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]
        ai = MagicMock()
        ai.get_visit_distribution.return_value = (
            moves,
            [float("nan"), float("inf"), -0.5, 0.25],
        )
        encode_map = dict(zip(moves, [10, 20, 30, 40], strict=True))
        encoder = MagicMock()
        encoder.encode_move.side_effect = lambda move, _board: encode_map[move]
        state = MagicMock()

        p_indices, p_values = extract_mcts_visit_distribution(
            ai, state, encoder=encoder, use_board_aware_encoding=False
        )

        assert list(p_indices) == [40]
        assert np.all(np.isfinite(p_values))
        assert p_values[0] == pytest.approx(1.0)

    def test_all_zero_or_invalid_probs_returns_empty_arrays(self) -> None:
        moves = [MagicMock(), MagicMock()]
        ai = MagicMock()
        ai.get_visit_distribution.return_value = (moves, [0.0, float("nan")])
        encoder = MagicMock()
        encoder.encode_move.side_effect = [10, 20]
        state = MagicMock()

        p_indices, p_values = extract_mcts_visit_distribution(
            ai, state, encoder=encoder, use_board_aware_encoding=False
        )

        assert p_indices.size == 0
        assert p_values.size == 0

    def test_merges_duplicate_policy_indices(self) -> None:
        moves = [MagicMock(), MagicMock(), MagicMock()]
        ai = MagicMock()
        ai.get_visit_distribution.return_value = (moves, [0.2, 0.3, 0.5])
        encoder = MagicMock()
        encoder.encode_move.side_effect = [10, 10, 20]
        state = MagicMock()

        p_indices, p_values = extract_mcts_visit_distribution(
            ai, state, encoder=encoder, use_board_aware_encoding=False
        )

        assert list(p_indices) == [10, 20]
        assert p_values[0] == pytest.approx(0.5)
        assert p_values[1] == pytest.approx(0.5)


# =============================================================================
# 3. calculate_multi_player_outcome draws, ties, and bounds
# =============================================================================


class TestCalculateMultiPlayerOutcomeParity:
    """Graded outcomes must respect draws, ties, and player/depth bounds."""

    def test_graded_draw_returns_all_zeros_not_seat_bias(self) -> None:
        state = _make_mock_state(winner=None)

        result = calculate_multi_player_outcome(
            state, num_players=3, depth=0, max_players=4, graded=True
        )

        assert np.all(result == 0.0)

    def test_graded_tied_non_winners_receive_equal_values(self) -> None:
        # Player 1 won; Players 2 and 3 have identical board metrics (0 territory/markers/elim).
        state = build_position(1, [(0, 0), (0, 0), (0, 0)])

        result = calculate_multi_player_outcome(
            state, num_players=3, depth=5, max_players=4, graded=True
        )

        assert result[0] > 0.0
        assert result[1] == pytest.approx(result[2])

    @pytest.mark.parametrize(
        ("num_players", "max_players", "depth"),
        [
            (4, 2, 0),
            (1, 4, 0),
            (2, 4, -1),
        ],
    )
    def test_invalid_bounds_raise_value_error(
        self, num_players: int, max_players: int, depth: int
    ) -> None:
        state = _make_mock_state(winner=1)
        with pytest.raises(ValueError):
            calculate_multi_player_outcome(
                state,
                num_players=num_players,
                depth=depth,
                max_players=max_players,
                graded=False,
            )


# =============================================================================
# 4. generate_dataset buffer truncation, empty append, FD safety, TT renorm, validation
# =============================================================================


class TestGenerateDatasetIntegrity:
    """Tests for buffer truncation alignment, empty append preservation, FD cleanup, and validation."""

    def test_buffer_truncation_slices_metadata_and_mp_arrays(self, tmp_path: Path) -> None:
        """Exceeding MAX_BUFFER_SIZE must truncate metadata and values_mp to match values length."""
        out_path = tmp_path / "dataset.npz"
        n_existing = 50002
        np.savez_compressed(
            out_path,
            features=np.zeros((n_existing, 1, 2, 2), dtype=np.float32),
            globals=np.zeros((n_existing, 4), dtype=np.float32),
            values=np.ones((n_existing,), dtype=np.float32),
            policy_indices=np.array(
                [np.array([0], dtype=np.int32) for _ in range(n_existing)],
                dtype=object,
            ),
            policy_values=np.array(
                [np.array([1.0], dtype=np.float32) for _ in range(n_existing)],
                dtype=object,
            ),
            move_numbers=np.arange(1, n_existing + 1, dtype=np.int32),
            total_game_moves=np.full((n_existing,), 10, dtype=np.int32),
            phases=np.array(["movement"] * n_existing, dtype=object),
            engines=np.array(["descent"] * n_existing, dtype=object),
            values_mp=np.zeros((n_existing, 4), dtype=np.float32),
            num_players=np.full((n_existing,), 2, dtype=np.int32),
        )

        # Generate 0 new games (or mock 1 tiny sample) against existing oversized file:
        # Mock 1 game with 1 move so both concatenation AND truncation paths execute.
        fake_state = MagicMock()
        fake_state.game_status = GameStatus.ACTIVE
        fake_state.current_player = 1
        fake_state.current_phase = GamePhase.MOVEMENT
        fake_state.winner = 1
        fake_state.zobrist_hash = 123
        fake_state.board.type = BoardType.SQUARE8
        fake_state.board.collapsed_spaces = {}
        fake_state.board.eliminated_rings = {}
        fake_state.board.markers = {}
        fake_state.model_copy.return_value = fake_state

        done_state = MagicMock()
        done_state.game_status = GameStatus.COMPLETED
        done_state.current_player = 1
        done_state.current_phase = GamePhase.MOVEMENT
        done_state.winner = 1
        done_state.zobrist_hash = 456
        done_state.board.type = BoardType.SQUARE8
        done_state.board.collapsed_spaces = {}
        done_state.board.eliminated_rings = {}
        done_state.board.markers = {}

        fake_env = MagicMock()
        fake_env.max_moves = 10
        fake_env.reset.return_value = fake_state
        fake_env.step.return_value = (done_state, 0.0, True, {})

        fake_ai = MagicMock()
        fake_ai.select_move.return_value = Move(
            id="m1",
            type=MoveType.PLACE_RING,
            player=1,
            to=Position(x=0, y=0),
            move_number=1,
        )
        fake_ai.get_search_data.return_value = []
        fake_ai._get_state_key.return_value = "k"
        fake_ai.transposition_table = {}
        fake_ai.neural_net._extract_features.return_value = (
            np.zeros((1, 2, 2), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
        )

        with (
            patch("app.training.generate_data.make_env", return_value=fake_env),
            patch(
                "app.training.generate_data.augment_data",
                side_effect=lambda f, g, pi, pv, *a, **kw: [(f, g, pi, pv)],
            ),
            patch("app.training.generate_data.encode_move_for_board", return_value=7),
            patch("app.training.generate_data.check_disk_space", return_value=True),
        ):
            generate_dataset(
                num_games=1,
                output_file=str(out_path),
                ai1=fake_ai,
                ai2=fake_ai,
                board_type=BoardType.SQUARE8,
                history_length=0,
                multi_player_values=True,
                max_players=4,
            )

        with np.load(out_path, allow_pickle=True) as loaded:
            expected_len = 50000
            assert len(loaded["values"]) == expected_len
            assert len(loaded["features"]) == expected_len
            assert len(loaded["move_numbers"]) == expected_len
            assert len(loaded["total_game_moves"]) == expected_len
            assert len(loaded["phases"]) == expected_len
            assert len(loaded["engines"]) == expected_len
            assert len(loaded["values_mp"]) == expected_len
            assert len(loaded["num_players"]) == expected_len

    def test_empty_new_samples_preserves_existing_npz_on_append(self, tmp_path: Path) -> None:
        """Generating 0 new samples must NOT crash 4D-vs-1D concat and wipe existing NPZ."""
        out_path = tmp_path / "existing.npz"
        np.savez_compressed(
            out_path,
            features=np.ones((3, 2, 2, 2), dtype=np.float32),
            globals=np.ones((3, 4), dtype=np.float32),
            values=np.array([1.0, -1.0, 0.5], dtype=np.float32),
            policy_indices=np.array([np.array([1], dtype=np.int32)] * 3, dtype=object),
            policy_values=np.array([np.array([1.0], dtype=np.float32)] * 3, dtype=object),
        )

        fake_ai = MagicMock()
        fake_env = MagicMock()
        with (
            patch("app.training.generate_data.make_env", return_value=fake_env),
            patch("app.training.generate_data.check_disk_space", return_value=True),
        ):
            generate_dataset(
                num_games=0,
                output_file=str(out_path),
                ai1=fake_ai,
                ai2=fake_ai,
                board_type=BoardType.SQUARE8,
            )

        with np.load(out_path, allow_pickle=True) as loaded:
            assert len(loaded["values"]) == 3
            assert loaded["features"].shape == (3, 2, 2, 2)

    @staticmethod
    def _add_samples(out_path: Path, num_games: int) -> None:
        """Run generate_dataset with a made-up game of one move, so nothing is played."""

        def state(status: GameStatus) -> MagicMock:
            made_up = _make_mock_state()
            made_up.game_status = status
            made_up.current_player = 1
            made_up.current_phase = GamePhase.MOVEMENT
            made_up.zobrist_hash = 123
            made_up.board.type = BoardType.SQUARE8
            made_up.model_copy.return_value = made_up
            return made_up

        env = MagicMock()
        env.max_moves = 10
        env.reset.return_value = state(GameStatus.ACTIVE)
        env.step.return_value = (state(GameStatus.COMPLETED), 0.0, True, {})
        ai = MagicMock()
        ai.select_move.return_value = Move(
            id="m1", type=MoveType.PLACE_RING, player=1, to=Position(x=0, y=0), move_number=1
        )
        ai.get_search_data.return_value = []
        ai._get_state_key.return_value = "k"
        ai.transposition_table = {}
        ai.neural_net._extract_features.return_value = (
            np.zeros((1, 2, 2), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
        )
        with (
            patch("app.training.generate_data.make_env", return_value=env),
            patch(
                "app.training.generate_data.augment_data",
                side_effect=lambda f, g, pi, pv, *a, **kw: [(f, g, pi, pv)],
            ),
            patch("app.training.generate_data.encode_move_for_board", return_value=7),
            patch("app.training.generate_data.check_disk_space", return_value=True),
        ):
            generate_dataset(
                num_games=num_games,
                output_file=str(out_path),
                ai1=ai,
                ai2=ai,
                board_type=BoardType.SQUARE8,
                history_length=0,
            )

    @staticmethod
    def _write_file_that_cannot_be_extended(path: Path, kind: str) -> None:
        if kind == "damaged":
            path.write_bytes(b"not a data file")
        elif kind == "no features":
            np.savez_compressed(path, values=np.ones(3, dtype=np.float32))
        else:  # The metadata fits, the features don't: it fails halfway
            np.savez_compressed(
                path,
                features=np.ones((3, 5, 2, 2), dtype=np.float32),
                globals=np.ones((3, 4), dtype=np.float32),
                values=np.ones(3, dtype=np.float32),
                policy_indices=np.array([np.array([1], dtype=np.int32)] * 3, dtype=object),
                policy_values=np.array([np.array([1.0], dtype=np.float32)] * 3, dtype=object),
                move_numbers=np.ones(3, dtype=np.int32),
                total_game_moves=np.ones(3, dtype=np.int32),
                phases=np.array(["movement"] * 3, dtype=object),
                engines=np.array(["descent"] * 3, dtype=object),
            )

    @pytest.mark.parametrize("kind", ["damaged", "no features", "other shape"])
    def test_a_file_that_cannot_be_extended_is_kept(self, tmp_path: Path, kind: str) -> None:
        out_path = tmp_path / "dataset.npz"
        self._write_file_that_cannot_be_extended(out_path, kind)
        before = out_path.read_bytes()

        self._add_samples(out_path, num_games=1)

        kept = [p for p in tmp_path.iterdir() if p != out_path]
        assert [p.read_bytes() for p in kept] == [before]
        assert list(tmp_path.glob("*.npz")) == [out_path]
        # Pickle is safe here: this test wrote the file itself
        with np.load(out_path, allow_pickle=True) as loaded:
            lengths = {
                len(loaded[key])
                for key in ("features", "globals", "values", "policy_indices", "policy_values",
                            "move_numbers", "total_game_moves", "phases", "engines")
            }
        assert lengths == {1}

    def test_such_a_file_keeps_its_name_when_saving_fails(self, tmp_path: Path) -> None:
        out_path = tmp_path / "dataset.npz"
        self._write_file_that_cannot_be_extended(out_path, "damaged")
        before = out_path.read_bytes()

        with (
            patch("app.training.generate_data.np.savez_compressed", side_effect=OSError("disk is full")),
            pytest.raises(OSError, match="disk is full"),
        ):
            self._add_samples(out_path, num_games=1)

        assert list(tmp_path.iterdir()) == [out_path]
        assert out_path.read_bytes() == before

    @pytest.mark.parametrize("kind", ["damaged", "no features"])
    def test_without_new_samples_such_a_file_stays_as_it_is(self, tmp_path: Path, kind: str) -> None:
        out_path = tmp_path / "dataset.npz"
        self._write_file_that_cannot_be_extended(out_path, kind)
        before = out_path.read_bytes()

        self._add_samples(out_path, num_games=0)

        assert list(tmp_path.iterdir()) == [out_path]
        assert out_path.read_bytes() == before

    def test_jsonl_file_closed_on_exception_during_game_loop(self, tmp_path: Path) -> None:
        """jsonl_file must be closed via try/finally even if game generation raises."""
        jsonl_path = tmp_path / "records.jsonl"
        out_path = tmp_path / "out.npz"
        opened_handles: list[object] = []
        real_open = open

        def tracking_open(file, *args, **kwargs):
            handle = real_open(file, *args, **kwargs)
            if str(file) == str(jsonl_path):
                opened_handles.append(handle)
            return handle

        fake_env = MagicMock()
        fake_env.reset.side_effect = RuntimeError("boom during reset")
        fake_ai = MagicMock()

        with (
            patch("builtins.open", side_effect=tracking_open),
            patch("app.training.generate_data.make_env", return_value=fake_env),
            pytest.raises(RuntimeError, match="boom during reset"),
        ):
            generate_dataset(
                num_games=1,
                output_file=str(out_path),
                ai1=fake_ai,
                ai2=fake_ai,
                game_records_jsonl=str(jsonl_path),
            )

        assert len(opened_handles) == 1
        assert getattr(opened_handles[0], "closed", False) is True

    def test_descent_tt_policy_renormalizes_after_filtering_invalid_moves(
        self, tmp_path: Path
    ) -> None:
        """When some TT children encode to INVALID_MOVE_INDEX, remaining probs must sum to 1.0."""
        out_path = tmp_path / "tt_norm.npz"
        m1 = Move(id="m1", type=MoveType.PLACE_RING, player=1, to=Position(x=0, y=0), move_number=1)
        m2 = Move(id="m2", type=MoveType.PLACE_RING, player=1, to=Position(x=1, y=0), move_number=1)

        fake_state = MagicMock()
        fake_state.game_status = GameStatus.ACTIVE
        fake_state.current_player = 1
        fake_state.current_phase = GamePhase.MOVEMENT
        fake_state.winner = 1
        fake_state.zobrist_hash = 10
        fake_state.board.type = BoardType.SQUARE8
        fake_state.board.collapsed_spaces = {}
        fake_state.board.eliminated_rings = {}
        fake_state.board.markers = {}
        fake_state.model_copy.return_value = fake_state

        done_state = MagicMock()
        done_state.game_status = GameStatus.COMPLETED
        done_state.current_player = 1
        done_state.current_phase = GamePhase.MOVEMENT
        done_state.winner = 1
        done_state.zobrist_hash = 20
        done_state.board.type = BoardType.SQUARE8
        done_state.board.collapsed_spaces = {}
        done_state.board.eliminated_rings = {}
        done_state.board.markers = {}

        fake_env = MagicMock()
        fake_env.max_moves = 5
        fake_env.reset.return_value = fake_state
        fake_env.step.return_value = (done_state, 0.0, True, {})

        fake_ai = MagicMock()
        fake_ai.select_move.return_value = m1
        fake_ai.get_search_data.return_value = []
        fake_ai._get_state_key.return_value = "root"
        fake_ai.transposition_table = {
            "root": (0.5, {"k1": (m1, 0.9, 0.7), "k2": (m2, 0.2, 0.3)})
        }
        fake_ai.neural_net._extract_features.return_value = (
            np.zeros((1, 2, 2), dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
        )

        with (
            patch("app.training.generate_data.make_env", return_value=fake_env),
            patch(
                "app.training.generate_data.augment_data",
                side_effect=lambda f, g, pi, pv, *a, **kw: [(f, g, pi, pv)],
            ),
            patch(
                "app.training.generate_data.encode_move_for_board",
                side_effect=[42, INVALID_MOVE_INDEX],
            ),
            patch("app.training.generate_data.check_disk_space", return_value=True),
        ):
            generate_dataset(
                num_games=1,
                output_file=str(out_path),
                ai1=fake_ai,
                ai2=fake_ai,
                board_type=BoardType.SQUARE8,
                history_length=0,
            )

        with np.load(out_path, allow_pickle=True) as loaded:
            pv = loaded["policy_values"][0]
            assert float(np.sum(pv)) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"num_games": -1},
            {"max_moves": 0},
            {"history_length": -1},
            {"num_players": 1},
            {"num_players": 5},
            {"num_players": 4, "multi_player_values": True, "max_players": 2},
            {"exploration_moves": -1},
            {"exploration_temperature": -0.5},
            {"exploration_temperature": float("nan")},
        ],
    )
    def test_generate_dataset_validates_numeric_and_player_args(
        self, tmp_path: Path, kwargs: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError):
            generate_dataset(output_file=str(tmp_path / "bad.npz"), **kwargs)  # type: ignore[arg-type]


# =============================================================================
# 5. generate_dataset_gpu_parallel validation
# =============================================================================


class TestGenerateDatasetGPUParallelFixes:
    """Tests for validation. test_generate_data.py plays real games on every board."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"gpu_batch_size": 0},
            {"gpu_batch_size": -4},
            {"num_games": 0},
            {"max_moves": 0},
            {"history_length": -1},
            {"num_players": 5},
        ],
    )
    def test_gpu_parallel_validates_args(
        self, tmp_path: Path, kwargs: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError):
            generate_dataset_gpu_parallel(
                output_file=str(tmp_path / "bad_gpu.npz"), **kwargs  # type: ignore[arg-type]
            )


# =============================================================================
# 6. Canonical gate JSON guard & CLI --engine gumbel support
# =============================================================================


class TestCanonicalGateAndCLI:
    """Tests for malformed canonical summary JSON and CLI --engine gumbel."""

    def test_canonical_gate_handles_non_dict_json_gracefully(self, tmp_path: Path) -> None:
        """A non-dict JSON summary (e.g. list) must not crash with AttributeError."""
        db_path = tmp_path / "canonical_square8_2p.db"
        summary_path = tmp_path / "db_health.canonical_square8_2p.json"
        summary_path.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")

        # Best-effort guard should warn and return instead of raising AttributeError
        result = _assert_db_is_canonical_if_summary_exists(db_path, allow_noncanonical=False)
        assert result is None

    def test_cli_accepts_gumbel_engine(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """CLI --engine must accept 'gumbel', matching generate_dataset()."""
        monkeypatch.setattr(sys, "argv", ["generate_data.py", "--engine", "gumbel"])
        args = _parse_args()
        assert args.engine == "gumbel"

    def test_save_npz_is_atomic_and_preserves_existing_on_write_error(
        self, tmp_path: Path
    ) -> None:
        """A failed NPZ write must not corrupt an existing output file on disk."""
        out_path = tmp_path / "atomic.npz"
        np.savez_compressed(
            out_path,
            features=np.ones((1, 2, 2, 2), dtype=np.float32),
            globals=np.ones((1, 4), dtype=np.float32),
            values=np.array([42.0], dtype=np.float32),
            policy_indices=np.array([[1]], dtype=np.int32),
            policy_values=np.array([[1.0]], dtype=np.float32),
        )
        original_bytes = out_path.read_bytes()

        fake_env = MagicMock()
        fake_ai = MagicMock()

        def failing_savez(file_or_path, **kwargs):
            # Simulate partial write followed by I/O failure
            if isinstance(file_or_path, (str, Path)):
                Path(file_or_path).write_bytes(b"corrupted-partial")
            else:
                file_or_path.write(b"corrupted-partial")
            raise OSError("simulated disk error")

        with (
            patch("app.training.generate_data.make_env", return_value=fake_env),
            patch("app.training.generate_data.check_disk_space", return_value=True),
            patch("app.training.generate_data.np.savez_compressed", side_effect=failing_savez),
            pytest.raises(OSError, match="simulated disk error"),
        ):
            generate_dataset(
                num_games=0,
                output_file=str(out_path),
                ai1=fake_ai,
                ai2=fake_ai,
                board_type=BoardType.SQUARE8,
            )

        assert out_path.read_bytes() == original_bytes
        # No leftover temp files in tmp_path
        assert sorted(p.name for p in tmp_path.iterdir()) == ["atomic.npz"]
