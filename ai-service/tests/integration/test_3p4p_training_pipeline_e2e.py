"""End-to-end integration tests for the 3p/4p training-data pipeline (Capability 1).

Verifies the complete 3-player and 4-player training-data lifecycle start-to-finish
using real game states, real SQLite GameReplayDB databases, real encoders, real NPZ
datasets, real PyTorch neural networks, real checkpoint checksums, and real gauntlet
gameplay — without mocking core pipeline logic:

1. Value-ranking parity across ``export_core`` and ``parallel_encoding``:
   - Canonical winner always receives +1.0 (even when out-scored on rings/territory)
   - Draws (``winner == 0``) and incomplete games (``winner is None``) return 0.0
   - Tied non-winners share averaged ranks (zero seat-order bias)
   - Eliminated players missing from ``final_state.players`` receive -1.0
   - 2-player ``values_mp`` assigns +1.0 to winner and -1.0 to loser
2. Ruleset-drift winner mismatch guard in BOTH ``parallel_encoding._encode_single_game``
   and ``scripts/export_replay_dataset.py``:
   - 2p games where replayed ``final_state.winner`` disagrees with DB ``winner`` are
     skipped instead of silently inverting value targets (3p/4p games are labelled
     from the replay, see ``test_multiplayer_export_outcomes.py``)
3. Database corruption detection (``data_quality.DatabaseQualityChecker`` and
   ``validate_database_for_export``) catches corrupted move payloads on 3p/4p DBs
4. Real end-to-end 3p (square8) & 4p (hex8) pipeline:
   GameReplayDB -> validate_database_for_export -> parallel & single-threaded export
   -> NPZDatasetWriter save/append -> validate_multiplayer_training_data -> 1-step
   PyTorch train -> save_model_checkpoint -> verify_model_architecture ->
   UnifiedModelLoader -> create_neural_ai (config.num_players parity) -> play_single_game
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.ai.neural_net.constants import get_policy_size_for_board
from app.ai.neural_net.hex_architectures import HexNeuralNet_v2
from app.ai.neural_net.square_architectures import RingRiftCNN_v2
from app.ai.random_ai import RandomAI
from app.ai.unified_loader import UnifiedModelLoader
from app.ai.universal_ai import UniversalAI
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus
from app.training.data_quality import (
    DatabaseQualityChecker,
    TrainingDataValidator,
    validate_database_for_export,
    validate_multiplayer_training_data,
)
from app.training.export_core import (
    NPZDatasetWriter,
    compute_multi_player_values,
    value_from_final_ranking,
)
from app.training.game_gauntlet import (
    create_neural_ai,
    play_single_game,
    verify_model_architecture,
)
from app.training.initial_state import create_initial_state
from app.training.model_versioning import save_model_checkpoint
from app.training.parallel_encoding import (
    _compute_multi_player_values,
    _encode_single_game,
    _value_from_final_ranking,
    samples_to_arrays,
)
from app.utils.numpy_utils import safe_load_npz
from scripts.export_replay_dataset import main as export_main


def _play_real_bounded_game(
    board_type: BoardType,
    num_players: int,
    seed: int,
    max_moves: int = 16,
):
    """Play a deterministic sequence of legal moves using the real GameEngine."""
    initial_state = create_initial_state(board_type=board_type, num_players=num_players)
    ais = {
        p: RandomAI(
            player_number=p,
            config=AIConfig(difficulty=1, randomness=0.0, rng_seed=seed + p * 17),
        )
        for p in range(1, num_players + 1)
    }
    state = initial_state
    moves = []
    for _ in range(max_moves):
        if state.game_status != GameStatus.ACTIVE:
            break
        mv = ais[state.current_player].select_move(state)
        if mv is None:
            break
        state = GameEngine.apply_move(state, mv, trace_mode=True)
        moves.append(mv)
    return initial_state, moves, state


def _store_synthetic_decided_game(
    db: GameReplayDB,
    game_id: str,
    board_type: BoardType,
    num_players: int,
    initial_state,
    moves: list,
    final_state,
    *,
    winner: int,
    termination_reason: str = "territory",
) -> None:
    """Persist a real-move game with an explicit decided winner into GameReplayDB."""
    decided_final = final_state.model_copy(
        update={"winner": winner, "game_status": GameStatus.COMPLETED}
    )
    db.store_game(
        game_id=game_id,
        initial_state=initial_state,
        final_state=decided_final,
        moves=moves,
        metadata={
            "source": "test_3p4p_e2e",
            "termination_reason": termination_reason,
        },
    )


# =============================================================================
# 1. Single-source-of-truth parity: export_core vs parallel_encoding
# =============================================================================


class TestExporterRankingParity:
    """Both export_core and parallel_encoding must agree on all ranking edge cases."""

    def test_draw_winner_zero_returns_zeros_in_both_exporters(self) -> None:
        players = [
            SimpleNamespace(player_number=1, eliminated_rings=8, territory_spaces=12),
            SimpleNamespace(player_number=2, eliminated_rings=5, territory_spaces=4),
            SimpleNamespace(player_number=3, eliminated_rings=2, territory_spaces=1),
            SimpleNamespace(player_number=4, eliminated_rings=0, territory_spaces=0),
        ]
        draw_state = SimpleNamespace(winner=0, players=players)

        assert compute_multi_player_values(draw_state, num_players=4) == [0.0, 0.0, 0.0, 0.0]
        np.testing.assert_allclose(
            _compute_multi_player_values(draw_state, num_players=4),
            np.zeros(4, dtype=np.float32),
        )
        for seat in range(1, 5):
            assert value_from_final_ranking(draw_state, perspective=seat, num_players=4) == 0.0
            assert _value_from_final_ranking(draw_state, perspective=seat, num_players=4) == 0.0

    def test_two_eliminated_players_get_last_place_in_both_exporters(self) -> None:
        """Eliminated players missing from final_state.players receive -1.0 in both exporters."""
        # 4p game: P3 wins, P1 active runner-up, P2 and P4 eliminated (absent from players)
        players = [
            SimpleNamespace(player_number=1, eliminated_rings=10, territory_spaces=8),
            SimpleNamespace(player_number=3, eliminated_rings=2, territory_spaces=15),
        ]
        state = SimpleNamespace(winner=3, players=players)

        core_mp = compute_multi_player_values(state, num_players=4)
        par_mp = _compute_multi_player_values(state, num_players=4)

        expected = [pytest.approx(1.0 / 3.0), -1.0, 1.0, -1.0]
        assert core_mp == expected
        np.testing.assert_allclose(par_mp, np.array(core_mp, dtype=np.float32), atol=1e-6)
        for seat in range(1, 5):
            assert _value_from_final_ranking(state, seat, 4) == pytest.approx(
                value_from_final_ranking(state, seat, 4)
            )

    def test_2p_territory_win_values_mp_matches_winner_not_rings(self) -> None:
        players = [
            SimpleNamespace(player_number=1, eliminated_rings=9, territory_spaces=1),
            SimpleNamespace(player_number=2, eliminated_rings=2, territory_spaces=20),
        ]
        state = SimpleNamespace(winner=2, players=players)

        assert compute_multi_player_values(state, num_players=2) == [-1.0, 1.0, 0.0, 0.0]
        np.testing.assert_allclose(
            _compute_multi_player_values(state, num_players=2),
            np.array([-1.0, 1.0, 0.0, 0.0], dtype=np.float32),
        )


# =============================================================================
# 2. Ruleset-drift winner divergence guard (both parallel and single-threaded)
# =============================================================================


class TestRulesetDriftWinnerGuard:
    """Replayed winner disagreeing with DB winner must skip rather than poison targets."""

    def test_parallel_encoding_skips_game_when_replayed_winner_disagrees_with_db(self) -> None:
        init_state, moves, final_state = _play_real_bounded_game(
            BoardType.HEX8, num_players=2, seed=42, max_moves=8
        )
        assert len(moves) >= 4

        # Simulate a game whose replayed final_state already completed with winner=2
        # while the DB metadata claims winner=1 (historical ruleset drift).
        divergent_final = final_state.model_copy(
            update={"winner": 2, "game_status": GameStatus.COMPLETED}
        )
        res = _encode_single_game(
            game_data={
                "game_id": "drift_2p_game",
                "initial_state": init_state,
                "moves": moves,
                "final_state": divergent_final,
                "winner": 1,
            },
            board_type_str="hex8",
            num_players=2,
            encoder_version="v2",
            feature_version=2,
            history_length=3,
            sample_every=1,
            use_board_aware_encoding=True,
        )
        assert res.samples == []
        assert res.error is not None
        assert "winner_mismatch" in res.error

    @pytest.mark.parametrize("drifted_winner", [None, "other_seat", "out_of_range"])
    def test_single_threaded_export_labels_undecided_replays_and_skips_bad_winners(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        drifted_winner: str | None,
    ) -> None:
        """The sequential exporter uses the stored winner of a 2p game, unless it is wrong."""

        def no_manifest():
            raise RuntimeError("tests must not touch the real cluster manifest")

        monkeypatch.setattr(
            "app.distributed.cluster_manifest.get_cluster_manifest", no_manifest
        )
        db_path = tmp_path / "drift_hex8_2p.db"
        out_npz = tmp_path / "experimental_drift_hex8_2p.npz"
        db = GameReplayDB(str(db_path))

        # Two cut-off games: the replay stays active, so only the DB knows the winner.
        for game_id, seed, winner in (("p1_win", 101, 1), ("p2_win", 202, 2)):
            initial, moves, final = _play_real_bounded_game(
                BoardType.HEX8, num_players=2, seed=seed, max_moves=10
            )
            assert final.winner is None
            _store_synthetic_decided_game(
                db, game_id, BoardType.HEX8, 2, initial, moves, final, winner=winner
            )

        if drifted_winner == "other_seat":
            initial, moves, final = _play_real_bounded_game(
                BoardType.HEX8, num_players=2, seed=5, max_moves=2000
            )
            assert final.winner is not None
            wrong = final.winner % 2 + 1
            _store_synthetic_decided_game(
                db, "drifted", BoardType.HEX8, 2, initial, moves, final, winner=wrong
            )
        elif drifted_winner == "out_of_range":
            initial, moves, final = _play_real_bounded_game(
                BoardType.HEX8, num_players=2, seed=303, max_moves=10
            )
            _store_synthetic_decided_game(
                db, "bad_seat", BoardType.HEX8, 2, initial, moves, final, winner=2
            )
            with sqlite3.connect(str(db_path)) as conn:
                conn.execute("UPDATE games SET winner = 7 WHERE game_id = 'bad_seat'")

        assert (
            export_main(
                [
                    "--db", str(db_path),
                    "--board-type", "hex8",
                    "--num-players", "2",
                    "--output", str(out_npz),
                    "--encoder-version", "v2",
                    "--board-aware-encoding",
                    "--single-threaded",
                    "--allow-noncanonical",
                    "--no-strict",
                    "--min-moves", "2",
                ]
            )
            == 0
        )
        assert ("Winner mismatch: 1 games" in capsys.readouterr().out) == (
            drifted_winner == "other_seat"
        )

        with safe_load_npz(out_npz) as data:
            values_mp = data["values_mp"][:, :4]
        # Only the two good games are exported, 10 positions each.
        assert np.bincount(np.argmax(values_mp, axis=1) + 1, minlength=5).tolist() == [0, 10, 10, 0, 0]
        assert np.allclose(np.max(values_mp, axis=1), 1.0)


# =============================================================================
# 3. Database corruption detection (#245) + NPZ validation
# =============================================================================


class TestDatabaseCorruptionDetection3p4p:
    """DatabaseQualityChecker must detect corrupted move payloads in 3p/4p DBs."""

    def test_clean_4p_db_passes_and_corrupted_move_db_is_flagged(self, tmp_path: Path) -> None:
        db_path = tmp_path / "hex8_4p_quality.db"
        db = GameReplayDB(str(db_path))
        init_state, moves, final_state = _play_real_bounded_game(
            BoardType.HEX8, num_players=4, seed=7, max_moves=12
        )
        _store_synthetic_decided_game(
            db, "clean_4p_1", BoardType.HEX8, 4, init_state, moves, final_state, winner=4
        )

        ok, msg = validate_database_for_export(db_path, board_type="hex8", num_players=4)
        assert ok is True, msg

        checker = DatabaseQualityChecker()
        assert checker.check_data_integrity(db_path) is True

        # Corrupt >50% of move_json payloads with PLACE_RING to=None (exact PR #245 gate)
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                """
                UPDATE game_moves
                SET move_json = '{"type": "place_ring", "player": 1, "to": null}'
                WHERE game_id = ? AND move_number < 9
                """,
                ("clean_4p_1",),
            )
            conn.commit()

        ok_bad, msg_bad = validate_database_for_export(db_path, board_type="hex8", num_players=4)
        assert ok_bad is False
        assert "corrupted" in msg_bad.lower() or "place_ring" in msg_bad.lower()


# =============================================================================
# 4. Full Start-to-Finish 3p & 4p Pipeline (Export -> Append -> Train -> Gauntlet)
# =============================================================================


@pytest.mark.parametrize(
    ("board_type", "board_type_str", "num_players", "expected_channels", "board_size"),
    [
        (BoardType.SQUARE8, "square8", 3, 56, 8),
        (BoardType.HEX8, "hex8", 4, 40, 9),
    ],
)
def test_full_3p_and_4p_pipeline_start_to_finish(
    tmp_path: Path,
    board_type: BoardType,
    board_type_str: str,
    num_players: int,
    expected_channels: int,
    board_size: int,
) -> None:
    """Prove the entire 3p/4p pipeline start-to-finish with real models and gameplay."""
    # 1. Generate real games and encode via parallel_encoding._encode_single_game
    all_samples = []
    for idx in range(2):
        winner_seat = (idx % num_players) + 1
        init_state, moves, final_state = _play_real_bounded_game(
            board_type, num_players=num_players, seed=300 + idx * 31, max_moves=10
        )
        # Boost another player's eliminated_rings above the winner to exercise #366/#285
        other_seat = (winner_seat % num_players) + 1
        tweaked_players = [
            p.model_copy(
                update={
                    "eliminated_rings": 15 if p.player_number == other_seat else 2,
                    "territory_spaces": 20 if p.player_number == winner_seat else 1,
                }
            )
            for p in final_state.players
        ]
        decided_state = final_state.model_copy(
            update={
                "players": tweaked_players,
                "winner": winner_seat,
                "game_status": GameStatus.COMPLETED,
            }
        )
        res = _encode_single_game(
            game_data={
                "game_id": f"e2e_{board_type_str}_{num_players}p_{idx}",
                "initial_state": init_state,
                "moves": moves,
                "final_state": decided_state,
                "winner": winner_seat,
            },
            board_type_str=board_type_str,
            num_players=num_players,
            encoder_version="v2",
            feature_version=2,
            history_length=3,
            sample_every=1,
            use_board_aware_encoding=True,
        )
        assert res.error is None
        assert len(res.samples) >= 4
        # Every sample must assign +1.0 to the canonical winner despite fewer rings!
        for s in res.samples:
            assert s.values_mp[winner_seat - 1] == pytest.approx(1.0)
            assert s.values_mp[other_seat - 1] < 1.0
            assert s.value == pytest.approx(s.values_mp[s.perspective - 1])
        all_samples.extend(res.samples)

    arrays = samples_to_arrays(all_samples)
    assert arrays["features"].shape[1] == expected_channels
    assert arrays["features"].shape[-1] == board_size

    # 2. Save NPZ + test NPZDatasetWriter.append() metadata preservation (#366)
    npz_path = tmp_path / f"experimental_{board_type_str}_{num_players}p.npz"
    split = len(all_samples) // 2
    NPZDatasetWriter.save(
        npz_path,
        features=arrays["features"][:split],
        globals_=arrays["globals"][:split],
        values=arrays["values"][:split],
        policy_indices=arrays["policy_indices"][:split],
        policy_values=arrays["policy_values"][:split],
        board_type=board_type_str,
        board_size=board_size,
        encoder_version="v2",
        in_channels=expected_channels,
        values_mp=arrays["values_mp"][:split],
        num_players=arrays["num_players"][:split],
    )
    total_after_append = NPZDatasetWriter.append(
        npz_path,
        features=arrays["features"][split:],
        globals_=arrays["globals"][split:],
        values=arrays["values"][split:],
        policy_indices=arrays["policy_indices"][split:],
        policy_values=arrays["policy_values"][split:],
        values_mp=arrays["values_mp"][split:],
        num_players=arrays["num_players"][split:],
    )
    assert total_after_append == len(all_samples)

    loaded_npz = NPZDatasetWriter.load(npz_path)
    assert str(loaded_npz["encoder_version"]) == "v2"
    assert int(loaded_npz["in_channels"]) == expected_channels
    assert loaded_npz["values_mp"].shape == (len(all_samples), 4)

    # 3. Validate NPZ with TrainingDataValidator + validate_multiplayer_training_data
    assert TrainingDataValidator().validate_npz_file(npz_path) is True
    mp_result = validate_multiplayer_training_data(
        npz_path, expected_players=num_players, min_samples=4
    )
    assert mp_result.valid is True, mp_result.errors

    # 4. Run 1 real forward+backward PyTorch training step on the exported NPZ
    torch.manual_seed(0)
    policy_size = get_policy_size_for_board(board_type)
    if board_type == BoardType.HEX8:
        model = HexNeuralNet_v2(
            in_channels=expected_channels,
            global_features=int(loaded_npz["globals"].shape[1]),
            num_res_blocks=2,
            num_filters=32,
            board_size=board_size,
            hex_radius=4,
            policy_size=policy_size,
            num_players=num_players,
        )
    else:
        model = RingRiftCNN_v2(
            board_size=board_size,
            in_channels=expected_channels // 4,
            global_features=int(loaded_npz["globals"].shape[1]),
            history_length=3,
            policy_size=policy_size,
            num_res_blocks=2,
            num_filters=32,
            num_players=num_players,
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.from_numpy(loaded_npz["features"][:4]).float()
    g = torch.from_numpy(loaded_npz["globals"][:4]).float()
    target_v = torch.from_numpy(loaded_npz["values_mp"][:4, :num_players]).float()

    val_pred, pol_logits = model(x, g)
    assert val_pred.shape == (4, num_players)
    assert pol_logits.ndim == 2
    loss = torch.nn.functional.mse_loss(val_pred, target_v)
    assert torch.isfinite(loss)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 5. Save real checkpoint with checksum + verify architecture + reload via UnifiedModelLoader
    ckpt_path = tmp_path / f"trained_{board_type_str}_{num_players}p.pth"
    save_model_checkpoint(
        model=model,
        path=str(ckpt_path),
        board_type=board_type,
        num_players=num_players,
        epoch=1,
        loss=float(loss.item()),
    )
    assert ckpt_path.exists()

    arch_ok, arch_msg = verify_model_architecture(ckpt_path, board_type, num_players)
    assert arch_ok is True, arch_msg

    loaded = UnifiedModelLoader().load(ckpt_path, board_type=board_type, num_players=num_players)
    assert loaded.is_multiplayer_value is True
    assert loaded.config.num_players == num_players
    assert loaded.config.board_type == board_type

    # 6. Instantiate neural AI via game_gauntlet.create_neural_ai (#251) & UniversalAI.from_checkpoint
    # Verify BOTH ai.num_players AND ai.config.num_players reflect num_players!
    direct_ai = UniversalAI.from_checkpoint(
        ckpt_path, player_number=1, board_type=board_type, num_players=num_players
    )
    assert direct_ai.num_players == num_players
    assert direct_ai.config.num_players == num_players

    candidate_ai = create_neural_ai(
        player=1,
        board_type=board_type,
        model_path=ckpt_path,
        num_players=num_players,
        use_search=False,
        game_seed=123,
    )
    assert candidate_ai.num_players == num_players
    assert candidate_ai.config.num_players == num_players

    opponent_ai = RandomAI(
        player_number=2,
        config=AIConfig(difficulty=1, randomness=0.0, rng_seed=456),
    )
    game_res = play_single_game(
        candidate_ai=candidate_ai,
        opponent_ai=opponent_ai,
        board_type=board_type,
        num_players=num_players,
        candidate_player=1,
        max_moves=20,
        seed=789,
    )
    assert game_res.move_count > 0
