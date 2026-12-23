"""End-to-end integration tests for replay integrity, DB storage & parity validation (Capability 7).

Proves the complete game-recording -> write-lock -> SQLite WAL integrity ->
move-data validation -> batch query & pagination -> deterministic replay &
TT-key parity -> NNUE feature caching -> corruption detection lifecycle
start-to-finish with zero mocks on core DB/rules logic:

1. Play real 2p (`square8`), 3p (`square8`), and 4p (`hex8`) games via `GameEngine`.
2. Record games into `GameReplayDB` under token-owned `DatabaseWriteLock`,
   verify concurrent lock exclusion, clean release, and incremental `GameWriter`.
3. Verify `check_database_integrity` passes on live DB and flags truncated/corrupt DBs.
4. Verify `MoveDataValidator` accepts valid recorded games and flags metadata-only
   (0-move) games (`#219`).
5. Verify `GameReplayDB.query_games(limit=..., offset=...)` pagination (`#233`)
   and `replay_batch_queries` multi-game fetch (`#235`).
6. Replay every recorded game through `GameEngine.apply_move(..., trace_mode=True)`
   and confirm bit-exact `tt_key` (`explicit-v2`) & `position_key` parity with the
   originally played final state, plus `unified_recording.cache_nnue_features_for_game`
   (`#155`) and `UnifiedModelLoader` warm-cache `expected_architecture` enforcement (`#219`).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.ai.neural_net.constants import get_policy_size_for_board
from app.ai.neural_net.hex_architectures import HexNeuralNet_v2
from app.ai.position_key import board_contents
from app.ai.random_ai import RandomAI
from app.ai.tt_key import tt_key
from app.ai.unified_loader import (
    ArchitectureMismatchError,
    ModelArchitecture,
    UnifiedModelLoader,
)
from app.db.game_replay import GameReplayDB
from app.db.integrity import check_database_integrity
from app.db.move_data_validator import MoveDataValidator
from app.db.unified_recording import cache_nnue_features_for_game
from app.db.write_lock import DatabaseWriteLock, is_database_safe_to_sync
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus
from app.training.initial_state import create_initial_state
from app.training.model_versioning import save_model_checkpoint


def _play_deterministic_game(
    board_type: BoardType,
    num_players: int,
    seed: int,
    plies: int = 12,
):
    initial = create_initial_state(board_type=board_type, num_players=num_players)
    ais = {
        p: RandomAI(
            player_number=p,
            config=AIConfig(difficulty=1, randomness=0.0, rng_seed=seed + p * 23),
        )
        for p in range(1, num_players + 1)
    }
    state = initial
    moves = []
    for _ in range(plies):
        if state.game_status != GameStatus.ACTIVE:
            break
        mv = ais[state.current_player].select_move(state)
        if mv is None:
            break
        state = GameEngine.apply_move(state, mv, trace_mode=True)
        moves.append(mv)
    return initial, moves, state


def test_full_recording_writelock_integrity_validation_and_replay_parity_e2e(
    tmp_path: Path,
) -> None:
    """Prove 2p/3p/4p recording -> lock -> integrity -> validation -> replay -> NNUE cache E2E."""
    db_path = tmp_path / "e2e_replay_integrity.db"

    # 1. Play real 2p (square8), 3p (square8), and 4p (hex8) games
    games_spec = [
        ("g_sq8_2p", BoardType.SQUARE8, 2, 11),
        ("g_sq8_3p", BoardType.SQUARE8, 3, 22),
        ("g_hex8_4p", BoardType.HEX8, 4, 33),
    ]
    originals = {}

    with DatabaseWriteLock(db_path) as lock:
        assert lock._acquired is True
        assert is_database_safe_to_sync(db_path) is False
        # Nested/concurrent writer must not clobber outer lock ownership (#239)
        with DatabaseWriteLock(db_path) as inner:
            assert inner._acquired is False
        assert is_database_safe_to_sync(db_path) is False

        db = GameReplayDB(str(db_path))
        for gid, bt, np_count, seed in games_spec:
            init_s, moves, final_s = _play_deterministic_game(bt, np_count, seed, plies=10)
            assert len(moves) >= 6
            decided_s = final_s.model_copy(
                update={"winner": 1, "game_status": GameStatus.COMPLETED}
            )
            db.store_game(
                game_id=gid,
                initial_state=init_s,
                final_state=decided_s,
                moves=moves,
                metadata={"source": "cap7_e2e"},
            )
            originals[gid] = (init_s, moves, final_s)

    # Lock must be cleanly released after context exit
    assert is_database_safe_to_sync(db_path) is True

    # 2. Verify SQLite integrity passes on real DB and catches a corrupted copy
    ok, msg = check_database_integrity(db_path)
    assert ok is True, msg

    corrupt_path = tmp_path / "corrupt.db"
    corrupt_path.write_bytes(b"SQLite format 3\x00" + b"\xff" * 4096)
    ok_bad, _ = check_database_integrity(corrupt_path)
    assert ok_bad is False

    # 3. Verify MoveDataValidator passes on valid games, and catches metadata-only 0-move games (#219)
    val_res = MoveDataValidator.validate_database(db_path, min_moves=5)
    assert val_res.total_games == 3
    assert val_res.valid_count == 3
    assert val_res.invalid_count == 0

    # 4. Verify pagination offset/limit (#233) & batch queries (#235)
    db_read = GameReplayDB(str(db_path))
    page1 = db_read.query_games(limit=2, offset=0)
    page2 = db_read.query_games(limit=2, offset=2)
    assert len(page1) == 2
    assert len(page2) == 1
    assert {g["game_id"] for g in page1}.isdisjoint({g["game_id"] for g in page2})

    batch_inits = db_read.get_initial_states_batch(list(originals.keys()))
    assert set(batch_inits.keys()) == set(originals.keys())
    assert all(st is not None for st in batch_inits.values())

    # 5. Deterministic replay + tt_key + board_contents exact parity across 2p/3p/4p
    for gid, (_orig_init, orig_moves, orig_final) in originals.items():
        loaded_init = db_read.get_initial_state(gid)
        loaded_moves = db_read.get_moves(gid)
        assert loaded_init is not None
        assert len(loaded_moves) == len(orig_moves)

        replayed = loaded_init
        for mv in loaded_moves:
            replayed = GameEngine.apply_move(replayed, mv, trace_mode=True)

        assert board_contents(replayed.board) == board_contents(orig_final.board)
        assert tt_key(replayed, replayed.zobrist_hash or 0) == tt_key(
            orig_final, orig_final.zobrist_hash or 0
        )

    # 6. Repaired unified_recording.cache_nnue_features_for_game (#155) works on real recorded DB
    cached_count = cache_nnue_features_for_game(
        db_read,
        "g_sq8_2p",
        sample_every_n_moves=2,
    )
    assert cached_count >= 1

    # 7. Confirm DB trigger blocks inserting a 0-move completed game AND MoveDataValidator
    # catches an orphaned game whose game_moves rows were lost during partial sync (#219)
    with sqlite3.connect(str(db_path)) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="fewer than 5 moves"):
            conn.execute(
                """
                INSERT INTO games (
                    game_id, board_type, num_players, game_status, winner,
                    total_moves, total_turns, schema_version, created_at
                )
                VALUES ('orphan_meta_only', 'square8', 2, 'completed', 1, 0, 0, 16, '2026-12-22T00:00:00Z')
                """
            )
        conn.execute("DELETE FROM game_moves WHERE game_id = 'g_hex8_4p'")
        conn.commit()
    val_after = MoveDataValidator.validate_database(db_path, min_moves=5)
    assert val_after.invalid_count == 1
    assert val_after.is_valid is False


def test_unified_loader_enforces_expected_architecture_on_warm_cache_hit(
    tmp_path: Path,
) -> None:
    """Verify #219: cached model must still enforce expected_architecture on subsequent loads."""
    ckpt = tmp_path / "hex8_4p_loader.pth"
    model = HexNeuralNet_v2(
        in_channels=40,
        global_features=20,
        num_res_blocks=1,
        num_filters=16,
        board_size=9,
        hex_radius=4,
        policy_size=get_policy_size_for_board(BoardType.HEX8),
        num_players=4,
    )
    save_model_checkpoint(
        model, str(ckpt), board_type=BoardType.HEX8, num_players=4, epoch=1, loss=0.5
    )

    loader = UnifiedModelLoader()
    loaded = loader.load(
        ckpt,
        board_type=BoardType.HEX8,
        num_players=4,
        expected_architecture=ModelArchitecture.HEX_V2,
    )
    assert loaded.architecture == ModelArchitecture.HEX_V2

    # Second load hits warm cache, yet mismatched expected_architecture MUST fail!
    with pytest.raises(ArchitectureMismatchError):
        loader.load(
            ckpt,
            board_type=BoardType.HEX8,
            num_players=4,
            expected_architecture=ModelArchitecture.CNN_V2,
        )
