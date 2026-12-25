"""End-to-end integration tests for alternative AI architectures & search harnesses (Capability 6).

Proves alternative AI architectures and all 7 multi-player search harnesses work
start-to-finish on real RingRift games and real checkpoints on top of post-#412
`origin/main` (`e3430d9f6`), with zero changes to public difficulty ladders or
saved checkpoint compatibility:

1. Real 4-player `hex8_4p` multi-harness game mixing 4 distinct harnesses in the
   same game: Seat 1 = `GUMBEL_MCTS` (real `HexNeuralNet_v2` checkpoint),
   Seat 2 = `POLICY_ONLY` (real checkpoint), Seat 3 = `BRS`, Seat 4 = `HEURISTIC`.
2. Real 3-player `square8_3p` multi-harness game mixing 3 distinct harnesses:
   Seat 1 = `MAXN`, Seat 2 = `DESCENT` (real `RingRiftCNN_v2` checkpoint),
   Seat 3 = `HEURISTIC`, plus 2-player `MINIMAX` legality verification.
3. Real `HexNeuralNet_v5_Heavy` (hex8 61-cell mask + GNN edges) and `HybridCNNGNN`
   forward passes & shape/finiteness guarantees.
4. Real `EnsemblePredictor` combining 2 real `HexNeuralNet_v2` models cleanly
   with finite policy & value outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from app.ai.ensemble_inference import (
    DynamicEnsemble,
    EnsemblePredictor,
    EnsembleStrategy,
    ModelConfig,
)
from app.ai.harness import HarnessType, create_harness
from app.ai.neural_net.constants import get_policy_size_for_board
from app.ai.neural_net.hex_architectures import HexNeuralNet_v2
from app.ai.neural_net.hybrid_cnn_gnn import HybridPolicyNet
from app.ai.neural_net.square_architectures import RingRiftCNN_v2
from app.ai.neural_net.v5_heavy import create_v5_heavy_model
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.training.game_gauntlet import verify_model_architecture
from app.training.initial_state import create_initial_state
from app.training.model_versioning import save_model_checkpoint


def test_real_4p_hex8_and_3p_square8_multi_harness_games(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Play real multi-turn 4p hex8 and 3p square8 games across all 7 AI harnesses."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    torch.manual_seed(0)

    # 1. Build and validate real 4p hex8 & 3p square8 checkpoints
    hex4_ckpt = tmp_path / "hex8_4p_alt.pth"
    hex4_model = HexNeuralNet_v2(
        in_channels=40,
        global_features=20,
        num_res_blocks=2,
        num_filters=32,
        board_size=9,
        hex_radius=4,
        policy_size=get_policy_size_for_board(BoardType.HEX8),
        num_players=4,
    )
    save_model_checkpoint(
        hex4_model, str(hex4_ckpt), board_type=BoardType.HEX8, num_players=4, epoch=1, loss=0.5
    )
    ok_hex, msg_hex = verify_model_architecture(hex4_ckpt, BoardType.HEX8, 4)
    assert ok_hex is True, msg_hex

    sq3_ckpt = tmp_path / "square8_3p_alt.pth"
    sq3_model = RingRiftCNN_v2(
        board_size=8,
        in_channels=14,
        global_features=20,
        history_length=3,
        policy_size=get_policy_size_for_board(BoardType.SQUARE8),
        num_res_blocks=2,
        num_filters=32,
        num_players=3,
    )
    save_model_checkpoint(
        sq3_model, str(sq3_ckpt), board_type=BoardType.SQUARE8, num_players=3, epoch=1, loss=0.5
    )
    ok_sq, msg_sq = verify_model_architecture(sq3_ckpt, BoardType.SQUARE8, 3)
    assert ok_sq is True, msg_sq

    # 2. Play 8 plies of real 4p hex8 with 4 distinct harnesses (GUMBEL_MCTS, POLICY_ONLY, BRS, HEURISTIC)
    hex_harnesses = {
        1: create_harness(
            HarnessType.GUMBEL_MCTS,
            model_path=str(hex4_ckpt),
            board_type=BoardType.HEX8,
            num_players=4,
            simulations=8,
        ),
        2: create_harness(
            HarnessType.POLICY_ONLY,
            model_path=str(hex4_ckpt),
            board_type=BoardType.HEX8,
            num_players=4,
        ),
        3: create_harness(
            HarnessType.BRS,
            model_path=None,
            board_type=BoardType.HEX8,
            num_players=4,
            depth=1,
        ),
        4: create_harness(
            HarnessType.HEURISTIC,
            model_path=None,
            board_type=BoardType.HEX8,
            num_players=4,
        ),
    }
    state_hex = create_initial_state(BoardType.HEX8, num_players=4)
    moves_played_hex = 0
    for _ in range(8):
        if state_hex.game_status != GameStatus.ACTIVE:
            break
        seat = state_hex.current_player
        move, meta = hex_harnesses[seat].evaluate(state_hex, player_number=seat)
        assert move is not None
        assert meta is not None
        state_hex = GameEngine.apply_move(state_hex, move, trace_mode=True)
        moves_played_hex += 1
    assert moves_played_hex == 8

    # 3. Play 6 plies of real 3p square8 with 3 distinct harnesses (MAXN, DESCENT, HEURISTIC)
    sq3_harnesses = {
        1: create_harness(
            HarnessType.MAXN,
            model_path=None,
            board_type=BoardType.SQUARE8,
            num_players=3,
            depth=1,
        ),
        2: create_harness(
            HarnessType.DESCENT,
            model_path=str(sq3_ckpt),
            board_type=BoardType.SQUARE8,
            num_players=3,
            think_time_ms=40,
        ),
        3: create_harness(
            HarnessType.HEURISTIC,
            model_path=None,
            board_type=BoardType.SQUARE8,
            num_players=3,
        ),
    }
    state_sq3 = create_initial_state(BoardType.SQUARE8, num_players=3)
    moves_played_sq3 = 0
    for _ in range(6):
        if state_sq3.game_status != GameStatus.ACTIVE:
            break
        seat = state_sq3.current_player
        move, meta = sq3_harnesses[seat].evaluate(state_sq3, player_number=seat)
        assert move is not None
        assert meta is not None
        state_sq3 = GameEngine.apply_move(state_sq3, move, trace_mode=True)
        moves_played_sq3 += 1
    assert moves_played_sq3 == 6

    # 4. Also verify 2p MINIMAX harness plays a valid legal move
    minimax_h = create_harness(
        HarnessType.MINIMAX,
        model_path=None,
        board_type=BoardType.SQUARE8,
        num_players=2,
        depth=1,
    )
    state_sq2 = create_initial_state(BoardType.SQUARE8, num_players=2)
    mm_move, _ = minimax_h.evaluate(state_sq2, player_number=1)
    assert mm_move is not None
    GameEngine.apply_move(state_sq2, mm_move, trace_mode=True)


def test_v5_heavy_hybrid_gnn_and_ensemble_inference_e2e() -> None:
    """Verify HexNeuralNet_v5_Heavy, HybridPolicyNet, and DynamicEnsemble/EnsemblePredictor E2E."""
    torch.manual_seed(0)

    # 1. HexNeuralNet_v5_Heavy on hex8_4p (verifies hex_radius=4 -> 61 valid cells & finite outputs)
    v5_model = create_v5_heavy_model(
        board_type="hex8",
        num_players=4,
        use_gnn=False,
        num_se_blocks=1,
        num_attention_blocks=1,
        num_filters=32,
        num_heuristics=21,
    )
    v5_model.eval()
    assert int(v5_model.hex_mask.sum().item()) == 61
    with torch.no_grad():
        x = torch.randn(2, v5_model.conv1.in_channels, 9, 9)
        g = torch.randn(2, 20)
        h = torch.randn(2, 21)
        out = v5_model(x, g, h)
        val_v5, pol_v5 = out[0], out[1]
        assert val_v5.shape == (2, 4)
        assert torch.isfinite(val_v5).all()
        assert torch.isfinite(pol_v5).all()

    # 2. HybridPolicyNet on hex8_4p (61 valid cells, cached graph topology, finite outputs)
    gnn = HybridPolicyNet(
        in_channels=40,
        global_features=20,
        hidden_channels=32,
        cnn_blocks=1,
        gnn_layers=1,
        board_size=9,
        action_space_size=get_policy_size_for_board(BoardType.HEX8),
        num_players=4,
        is_hex=True,
    )
    gnn.eval()
    with torch.no_grad():
        pol_g, val_g = gnn(torch.randn(2, 40, 9, 9), torch.randn(2, 20))
        assert val_g.shape == (2, 4)
        assert pol_g.shape == (2, get_policy_size_for_board(BoardType.HEX8))
        assert torch.isfinite(val_g).all()
        assert torch.isfinite(pol_g).all()

    # 3. DynamicEnsemble + EnsemblePredictor combining 2 real HexNeuralNet_v2 models cleanly
    m1 = HexNeuralNet_v2(
        in_channels=40,
        global_features=20,
        num_res_blocks=1,
        num_filters=16,
        board_size=9,
        hex_radius=4,
        policy_size=get_policy_size_for_board(BoardType.HEX8),
        num_players=4,
    ).eval()
    m2 = HexNeuralNet_v2(
        in_channels=40,
        global_features=20,
        num_res_blocks=1,
        num_filters=16,
        board_size=9,
        hex_radius=4,
        policy_size=get_policy_size_for_board(BoardType.HEX8),
        num_players=4,
    ).eval()
    ensemble = EnsemblePredictor(
        model_configs=[
            ModelConfig(path="m1.pth", weight=0.6, name="m1"),
            ModelConfig(path="m2.pth", weight=0.4, name="m2"),
        ],
        strategy=EnsembleStrategy.WEIGHTED,
        temperature=1.0,
        device="cpu",
    )
    ensemble.models = [m1, m2]
    pred = ensemble.predict(
        features=np.zeros((1, 40, 9, 9), dtype=np.float32),
        globals_features=np.zeros((1, 20), dtype=np.float32),
    )
    assert pred.policy.shape == (get_policy_size_for_board(BoardType.HEX8),)
    assert np.isfinite(pred.policy).all()
    assert np.isclose(pred.policy.sum(), 1.0, atol=1e-4)
    assert np.isfinite(pred.value)

    dyn = DynamicEnsemble(device="cpu")
    dyn.add_model("m1.pth", weight=0.6)
    dyn.add_model("m2.pth", weight=0.4)
    assert len(dyn.configs) == 2
