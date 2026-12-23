"""Regression tests for square_architectures.py, v5_heavy_large.py, and blocks.py.

Covers live correctness, validation, non-contiguous tensor safety, training-mode
preservation, and bit-exact vectorized buffer invariants.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from app.ai.neural_net.blocks import (
    AttentionResidualBlock,
    SEResidualBlock,
    create_hex_mask,
)
from app.ai.neural_net.constants import (
    MAX_DIST_SQUARE8,
    MAX_DIST_SQUARE19,
    NUM_LINE_DIRS,
    NUM_SQUARE_DIRS,
    SQUARE8_LINE_FORM_BASE,
    SQUARE8_MOVEMENT_BASE,
    SQUARE8_TERRITORY_CHOICE_BASE,
    SQUARE8_TERRITORY_CLAIM_BASE,
    SQUARE19_LINE_FORM_BASE,
    SQUARE19_MOVEMENT_BASE,
    SQUARE19_TERRITORY_CHOICE_BASE,
    SQUARE19_TERRITORY_CLAIM_BASE,
    TERRITORY_MAX_PLAYERS,
    TERRITORY_SIZE_BUCKETS,
)
from app.ai.neural_net.square_architectures import (
    RingRiftCNN_v2,
    RingRiftCNN_v2_Lite,
    RingRiftCNN_v3,
    RingRiftCNN_v3_Flat,
    RingRiftCNN_v3_Lite,
    RingRiftCNN_v4,
)
from app.ai.neural_net.v5_heavy_large import (
    V5_1_CONFIG,
    create_v5_heavy_large,
    estimate_parameters,
)


class TestSquareArchitectureCorrectness:
    """Correctness regressions for square CNN architectures."""

    @pytest.mark.parametrize(
        "cls,in_channels,history_length",
        [
            (RingRiftCNN_v3, 14, 3),
            (RingRiftCNN_v3_Lite, 12, 2),
            (RingRiftCNN_v4, 14, 3),
        ],
    )
    def test_spatial_head_rejects_mismatched_board_dimensions(
        self, cls, in_channels, history_length
    ):
        """Passing 19x19 input to an 8x8 spatial-policy model must raise, not silently truncate."""
        model = cls(
            board_size=8,
            in_channels=in_channels,
            history_length=history_length,
            num_res_blocks=1,
            num_filters=16,
        )
        total_ch = in_channels * (history_length + 1)
        x_wrong = torch.randn(2, total_ch, 19, 19)
        g = torch.randn(2, 20)

        with pytest.raises(RuntimeError, match="Spatial size mismatch"):
            model(x_wrong, g)

    @pytest.mark.parametrize("cls", [RingRiftCNN_v3, RingRiftCNN_v3_Lite, RingRiftCNN_v4])
    def test_placement_indices_use_num_ring_counts_not_hardcoded_three(self, cls):
        """Non-default num_ring_counts must not collide across adjacent cells."""
        model = cls(
            board_size=8,
            num_res_blocks=1,
            num_filters=16,
            num_ring_counts=4,
        )
        flat = model.placement_idx.reshape(-1)
        assert flat.numel() == 4 * 8 * 8
        assert torch.unique(flat).numel() == flat.numel()
        # Verify exact strided layout for cell (y=1, x=2, r=3)
        assert int(model.placement_idx[3, 1, 2]) == (1 * 8 + 2) * 4 + 3

    @pytest.mark.parametrize(
        "cls,in_channels,history_length",
        [
            (RingRiftCNN_v2, 14, 3),
            (RingRiftCNN_v2_Lite, 12, 2),
            (RingRiftCNN_v3, 14, 3),
            (RingRiftCNN_v3_Lite, 12, 2),
            (RingRiftCNN_v3_Flat, 14, 3),
            (RingRiftCNN_v4, 14, 3),
        ],
    )
    def test_forward_single_preserves_training_mode_and_validates_player_idx(
        self, cls, in_channels, history_length
    ):
        """forward_single must restore model.training and reject out-of-range/negative player_idx."""
        model = cls(
            board_size=8,
            in_channels=in_channels,
            history_length=history_length,
            num_res_blocks=1,
            num_filters=16,
            num_players=2,
        )
        model.train()
        assert model.training is True

        total_ch = in_channels * (history_length + 1)
        feat = np.random.randn(total_ch, 8, 8).astype(np.float32)
        glob = np.random.randn(20).astype(np.float32)

        model.forward_single(feat, glob, player_idx=1)
        assert model.training is True

        with pytest.raises(ValueError, match="player_idx"):
            model.forward_single(feat, glob, player_idx=-1)
        assert model.training is True

        with pytest.raises(ValueError, match="player_idx"):
            model.forward_single(feat, glob, player_idx=2)
        assert model.training is True

    @pytest.mark.parametrize(
        "cls,in_channels,history_length",
        [
            (RingRiftCNN_v3, 14, 3),
            (RingRiftCNN_v3_Lite, 12, 2),
            (RingRiftCNN_v4, 14, 3),
        ],
    )
    def test_spatial_models_accept_channels_last_non_contiguous_input(
        self, cls, in_channels, history_length
    ):
        """Channels-last / non-contiguous tensors must not crash .view() in scatter or attention."""
        model = cls(
            board_size=8,
            in_channels=in_channels,
            history_length=history_length,
            num_res_blocks=1,
            num_filters=16,
        )
        model.eval()
        total_ch = in_channels * (history_length + 1)
        x_contig = torch.randn(2, total_ch, 8, 8)
        x_cl = x_contig.to(memory_format=torch.channels_last)
        g = torch.randn(2, 20)

        with torch.no_grad():
            v1, p1, r1 = model(x_contig, g)
            v2, p2, r2 = model(x_cl, g)

        assert torch.allclose(v1, v2, atol=1e-5)
        assert torch.allclose(p1, p2, atol=1e-5)
        assert torch.allclose(r1, r2, atol=1e-5)

    @pytest.mark.parametrize("board_size", [8, 19])
    def test_vectorized_policy_indices_bit_exact_with_reference_loops(self, board_size):
        """Vectorized index buffers must match the canonical nested-loop layout bit-for-bit."""
        model = RingRiftCNN_v3(board_size=board_size, num_res_blocks=1, num_filters=16)
        H = W = board_size
        if board_size == 8:
            mv_base = SQUARE8_MOVEMENT_BASE
            lf_base = SQUARE8_LINE_FORM_BASE
            tc_base = SQUARE8_TERRITORY_CLAIM_BASE
            tchoice_base = SQUARE8_TERRITORY_CHOICE_BASE
            max_dist = MAX_DIST_SQUARE8
        else:
            mv_base = SQUARE19_MOVEMENT_BASE
            lf_base = SQUARE19_LINE_FORM_BASE
            tc_base = SQUARE19_TERRITORY_CLAIM_BASE
            tchoice_base = SQUARE19_TERRITORY_CHOICE_BASE
            max_dist = MAX_DIST_SQUARE19

        # Spot-check boundary & interior coordinates across all 5 buffers
        for y in (0, H // 2, H - 1):
            for x in (0, W // 2, W - 1):
                for r in range(3):
                    assert int(model.placement_idx[r, y, x]) == y * W * 3 + x * 3 + r
                for d in (0, NUM_SQUARE_DIRS - 1):
                    for dm1 in (0, max_dist - 1):
                        ch = d * max_dist + dm1
                        expected = (
                            mv_base
                            + y * W * NUM_SQUARE_DIRS * max_dist
                            + x * NUM_SQUARE_DIRS * max_dist
                            + d * max_dist
                            + dm1
                        )
                        assert int(model.movement_idx[ch, y, x]) == expected
                for ld in range(NUM_LINE_DIRS):
                    expected = lf_base + y * W * NUM_LINE_DIRS + x * NUM_LINE_DIRS + ld
                    assert int(model.line_form_idx[ld, y, x]) == expected
                assert int(model.territory_claim_idx[0, y, x]) == tc_base + y * W + x
                for sb in (0, TERRITORY_SIZE_BUCKETS - 1):
                    for pidx in (0, TERRITORY_MAX_PLAYERS - 1):
                        ch = sb * TERRITORY_MAX_PLAYERS + pidx
                        expected = (
                            tchoice_base
                            + y * W * (TERRITORY_SIZE_BUCKETS * TERRITORY_MAX_PLAYERS)
                            + x * (TERRITORY_SIZE_BUCKETS * TERRITORY_MAX_PLAYERS)
                            + sb * TERRITORY_MAX_PLAYERS
                            + pidx
                        )
                        assert int(model.territory_choice_idx[ch, y, x]) == expected


class TestV5HeavyLargeCorrectness:
    """Correctness regressions for v5_heavy_large.py."""

    @pytest.mark.parametrize("variant", ["v5.1", "v5_1"])
    def test_estimate_parameters_handles_v5_1_variant(self, variant):
        """estimate_parameters must use V5_1_CONFIG (10 attention blocks), not fall back to large (8)."""
        est = estimate_parameters(board_type="square8", variant=variant)
        assert est["filters"] == V5_1_CONFIG["num_filters"]
        assert est["se_blocks"] == V5_1_CONFIG["num_se_blocks"]
        assert est["attn_blocks"] == V5_1_CONFIG["num_attention_blocks"]
        assert est["attn_blocks"] == 10

    def test_unknown_variant_raises_value_error(self):
        """Unknown variants must raise ValueError instead of silently falling back to large."""
        with pytest.raises(ValueError, match="Unknown V5 Heavy variant"):
            estimate_parameters(board_type="square8", variant="xxl-typo")

        with pytest.raises(ValueError, match="Unknown V5 Heavy variant"):
            create_v5_heavy_large(board_type="square8", num_players=2, variant="xxl-typo")


class TestBlocksCorrectness:
    """Correctness regressions for blocks.py."""

    def test_se_residual_block_rejects_invalid_reduction_or_channels(self):
        with pytest.raises(ValueError, match="reduction"):
            SEResidualBlock(channels=32, reduction=0)
        with pytest.raises(ValueError, match="reduction"):
            SEResidualBlock(channels=32, reduction=-4)
        with pytest.raises(ValueError, match="channels"):
            SEResidualBlock(channels=0, reduction=16)

    def test_attention_residual_block_validates_heads_and_handles_non_contiguous(self):
        with pytest.raises(ValueError, match="num_heads"):
            AttentionResidualBlock(channels=16, num_heads=0)
        with pytest.raises(ValueError, match="divisible"):
            AttentionResidualBlock(channels=15, num_heads=4)

        block = AttentionResidualBlock(channels=16, num_heads=4, dropout=0.0)
        block.eval()
        x = torch.randn(2, 16, 8, 8)
        x_noncontig = x.to(memory_format=torch.channels_last)
        with torch.no_grad():
            y1 = block(x)
            y2 = block(x_noncontig)
        assert torch.allclose(y1, y2, atol=1e-5)

    def test_create_hex_mask_validates_inputs_and_matches_exact_cell_counts(self):
        with pytest.raises(ValueError, match="radius"):
            create_hex_mask(radius=-1, bounding_size=9)
        with pytest.raises(ValueError, match="bounding_size"):
            create_hex_mask(radius=4, bounding_size=0)

        m_hex8 = create_hex_mask(radius=4, bounding_size=9)
        assert m_hex8.shape == (1, 1, 9, 9)
        assert int(m_hex8.sum().item()) == 61

        m_hex = create_hex_mask(radius=12, bounding_size=25)
        assert m_hex.shape == (1, 1, 25, 25)
        assert int(m_hex.sum().item()) == 469
