"""RED->GREEN regression tests for hybrid_cnn_gnn, graph_encoding, and gnn_policy."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from app.ai.neural_net import gnn_policy
from app.ai.neural_net.gnn_policy import GraphAttentionPooling, create_gnn_policy
from app.ai.neural_net.graph_encoding import (
    NODE_FEATURE_IDX,
    board_to_graph,
    board_to_graph_hex,
)
from app.ai.neural_net.hybrid_cnn_gnn import (
    HybridPolicyNet,
    SEBlock,
    create_hybrid_model,
)
from app.models import BoardType
from app.training.initial_state import create_initial_state


class TestHybridCnnGnnParity:
    def test_se_block_small_channels_keeps_nonzero_bottleneck(self):
        se = SEBlock(channels=8, reduction=16)
        assert se.fc1.out_features >= 1
        assert se.fc2.in_features >= 1
        x = torch.randn(2, 8, 4, 4)
        out = se(x)
        assert out.shape == x.shape

    def test_se_block_rejects_nonpositive_args(self):
        with pytest.raises(ValueError, match="channels"):
            SEBlock(channels=0, reduction=16)
        with pytest.raises(ValueError, match="reduction"):
            SEBlock(channels=16, reduction=0)

    def test_hybrid_hex_edge_index_excludes_invalid_corner_padding(self):
        model = HybridPolicyNet(
            in_channels=8,
            global_features=4,
            hidden_channels=16,
            cnn_blocks=1,
            gnn_layers=1,
            board_size=9,
            action_space_size=32,
            num_players=2,
            is_hex=True,
        )
        # Corner cell (0, 0) on hex8 (9x9, radius=4) has axial q=-4, r=-4 -> |q+r|=8 > 4 (invalid padding)
        edge_index = model._edge_index
        assert edge_index.ndim == 2 and edge_index.shape[0] == 2
        assert 0 not in edge_index.tolist()[0]
        assert 0 not in edge_index.tolist()[1]
        # Total valid cells on hex8 (radius 4) is 61; number of directed edges is 6 * 61 - 6 * (4 * 3 + 2?) = 312
        # Verify exact match with board_to_graph_hex(radius=4) edge count!
        state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
        _, canonical_edges, _ = board_to_graph_hex(state, player_number=1, radius=4)
        assert edge_index.shape[1] == canonical_edges.shape[1]

    def test_hybrid_edge_index_is_nonpersistent_buffer_and_size1_has_2x0_shape(self):
        model = HybridPolicyNet(
            in_channels=4,
            global_features=4,
            hidden_channels=16,
            cnn_blocks=1,
            gnn_layers=1,
            board_size=1,
            action_space_size=8,
            num_players=2,
            is_hex=False,
        )
        assert "_edge_index" in dict(model.named_buffers())
        assert "_edge_index" not in model.state_dict()
        assert model._edge_index.shape == (2, 0)

    def test_hybrid_forward_handles_empty_batch_and_matches_vectorized_batch(self):
        model = HybridPolicyNet(
            in_channels=4,
            global_features=4,
            hidden_channels=16,
            cnn_blocks=1,
            gnn_layers=1,
            board_size=4,
            action_space_size=12,
            num_players=2,
            is_hex=False,
        )
        model.eval()
        empty_feats = torch.empty((0, 4, 4, 4))
        empty_globals = torch.empty((0, 4))
        policy, value = model(empty_feats, empty_globals)
        assert policy.shape == (0, 12)
        assert value.shape == (0, 2)

        # Verify vectorized batched edge_index and batch_tensor match reference loop
        captured: dict[str, torch.Tensor] = {}

        def _pre_hook(_mod, args):
            captured["edge_index"] = args[1].clone()
            captured["batch"] = args[2].clone()

        hook = model.gnn.register_forward_pre_hook(_pre_hook)
        try:
            feats = torch.randn(3, 4, 4, 4)
            globals_ = torch.randn(3, 4)
            policy3, value3 = model(feats, globals_)
        finally:
            hook.remove()
        assert policy3.shape == (3, 12)
        assert value3.shape == (3, 2)

        base_ei = model._edge_index
        expected_ei = torch.cat([base_ei + b * 16 for b in range(3)], dim=1)
        expected_batch = torch.tensor([0] * 16 + [1] * 16 + [2] * 16, dtype=torch.long)
        assert torch.equal(captured["edge_index"], expected_ei)
        assert torch.equal(captured["batch"], expected_batch)

    def test_create_hybrid_model_rejects_unknown_board_type_or_variant(self):
        with pytest.raises(ValueError, match="Unknown board_type"):
            create_hybrid_model(board_type="sqaure8")
        with pytest.raises(ValueError, match="Unknown variant"):
            create_hybrid_model(board_type="square8", variant="ultra")


class TestGraphEncodingParity:
    def test_empty_edge_graphs_have_shape_2_by_0(self):
        sq_state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        nodes, edge_index, edge_attr = board_to_graph(sq_state, player_number=1, board_size=1)
        assert nodes.shape == (1, 32)
        assert edge_index.shape == (2, 0)
        assert edge_attr.shape == (0, 12)

        hex_state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
        h_nodes, h_edge_index, h_edge_attr = board_to_graph_hex(
            hex_state, player_number=1, radius=0
        )
        assert h_nodes.shape == (1, 32)
        assert h_edge_index.shape == (2, 0)
        assert h_edge_attr.shape == (0, 12)

    def test_graph_encoding_validates_dimensions_and_bounds(self):
        sq_state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        with pytest.raises(ValueError, match="board_size"):
            board_to_graph(sq_state, player_number=1, board_size=0)
        with pytest.raises(ValueError, match="node_feature_dim"):
            board_to_graph(sq_state, player_number=1, node_feature_dim=len(NODE_FEATURE_IDX) - 1)

        hex_state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
        with pytest.raises(ValueError, match="radius"):
            board_to_graph_hex(hex_state, player_number=1, radius=-1)
        with pytest.raises(ValueError, match="node_feature_dim"):
            board_to_graph_hex(
                hex_state, player_number=1, radius=4, node_feature_dim=len(NODE_FEATURE_IDX) - 1
            )

    def test_cached_topology_returns_isolated_clones(self):
        sq_state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        _, ei1, ea1 = board_to_graph(sq_state, player_number=1, board_size=8)
        orig_ei = ei1.clone()
        orig_ea = ea1.clone()
        ei1.fill_(-1)
        ea1.fill_(99.0)
        _, ei2, ea2 = board_to_graph(sq_state, player_number=1, board_size=8)
        assert torch.equal(ei2, orig_ei)
        assert torch.equal(ea2, orig_ea)

        hex_state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
        _, hei1, hea1 = board_to_graph_hex(hex_state, player_number=1, radius=4)
        orig_hei = hei1.clone()
        orig_hea = hea1.clone()
        hei1.fill_(-1)
        hea1.fill_(99.0)
        _, hei2, hea2 = board_to_graph_hex(hex_state, player_number=1, radius=4)
        assert torch.equal(hei2, orig_hei)
        assert torch.equal(hea2, orig_hea)


class TestGnnPolicyParity:
    def test_graph_attention_pooling_small_dim_and_empty_input(self):
        pool = GraphAttentionPooling(hidden_dim=1)
        x = torch.randn(3, 1)
        out = pool(x)
        assert out.shape == (1, 1)

        empty = torch.empty((0, 4))
        pool4 = GraphAttentionPooling(hidden_dim=4)
        out_empty = pool4(empty)
        assert out_empty.shape == (0, 4)

    def test_gnn_policy_validates_conv_type_and_gat_heads(self, monkeypatch):
        class _DummyConv(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()

            def forward(self, x, edge_index):
                return x

        monkeypatch.setattr(gnn_policy, "HAS_PYG", True)
        monkeypatch.setattr(gnn_policy, "SAGEConv", _DummyConv, raising=False)
        monkeypatch.setattr(gnn_policy, "GATConv", _DummyConv, raising=False)

        with pytest.raises(ValueError, match="conv_type"):
            gnn_policy.GNNPolicyNet(conv_type="gcn")

        with pytest.raises(ValueError, match="divisible by num_heads"):
            gnn_policy.GNNPolicyNet(conv_type="gat", hidden_dim=10, num_heads=4)

        with pytest.raises(ValueError, match="Unknown board_type"):
            create_gnn_policy(board_type="unknown_board")

        with pytest.raises(ValueError, match="Unknown variant"):
            create_gnn_policy(board_type="square8", variant="turbo")
