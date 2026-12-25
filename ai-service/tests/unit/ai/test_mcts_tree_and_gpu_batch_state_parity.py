"""RED->GREEN regression tests for mcts_tree.py and gpu_batch_state.py (Wave 54)."""

from __future__ import annotations

import math
import random
from datetime import datetime
from types import SimpleNamespace

import pytest
import torch

from app.ai import mcts_tree as mcts_tree_mod
from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_game_types import (
    GamePhase as GPUGamePhase,
    GameStatus as GPUGameStatus,
    MoveType as GPUMoveType,
)
from app.ai.mcts_tree import MCTSNode, MCTSNodeLite, MCTSSearchSupportMixin, policy_move_key
from app.models import (
    BoardState,
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    Move,
    MoveType,
    Player,
    Position,
    RingStack,
    TimeControl,
)


class _DummyMCTSHelper(MCTSSearchSupportMixin):
    def __init__(self) -> None:
        self.rng = random.Random(42)
        self.self_play = True
        self._dirichlet_applied_this_search = False
        self.root_dirichlet_alpha = -1.0  # invalid alpha should fall back safely
        self.root_noise_fraction = 1.5  # out-of-range epsilon should clamp to [0, 1]


def _make_sample_gamestate(board_type: BoardType, num_players: int = 2) -> GameState:
    now = datetime.now()
    if board_type == BoardType.HEX8:
        size = 9
        pos = Position(x=-2, y=1, z=1)
        pos_key = "-2,1,1"
        to_pos = Position(x=-1, y=1, z=0)
    else:
        size = 8
        pos = Position(x=2, y=5)
        pos_key = "2,5"
        to_pos = Position(x=4, y=3)

    stack = RingStack(
        position=pos,
        rings=[2, 1, 1],  # P2 buried at bottom, P1 cap of height 2 on top
        stackHeight=3,
        capHeight=2,
        controllingPlayer=1,
    )
    board = BoardState(
        type=board_type,
        size=size,
        stacks={pos_key: stack},
        markers={},
        collapsedSpaces={},
    )
    players = [
        Player(
            id=f"player-{p}",
            username=f"P{p}",
            type="ai",
            playerNumber=p,
            isReady=True,
            timeRemaining=600000,
            ringsInHand=15,
            eliminatedRings=0,
            territorySpaces=4 if p == 1 else 2,
        )
        for p in range(1, num_players + 1)
    ]
    mv = Move(
        id="m1",
        type=MoveType.MOVE_STACK,
        player=1,
        from_pos=pos,
        to=to_pos,
        phase=GamePhase.MOVEMENT,
    )
    gs = GameState(
        id="gs-1",
        boardType=board_type,
        board=board,
        players=players,
        currentPhase=GamePhase.MOVEMENT,
        currentPlayer=1,
        moveHistory=[mv],
        timeControl=TimeControl(initialTime=600000, increment=0, type="none"),
        gameStatus=GameStatus.ACTIVE,
        winner=None,
        createdAt=now,
        lastMoveAt=now,
        isRated=False,
        maxPlayers=num_players,
        totalRingsInPlay=33,
        totalRingsEliminated=0,
        victoryThreshold=18,
        territoryVictoryThreshold=33,
    )
    gs.must_move_from_stack_key = pos_key
    return gs


# =============================================================================
# mcts_tree.py RED->GREEN tests
# =============================================================================


class TestMCTSTreeParity:
    def test_sample_child_by_temperature_no_underflow_at_small_or_nan_temperature(self):
        """Small temperature (0.0005) must not underflow probs**2000 to all-zeros and crash rng.choices."""
        helper = _DummyMCTSHelper()
        c0 = SimpleNamespace(visits=60, move="m0")
        c1 = SimpleNamespace(visits=40, move="m1")

        chosen = helper._sample_child_by_temperature([c0, c1], temperature=0.0005)
        assert chosen is c0

        chosen_nan = helper._sample_child_by_temperature([c0, c1], temperature=float("nan"))
        assert chosen_nan is c0

    def test_normalized_entropy_sanitizes_nan_and_negative_priors(self):
        helper = _DummyMCTSHelper()
        ent_nan = helper._normalized_entropy([0.5, float("nan")])
        assert math.isfinite(ent_nan)
        assert ent_nan == 0.0

        ent_neg = helper._normalized_entropy([-0.5, 0.5])
        assert ent_neg == 0.0

    def test_root_dirichlet_noise_handles_invalid_alpha_and_epsilon_and_nan_priors(self):
        helper = _DummyMCTSHelper()
        node = SimpleNamespace(parent=None, policy_map={"a": float("nan"), "b": 0.5})
        helper._maybe_apply_root_dirichlet_noise(node, BoardType.SQUARE8)
        assert helper._dirichlet_applied_this_search is True
        vals = list(node.policy_map.values())
        assert all(math.isfinite(v) and v >= 0.0 for v in vals)
        assert sum(vals) == pytest.approx(1.0)

    def test_defer_priors_validates_length_mismatch_and_handles_nan(self):
        node = MCTSNodeLite()
        m1 = SimpleNamespace(tag="a")
        m2 = SimpleNamespace(tag="b")
        with pytest.raises(ValueError, match="length"):
            node.defer_priors([m1, m2], [0.5])

        node.defer_priors([m1, m2], [float("nan"), 0.8])
        assert node.untried_moves[0] is m2
        assert node.policy_map[str(m1)] == 0.0

    def test_extract_visit_dist_normalizes_when_child_has_none_move(self):
        helper = _DummyMCTSHelper()
        root = MCTSNodeLite()
        c_none = MCTSNodeLite(parent=root, move=None)
        c_none.visits = 5
        c_real = MCTSNodeLite(parent=root, move=SimpleNamespace(tag="m1"))
        c_real.visits = 5
        root.children = [c_none, c_real]

        moves, probs = helper._extract_visit_dist_lite(root)
        assert len(moves) == 1
        assert sum(probs) == pytest.approx(1.0)

    def test_policy_move_key_handles_string_move_type_and_is_exported(self):
        assert "policy_move_key" in mcts_tree_mod.__all__
        assert mcts_tree_mod._NNUE_POLICY_CACHE_LOCK is not None
        mv = SimpleNamespace(type="place_ring", from_pos=None, to=Position(x=1, y=2))
        assert policy_move_key(mv) == "place_ring_none_1,2"

    def test_uct_select_child_raises_clear_error_on_empty_children(self):
        n_lite = MCTSNodeLite()
        with pytest.raises(ValueError, match="children"):
            n_lite.uct_select_child()
        n_leg = MCTSNode(game_state=SimpleNamespace())
        with pytest.raises(ValueError, match="children"):
            n_leg.uct_select_child()


# =============================================================================
# gpu_batch_state.py RED->GREEN tests
# =============================================================================


class TestGPUBatchStateParity:
    def test_encode_for_nn_hex_phase_one_hot_uses_actual_game_phase_enum_values(self):
        """_encode_for_nn_hex previously compared phase against wrong literals 1..6 instead of GamePhase enums!"""
        state = BatchGameState.create_batch(
            batch_size=5,
            board_size=9,
            num_players=2,
            device=torch.device("cpu"),
            board_type="hex8",
        )
        state.current_phase[0] = GPUGamePhase.RING_PLACEMENT
        state.current_phase[1] = GPUGamePhase.MOVEMENT
        state.current_phase[2] = GPUGamePhase.CAPTURE
        state.current_phase[3] = GPUGamePhase.LINE_PROCESSING
        state.current_phase[4] = GPUGamePhase.TERRITORY_PROCESSING

        _, globals_vec = state.encode_for_nn(base_channels=10)
        # Each phase must activate its exact one-hot index 0..4
        expected = torch.eye(5, dtype=torch.float32)
        assert torch.allclose(globals_vec[:, :5], expected)

    def test_from_game_states_preserves_move_history_row_col_order_and_hex_offset(self):
        """from_game_states must store (from_y, from_x, to_y, to_x) without swapping x/y, and offset hex coords."""
        # Square8: from=(x=2, y=5) -> (row=5, col=2), to=(x=4, y=3) -> (row=3, col=4)
        gs_sq = _make_sample_gamestate(BoardType.SQUARE8)
        batch_sq = BatchGameState.from_single_game(gs_sq, device=torch.device("cpu"))
        moves_sq = batch_sq.extract_move_history(0)
        assert moves_sq[0]["from_pos"] == (5, 2)
        assert moves_sq[0]["to_pos"] == (3, 4)

        # Hex8 (radius=4): from=(x=-2, y=1) -> (row=5, col=2), to=(x=-1, y=1) -> (row=5, col=3)
        gs_hex = _make_sample_gamestate(BoardType.HEX8)
        batch_hex = BatchGameState.from_single_game(gs_hex, device=torch.device("cpu"))
        moves_hex = batch_hex.extract_move_history(0)
        assert moves_hex[0]["from_pos"] == (5, 2)
        assert moves_hex[0]["to_pos"] == (5, 3)

    def test_from_single_game_and_to_game_state_roundtrip_buried_territory_and_hex_must_move(self):
        """Round-trip must populate buried_at/ring_under_cap/must_move_from and restore territorySpaces & 3D hex key."""
        gs_hex = _make_sample_gamestate(BoardType.HEX8)
        batch = BatchGameState.from_single_game(gs_hex, device=torch.device("cpu"))

        # Stack at cube (-2, 1, 1) -> canvas (row=5, col=2) has rings [2, 1, 1], cap_h=2
        assert batch.buried_at[0, 2, 5, 2].item() == 1
        assert batch.ring_under_cap[0, 5, 2].item() == 2
        assert batch.must_move_from_y[0].item() == 5
        assert batch.must_move_from_x[0].item() == 2

        restored = batch.to_game_state(0)
        assert restored.must_move_from_stack_key == "-2,1,1"
        assert restored.players[0].territory_spaces == 4
        assert restored.players[1].territory_spaces == 2

    def test_single_and_batch_tiebreaker_agree_on_3p_tied_markers(self):
        """Single-game _determine_tiebreaker must agree with the batch labels when top markers tie."""
        state = BatchGameState.create_batch(
            batch_size=1,
            board_size=8,
            num_players=3,
            device=torch.device("cpu"),
        )
        state.winner[0] = 1
        state.game_status[0] = GPUGameStatus.COMPLETED
        state.move_history[0, 0, 0] = GPUMoveType.MOVEMENT
        state.move_history[0, 0, 1] = 1
        state.move_count[0] = 1
        # P1 and P2 tied at 2 markers, P3 has 0 -> NOT a unique markers win; must fall through to last_actor
        state.marker_owner[0, 0, 0] = 1
        state.marker_owner[0, 0, 1] = 1
        state.marker_owner[0, 1, 0] = 2
        state.marker_owner[0, 1, 1] = 2

        single_vt, single_tb = state.derive_victory_type(0, max_moves=500)
        batch_vts, batch_tbs = state.derive_victory_types_batch(max_moves=500)
        assert (single_vt, single_tb) == (batch_vts[0], batch_tbs[0]) == ("stalemate", "last_actor")

    def test_extract_move_history_single_matches_batch_capture_target_and_expand_validation(self):
        state = BatchGameState.create_batch(
            batch_size=1,
            board_size=8,
            num_players=2,
            device=torch.device("cpu"),
        )
        state.move_history[0, 0, 0] = GPUMoveType.OVERTAKING_CAPTURE
        state.move_history[0, 0, 1] = 1
        state.move_history[0, 0, 2] = 2
        state.move_history[0, 0, 3] = 2
        state.move_history[0, 0, 4] = 4
        state.move_history[0, 0, 5] = 2
        state.move_history[0, 0, 6] = GPUGamePhase.CAPTURE
        state.move_history[0, 0, 7] = 3
        state.move_history[0, 0, 8] = 2

        single_hist = state.extract_move_history(0)
        batch_hist = state.extract_move_history_batch_dicts()[0]
        assert single_hist == batch_hist
        assert single_hist[0]["capture_target"] == (3, 2)

        with pytest.raises(ValueError, match="n_copies"):
            state.expand_to_batch(0)
