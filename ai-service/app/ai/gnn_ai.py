#!/usr/bin/env python3
"""GNN-based AI player for RingRift.

This module provides a Graph Neural Network based AI that uses
message passing to understand board connectivity and territory control.

Key advantages over CNN:
- Natural hex geometry handling (6-connectivity)
- Better generalization (no overfitting)
- 18x smaller model size
- 4x faster training

Usage:
    from app.ai.gnn_ai import GNNAI, create_gnn_ai

    ai = create_gnn_ai(
        player_number=1,
        model_path="models/gnn_hex8_2p/gnn_policy_best.pt",
    )
    move = ai.select_move(state)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from app.models import AIConfig, BoardType
from app.game_engine import GameEngine
from app.ai.base import BaseAI
from app.ai.canonical_move_encoding import encode_move_for_board
from app.ai.neural_net.graph_encoding import board_to_graph, board_to_graph_hex

if TYPE_CHECKING:
    from app.models import GameState, Move

logger = logging.getLogger(__name__)
_PYG_WARNING_EMITTED = False


def _warn_pyg_once(message: str) -> None:
    """Log PyG warnings once per process."""
    global _PYG_WARNING_EMITTED
    if _PYG_WARNING_EMITTED:
        return
    logger.warning(message)
    _PYG_WARNING_EMITTED = True

# Check for PyTorch Geometric
try:
    from torch_geometric.data import Data, Batch
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    Data = None
    Batch = None
    _warn_pyg_once("PyTorch Geometric not installed - GNN AI unavailable")


def _load_checkpoint(model_path: str | Path, device: str):
    """Load a torch checkpoint using safe loading (tries weights_only=True first)."""
    from app.utils.torch_utils import safe_load_checkpoint
    return safe_load_checkpoint(model_path, map_location=device)


class GNNAI(BaseAI):
    """Graph Neural Network AI player.

    Uses a trained GNN policy network to select moves.
    Naturally handles hex board connectivity through message passing.

    Inherits from BaseAI to comply with factory contract, providing:
    - RNG seeding and reproducibility
    - Rules engine integration
    - Standard AI interface (select_move, evaluate_position)
    """

    def __init__(
        self,
        player_number: int,
        config: AIConfig,
        model_path: str | Path | None = None,
        device: str = "cpu",
        temperature: float = 1.0,
    ):
        """Initialize GNN AI.

        Args:
            player_number: Player number (1-4)
            config: AI configuration
            model_path: Path to trained model checkpoint
            device: Device to use (cpu, cuda, mps)
            temperature: Softmax temperature for action selection
        """
        super().__init__(player_number, config)
        self.device = device
        self.temperature = temperature
        self.model = None
        self.action_space_size = 4132  # Default for hex8

        if model_path:
            self.load_model(model_path)

    def _is_gnn_checkpoint(self, ckpt: dict) -> bool:
        """Detect if checkpoint is a GNN model (vs CNN).

        GNN checkpoints have specific signatures:
        - Top-level keys: conv_type, num_layers (GNN-specific config)
        - State dict keys: convs.*, global_*, lin_* (GNN layer names)

        CNN checkpoints have:
        - State dict keys: conv1.*, res_blocks.*, policy_fc.* (CNN layer names)
        """
        # Check for GNN-specific top-level config keys
        if ckpt.get("conv_type") is not None:
            return True

        # Check state dict key patterns
        state_dict = ckpt.get("model_state_dict", ckpt)
        if not isinstance(state_dict, dict):
            return False

        keys = set(state_dict.keys())

        # GNN signatures: convs.*, global_mlp.*, lin_policy.*
        gnn_prefixes = ("convs.", "global_mlp.", "lin_policy.", "lin_value.")
        has_gnn_keys = any(any(k.startswith(p) for p in gnn_prefixes) for k in keys)

        # CNN signatures: conv1.*, res_blocks.*, policy_fc.*
        cnn_prefixes = ("conv1.", "res_blocks.", "policy_fc.", "value_fc.")
        has_cnn_keys = any(any(k.startswith(p) for p in cnn_prefixes) for k in keys)

        # If has GNN keys and no CNN keys, it's a GNN checkpoint
        if has_gnn_keys and not has_cnn_keys:
            return True

        # If has CNN keys, it's not a GNN checkpoint
        if has_cnn_keys:
            return False

        # Default: check for GNN-specific versioning metadata
        versioning = ckpt.get("_versioning_metadata", {})
        model_name = versioning.get("model", "")
        if "gnn" in model_name.lower():
            return True

        return False

    def load_model(self, model_path: str | Path):
        """Load trained GNN model.

        If the checkpoint is not a GNN model (e.g., CNN), logs a warning
        and falls back to random move selection.
        """
        from app.ai.neural_net.gnn_policy import GNNPolicyNet

        if not HAS_PYG:
            _warn_pyg_once("PyTorch Geometric not installed; skipping GNN model load")
            return

        try:
            ckpt = _load_checkpoint(model_path, self.device)
        except Exception as e:
            logger.warning(f"Failed to load checkpoint {model_path}: {e}")
            return

        # Check if this is actually a GNN checkpoint
        if not self._is_gnn_checkpoint(ckpt):
            logger.warning(
                f"Checkpoint {model_path} is not a GNN model (appears to be CNN). "
                f"Falling back to random move selection. Use model_type='cnn' for CNN models."
            )
            return

        # Extract action_space_size with fallback chain:
        # 1. Top-level action_space_size (GNN format)
        # 2. Nested _versioning_metadata.config.policy_size (RingRiftCNN_v4 format)
        # 3. Default 4132 (hex8 action space)
        action_space = ckpt.get("action_space_size")
        if action_space is None:
            versioning = ckpt.get("_versioning_metadata", {})
            config = versioning.get("config", {})
            action_space = config.get("policy_size", self.action_space_size)

        try:
            self.model = GNNPolicyNet(
                node_feature_dim=32,
                hidden_dim=ckpt.get("hidden_dim", 128),
                num_layers=ckpt.get("num_layers", 6),
                conv_type=ckpt.get("conv_type", "sage"),
                action_space_size=action_space,
                global_feature_dim=20,
            )
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.to(self.device)
            self.model.eval()

            self.action_space_size = action_space
            self.board_type = ckpt.get("board_type", "hex8")

            logger.info(
                f"Loaded GNN model: val_acc={ckpt.get('val_acc', 0):.4f}, "
                f"action_space={self.action_space_size}"
            )
        except RuntimeError as e:
            logger.warning(
                f"Failed to load GNN model from {model_path}: {e}. "
                f"State dict may not match GNNPolicyNet architecture. "
                f"Falling back to random move selection."
            )

    def _state_to_graph(self, state: "GameState") -> "Data":
        """Convert game state to graph format for GNN.

        Automatically detects board type and uses the appropriate encoding:
        - board_to_graph() for square boards (4-connectivity)
        - board_to_graph_hex() for hex boards (6-connectivity)
        """
        board_type = getattr(state.board, 'type', BoardType.HEX8)

        # Square boards use 4-connectivity
        if board_type in (BoardType.SQUARE8, BoardType.SQUARE19):
            board_size = 8 if board_type == BoardType.SQUARE8 else 19
            node_features, edge_index, _ = board_to_graph(
                state, self.player_number, board_size=board_size, node_feature_dim=32
            )
        # Hex boards use 6-connectivity
        else:
            radius = 4 if board_type == BoardType.HEX8 else 12
            node_features, edge_index, _ = board_to_graph_hex(
                state, self.player_number, radius=radius, node_feature_dim=32
            )

        return Data(
            x=node_features.to(self.device),
            edge_index=edge_index.to(self.device),
        )

    def _get_global_features(self, state: "GameState") -> np.ndarray:
        """Extract global features from game state."""
        features = np.zeros(20, dtype=np.float32)

        # Turn information (use move_history length as proxy for turn)
        turn_number = len(state.move_history) if hasattr(state, 'move_history') else 0
        features[0] = turn_number / 100.0
        features[1] = self.player_number / 4.0
        features[2] = (state.current_player or 1) / 4.0

        # Game phase
        if hasattr(state, 'current_phase') and state.current_phase:
            phase_str = str(state.current_phase.value if hasattr(state.current_phase, 'value') else state.current_phase)
            phase_idx = {"setup": 0, "play": 1, "scoring": 2, "placement": 1, "movement": 1}.get(
                phase_str.lower(), 1
            )
            features[3 + phase_idx] = 1.0

        # Player resources
        if hasattr(state, 'players') and state.players:
            for i, player in enumerate(state.players[:4]):
                rings = getattr(player, 'rings_in_hand', None)
                if rings is None:
                    rings = getattr(player, 'rings_remaining', None)
                if rings is not None:
                    features[7 + i] = rings / 10.0

        return features

    def _sample_weighted_index(self, weights: np.ndarray) -> int:
        """Sample an index from normalized probabilities using BaseAI's seeded rng."""
        r = self.rng.random()
        acc = 0.0
        for i, w in enumerate(weights):
            acc += float(w)
            if r <= acc:
                return i
        return len(weights) - 1

    def select_move(self, state: "GameState") -> "Move | None":
        """Select move using GNN policy.

        Args:
            state: Current game state

        Returns:
            Selected move or None if no legal moves
        """
        legal_moves = GameEngine.get_valid_moves(state, self.player_number)

        if not legal_moves:
            # Check for bookkeeping moves
            req = GameEngine.get_phase_requirement(state, self.player_number)
            if req:
                return GameEngine.synthesize_bookkeeping_move(req, state)
            return None

        if len(legal_moves) == 1:
            return legal_moves[0]

        if self.model is None:
            # Fallback to seeded random if no model loaded
            return self.rng.choice(legal_moves)

        # Convert state to graph
        graph = self._state_to_graph(state)
        globals_ = self._get_global_features(state)
        globals_t = torch.tensor(globals_, dtype=torch.float32).unsqueeze(0).to(self.device)

        # Forward pass
        with torch.no_grad():
            policy_logits, value = self.model(
                x=graph.x,
                edge_index=graph.edge_index,
                batch=torch.zeros(graph.x.size(0), dtype=torch.long, device=self.device),
                globals_=globals_t,
            )

        raw_logits = policy_logits[0].detach().cpu().numpy()

        # Greedy selection when temperature <= 0 (avoids ZeroDivisionError / NaN)
        if self.temperature <= 0.0:
            best_idx = 0
            best_logit = float("-inf")
            for i, move in enumerate(legal_moves):
                action_idx = encode_move_for_board(move, state)
                score = (
                    float(raw_logits[action_idx])
                    if 0 <= action_idx < len(raw_logits)
                    else float("-inf")
                )
                if score > best_logit:
                    best_logit = score
                    best_idx = i
            return legal_moves[best_idx]

        # Apply temperature and get probabilities
        logits = policy_logits[0] / self.temperature
        probs = F.softmax(logits, dim=-1).detach().cpu().numpy()

        # Get probability for each legal move using canonical encoding
        move_probs = []
        valid_moves = []
        for move in legal_moves:
            action_idx = encode_move_for_board(move, state)
            if action_idx >= 0 and action_idx < len(probs):
                move_probs.append(probs[action_idx])
                valid_moves.append(move)
            else:
                # Fallback: assign small probability for moves we can't encode
                move_probs.append(1e-6)
                valid_moves.append(move)

        if not valid_moves:
            return legal_moves[0]

        # Normalize and select
        weights = np.array(move_probs, dtype=np.float64)
        weights_sum = weights.sum()

        if weights_sum < 1e-10 or not np.isfinite(weights_sum):
            # All probabilities are essentially zero - fall back to uniform
            logger.warning("GNN policy has near-zero probability for all moves, using uniform sampling")
            idx = self.rng.randrange(len(valid_moves))
        else:
            weights = weights / weights_sum
            # Clip and renormalize to avoid numerical issues
            weights = np.clip(weights, 0, 1)
            weights = weights / weights.sum()
            idx = self._sample_weighted_index(weights)

        return valid_moves[idx]

    def get_move(self, state: "GameState") -> "Move | None":
        """Alias for select_move."""
        return self.select_move(state)

    def get_value(self, state: "GameState") -> float:
        """Get value estimate for current state."""
        if self.model is None:
            return 0.0

        graph = self._state_to_graph(state)
        globals_ = self._get_global_features(state)
        globals_t = torch.tensor(globals_, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            _, value = self.model(
                x=graph.x,
                edge_index=graph.edge_index,
                batch=torch.zeros(graph.x.size(0), dtype=torch.long, device=self.device),
                globals_=globals_t,
            )

        # Return value for this AI's seat on multiplayer value heads, else scalar slot 0
        if value.dim() >= 2 and value.shape[1] >= self.player_number:
            return float(value[0, self.player_number - 1].item())
        return float(value.reshape(-1)[0].item())

    def evaluate_position(self, game_state: "GameState") -> float:
        """Evaluate the current position from this AI's perspective.

        Required by BaseAI contract. Delegates to get_value() which
        returns the neural network's value estimate.

        Args:
            game_state: Current game state

        Returns:
            Evaluation score (positive = good for this AI)
        """
        return self.get_value(game_state)

    def get_policy_batch(
        self,
        states: list["GameState"],
    ) -> list[np.ndarray]:
        """Get policy probabilities for multiple states in one forward pass.

        This is more efficient than calling select_move() repeatedly
        when evaluating multiple positions (e.g., in tournaments).

        Args:
            states: List of game states to evaluate

        Returns:
            List of probability arrays (one per state)
        """
        if self.model is None or not states:
            return [np.ones(self.action_space_size) / self.action_space_size] * len(states)

        # Convert all states to graphs
        graphs = [self._state_to_graph(s) for s in states]
        globals_list = [self._get_global_features(s) for s in states]

        # Batch graphs using PyG Batch
        batched = Batch.from_data_list(graphs)
        globals_t = torch.tensor(
            np.stack(globals_list), dtype=torch.float32
        ).to(self.device)

        # Single forward pass for all states
        with torch.no_grad():
            policy_logits, _ = self.model(
                x=batched.x,
                edge_index=batched.edge_index,
                batch=batched.batch,
                globals_=globals_t,
            )

        # Apply temperature and convert to probabilities
        logits = policy_logits / self.temperature
        probs = F.softmax(logits, dim=-1).cpu().numpy()

        return [probs[i] for i in range(len(states))]

    def get_values_batch(
        self,
        states: list["GameState"],
    ) -> list[float]:
        """Get value estimates for multiple states in one forward pass.

        Args:
            states: List of game states to evaluate

        Returns:
            List of value estimates (one per state)
        """
        if self.model is None or not states:
            return [0.0] * len(states)

        # Convert all states to graphs
        graphs = [self._state_to_graph(s) for s in states]
        globals_list = [self._get_global_features(s) for s in states]

        # Batch graphs
        batched = Batch.from_data_list(graphs)
        globals_t = torch.tensor(
            np.stack(globals_list), dtype=torch.float32
        ).to(self.device)

        # Single forward pass
        with torch.no_grad():
            _, values = self.model(
                x=batched.x,
                edge_index=batched.edge_index,
                batch=batched.batch,
                globals_=globals_t,
            )

        return [values[i, 0].item() for i in range(len(states))]

    def select_moves_batch(
        self,
        states: list["GameState"],
        player_numbers: list[int] | None = None,
    ) -> list["Move | None"]:
        """Select moves for multiple states efficiently.

        Uses batched inference for the forward pass, then samples
        moves for each state individually.

        Args:
            states: List of game states
            player_numbers: Optional list of player numbers (defaults to self.player_number)

        Returns:
            List of selected moves (one per state)
        """
        if not states:
            return []

        if player_numbers is None:
            player_numbers = [self.player_number] * len(states)

        # Get batched policy probabilities
        probs_list = self.get_policy_batch(states)

        moves = []
        for state, probs, player in zip(states, probs_list, player_numbers):
            legal_moves = GameEngine.get_valid_moves(state, player)

            if not legal_moves:
                # Check for bookkeeping moves
                req = GameEngine.get_phase_requirement(state, player)
                if req:
                    moves.append(GameEngine.synthesize_bookkeeping_move(req, state))
                else:
                    moves.append(None)
                continue

            if len(legal_moves) == 1:
                moves.append(legal_moves[0])
                continue

            # Get probability for each legal move
            move_probs = []
            valid_moves = []
            for move in legal_moves:
                action_idx = encode_move_for_board(move, state)
                if 0 <= action_idx < len(probs):
                    move_probs.append(probs[action_idx])
                    valid_moves.append(move)
                else:
                    move_probs.append(1e-6)
                    valid_moves.append(move)

            if not valid_moves:
                moves.append(legal_moves[0])
                continue

            # Normalize and sample
            weights = np.array(move_probs, dtype=np.float64)
            weights_sum = weights.sum()

            if weights_sum < 1e-10:
                idx = np.random.randint(len(valid_moves))
            else:
                weights = weights / weights_sum
                weights = np.clip(weights, 0, 1)
                weights = weights / weights.sum()
                idx = np.random.choice(len(valid_moves), p=weights)

            moves.append(valid_moves[idx])

        return moves


def create_gnn_ai(
    player_number: int,
    model_path: str | Path | None = None,
    config: AIConfig | None = None,
    device: str = "cpu",
    **kwargs,
) -> GNNAI:
    """Factory function to create GNN AI.

    Args:
        player_number: Player number (1-4)
        model_path: Path to trained model (default: best hex8 model)
        config: AI configuration
        device: Device to use
        **kwargs: Additional GNNAI parameters

    Returns:
        Configured GNNAI instance
    """
    if config is None:
        config = AIConfig(difficulty=6)

    if model_path is None:
        # Default to best available model
        default_path = Path("models/gnn_hex8_2p/gnn_policy_best.pt")
        if default_path.exists():
            model_path = default_path
        else:
            logger.warning("No GNN model found, using untrained network")

    return GNNAI(
        player_number=player_number,
        config=config,
        model_path=model_path,
        device=device,
        **kwargs,
    )


__all__ = ["GNNAI", "create_gnn_ai"]
