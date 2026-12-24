"""Universal AI Wrapper for RingRift.

This module provides a wrapper that can play games using ANY model architecture
(NNUE, CNN, Hex, experimental). The wrapper automatically detects the model type
and uses the appropriate play strategy.

Usage:
    from app.ai.unified_loader import UnifiedModelLoader
    from app.ai.universal_ai import UniversalAI

    loader = UnifiedModelLoader()
    loaded = loader.load("models/my_model.pth", BoardType.SQUARE8)
    ai = UniversalAI(player_number=1, config=config, loaded_model=loaded)
    move = ai.select_move(game_state)
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from app.ai.base import BaseAI
from app.ai.heuristic_ai import HeuristicAI
from app.ai.unified_loader import (
    LoadedModel,
    ModelArchitecture,
    UnifiedModelLoader,
)
from app.models import AIConfig, BoardType, GameState, Move

if TYPE_CHECKING:
    from app.ai.mutable import MutableGameState

logger = logging.getLogger(__name__)

# Earlier positions stacked behind the current one; the training export's default.
HISTORY_LENGTH = 3


class UniversalAI(BaseAI):
    """Universal AI wrapper that can play games using ANY model architecture.

    Wraps any loaded model (NNUE, CNN, Hex) with the appropriate play strategy
    based on the model's output signature:

    - Value-only models (NNUE): Use MinimaxAI with neural evaluation
    - Policy+Value models: Use direct policy selection or MCTS

    The wrapper automatically handles:
    - Feature extraction for different architectures
    - Move encoding/decoding for policy heads
    - Perspective rotation for correct player evaluation
    - Fallback to heuristic on any model failure
    """

    def __init__(
        self,
        player_number: int,
        config: AIConfig,
        loaded_model: LoadedModel | None = None,
        checkpoint_path: str | Path | None = None,
        board_type: BoardType | None = None,
        num_players: int = 2,
        use_mcts: bool = False,
        mcts_simulations: int = 800,  # AlphaZero-quality (was 100)
        policy_temperature: float = 0.1,
    ):
        """Initialize the UniversalAI.

        Args:
            player_number: Player number this AI controls (1-based).
            config: AI configuration.
            loaded_model: Pre-loaded model from UnifiedModelLoader.
            checkpoint_path: Path to load model from (if loaded_model is None).
            board_type: Board type for the game.
            num_players: Number of players in the game.
            use_mcts: Whether to use MCTS for policy models.
            mcts_simulations: Number of MCTS simulations (if use_mcts=True).
            policy_temperature: Temperature for policy sampling.
        """
        super().__init__(player_number, config)

        if num_players not in (2, 3, 4):
            raise ValueError(f"num_players must be in (2, 3, 4), got {num_players!r}")
        if mcts_simulations <= 0:
            raise ValueError(f"mcts_simulations must be > 0, got {mcts_simulations!r}")
        if not math.isfinite(policy_temperature) or policy_temperature < 0.0:
            raise ValueError(
                f"policy_temperature must be finite and >= 0, got {policy_temperature!r}"
            )

        self.board_type = board_type or config.board_type or BoardType.SQUARE8
        self.num_players = num_players
        self.use_mcts = use_mcts
        self.mcts_simulations = mcts_simulations
        self.policy_temperature = policy_temperature

        # Load model if not provided
        if loaded_model is None and checkpoint_path is not None:
            loader = UnifiedModelLoader()
            loaded_model = loader.load(
                checkpoint_path,
                board_type=self.board_type,
                num_players=num_players,
                allow_fresh=True,
            )

        self.loaded_model = loaded_model

        # Fallback heuristic AI (always available)
        self._fallback_ai = HeuristicAI(player_number, config)

        # Feature & action encoders (lazy initialized)
        self._encoder = None
        self._action_encoder = None

        # The training export's encoder, and the game's last positions as
        # (state, frame), oldest first. Filled by observe_position().
        self._export_encoder: Any | None = None
        self._observed: list[tuple[GameState, np.ndarray]] = []

    def reset_for_new_game(self, *, rng_seed: int | None = None) -> None:
        """Also forget the positions of the previous game."""
        super().reset_for_new_game(rng_seed=rng_seed)
        self._observed.clear()

    def observe_position(self, game_state: GameState) -> None:
        """Remember a position of the game, whoever is to move.

        CNN and hex networks are trained on the current position plus the ones
        just before it, one per move by any player. ``select_move`` only sees
        this player's own turns, so the match loop has to show every position,
        in order, before each move. Without that the current position is
        repeated in place of the earlier ones, which no network was trained on.
        """
        if self.loaded_model is None or self.loaded_model.architecture in (
            ModelArchitecture.NNUE_VALUE_ONLY,
            ModelArchitecture.NNUE_WITH_POLICY,
        ):
            return
        if not game_state.move_history:
            self._observed.clear()
        try:
            frame, _ = self._export_input(game_state, [], 0)
        except (RuntimeError, ValueError, TypeError, AttributeError, IndexError, KeyError, ImportError) as e:
            logger.warning(f"UniversalAI: could not encode a position of the game: {e}")
            self._observed.clear()
            return
        self._observed.append((game_state, frame))
        del self._observed[: -(HISTORY_LENGTH + 1)]

    def _export_input(
        self, game_state: GameState, frames: list[np.ndarray], history_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode a position exactly as the training export does."""
        from app.training.export_core import encode_state_with_history

        if self._export_encoder is None:
            if self.board_type in (BoardType.HEX8, BoardType.HEXAGONAL):
                self._export_encoder = SimpleNamespace(_hex_encoder=self._get_encoder())
            else:
                from app.ai.neural_net import NeuralNetAI

                # Without a board type it loads no network; only its encoder is used.
                self._export_encoder = NeuralNetAI(self.player_number, self.config)
        return encode_state_with_history(self._export_encoder, game_state, frames, history_length)

    def _policy_input(self, encoder: Any, game_state: GameState) -> tuple[np.ndarray, np.ndarray]:
        """Network input for the position to move in."""
        if self._observed and self._observed[-1][0] is game_state:
            frames = [frame for _, frame in self._observed[:-1]]
            return self._export_input(game_state, frames, HISTORY_LENGTH)
        if hasattr(encoder, "encode"):
            return encoder.encode(game_state)
        return encoder.extract(game_state), np.zeros(20)  # Legacy encoder

    def _get_action_encoder(self):
        """Get the canonical action encoder for this board type."""
        if self._action_encoder is not None:
            return self._action_encoder

        if self.board_type == BoardType.SQUARE8:
            from app.ai.neural_net.square_encoding import ActionEncoderSquare8

            self._action_encoder = ActionEncoderSquare8()
        elif self.board_type == BoardType.SQUARE19:
            from app.ai.neural_net.square_encoding import ActionEncoderSquare19

            self._action_encoder = ActionEncoderSquare19()
        elif self.board_type == BoardType.HEX8:
            from app.ai.neural_net.hex_encoding import ActionEncoderHex

            self._action_encoder = ActionEncoderHex(board_size=9)
        elif self.board_type == BoardType.HEXAGONAL:
            from app.ai.neural_net.hex_encoding import ActionEncoderHex

            self._action_encoder = ActionEncoderHex(board_size=25)
        return self._action_encoder

    def _get_board_grid_size(self) -> int:
        """Return canonical spatial grid size for NNUE flat position indexing."""
        if self.board_type == BoardType.SQUARE8:
            return 8
        if self.board_type == BoardType.SQUARE19:
            return 19
        if self.board_type == BoardType.HEX8:
            return 9
        if self.board_type == BoardType.HEXAGONAL:
            return 25
        return 8

    def _call_cnn_model(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        g: torch.Tensor,
        game_state: GameState,
    ):
        """Invoke a CNN/Hex model with the arguments its forward() expects."""
        import inspect

        device = x.device
        sig = inspect.signature(model.forward)
        params = list(sig.parameters.keys())

        heuristics_tensor = None
        if hasattr(model, "num_heuristics") and getattr(model, "num_heuristics", 0) > 0:
            try:
                from app.training.fast_heuristic_features import NUM_HEURISTIC_FEATURES

                num_h = model.num_heuristics
                player = game_state.current_player if hasattr(game_state, "current_player") else 1
                # Same choice as NeuralNetAI: 21-wide networks are trained on the
                # fast features, which are not the first 21 full ones.
                if num_h != NUM_HEURISTIC_FEATURES:
                    from app.training.fast_heuristic_features import (
                        extract_full_heuristic_features,
                    )

                    h = extract_full_heuristic_features(game_state, player, normalize=True)
                    h = h[:num_h]
                else:
                    from app.training.fast_heuristic_features import (
                        extract_heuristic_features,
                    )

                    h = extract_heuristic_features(game_state, player, normalize=True)
                heuristics_tensor = torch.tensor(h, dtype=torch.float32, device=device).unsqueeze(0)
            except (RuntimeError, ValueError, TypeError, ImportError) as e:
                logger.debug(f"Failed to extract heuristics: {e}")

        if len(params) >= 2 and params[1] in ("globals", "globals_vec", "g", "globals_"):
            if heuristics_tensor is not None and "heuristics" in params:
                return model(x, g, heuristics_tensor)
            return model(x, g)
        return model(x)

    def _get_encoder(self):
        """Get the appropriate feature encoder for this board type and model architecture.

        Uses the centralized get_encoder_for_board_type factory to ensure consistent
        encoder selection across the codebase.
        """
        if self._encoder is not None:
            return self._encoder

        try:
            from app.training.encoding import get_encoder_for_board_type

            # Determine encoder version from model architecture
            arch = self.loaded_model.architecture if self.loaded_model else None
            if arch in (ModelArchitecture.HEX_V3, ModelArchitecture.HEX_V3_LITE):
                version = "v3"
            else:
                version = "v2"

            # Use centralized factory to get the correct encoder
            self._encoder = get_encoder_for_board_type(
                self.board_type,
                version=version,
                feature_version=self.loaded_model.config.feature_version if self.loaded_model else 1,
            )

            if self._encoder is None:
                raise ValueError(f"No encoder available for board type {self.board_type}")

        except (ImportError, RuntimeError, ValueError, TypeError, AttributeError, OSError) as e:
            logger.warning(f"Failed to get encoder: {e}, using NeuralNetAI fallback")
            # Fallback to NeuralNetAI which has built-in encoding
            from app.ai.neural_net import NeuralNetAI

            # Create a minimal NeuralNetAI just for encoding
            self._encoder = NeuralNetAI(
                self.player_number,
                self.config,
                board_type=self.board_type,
            )

        return self._encoder

    def select_move(self, game_state: GameState) -> Move | None:
        """Select the best move for the current game state.

        Uses the appropriate strategy based on model architecture:
        - NNUE: Minimax search with neural evaluation
        - CNN/Hex: Direct policy or MCTS

        Falls back to heuristic AI on any failure.
        """
        if self.loaded_model is None:
            move = self._fallback_ai.select_move(game_state)
            if move is not None:
                self.move_count += 1
            return move

        arch = self.loaded_model.architecture

        try:
            if arch == ModelArchitecture.NNUE_VALUE_ONLY:
                move = self._select_move_minimax(game_state)
            elif arch == ModelArchitecture.NNUE_WITH_POLICY:
                move = self._select_move_nnue_policy(game_state)
            else:
                # CNN/Hex models with full policy
                move = self._select_move_cnn_policy(game_state)

            if move is not None:
                self.move_count += 1
                return move

        except (RuntimeError, ValueError, TypeError, AttributeError, IndexError, KeyError, ImportError, OSError) as e:
            logger.warning(f"UniversalAI: model failed, using fallback: {e}")

        # Fallback to heuristic
        move = self._fallback_ai.select_move(game_state)
        if move is not None:
            self.move_count += 1
        return move

    def _select_move_minimax(self, game_state: GameState) -> Move | None:
        """Select move using minimax with NNUE evaluation."""
        from app.ai.minimax_ai import MinimaxAI

        # Create minimax AI with custom evaluator
        minimax = MinimaxAI(self.player_number, self.config)

        # Inject custom NNUE evaluation
        model = self.loaded_model.model
        device = self.loaded_model.device

        original_evaluate = minimax._evaluate_mutable

        def custom_evaluate(state: MutableGameState) -> float:
            try:
                from app.ai.nnue import extract_features_from_mutable

                features = extract_features_from_mutable(state, self.player_number)
                features_tensor = torch.tensor(
                    features, dtype=torch.float32, device=device
                ).unsqueeze(0)

                with torch.no_grad():
                    output = model(features_tensor)
                    value = output[0] if isinstance(output, tuple) else output
                    if value.ndim >= 2 and value.shape[-1] > 1:
                        player_idx = min(max(self.player_number - 1, 0), value.shape[-1] - 1)
                        scalar = float(value[0, player_idx].item())
                    else:
                        scalar = float(value.reshape(-1)[0].item())
                    # Scale to centipawn range
                    scaled = scalar * 10000
                    if not math.isfinite(scaled):
                        raise ValueError(f"Non-finite NNUE evaluation: {scalar!r}")
                    return scaled
            except (RuntimeError, ValueError, TypeError, ImportError) as e:
                logger.debug(f"UniversalAI: NNUE evaluation failed, using heuristic fallback: {e}")
                return original_evaluate(state)

        minimax._evaluate_mutable = custom_evaluate

        return minimax.select_move(game_state)

    def _select_move_nnue_policy(self, game_state: GameState) -> Move | None:
        """Select move using NNUE policy head."""
        valid_moves = self.get_valid_moves(game_state)
        if not valid_moves:
            return None
        if len(valid_moves) == 1:
            return valid_moves[0]

        model = self.loaded_model.model
        device = self.loaded_model.device

        try:
            from app.ai.nnue import extract_features_from_gamestate

            features = extract_features_from_gamestate(game_state, self.player_number)
            features_tensor = torch.tensor(
                features, dtype=torch.float32, device=device
            ).unsqueeze(0)

            with torch.no_grad():
                _value, from_logits, to_logits = model(features_tensor)

            # Score valid moves based on from/to positions
            from_logits = from_logits.cpu().numpy()[0]
            to_logits = to_logits.cpu().numpy()[0]

            move_scores = []
            for move in valid_moves:
                # Extract from/to positions from move
                from_idx, to_idx = self._get_move_positions(move)
                score = 0.0
                if 0 <= from_idx < len(from_logits) and 0 <= to_idx < len(to_logits):
                    score = float(from_logits[from_idx] + to_logits[to_idx])
                elif 0 <= to_idx < len(to_logits):
                    # Placement moves have only `to` (no `from_pos`)
                    score = float(to_logits[to_idx])
                elif 0 <= from_idx < len(from_logits):
                    score = float(from_logits[from_idx])
                move_scores.append(score)

            # Temperature-scaled selection
            return self._sample_move(valid_moves, np.array(move_scores))

        except (RuntimeError, ValueError, TypeError, AttributeError, IndexError, KeyError, ImportError) as e:
            logger.debug(f"NNUE policy failed: {e}")
            # Fall through to minimax
            return self._select_move_minimax(game_state)

    def _select_move_cnn_policy(self, game_state: GameState) -> Move | None:
        """Select move using CNN policy head."""
        valid_moves = self.get_valid_moves(game_state)
        if not valid_moves:
            return None
        if len(valid_moves) == 1:
            return valid_moves[0]

        model = self.loaded_model.model
        device = self.loaded_model.device

        try:
            encoder = self._get_encoder()

            features, globals_vec = self._policy_input(encoder, game_state)

            with torch.no_grad():
                x = torch.tensor(features, dtype=torch.float32, device=device).unsqueeze(
                    0
                )
                g = torch.tensor(globals_vec, dtype=torch.float32, device=device).unsqueeze(
                    0
                )

                # Handle different model signatures
                if hasattr(model, "forward"):
                    output = self._call_cnn_model(model, x, g, game_state)

                    if isinstance(output, tuple) and len(output) >= 2:
                        _value, policy = output[0], output[1]
                    else:
                        # Model only returns value
                        return self._fallback_ai.select_move(game_state)
                else:
                    return self._fallback_ai.select_move(game_state)

                policy = policy.cpu().numpy()[0]

            # Score valid moves
            move_scores = []
            for move in valid_moves:
                idx = self._encode_move(move, encoder, game_state.board)
                if 0 <= idx < len(policy):
                    move_scores.append(policy[idx])
                else:
                    move_scores.append(-1e10)

            return self._sample_move(valid_moves, np.array(move_scores))

        except (RuntimeError, ValueError, TypeError, AttributeError, IndexError, KeyError, ImportError) as e:
            logger.debug(f"CNN policy failed: {e}")
            return self._fallback_ai.select_move(game_state)

    def _sample_move(
        self, moves: list[Move], scores: np.ndarray
    ) -> Move | None:
        """Sample a move based on scores with temperature."""
        if len(moves) == 0:
            return None

        raw_scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if len(raw_scores) != len(moves):
            raise ValueError(
                f"scores length ({len(raw_scores)}) must match moves length ({len(moves)})"
            )

        # If any score is +inf, pick deterministically/uniformly among +inf moves
        pos_inf_mask = np.isposinf(raw_scores)
        if np.any(pos_inf_mask):
            inf_indices = np.flatnonzero(pos_inf_mask)
            if self.policy_temperature <= 0.01 or len(inf_indices) == 1:
                return moves[int(inf_indices[0])]
            return moves[int(inf_indices[int(self.rng.random() * len(inf_indices))])]

        finite_mask = np.isfinite(raw_scores)
        if not np.any(finite_mask):
            return moves[int(self.rng.random() * len(moves))]

        if not math.isfinite(self.policy_temperature) or self.policy_temperature <= 0.01:
            # Greedy among finite scores (never let NaN win argmax)
            sanitized = np.where(finite_mask, raw_scores, -np.inf)
            best_idx = int(np.argmax(sanitized))
        else:
            # Softmax sampling over finite entries only (non-finite get prob 0)
            max_finite = float(np.max(raw_scores[finite_mask]))
            shifted = np.where(finite_mask, (raw_scores - max_finite) / self.policy_temperature, -np.inf)
            exp_scores = np.where(finite_mask, np.exp(np.clip(shifted, -700.0, 0.0)), 0.0)
            total = float(np.sum(exp_scores))

            if not math.isfinite(total) or total <= 0.0:
                probs = np.where(finite_mask, 1.0 / float(np.sum(finite_mask)), 0.0)
            else:
                probs = exp_scores / total

            # Use BaseAI seeded self.rng for deterministic reproducibility
            r = self.rng.random()
            cumulative = 0.0
            best_idx = int(np.flatnonzero(finite_mask)[-1])
            for i, p in enumerate(probs):
                cumulative += float(p)
                if r <= cumulative:
                    best_idx = i
                    break

        return moves[best_idx]

    def _get_move_positions(self, move: Move) -> tuple[int, int]:
        """Extract from/to board indices from a move."""
        try:
            from_pos = getattr(move, "from_pos", None)
            to_pos = getattr(move, "to", None)
            if to_pos is None:
                to_pos = getattr(move, "to_pos", None)
            if from_pos is None and to_pos is None:
                pos = getattr(move, "position", None)
                if pos is not None:
                    idx = self._pos_to_idx(pos)
                    return idx, idx
            from_idx = self._pos_to_idx(from_pos) if from_pos is not None else -1
            to_idx = self._pos_to_idx(to_pos) if to_pos is not None else -1
            return from_idx, to_idx
        except AttributeError as e:
            logger.debug(f"UniversalAI: Failed to extract move positions: {e}")
        return -1, -1

    def _pos_to_idx(self, pos) -> int:
        """Convert position to flat NNUE board index across square and hex boards."""
        if pos is None:
            return -1
        board_size = self._get_board_grid_size()
        if hasattr(pos, "x") and hasattr(pos, "y"):
            from app.ai.nnue_policy import pos_to_flat_index

            return pos_to_flat_index(pos, board_size, self.board_type)
        if hasattr(pos, "row") and hasattr(pos, "col"):
            row = int(pos.row)
            col = int(pos.col)
            if 0 <= row < board_size and 0 <= col < board_size:
                return row * board_size + col
            return -1
        return -1

    def _encode_move(self, move: Move, encoder, board=None) -> int:
        """Encode a move to policy index."""
        try:
            if hasattr(encoder, "encode_move"):
                if board is not None:
                    try:
                        return encoder.encode_move(move, board)
                    except TypeError:
                        return encoder.encode_move(move)
                return encoder.encode_move(move)
            if hasattr(encoder, "move_to_index"):
                return encoder.move_to_index(move)
            action_encoder = self._get_action_encoder()
            if action_encoder is not None and board is not None:
                return action_encoder.encode_move(move, board)
        except (AttributeError, TypeError, ValueError) as e:
            logger.debug(f"UniversalAI: Failed to encode move: {e}")
        return -1

    def _own_value(self, value: torch.Tensor, game_state: GameState) -> float:
        """This player's value from a CNN/Hex value output.

        Networks trained with one value per seat hold it in this seat's column.
        In all others only column 0 is trained: the value for the side to move,
        so an opponent's turn is negated. With 3-4 players that is approximate,
        and positions with different players to move should not be compared by it
        (see multiplayer_value.py).
        """
        if getattr(self.loaded_model.model, "per_player_value_heads_trained", False):
            return float(value[0, self.player_number - 1].item())
        result = float(value.reshape(-1)[0].item())
        return result if game_state.current_player == self.player_number else -result

    def evaluate_position(self, game_state: GameState) -> float:
        """Evaluate position using the loaded model."""
        if self.loaded_model is None:
            return self._fallback_ai.evaluate_position(game_state)

        try:
            model = self.loaded_model.model
            device = self.loaded_model.device
            arch = self.loaded_model.architecture

            if arch in (
                ModelArchitecture.NNUE_VALUE_ONLY,
                ModelArchitecture.NNUE_WITH_POLICY,
            ):
                from app.ai.nnue import extract_features_from_gamestate

                features = extract_features_from_gamestate(
                    game_state, self.player_number
                )
                features_tensor = torch.tensor(
                    features, dtype=torch.float32, device=device
                ).unsqueeze(0)

                with torch.no_grad():
                    if arch == ModelArchitecture.NNUE_WITH_POLICY:
                        value, _, _ = model(features_tensor)
                    else:
                        output = model(features_tensor)
                        value = output[0] if isinstance(output, tuple) else output
                    if value.ndim >= 2 and value.shape[-1] > 1:
                        player_idx = min(max(self.player_number - 1, 0), value.shape[-1] - 1)
                        result = float(value[0, player_idx].item())
                    else:
                        result = float(value.reshape(-1)[0].item())
                    if not math.isfinite(result):
                        raise ValueError(f"Non-finite NNUE evaluation: {result!r}")
                    return result
            else:
                # CNN models
                encoder = self._get_encoder()
                if hasattr(encoder, "encode"):
                    features, globals_vec = encoder.encode(game_state)
                else:
                    features = encoder.extract(game_state)
                    globals_vec = np.zeros(20)

                x = torch.tensor(
                    features, dtype=torch.float32, device=device
                ).unsqueeze(0)
                g = torch.tensor(
                    globals_vec, dtype=torch.float32, device=device
                ).unsqueeze(0)

                with torch.no_grad():
                    output = self._call_cnn_model(model, x, g, game_state)
                    if isinstance(output, tuple):
                        value = output[0]
                    else:
                        value = output

                    result = self._own_value(value, game_state)
                    if not math.isfinite(result):
                        raise ValueError(f"Non-finite CNN evaluation: {result!r}")
                    return result

        except (RuntimeError, ValueError, TypeError, AttributeError, IndexError, KeyError, ImportError) as e:
            logger.debug(f"Evaluation failed: {e}")

        return self._fallback_ai.evaluate_position(game_state)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        player_number: int,
        board_type: BoardType,
        num_players: int = 2,
        **kwargs,
    ) -> UniversalAI:
        """Factory method to create UniversalAI from a checkpoint path."""
        loader = UnifiedModelLoader()
        loaded = loader.load(checkpoint_path, board_type, num_players)

        config = AIConfig(
            difficulty=5,
            board_type=board_type,
            num_players=num_players,
        )

        return cls(
            player_number=player_number,
            config=config,
            loaded_model=loaded,
            board_type=board_type,
            num_players=num_players,
            **kwargs,
        )

    @classmethod
    def from_model_path(
        cls,
        model_path: str | Path,
        player_number: int,
        board_type: BoardType | None = None,
        num_players: int = 2,
        **kwargs,
    ) -> UniversalAI:
        """Create UniversalAI from a model path, inferring config from checkpoint."""
        return cls.from_checkpoint(
            model_path, player_number, board_type or BoardType.SQUARE8, num_players, **kwargs
        )
