"""Improved MCTS AI for RingRift.

This module provides an AI player that uses the advanced ImprovedMCTS algorithm
featuring PUCT exploration, progressive widening, virtual loss for parallelization,
transposition tables, and tree reuse between moves.

Usage:
    from app.ai.improved_mcts_ai import ImprovedMCTSAI
    from app.models import AIConfig

    config = AIConfig(difficulty=8, think_time=10000)
    ai = ImprovedMCTSAI(player_number=1, config=config)
    move = ai.select_move(game_state)

The AI can be created via the factory:
    ai = AIFactory.create(AIType.IMPROVED_MCTS, player_number=1, config=config)
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.ai.base import BaseAI
from app.ai.mcts_tree import _move_key
from app.ai.turn_budget import out_of_time
from app.mcts import GameState as MCTSGameState
from app.mcts import ImprovedMCTS, MCTSConfig, NeuralNetworkInterface
from app.models import AIConfig, GameState, GameStatus, Move

if TYPE_CHECKING:
    from app.ai.nnue_policy import RingRiftNNUEWithPolicy

logger = logging.getLogger(__name__)


class RingRiftGameStateAdapter(MCTSGameState):
    """Adapter that makes RingRift GameState compatible with ImprovedMCTS.

    This adapter wraps a RingRift GameState and provides the interface
    required by ImprovedMCTS (get_legal_moves, apply_move, is_terminal, etc.).
    """

    def __init__(
        self,
        game_state: GameState,
        rules_engine: Any,
        player_number: int,
        move_to_index: dict[str, int],
        index_to_move: dict[int, Move],
    ):
        """Initialize the adapter.

        Args:
            game_state: The RingRift game state to wrap
            rules_engine: The rules engine for move generation
            player_number: The current AI's player number
            move_to_index: Mapping from move keys to action indices
            index_to_move: Mapping from action indices back to moves
        """
        self._game_state = game_state
        self._rules_engine = rules_engine
        self._player_number = player_number
        self._move_to_index = move_to_index
        self._index_to_move = index_to_move
        self._legal_moves: list[Move] | None = None
        self._cached_hash: str | None = None
        self._actions: list[int] | None = None

    @property
    def game_state(self) -> GameState:
        """Access the underlying RingRift game state."""
        return self._game_state

    def _ensure_moves(self) -> list[Move]:
        if self._legal_moves is None:
            self._legal_moves = list(
                self._rules_engine.get_valid_moves(
                    self._game_state, self._game_state.current_player
                )
            )
        return self._legal_moves

    def legal_move(self, action: int) -> Move:
        """The legal Move object of *this* position for a position-local action index."""
        return self._ensure_moves()[action]

    def limit_to(self, moves: list[Move]) -> None:
        """Search only ``moves`` from this position; their indices stay the same."""
        keys = {_move_key(m) for m in moves}
        self._actions = [i for i, m in enumerate(self._ensure_moves()) if _move_key(m) in keys]

    def all_actions(self) -> list[int]:
        """Every legal action, also those ``limit_to`` leaves out."""
        return list(range(len(self._ensure_moves())))

    def get_legal_moves(self) -> list[int]:
        """Actions to search: indices into this position's own legal-move list."""
        return self.all_actions() if self._actions is None else list(self._actions)

    def apply_move(self, move: int) -> RingRiftGameStateAdapter:
        """Apply move and return new state."""
        moves = self._ensure_moves()
        if not 0 <= move < len(moves):
            raise ValueError(f"Unknown move index: {move}")

        new_state = self._rules_engine.apply_move(self._game_state, moves[move])

        return RingRiftGameStateAdapter(
            new_state,
            self._rules_engine,
            self._player_number,
            self._move_to_index,
            self._index_to_move,
        )

    def is_terminal(self) -> bool:
        """Check if state is terminal."""
        return self._game_state.game_status != GameStatus.ACTIVE

    def get_outcome(self, player: int) -> float:
        """Get outcome for the requested 0-indexed player (-1, 0, or 1)."""
        if not self.is_terminal():
            return 0.0

        # Check winner (1-indexed in RingRift GameState; `player` is 0-indexed)
        winner = getattr(self._game_state, "winner", None)
        if winner is None:
            return 0.0  # Draw

        target_player = player + 1
        return 1.0 if winner == target_player else -1.0

    def current_player(self) -> int:
        """Get current player (0-indexed for MCTS)."""
        return self._game_state.current_player - 1

    def hash(self) -> str:
        """Get unique hash for state (including markers, collapsed spaces, and player rings)."""
        if self._cached_hash is not None:
            return self._cached_hash

        # Use full strategic board/player state plus turn & phase
        board = self._game_state.board
        key_parts = [
            f"t{self._game_state.current_player}",
            f"p{self._game_state.current_phase.value}",
        ]
        must_move = getattr(self._game_state, "must_move_from_stack_key", None)
        if must_move:
            key_parts.append(f"mm:{must_move}")

        # Add stack positions
        for pos_key, stack in sorted(board.stacks.items()):
            if stack.rings:
                rings_str = ",".join(str(r) for r in stack.rings)
                key_parts.append(f"S{pos_key}:{rings_str}")

        # Add markers
        for pos_key, marker in sorted(board.markers.items()):
            key_parts.append(f"M{pos_key}:{marker.player}:{marker.type}")

        # Add collapsed spaces
        for pos_key, owner in sorted(board.collapsed_spaces.items()):
            key_parts.append(f"C{pos_key}:{owner}")

        # Add per-player ring/territory counters
        for p in sorted(self._game_state.players, key=lambda pl: pl.player_number):
            key_parts.append(
                f"R{p.player_number}:{p.rings_in_hand}:{p.eliminated_rings}:{p.territory_spaces}"
            )

        if self._game_state.turn_points:
            key_parts.append(f"P{self._game_state.turn_points!r}")
        if self._game_state.quiet_turns:
            key_parts.append(f"Q{self._game_state.quiet_turns!r}")

        # Actions are position-local indices, so a shared tree node must have
        # the same ordered legal-move list.
        move_keys = "\n".join(self._move_key(m) for m in self._ensure_moves())
        key_parts.append("m" + hashlib.sha1(move_keys.encode()).hexdigest()[:16])

        self._cached_hash = "|".join(key_parts)
        return self._cached_hash

    _KEY_EXCLUDE = frozenset({"id", "timestamp", "think_time", "move_number", "placed_on_stack"})

    def _move_key(self, move: Move) -> str:
        """Key covering every field the rules engine reads when applying a move.

        Excludes only bookkeeping (id, timestamp, think_time, move_number) and
        ``placed_on_stack``, which the rules recompute.
        """
        return json.dumps(
            move.model_dump(mode="json", exclude=self._KEY_EXCLUDE),
            sort_keys=True,
            separators=(",", ":"),
        )


class RingRiftNNAdapter(NeuralNetworkInterface):
    """Adapter that makes RingRift neural networks compatible with ImprovedMCTS.

    Wraps a RingRiftNNUEWithPolicy model and provides the evaluate() interface
    required by ImprovedMCTS.
    """

    def __init__(
        self,
        model: RingRiftNNUEWithPolicy | None,
        move_to_index: dict[str, int],
        index_to_move: dict[int, Move],
        rules_engine: Any,
        fallback_evaluator: BaseAI | None = None,
        model_path: str | None = None,
        board_type: Any = None,
    ):
        """Initialize the adapter.

        Args:
            model: Optional neural network model
            move_to_index: Mapping from move keys to action indices
            index_to_move: Mapping from action indices back to moves
            rules_engine: Rules engine for fallback evaluation
            fallback_evaluator: Heuristic evaluator for when NN is unavailable
            model_path: Path to model checkpoint (for encoder auto-detection)
            board_type: Board type for encoder selection
        """
        self._model = model
        self._move_to_index = move_to_index
        self._index_to_move = index_to_move
        self._rules_engine = rules_engine
        self._fallback = fallback_evaluator
        self._model_path = model_path
        self._board_type = board_type
        self._encoder = None  # Lazy-loaded encoder

    def evaluate(self, state: MCTSGameState) -> tuple[list[float], float]:
        """Evaluate state with neural network.

        Returns:
            (policy, value) where policy is list of move probabilities
        """
        if not isinstance(state, RingRiftGameStateAdapter):
            raise TypeError("Expected RingRiftGameStateAdapter")

        game_state = state.game_state
        # The result is kept for the position, so it covers every legal move.
        legal_moves = state.all_actions()

        if not legal_moves:
            return [], 0.0

        # A network that fails here stops the search: it would otherwise go on
        # with the heuristic under the network's name.
        if self._model is not None:
            return self._nn_evaluate(game_state, legal_moves, state)

        # Without a network by choice (use_neural_net off)
        return self._heuristic_evaluate(game_state, legal_moves, state)

    @staticmethod
    def _board_grid_size(board_type: Any) -> int:
        from app.models import BoardType

        if board_type == BoardType.SQUARE8:
            return 8
        if board_type == BoardType.SQUARE19:
            return 19
        if board_type == BoardType.HEX8:
            return 9
        if board_type == BoardType.HEXAGONAL:
            return 25
        return 8

    @staticmethod
    def _extract_value_scalar(value: Any, current_player: int) -> float:
        if value.ndim >= 2 and value.shape[-1] > 1:
            seat = min(max(current_player - 1, 0), value.shape[-1] - 1)
            return float(value[0, seat].item())
        return float(value.reshape(-1)[0].item())

    def _nn_evaluate(
        self,
        game_state: GameState,
        legal_moves: list[int],
        state: RingRiftGameStateAdapter,
    ) -> tuple[list[float], float]:
        """Evaluate using neural network (supports NNUEWithPolicy and CNN models)."""
        import math

        import torch

        board_type = self._board_type or game_state.board_type
        max_idx = max(legal_moves) + 1 if legal_moves else 0
        policy = [0.0] * max_idx

        # NNUE-with-policy models expose from_head / to_head and return (value, from_logits, to_logits)
        if hasattr(self._model, "from_head") and hasattr(self._model, "to_head"):
            from app.ai.nnue import extract_features_from_gamestate
            from app.ai.nnue_policy import pos_to_flat_index

            features = extract_features_from_gamestate(game_state, game_state.current_player)
            board_size = self._board_grid_size(board_type)
            with torch.no_grad():
                x = torch.as_tensor(features, dtype=torch.float32).unsqueeze(0)
                value_t, from_logits_t, to_logits_t = self._model(x, return_policy=True)
                from_logits = from_logits_t.detach().cpu().numpy()[0]
                to_logits = to_logits_t.detach().cpu().numpy()[0]
                value_scalar = self._extract_value_scalar(value_t, game_state.current_player)

            raw_scores: list[float] = []
            for idx in legal_moves:
                move = state.legal_move(idx)
                from_pos = getattr(move, "from_pos", None)
                to_pos = getattr(move, "to", None)
                from_i = pos_to_flat_index(from_pos, board_size, board_type) if from_pos is not None else -1
                to_i = pos_to_flat_index(to_pos, board_size, board_type) if to_pos is not None else -1
                score = 0.0
                if 0 <= from_i < len(from_logits) and 0 <= to_i < len(to_logits):
                    score = float(from_logits[from_i] + to_logits[to_i])
                elif 0 <= to_i < len(to_logits):
                    score = float(to_logits[to_i])
                elif 0 <= from_i < len(from_logits):
                    score = float(from_logits[from_i])
                raw_scores.append(score)

            max_score = max(raw_scores) if raw_scores else 0.0
            exps = [math.exp(s - max_score) for s in raw_scores]
            total = sum(exps)
            if total > 0.0:
                for idx, e in zip(legal_moves, exps, strict=True):
                    policy[idx] = e / total
            else:
                uniform = 1.0 / len(legal_moves)
                for idx in legal_moves:
                    policy[idx] = uniform
            return policy, value_scalar

        # Lazy-load encoder for CNN/Hex models
        if self._encoder is None:
            if self._model_path:
                from app.training.encoder_registry import get_encoder_for_model

                self._encoder = get_encoder_for_model(
                    self._model_path,
                    board_type=board_type,
                )
            else:
                from app.ai.feature_versions import uses_corrected_threat
                from app.training.encoding import get_encoder_for_board_type

                trained = getattr(self._model, "feature_version", None)
                self._encoder = get_encoder_for_board_type(
                    board_type or "hex8",
                    version="v2",
                    feature_version=trained if uses_corrected_threat(trained) else 1,
                )

        encoded = self._encoder.encode_state(game_state)
        if isinstance(encoded, tuple) and len(encoded) >= 2:
            features, globals_vec = encoded[0], encoded[1]
        else:
            features, globals_vec = encoded, None

        # Run inference
        with torch.no_grad():
            x = torch.as_tensor(features, dtype=torch.float32).unsqueeze(0)
            if globals_vec is not None:
                import inspect

                params = list(inspect.signature(self._model.forward).parameters.keys())
                if len(params) >= 2:
                    g = torch.as_tensor(globals_vec, dtype=torch.float32).unsqueeze(0)
                    out = self._model(x, g)
                else:
                    out = self._model(x)
            else:
                out = self._model(x)

            # Standard RingRift CNN models return (value, policy); support both orders
            if isinstance(out, tuple) and len(out) >= 2:
                first, second = out[0], out[1]
                if first.shape[-1] <= 4 and second.shape[-1] > 4:
                    value_t, policy_logits = first, second
                else:
                    policy_logits, value_t = first, second
            else:
                raise ValueError("Model forward did not return (value, policy) tuple")

            policy_probs = torch.softmax(policy_logits, dim=-1).squeeze(0).detach().cpu().numpy()
            value_scalar = self._extract_value_scalar(value_t, game_state.current_player)

        # Map each legal move to its canonical action-space index
        from app.models import BoardType

        action_encoder = None
        if board_type == BoardType.SQUARE8:
            from app.ai.neural_net.square_encoding import ActionEncoderSquare8

            action_encoder = ActionEncoderSquare8()
        elif board_type == BoardType.SQUARE19:
            from app.ai.neural_net.square_encoding import ActionEncoderSquare19

            action_encoder = ActionEncoderSquare19()
        elif board_type == BoardType.HEX8:
            from app.ai.neural_net.hex_encoding import ActionEncoderHex

            action_encoder = ActionEncoderHex(board_size=9)
        elif board_type == BoardType.HEXAGONAL:
            from app.ai.neural_net.hex_encoding import ActionEncoderHex

            action_encoder = ActionEncoderHex(board_size=25)

        total = 0.0
        for idx in legal_moves:
            move = state.legal_move(idx)
            action_idx = (
                action_encoder.encode_move(move, game_state.board)
                if action_encoder is not None
                else idx
            )
            if 0 <= action_idx < len(policy_probs):
                policy[idx] = float(policy_probs[action_idx])
                total += policy[idx]

        # Normalize
        if total > 0:
            for idx in legal_moves:
                policy[idx] /= total
        else:
            # Uniform distribution
            uniform = 1.0 / len(legal_moves)
            for idx in legal_moves:
                policy[idx] = uniform

        return policy, value_scalar

    def _heuristic_evaluate(
        self,
        game_state: GameState,
        legal_moves: list[int],
        state: RingRiftGameStateAdapter,
    ) -> tuple[list[float], float]:
        """Evaluate using heuristic fallback from state.current_player's perspective."""
        # Uniform policy over legal moves
        max_idx = max(legal_moves) + 1 if legal_moves else 0
        policy = [0.0] * max_idx

        uniform = 1.0 / len(legal_moves) if legal_moves else 0.0
        for idx in legal_moves:
            policy[idx] = uniform

        # Get value from fallback evaluator from the current player's perspective
        value = 0.0
        if self._fallback is not None:
            saved_player = getattr(self._fallback, "player_number", None)
            try:
                if saved_player is not None:
                    self._fallback.player_number = game_state.current_player
                raw_value = self._fallback.evaluate_position(game_state)
                # Normalize to [-1, 1] range
                value = max(-1.0, min(1.0, raw_value / 1000.0))
            except (ValueError, TypeError):
                pass
            finally:
                if saved_player is not None:
                    self._fallback.player_number = saved_player

        return policy, value


class ImprovedMCTSAI(BaseAI):
    """AI player using advanced MCTS with PUCT, progressive widening, etc.

    Features:
    - PUCT exploration (AlphaZero-style)
    - Progressive widening for large action spaces
    - Virtual loss for parallel search
    - Transposition tables for position caching
    - Tree reuse between consecutive moves
    - Dirichlet noise at root for exploration

    Configuration via AIConfig:
    - difficulty: Controls search depth and simulation count
    - think_time: Maximum search time in milliseconds
    - use_neural_net: Whether to use neural network evaluation
    """

    def __init__(
        self,
        player_number: int,
        config: AIConfig,
        *,
        mcts_config: MCTSConfig | None = None,
    ):
        """Initialize the Improved MCTS AI.

        Args:
            player_number: The player number this AI controls (1-indexed)
            config: AI configuration
            mcts_config: Optional custom MCTS configuration
        """
        super().__init__(player_number, config)

        # Action space mappings (populated during search)
        self._move_to_index: dict[str, int] = {}
        self._index_to_move: dict[int, Move] = {}

        # Configure MCTS based on difficulty/think_time
        if mcts_config is None:
            mcts_config = self._default_mcts_config()

        self._mcts_config = mcts_config
        self._mcts: ImprovedMCTS | None = None
        self._nn_adapter: RingRiftNNAdapter | None = None
        self._fallback_evaluator: BaseAI | None = None
        self._nn_model_path: str | None = None  # Path to loaded NN model
        self._nn_board_type: Any = None  # Board type for encoder selection

        logger.info(
            f"ImprovedMCTSAI initialized: player={player_number}, "
            f"sims={mcts_config.num_simulations}, cpuct={mcts_config.cpuct}"
        )

    def _default_mcts_config(self) -> MCTSConfig:
        """Create default MCTS config based on AI config."""
        difficulty = self.config.difficulty
        think_time = self.config.think_time or 5000

        # Scale simulations with difficulty and think time
        base_sims = 50 * difficulty
        time_factor = think_time / 5000.0
        num_simulations = int(base_sims * time_factor)
        num_simulations = max(100, min(2000, num_simulations))

        # Adjust exploration based on difficulty
        cpuct = 1.5 if difficulty <= 5 else 1.25

        return MCTSConfig(
            num_simulations=num_simulations,
            cpuct=cpuct,
            root_dirichlet_alpha=0.3,
            root_noise_weight=0.25 if difficulty <= 6 else 0.1,
            use_progressive_widening=True,
            pw_alpha=0.5,
            pw_beta=0.5,
            use_transposition_table=True,
            tt_max_size=50000,
            tree_reuse=True,
            fpu_reduction=0.25,
        )

    def _get_or_create_mcts(self, game_state: GameState) -> ImprovedMCTS:
        """Get or create the MCTS instance with proper network adapter."""
        if self._mcts is not None:
            return self._mcts

        # Create fallback evaluator
        if self._fallback_evaluator is None:
            from app.ai.heuristic_ai import HeuristicAI

            self._fallback_evaluator = HeuristicAI(self.player_number, self.config)

        # Load the neural network if enabled
        nn_model = None
        if self.config.use_neural_net:
            nn_model = self._load_neural_network(game_state)

        # Create network adapter with encoder info (January 2026 fix)
        self._nn_adapter = RingRiftNNAdapter(
            model=nn_model,
            move_to_index=self._move_to_index,
            index_to_move=self._index_to_move,
            rules_engine=self.rules_engine,
            fallback_evaluator=self._fallback_evaluator,
            model_path=self._nn_model_path,
            board_type=self._nn_board_type,
        )

        self._mcts = ImprovedMCTS(self._nn_adapter, self._mcts_config)
        return self._mcts

    def _load_neural_network(self, game_state: GameState) -> RingRiftNNUEWithPolicy:
        """Load the policy network of this board and player count.

        Raises an error when it is missing or cannot be loaded.
        """
        from app.ai.nnue_policy import RingRiftNNUEWithPolicy, prepare_policy_checkpoint
        from app.utils.torch_utils import safe_load_checkpoint

        board_type = game_state.board_type
        num_players = len(game_state.players)
        model_path = (
            Path(__file__).resolve().parents[2]
            / "models"
            / "nnue"
            / f"nnue_policy_{board_type.value}_{num_players}p.pt"
        )
        if not model_path.exists():
            raise FileNotFoundError(f"ImprovedMCTSAI: policy network not found at {model_path}")

        checkpoint = safe_load_checkpoint(str(model_path), map_location="cpu")
        state_dict, hidden_dim, num_hidden_layers = prepare_policy_checkpoint(checkpoint, board_type)
        model = RingRiftNNUEWithPolicy(
            board_type=board_type,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
        )
        model.load_state_dict(state_dict)
        model.eval()

        # Store model path and board type for encoder selection (January 2026 fix)
        self._nn_model_path = str(model_path)
        self._nn_board_type = board_type

        logger.info("Loaded NNUE policy model for ImprovedMCTSAI")
        return model

    def select_move(self, game_state: GameState) -> Move | None:
        """Select the best move using MCTS search.

        Args:
            game_state: Current game state

        Returns:
            The selected move, or None if no valid moves
        """
        stop = out_of_time(self.config.think_time)
        valid_moves = self.get_valid_moves(game_state)
        if not valid_moves:
            return None

        if len(valid_moves) == 1:
            self.move_count += 1
            return valid_moves[0]

        # Check for swap decision
        swap_move = self.maybe_select_swap_move(game_state, valid_moves)
        if swap_move is not None:
            self.move_count += 1
            return swap_move

        # Random move check
        if self.should_pick_random_move():
            self.move_count += 1
            return self.get_random_element(valid_moves)

        # Run MCTS search
        mcts = self._get_or_create_mcts(game_state)

        # Create state adapter
        state_adapter = RingRiftGameStateAdapter(
            game_state,
            self.rules_engine,
            self.player_number,
            self._move_to_index,
            self._index_to_move,
        )

        if self.root_choice is not None:  # turn_guard: only these moves
            state_adapter.limit_to(valid_moves)
            mcts.root = None  # a kept tree may hold the others

        # Run search
        best_action = mcts.search(state_adapter, add_noise=True, should_stop=stop)

        if best_action is not None and best_action in state_adapter.get_legal_moves():
            self.move_count += 1
            return state_adapter.legal_move(best_action)

        # Fallback to first valid move
        logger.warning("MCTS returned no valid action, using first legal move")
        self.move_count += 1
        return valid_moves[0]

    def evaluate_position(self, game_state: GameState) -> float:
        """Evaluate position using the neural network or heuristic fallback.

        Args:
            game_state: Current game state

        Returns:
            Evaluation score (positive = good for this AI)
        """
        if self._fallback_evaluator is None:
            from app.ai.heuristic_ai import HeuristicAI

            self._fallback_evaluator = HeuristicAI(self.player_number, self.config)

        return self._fallback_evaluator.evaluate_position(game_state)

    def get_search_statistics(self) -> dict[str, Any]:
        """Get statistics from the last MCTS search.

        Returns:
            Dict with root_visits, root_value, top_moves, etc.
        """
        if self._mcts is None:
            return {}
        return self._mcts.get_search_statistics()

    def clear_search_tree(self) -> None:
        """Clear the MCTS search tree for a new game."""
        if self._mcts is not None:
            self._mcts.root = None
            if self._mcts.transposition_table:
                self._mcts.transposition_table.clear()

        # Clear action mappings
        self._move_to_index.clear()
        self._index_to_move.clear()

    def reset_for_new_game(self, *, rng_seed: int | None = None) -> None:
        """Reset for a new game, clearing search tree."""
        super().reset_for_new_game(rng_seed=rng_seed)
        self.clear_search_tree()
