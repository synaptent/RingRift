"""Adversarial Position Generation for RingRift AI.

.. note:: Integration Complete (2025-12-20)
    This module is now integrated into app/training/model_lifecycle.py.
    ModelRetentionManager.validate_model_robustness() uses UNCERTAINTY and
    REPLAY strategies for model validation before promotion decisions.

    Usage:
        from app.training.model_lifecycle import ModelRetentionManager

        manager = ModelRetentionManager()
        result = manager.validate_model_robustness(
            model_path=Path("models/candidate.pt"),
            config_key="square8_2p",
        )
        if result["passed"]:
            print("Model is robust enough for promotion")

Generates challenging board positions that expose model weaknesses.
Used to improve training data quality and model robustness.

Strategies:
1. Uncertainty-based: Positions where models disagree or are uncertain
2. Gradient-based: Positions that maximize prediction error
3. Search-based: Positions found by targeted game tree search
4. Replay-based: Positions where model made mistakes in past games
5. Perturbation-based: Slight modifications to known hard positions

Usage:
    from app.training.adversarial_positions import AdversarialGenerator

    generator = AdversarialGenerator(model_path="models/best.pt")

    # Generate adversarial positions
    positions = generator.generate(num_positions=100)

    # Evaluate model on adversarial positions
    accuracy = generator.evaluate_model_robustness(positions)
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import random
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from app.utils.checksum_utils import compute_bytes_checksum
from app.utils.datetime_utils import iso_now
from app.utils.torch_utils import safe_load_checkpoint

logger = logging.getLogger(__name__)


class AdversarialStrategy(Enum):
    """Strategies for generating adversarial positions."""
    UNCERTAINTY = "uncertainty"      # High model uncertainty
    DISAGREEMENT = "disagreement"    # Multiple models disagree
    GRADIENT = "gradient"            # Maximize loss via gradients
    SEARCH = "search"               # Targeted game tree search
    REPLAY = "replay"               # Mistakes from past games
    PERTURBATION = "perturbation"   # Perturb known hard positions
    BOUNDARY = "boundary"           # Near decision boundaries


@dataclass
class AdversarialPosition:
    """An adversarial board position."""
    position_id: str
    board_type: str
    num_players: int
    board_state: np.ndarray
    move_history: list[Any]
    strategy: AdversarialStrategy
    difficulty_score: float  # How challenging (0-1)
    uncertainty_score: float  # Model uncertainty (0-1)
    disagreement_score: float  # Multi-model disagreement (0-1)
    ground_truth_value: float | None = None
    ground_truth_policy: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""


@dataclass
class AdversarialConfig:
    """Configuration for adversarial generation."""
    # General settings
    num_positions: int = 100
    strategies: list[AdversarialStrategy] = field(default_factory=lambda: [
        AdversarialStrategy.UNCERTAINTY,
        AdversarialStrategy.DISAGREEMENT,
        AdversarialStrategy.REPLAY,
    ])
    strategy_weights: dict[str, float] = field(default_factory=lambda: {
        "uncertainty": 0.3,
        "disagreement": 0.2,
        "replay": 0.3,
        "perturbation": 0.1,
        "search": 0.1,
    })

    # Uncertainty thresholds
    min_uncertainty: float = 0.3
    min_disagreement: float = 0.25

    # Search settings
    search_depth: int = 3
    search_width: int = 10

    # Perturbation settings
    max_perturbations: int = 3
    perturbation_prob: float = 0.1

    # Filtering
    dedupe: bool = True
    max_game_length: int = 200
    min_game_length: int = 5


class PositionEvaluator:
    """Evaluates positions for adversarial potential."""

    def __init__(
        self,
        model_paths: list[Path] | None = None,
        device: str = "cpu",
    ):
        """Initialize evaluator.

        Args:
            model_paths: Paths to models for evaluation
            device: Device for inference
        """
        self.model_paths = model_paths or []
        self.device = device
        self.models = []
        self._load_models()

    def _load_models(self):
        """Load models for evaluation."""
        try:
            for path in self.model_paths:
                if path.exists():
                    model = safe_load_checkpoint(path, map_location=self.device, warn_on_unsafe=False)
                    if hasattr(model, "eval"):
                        model.eval()
                    self.models.append(model)
        except ImportError:
            logger.warning("PyTorch not available, using dummy evaluator")

    def evaluate_uncertainty(
        self,
        features: np.ndarray,
    ) -> tuple[float, np.ndarray, float]:
        """Evaluate model uncertainty on a position.

        Args:
            features: Board features

        Returns:
            Tuple of (uncertainty, policy, value)
        """
        if not self.models:
            # Dummy evaluation
            return random.random(), np.ones(64) / 64, 0.5

        try:
            import torch
            import torch.nn.functional as F

            with torch.no_grad():
                input_tensor = torch.tensor(features, dtype=torch.float32)
                if input_tensor.dim() == 3:
                    input_tensor = input_tensor.unsqueeze(0)
                input_tensor = input_tensor.to(self.device)

                policies = []
                values = []

                for model in self.models:
                    output = model(input_tensor)
                    if isinstance(output, tuple):
                        policy_logits, value = output
                    else:
                        policy_logits = output
                        value = torch.tensor([0.5])

                    policy = F.softmax(policy_logits, dim=-1)
                    policies.append(policy.cpu().numpy().flatten())
                    values.append(float(value.cpu().numpy().flatten()[0]))

                # Compute uncertainty from policy entropy (+ value disagreement for ensembles)
                stacked = np.stack(policies)
                mean_policy = np.clip(np.mean(stacked, axis=0), 0.0, 1.0)
                if len(mean_policy) > 1:
                    entropy = float(-np.sum(mean_policy * np.log(mean_policy + 1e-10)))
                    max_entropy = float(np.log(len(mean_policy)))
                    policy_uncertainty = entropy / max_entropy if max_entropy > 0.0 else 0.0
                else:
                    policy_uncertainty = 0.0

                if len(policies) > 1:
                    value_std = float(np.std(values))
                    uncertainty = 0.7 * policy_uncertainty + 0.3 * min(value_std * 2.0, 1.0)
                else:
                    uncertainty = policy_uncertainty

                if not math.isfinite(uncertainty):
                    uncertainty = 0.0
                uncertainty = max(0.0, min(1.0, float(uncertainty)))

                return uncertainty, policies[0], values[0]

        except Exception as e:  # noqa: BLE001
            logger.error(f"Error evaluating uncertainty: {e}")
            return random.random(), np.ones(64) / 64, 0.5

    def evaluate_disagreement(
        self,
        features: np.ndarray,
    ) -> float:
        """Evaluate disagreement between multiple models.

        Returns disagreement score (0-1).
        """
        if len(self.models) < 2:
            return 0.0

        try:
            import torch

            with torch.no_grad():
                input_tensor = torch.tensor(features, dtype=torch.float32)
                if input_tensor.dim() == 3:
                    input_tensor = input_tensor.unsqueeze(0)
                input_tensor = input_tensor.to(self.device)

                best_moves = []
                for model in self.models:
                    output = model(input_tensor)
                    if isinstance(output, tuple):
                        policy_logits = output[0]
                    else:
                        policy_logits = output
                    best_move = torch.argmax(policy_logits).item()
                    best_moves.append(best_move)

                # Count unique best moves
                from collections import Counter
                move_counts = Counter(best_moves)
                most_common = move_counts.most_common(1)[0][1]
                agreement = most_common / len(best_moves)

                return 1.0 - agreement

        except Exception as e:  # noqa: BLE001
            logger.error(f"Error evaluating disagreement: {e}")
            return 0.0


class AdversarialGenerator:
    """Generates adversarial board positions."""

    def __init__(
        self,
        model_paths: list[Path] | None = None,
        config: AdversarialConfig | None = None,
        game_db_path: Path | None = None,
        device: str = "cpu",
    ):
        """Initialize generator.

        Args:
            model_paths: Paths to models for evaluation
            config: Generation configuration
            game_db_path: Path to game database for replay-based generation
            device: Device for inference
        """
        self.model_paths = model_paths or []
        self.config = config or AdversarialConfig()
        self.game_db_path = game_db_path
        self.device = device

        self.evaluator = PositionEvaluator(model_paths, device)
        self._seen_positions: set[str] = set()

    def _hash_position(self, board_state: np.ndarray) -> str:
        """Generate hash for position deduplication."""
        return compute_bytes_checksum(board_state.tobytes(), algorithm="md5", truncate=16)

    def generate(
        self,
        num_positions: int | None = None,
        board_type: str = "square8",
        num_players: int = 2,
    ) -> list[AdversarialPosition]:
        """Generate adversarial positions.

        Args:
            num_positions: Number of positions to generate
            board_type: Board type
            num_players: Number of players

        Returns:
            List of adversarial positions
        """
        if num_positions is None:
            num_positions = self.config.num_positions
        if num_positions <= 0:
            return []
        positions = []

        # Calculate positions per strategy based on weights
        strategy_counts = {}
        for strategy in self.config.strategies:
            weight = self.config.strategy_weights.get(strategy.value, 0.1)
            strategy_counts[strategy] = int(num_positions * weight)

        # Ensure we generate at least num_positions
        remaining = num_positions - sum(strategy_counts.values())
        if remaining > 0 and self.config.strategies:
            strategy_counts[self.config.strategies[0]] += remaining

        # Generate positions for each strategy
        for strategy, count in strategy_counts.items():
            if count <= 0:
                continue

            logger.info(f"Generating {count} positions using {strategy.value} strategy")

            if strategy == AdversarialStrategy.UNCERTAINTY:
                new_positions = self._generate_uncertainty_based(
                    count, board_type, num_players
                )
            elif strategy == AdversarialStrategy.DISAGREEMENT:
                new_positions = self._generate_disagreement_based(
                    count, board_type, num_players
                )
            elif strategy == AdversarialStrategy.REPLAY:
                new_positions = self._generate_replay_based(
                    count, board_type, num_players
                )
            elif strategy == AdversarialStrategy.PERTURBATION:
                new_positions = self._generate_perturbation_based(
                    count, board_type, num_players
                )
            elif strategy == AdversarialStrategy.SEARCH:
                new_positions = self._generate_search_based(
                    count, board_type, num_players
                )
            elif strategy == AdversarialStrategy.BOUNDARY:
                new_positions = self._generate_boundary_based(
                    count, board_type, num_players
                )
            else:
                new_positions = []

            positions.extend(new_positions)

        # Deduplicate if configured
        if self.config.dedupe:
            unique_positions = []
            for pos in positions:
                pos_hash = self._hash_position(pos.board_state)
                if pos_hash not in self._seen_positions:
                    self._seen_positions.add(pos_hash)
                    unique_positions.append(pos)
            positions = unique_positions

        logger.info(f"Generated {len(positions)} adversarial positions")
        return positions

    def _generate_uncertainty_based(
        self,
        count: int,
        board_type: str,
        num_players: int,
    ) -> list[AdversarialPosition]:
        """Generate positions with high model uncertainty."""
        positions = []

        # Generate random positions and keep high-uncertainty ones
        attempts = 0
        max_attempts = count * 10

        while len(positions) < count and attempts < max_attempts:
            attempts += 1

            # Generate random position
            board_state, move_history = self._generate_random_position(
                board_type, num_players
            )

            if board_state is None:
                continue

            # Evaluate uncertainty
            features = self._state_to_features(board_state, board_type)
            uncertainty, _policy, _value = self.evaluator.evaluate_uncertainty(features)

            if uncertainty >= self.config.min_uncertainty:
                position = AdversarialPosition(
                    position_id=f"unc_{len(positions)}_{int(time.time())}",
                    board_type=board_type,
                    num_players=num_players,
                    board_state=board_state,
                    move_history=move_history,
                    strategy=AdversarialStrategy.UNCERTAINTY,
                    difficulty_score=uncertainty,
                    uncertainty_score=uncertainty,
                    disagreement_score=0.0,
                    created_at=iso_now(),
                )
                positions.append(position)

        return positions

    def _generate_disagreement_based(
        self,
        count: int,
        board_type: str,
        num_players: int,
    ) -> list[AdversarialPosition]:
        """Generate positions where models disagree."""
        positions = []

        if len(self.evaluator.models) < 2:
            logger.warning("Need at least 2 models for disagreement-based generation")
            return positions

        attempts = 0
        max_attempts = count * 10

        while len(positions) < count and attempts < max_attempts:
            attempts += 1

            board_state, move_history = self._generate_random_position(
                board_type, num_players
            )

            if board_state is None:
                continue

            features = self._state_to_features(board_state, board_type)
            disagreement = self.evaluator.evaluate_disagreement(features)
            uncertainty, _, _ = self.evaluator.evaluate_uncertainty(features)

            if disagreement >= self.config.min_disagreement:
                position = AdversarialPosition(
                    position_id=f"dis_{len(positions)}_{int(time.time())}",
                    board_type=board_type,
                    num_players=num_players,
                    board_state=board_state,
                    move_history=move_history,
                    strategy=AdversarialStrategy.DISAGREEMENT,
                    difficulty_score=disagreement,
                    uncertainty_score=uncertainty,
                    disagreement_score=disagreement,
                    created_at=iso_now(),
                )
                positions.append(position)

        return positions

    def _generate_replay_based(
        self,
        count: int,
        board_type: str,
        num_players: int,
    ) -> list[AdversarialPosition]:
        """Generate positions from past game mistakes."""
        positions = []

        if not self.game_db_path or not self.game_db_path.exists():
            logger.warning("No game database for replay-based generation")
            return self._generate_uncertainty_based(count, board_type, num_players)

        try:
            from app.utils.sqlite_utils import open_readonly_sqlite

            with contextlib.closing(open_readonly_sqlite(self.game_db_path, timeout=5.0)) as conn:
                cursor = conn.cursor()

                # Find games where AI lost or played suboptimally
                cursor.execute("""
                    SELECT game_id, move_history, winner
                    FROM games
                    WHERE status = 'completed'
                    AND board_type = ?
                    AND num_players = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                """, (board_type, num_players, count * 5))

                games = cursor.fetchall()

            for game_id, move_history_json, _winner in games:
                if len(positions) >= count:
                    break

                try:
                    move_history = json.loads(move_history_json or "[]")
                except json.JSONDecodeError:
                    continue

                # Sample positions from games meeting min_game_length
                min_len = max(1, self.config.min_game_length)
                if len(move_history) < min_len or len(move_history) < 2:
                    continue

                start_idx = min(min_len, len(move_history) - 1)
                available = len(move_history) - start_idx
                num_samples = min(3, max(1, available))
                for _ in range(num_samples):
                    if len(positions) >= count:
                        break

                    # Random position index within valid game prefix
                    idx = random.randint(start_idx, len(move_history) - 1)
                    partial_history = move_history[:idx]

                    # Reconstruct board state
                    board_state = self._reconstruct_board(
                        board_type, num_players, partial_history
                    )

                    if board_state is None:
                        continue

                    features = self._state_to_features(board_state, board_type)
                    uncertainty, _, _ = self.evaluator.evaluate_uncertainty(features)

                    position = AdversarialPosition(
                        position_id=f"rep_{len(positions)}_{game_id[:8]}",
                        board_type=board_type,
                        num_players=num_players,
                        board_state=board_state,
                        move_history=partial_history,
                        strategy=AdversarialStrategy.REPLAY,
                        difficulty_score=0.5 + 0.5 * uncertainty,
                        uncertainty_score=uncertainty,
                        disagreement_score=0.0,
                        metadata={"source_game": game_id, "move_idx": idx},
                        created_at=iso_now(),
                    )
                    positions.append(position)

        except Exception as e:  # noqa: BLE001
            logger.error(f"Error in replay-based generation: {e}")
            return self._generate_uncertainty_based(count, board_type, num_players)

        return positions

    def _generate_perturbation_based(
        self,
        count: int,
        board_type: str,
        num_players: int,
    ) -> list[AdversarialPosition]:
        """Generate positions by perturbing known difficult ones."""
        positions = []
        if count <= 0:
            return positions

        # First get at least 1 base position even when count == 1
        base_positions = self._generate_uncertainty_based(
            max(1, count // 2), board_type, num_players
        )

        for base in base_positions:
            if len(positions) >= count:
                break

            # Create perturbations
            for _ in range(min(self.config.max_perturbations, count - len(positions))):
                perturbed_state = self._perturb_position(
                    base.board_state.copy(),
                    board_type,
                )

                if perturbed_state is None:
                    continue

                features = self._state_to_features(perturbed_state, board_type)
                uncertainty, _, _ = self.evaluator.evaluate_uncertainty(features)

                position = AdversarialPosition(
                    position_id=f"pert_{len(positions)}_{int(time.time())}",
                    board_type=board_type,
                    num_players=num_players,
                    board_state=perturbed_state,
                    move_history=base.move_history.copy(),
                    strategy=AdversarialStrategy.PERTURBATION,
                    difficulty_score=uncertainty,
                    uncertainty_score=uncertainty,
                    disagreement_score=0.0,
                    metadata={"base_position": base.position_id},
                    created_at=iso_now(),
                )
                positions.append(position)

        return positions

    def _generate_search_based(
        self,
        count: int,
        board_type: str,
        num_players: int,
    ) -> list[AdversarialPosition]:
        """Generate positions through targeted search."""
        positions = []

        # Use search to find positions that maximize uncertainty
        for i in range(count):
            # Start from random position
            board_state, move_history = self._generate_random_position(
                board_type, num_players
            )

            if board_state is None:
                continue

            # Greedy search for higher uncertainty
            best_state = board_state
            best_history = move_history
            best_uncertainty = 0.0

            for _ in range(self.config.search_depth):
                # Generate candidate moves
                candidates = self._generate_candidate_moves(
                    best_state, board_type, self.config.search_width
                )

                for candidate_state, candidate_history in candidates:
                    features = self._state_to_features(candidate_state, board_type)
                    uncertainty, _, _ = self.evaluator.evaluate_uncertainty(features)

                    if uncertainty > best_uncertainty:
                        best_uncertainty = uncertainty
                        best_state = candidate_state
                        best_history = candidate_history

            if best_uncertainty >= self.config.min_uncertainty:
                position = AdversarialPosition(
                    position_id=f"search_{i}_{int(time.time())}",
                    board_type=board_type,
                    num_players=num_players,
                    board_state=best_state,
                    move_history=best_history,
                    strategy=AdversarialStrategy.SEARCH,
                    difficulty_score=best_uncertainty,
                    uncertainty_score=best_uncertainty,
                    disagreement_score=0.0,
                    metadata={"search_depth": self.config.search_depth},
                    created_at=iso_now(),
                )
                positions.append(position)

        return positions

    def _generate_boundary_based(
        self,
        count: int,
        board_type: str,
        num_players: int,
    ) -> list[AdversarialPosition]:
        """Generate positions near decision boundaries."""
        positions = []

        # Find positions where value is close to 0.5 (uncertain outcome)
        attempts = 0
        max_attempts = count * 10

        while len(positions) < count and attempts < max_attempts:
            attempts += 1

            board_state, move_history = self._generate_random_position(
                board_type, num_players
            )

            if board_state is None:
                continue

            features = self._state_to_features(board_state, board_type)
            uncertainty, _policy, value = self.evaluator.evaluate_uncertainty(features)

            # Look for positions near decision boundary (value ~0.5)
            boundary_distance = abs(value - 0.5)
            if boundary_distance < 0.15:  # Within 15% of decision boundary
                position = AdversarialPosition(
                    position_id=f"bound_{len(positions)}_{int(time.time())}",
                    board_type=board_type,
                    num_players=num_players,
                    board_state=board_state,
                    move_history=move_history,
                    strategy=AdversarialStrategy.BOUNDARY,
                    difficulty_score=1.0 - boundary_distance * 2,
                    uncertainty_score=uncertainty,
                    disagreement_score=0.0,
                    metadata={"value": value, "boundary_distance": boundary_distance},
                    created_at=iso_now(),
                )
                positions.append(position)

        return positions

    @staticmethod
    def _board_grid_size(board_type: str) -> int:
        """Return canonical 2D grid dimension for board_type."""
        normalized = board_type.strip().lower()
        if normalized in ("square8", "sq8"):
            return 8
        if normalized in ("square19", "sq19"):
            return 19
        if normalized == "hex8":
            return 9
        if normalized in ("hexagonal", "hex", "full_hex", "hex24"):
            return 25
        return 8

    def _generate_random_position(
        self,
        board_type: str,
        num_players: int,
    ) -> tuple[np.ndarray | None, list[Any]]:
        """Generate a random valid board position."""
        size = self._board_grid_size(board_type)

        # Create empty board
        board_state = np.zeros((size, size), dtype=np.int8)

        # Randomly place some pieces with safe min/max bounds
        max_moves = max(0, min(self.config.max_game_length, size * size // 2))
        min_moves = max(0, min(self.config.min_game_length, max_moves))
        num_moves = random.randint(min_moves, max_moves)

        move_history = []
        player = 0

        for _i in range(num_moves):
            # Find empty positions
            empty = list(zip(*np.where(board_state == 0), strict=False))
            if not empty:
                break

            # Random move (convert np.int64 coordinates to native Python int for JSON safety)
            r_raw, c_raw = random.choice(empty)
            pos = (int(r_raw), int(c_raw))
            board_state[pos] = player + 1
            move_history.append({"position": [pos[0], pos[1]], "player": player})
            player = (player + 1) % max(1, num_players)

        return board_state, move_history

    def _reconstruct_board(
        self,
        board_type: str,
        num_players: int,
        move_history: list[Any],
    ) -> np.ndarray | None:
        """Reconstruct board state from move history."""
        try:
            size = self._board_grid_size(board_type)

            board_state = np.zeros((size, size), dtype=np.int8)

            for move in move_history:
                if isinstance(move, dict):
                    pos = move.get("position") or move.get("pos")
                    player = move.get("player", 0)
                elif isinstance(move, (list, tuple)) and len(move) >= 2:
                    pos = move[:2]
                    player = move[2] if len(move) > 2 else 0
                else:
                    continue

                if pos and len(pos) >= 2:
                    r, c = int(pos[0]), int(pos[1])
                    if 0 <= r < size and 0 <= c < size:
                        board_state[r, c] = player + 1

            return board_state

        except Exception as e:  # noqa: BLE001
            logger.error(f"Error reconstructing board: {e}")
            return None

    def _state_to_features(
        self,
        board_state: np.ndarray,
        board_type: str,
    ) -> np.ndarray:
        """Convert board state to model input features."""
        # Simple feature representation
        # Channel 0: Empty
        # Channels 1..4: Players 1..4

        size = board_state.shape[0]
        num_channels = 5  # Empty + 4 players max

        features = np.zeros((num_channels, size, size), dtype=np.float32)

        # Empty positions
        features[0] = (board_state == 0).astype(np.float32)

        # Player positions
        for p in range(1, num_channels):
            features[p] = (board_state == p).astype(np.float32)

        return features

    def _perturb_position(
        self,
        board_state: np.ndarray,
        board_type: str,
    ) -> np.ndarray | None:
        """Create slight perturbation of a position."""
        if self.config.max_perturbations < 1:
            return board_state

        # Random perturbations
        for _ in range(random.randint(1, self.config.max_perturbations)):
            if random.random() < self.config.perturbation_prob:
                # Swap two pieces
                filled = list(zip(*np.where(board_state > 0), strict=False))
                empty = list(zip(*np.where(board_state == 0), strict=False))

                if filled and empty:
                    from_pos = random.choice(filled)
                    to_pos = random.choice(empty)
                    board_state[to_pos] = board_state[from_pos]
                    board_state[from_pos] = 0

            elif random.random() < self.config.perturbation_prob:
                # Add a piece
                empty = list(zip(*np.where(board_state == 0), strict=False))
                if empty:
                    pos = random.choice(empty)
                    board_state[pos] = random.randint(1, 2)

            elif random.random() < self.config.perturbation_prob:
                # Remove a piece
                filled = list(zip(*np.where(board_state > 0), strict=False))
                if filled:
                    pos = random.choice(filled)
                    board_state[pos] = 0

        return board_state

    def _generate_candidate_moves(
        self,
        board_state: np.ndarray,
        board_type: str,
        num_candidates: int,
    ) -> list[tuple[np.ndarray, list[Any]]]:
        """Generate candidate next moves for search."""
        candidates = []
        empty = list(zip(*np.where(board_state == 0), strict=False))

        if not empty:
            return candidates

        # Sample random moves
        for _ in range(min(num_candidates, len(empty))):
            r_raw, c_raw = random.choice(empty)
            empty.remove((r_raw, c_raw))
            pos = (int(r_raw), int(c_raw))

            new_state = board_state.copy()
            new_state[pos] = 1  # Assume player 1's turn

            candidates.append((new_state, [{"position": [pos[0], pos[1]], "player": 0}]))

        return candidates

    def evaluate_model_robustness(
        self,
        positions: list[AdversarialPosition],
    ) -> dict[str, float]:
        """Evaluate model robustness on adversarial positions.

        Args:
            positions: Adversarial positions to test

        Returns:
            Dict with robustness metrics
        """
        if not positions:
            return {"robustness": 1.0, "avg_uncertainty": 0.0}

        uncertainties: list[float] = []
        disagreements: list[float] = []

        for pos in positions:
            features = self._state_to_features(pos.board_state, pos.board_type)
            uncertainty, _, _ = self.evaluator.evaluate_uncertainty(features)
            disagreement = self.evaluator.evaluate_disagreement(features)

            if math.isfinite(uncertainty):
                uncertainties.append(float(uncertainty))
            if math.isfinite(disagreement):
                disagreements.append(float(disagreement))

        avg_unc = float(np.mean(uncertainties)) if uncertainties else 0.0
        max_unc = float(np.max(uncertainties)) if uncertainties else 0.0
        avg_dis = float(np.mean(disagreements)) if disagreements else 0.0

        return {
            "robustness": 1.0 - avg_unc,
            "avg_uncertainty": avg_unc,
            "max_uncertainty": max_unc,
            "avg_disagreement": avg_dis,
            "num_positions": len(positions),
        }

    @staticmethod
    def _to_json_safe(obj: Any) -> Any:
        """Recursively convert numpy scalars/arrays to native JSON-serializable Python types."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            val = float(obj)
            return val if math.isfinite(val) else None
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, dict):
            return {str(k): AdversarialGenerator._to_json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [AdversarialGenerator._to_json_safe(v) for v in obj]
        return obj

    def save_positions(
        self,
        positions: list[AdversarialPosition],
        output_path: Path,
    ):
        """Save positions to file atomically.

        Args:
            positions: Positions to save
            output_path: Output file path
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = []
        for pos in positions:
            data.append({
                "position_id": pos.position_id,
                "board_type": pos.board_type,
                "num_players": int(pos.num_players),
                "board_state": pos.board_state.tolist(),
                "move_history": self._to_json_safe(pos.move_history),
                "strategy": pos.strategy.value,
                "difficulty_score": float(pos.difficulty_score),
                "uncertainty_score": float(pos.uncertainty_score),
                "disagreement_score": float(pos.disagreement_score),
                "ground_truth_value": (
                    float(pos.ground_truth_value)
                    if pos.ground_truth_value is not None
                    else None
                ),
                "ground_truth_policy": (
                    pos.ground_truth_policy.tolist()
                    if pos.ground_truth_policy is not None
                    else None
                ),
                "metadata": self._to_json_safe(pos.metadata),
                "created_at": pos.created_at,
            })

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=output_path.parent,
                prefix=".adversarial_positions_",
                suffix=".tmp",
                delete=False,
            ) as f:
                tmp_path = f.name
                json.dump(data, f, indent=2)
            os.replace(tmp_path, output_path)
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)

        logger.info(f"Saved {len(positions)} positions to {output_path}")

    @staticmethod
    def load_positions(input_path: Path) -> list[AdversarialPosition]:
        """Load positions from file.

        Args:
            input_path: Input file path

        Returns:
            List of adversarial positions
        """
        with open(input_path) as f:
            data = json.load(f)

        positions = []
        for item in data:
            raw_gt_policy = item.get("ground_truth_policy")
            gt_policy = (
                np.array(raw_gt_policy, dtype=np.float32)
                if raw_gt_policy is not None
                else None
            )
            positions.append(AdversarialPosition(
                position_id=item["position_id"],
                board_type=item["board_type"],
                num_players=item["num_players"],
                board_state=np.array(item["board_state"]),
                move_history=item["move_history"],
                strategy=AdversarialStrategy(item["strategy"]),
                difficulty_score=item["difficulty_score"],
                uncertainty_score=item["uncertainty_score"],
                disagreement_score=item["disagreement_score"],
                ground_truth_value=item.get("ground_truth_value"),
                ground_truth_policy=gt_policy,
                metadata=item.get("metadata", {}),
                created_at=item.get("created_at", ""),
            ))

        return positions


def generate_adversarial_training_data(
    model_paths: list[Path],
    game_db_path: Path,
    output_path: Path,
    num_positions: int = 1000,
    board_type: str = "square8",
    num_players: int = 2,
) -> dict[str, Any]:
    """Generate adversarial training data for model improvement.

    Args:
        model_paths: Paths to current models
        game_db_path: Path to game database
        output_path: Where to save generated positions
        num_positions: Number of positions to generate
        board_type: Board type
        num_players: Number of players

    Returns:
        Generation statistics
    """
    config = AdversarialConfig(num_positions=num_positions)
    generator = AdversarialGenerator(
        model_paths=model_paths,
        config=config,
        game_db_path=game_db_path,
    )

    # Generate positions
    positions = generator.generate(
        num_positions=num_positions,
        board_type=board_type,
        num_players=num_players,
    )

    # Evaluate robustness
    metrics = generator.evaluate_model_robustness(positions)

    # Save positions
    generator.save_positions(positions, output_path)

    avg_difficulty = (
        float(np.mean([p.difficulty_score for p in positions])) if positions else 0.0
    )

    return {
        "num_generated": len(positions),
        "strategies_used": list({p.strategy.value for p in positions}),
        "avg_difficulty": avg_difficulty,
        "robustness_metrics": metrics,
        "output_path": str(output_path),
    }
