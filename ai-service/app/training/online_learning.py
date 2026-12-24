"""Online Learning Module for RingRift AI.

Provides continuous learning capabilities for AI models during gameplay.
This module consolidates online learning patterns from across the codebase.

Key Features:
- TD-Energy updates: E(s,a) predicts min E(s', a') over next state
- Outcome-weighted contrastive loss: Winner's moves → low energy, loser's → high
- Rolling buffer: Maintains last N games for stability
- Gradient accumulation with conservative learning rates

Available Components:
- OnlineLearningConfig: Unified configuration for online learning
- OnlineLearner: Generic online learning interface
- EBMOOnlineLearner: EBMO-specific implementation (TD-Energy + contrastive)
- EBMOOnlineAI: EBMO AI wrapper with integrated online learning

Usage:
    # Basic EBMO online learning
    from app.ai.ebmo_online_learner import EBMOOnlineLearner, OnlineLearningConfig

    config = OnlineLearningConfig(
        buffer_size=20,
        learning_rate=1e-5,
        td_weight=0.5,
        outcome_weight=0.5,
    )
    learner = EBMOOnlineLearner(network, config=config)

    # During gameplay
    learner.record_transition(state, move, player, next_state)

    # After game ends
    metrics = learner.update_from_game(winner)

    # Full AI wrapper
    from app.ai.ebmo_online_learner import EBMOOnlineAI

    ai = EBMOOnlineAI(player_number=1, config=ai_config, model_path="model.pt")
    move = ai.select_move(state)  # Records transitions automatically
    ai.end_game(winner)  # Runs learning update

Integration with Training Pipeline:
    The online learning components integrate with the unified training
    orchestrator through the hot buffer interface. New games from online
    learning can feed into the main training loop.

    from app.training import (
        UnifiedTrainingOrchestrator,
    )
    from app.ai.ebmo_online_learner import EBMOOnlineLearner
    from app.training.hot_data_buffer import HotDataBuffer

    # Online learner feeds hot buffer
    hot_buffer.add_game(game_record)

History:
    - December 2025: Consolidated to app.ai.ebmo_online_learner (canonical location)
    - December 2025: Added to main training module
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from app.models import GameState, Move

logger = logging.getLogger(__name__)


def _validate_int(
    name: str,
    value: Any,
    *,
    min_value: int | None = None,
) -> int:
    """Validate an integer field (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _validate_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    """Validate a finite numeric field (rejecting booleans/NaN/Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and numeric <= 0.0:
        raise ValueError(f"{name} must be > 0, got {numeric}")
    if min_value is not None and numeric < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {numeric}")
    if max_value is not None and numeric > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {numeric}")
    return numeric


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class OnlineLearningConfig:
    """Unified configuration for online learning.

    This configuration applies to all online learning implementations.
    Specific implementations may have additional configuration options.

    Attributes:
        buffer_size: Number of games to keep in rolling buffer
        min_games_before_update: Minimum games before first update
        learning_rate: Learning rate (very low for stability)
        batch_size: Games to sample per update
        gradient_clip: Gradient clipping norm (0 to disable)
        td_weight: Weight for TD-energy loss
        outcome_weight: Weight for outcome-contrastive loss
        gamma: Discount factor for TD updates
        td_lambda: Eligibility trace decay
        winner_energy_target: Target energy for winner's moves
        loser_energy_target: Target energy for loser's moves
    """
    # Buffer settings
    buffer_size: int = 20
    min_games_before_update: int = 1

    # Learning rate
    learning_rate: float = 1e-5  # Very low for stability

    # Update settings
    batch_size: int = 8
    gradient_clip: float = 1.0

    # Loss weights
    td_weight: float = 0.5
    outcome_weight: float = 0.5

    # TD settings
    gamma: float = 0.99
    td_lambda: float = 0.9

    # Outcome targets
    winner_energy_target: float = -1.0
    loser_energy_target: float = 1.0

    # Board settings (for feature extraction)
    board_size: int = 8

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all hyperparameters and cross-field invariants."""
        self.buffer_size = _validate_int("buffer_size", self.buffer_size, min_value=1)
        self.min_games_before_update = _validate_int(
            "min_games_before_update", self.min_games_before_update, min_value=1
        )
        if self.min_games_before_update > self.buffer_size:
            raise ValueError(
                f"min_games_before_update ({self.min_games_before_update}) "
                f"must be <= buffer_size ({self.buffer_size})"
            )
        self.learning_rate = _validate_float(
            "learning_rate", self.learning_rate, strictly_positive=True
        )
        self.batch_size = _validate_int("batch_size", self.batch_size, min_value=1)
        self.gradient_clip = _validate_float(
            "gradient_clip", self.gradient_clip, min_value=0.0
        )
        self.td_weight = _validate_float("td_weight", self.td_weight, min_value=0.0)
        self.outcome_weight = _validate_float(
            "outcome_weight", self.outcome_weight, min_value=0.0
        )
        if self.td_weight + self.outcome_weight <= 0.0:
            raise ValueError("At least one of td_weight or outcome_weight must be > 0")
        self.gamma = _validate_float("gamma", self.gamma, min_value=0.0, max_value=1.0)
        self.td_lambda = _validate_float(
            "td_lambda", self.td_lambda, min_value=0.0, max_value=1.0
        )
        self.winner_energy_target = _validate_float(
            "winner_energy_target", self.winner_energy_target
        )
        self.loser_energy_target = _validate_float(
            "loser_energy_target", self.loser_energy_target
        )
        self.board_size = _validate_int("board_size", self.board_size, min_value=1)


_ONLINE_LEARNING_CONFIG_FIELDS = frozenset(f.name for f in fields(OnlineLearningConfig))


@dataclass
class OnlineLearningMetrics:
    """Metrics from an online learning update.

    Attributes:
        total_loss: Combined loss value
        td_loss: TD-energy loss component
        outcome_loss: Outcome-weighted loss component
        samples: Number of samples processed
        games: Number of games used
        buffer_size: Current buffer size
    """
    total_loss: float = 0.0
    td_loss: float = 0.0
    outcome_loss: float = 0.0
    samples: int = 0
    games: int = 0
    buffer_size: int = 0
    status: str = "ok"

    def __post_init__(self) -> None:
        self.total_loss = _validate_float("total_loss", self.total_loss)
        self.td_loss = _validate_float("td_loss", self.td_loss)
        self.outcome_loss = _validate_float("outcome_loss", self.outcome_loss)
        self.samples = _validate_int("samples", self.samples, min_value=0)
        self.games = _validate_int("games", self.games, min_value=0)
        self.buffer_size = _validate_int("buffer_size", self.buffer_size, min_value=0)


@dataclass
class Transition:
    """A single state-action transition for learning."""
    state: GameState
    move: Move
    player: int
    next_state: GameState | None
    energy: float | None = None


@dataclass
class GameRecord:
    """Complete record of a played game for learning."""
    transitions: list[Transition]
    winner: int | None
    players: tuple[int, ...]


@dataclass
class OnlineLearningStats:
    """Statistics for online learning session.

    Attributes:
        games_trained: Total games used for training
        total_updates: Total update steps performed
        buffer_size: Current buffer size
        buffer_capacity: Maximum buffer capacity
        avg_recent_loss: Average loss over recent updates
        learning_rate: Current learning rate
    """
    games_trained: int = 0
    total_updates: int = 0
    buffer_size: int = 0
    buffer_capacity: int = 20
    avg_recent_loss: float = 0.0
    learning_rate: float = 1e-5

    def __post_init__(self) -> None:
        self.games_trained = _validate_int("games_trained", self.games_trained, min_value=0)
        self.total_updates = _validate_int("total_updates", self.total_updates, min_value=0)
        self.buffer_size = _validate_int("buffer_size", self.buffer_size, min_value=0)
        self.buffer_capacity = _validate_int(
            "buffer_capacity", self.buffer_capacity, min_value=0
        )
        self.avg_recent_loss = _validate_float("avg_recent_loss", self.avg_recent_loss)
        self.learning_rate = _validate_float(
            "learning_rate", self.learning_rate, min_value=0.0
        )


# =============================================================================
# Abstract Base Class
# =============================================================================

@runtime_checkable
class OnlineLearner(Protocol):
    """Protocol for online learning implementations."""

    def record_transition(
        self,
        state: GameState,
        move: Move,
        player: int,
        next_state: GameState | None = None,
    ) -> None:
        """Record a state-action transition during gameplay."""
        ...

    def end_game(self, winner: int | None) -> None:
        """Signal end of game and add to buffer."""
        ...

    def update_from_game(self, winner: int | None) -> dict[str, Any]:
        """Complete game and run update step."""
        ...

    def get_stats(self) -> dict[str, Any]:
        """Get training statistics."""
        ...


@runtime_checkable
class TDStepLearner(Protocol):
    """Protocol for single-step TD learning implementations.

    This extends online learning with real-time per-move updates.
    Not recommended for general use - only for aggressive adaptation scenarios.

    The key pattern is TD-Energy learning:
    - E(s,a) should predict gamma * E(s', a') for temporal consistency
    - Update immediately after each transition for real-time learning
    - Uses small learning rate to prevent instability
    """

    def td_step_update(
        self,
        state: GameState,
        move: Move,
        player: int,
        next_state: GameState,
        next_move: Move,
        reward: float = 0.0,
    ) -> float:
        """Single TD-style update step.

        TD-Energy Pattern:
            target = reward + gamma * E(s', a')
            error = E(s, a) - target
            loss = error^2

        Args:
            state: Current state
            move: Action taken
            player: Acting player
            next_state: Resulting state
            next_move: Best/actual next move (for computing target energy)
            reward: Immediate reward (usually 0 except at game end)

        Returns:
            TD error (for logging/monitoring)
        """
        ...


# =============================================================================
# EBMO Online Learning Implementation
# =============================================================================

# Re-export from canonical location (consolidated December 2025)

class _StubEBMOOnlineConfig:
    """Stub for EBMOOnlineConfig when import fails."""


class _StubEBMOOnlineLearner:
    """Stub for EBMOOnlineLearner when import fails."""


class _StubEBMOOnlineAI:
    """Stub for EBMOOnlineAI when import fails."""


EBMOOnlineConfig: Any
EBMOOnlineLearner: Any
EBMOOnlineAI: Any
EBMOGameRecord: Any
EBMOTransition: Any

try:
    from app.ai.ebmo_online_learner import (
        EBMOOnlineAI,
        EBMOOnlineConfig,
        EBMOOnlineLearner,
        GameRecord as EBMOGameRecord,
        Transition as EBMOTransition,
    )
    HAS_EBMO_ONLINE = True
except ImportError:
    HAS_EBMO_ONLINE = False
    EBMOOnlineConfig = _StubEBMOOnlineConfig
    EBMOOnlineLearner = _StubEBMOOnlineLearner
    EBMOOnlineAI = _StubEBMOOnlineAI
    EBMOGameRecord = GameRecord
    EBMOTransition = Transition


# =============================================================================
# Factory Functions
# =============================================================================

def create_online_learner(
    model: torch.nn.Module,
    learner_type: str = "ebmo",
    config: OnlineLearningConfig | None = None,
    device: str | torch.device = "cpu",
) -> OnlineLearner:
    """Create an online learner instance.

    Args:
        model: Neural network model to train
        learner_type: Type of online learner ("ebmo")
        config: Online learning configuration
        device: Device for computation

    Returns:
        OnlineLearner instance

    Raises:
        ValueError: If model is None, config is invalid, or learner_type is not supported
        ImportError: If required dependencies are not available
    """
    if model is None:
        raise ValueError("model must not be None")
    if not isinstance(learner_type, str):
        raise ValueError(f"Unknown learner type: {learner_type!r}")

    normalized_type = learner_type.strip().lower()
    if normalized_type == "ebmo":
        if not HAS_EBMO_ONLINE:
            raise ImportError(
                "EBMO online learning not available. "
                "Check app.ai.ebmo_online_learner module."
            )

        ebmo_config = None
        if config is not None:
            if not isinstance(config, OnlineLearningConfig):
                raise TypeError(
                    f"config must be an OnlineLearningConfig or None, "
                    f"got {type(config).__name__}"
                )
            config.validate()
            ebmo_config = EBMOOnlineConfig(
                buffer_size=config.buffer_size,
                min_games_before_update=config.min_games_before_update,
                learning_rate=config.learning_rate,
                batch_size=config.batch_size,
                gradient_clip=config.gradient_clip,
                td_weight=config.td_weight,
                outcome_weight=config.outcome_weight,
                gamma=config.gamma,
                td_lambda=config.td_lambda,
                winner_energy_target=config.winner_energy_target,
                loser_energy_target=config.loser_energy_target,
                board_size=config.board_size,
            )

        return EBMOOnlineLearner(model, device=device, config=ebmo_config)

    raise ValueError(f"Unknown learner type: {learner_type}")


def get_online_learning_config(
    profile: str = "default",
    **overrides: Any,
) -> OnlineLearningConfig:
    """Get a predefined online learning configuration.

    Args:
        profile: Configuration profile name
        **overrides: Values to override

    Returns:
        OnlineLearningConfig instance

    Available profiles:
        - "default": Balanced settings for general use
        - "conservative": Very slow learning, maximum stability
        - "aggressive": Faster learning, less stable
        - "tournament": Optimized for tournament play
    """
    profiles = {
        "default": OnlineLearningConfig(),
        "conservative": OnlineLearningConfig(
            learning_rate=1e-6,
            buffer_size=50,
            min_games_before_update=5,
            gradient_clip=0.5,
        ),
        "aggressive": OnlineLearningConfig(
            learning_rate=1e-4,
            buffer_size=10,
            min_games_before_update=1,
            batch_size=4,
        ),
        "tournament": OnlineLearningConfig(
            learning_rate=5e-6,
            buffer_size=30,
            min_games_before_update=3,
            td_weight=0.7,
            outcome_weight=0.3,
        ),
    }

    if not isinstance(profile, str):
        raise ValueError(
            f"Unknown profile: {profile!r}. Available: {list(profiles.keys())}"
        )

    profile_key = profile.strip().lower()
    if profile_key not in profiles:
        raise ValueError(
            f"Unknown profile: {profile}. "
            f"Available: {list(profiles.keys())}"
        )

    for key in overrides:
        if key not in _ONLINE_LEARNING_CONFIG_FIELDS:
            raise ValueError(f"Unknown config key: {key}")

    config = profiles[profile_key]
    if overrides:
        return replace(config, **overrides)
    return config


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    "HAS_EBMO_ONLINE",
    "EBMOGameRecord",
    "EBMOOnlineAI",
    "EBMOOnlineConfig",
    "EBMOOnlineLearner",
    "EBMOTransition",
    "GameRecord",
    "OnlineLearner",
    "OnlineLearningConfig",
    "OnlineLearningMetrics",
    "OnlineLearningStats",
    "TDStepLearner",
    "Transition",
    "create_online_learner",
    "get_online_learning_config",
]
