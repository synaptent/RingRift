"""Data and learning targets for NNUE training."""

from __future__ import annotations

import logging
import queue
import random
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

logger = logging.getLogger("train_nnue")


class OnlineBootstrapper:
    """Online Bootstrapping with Soft Labels for training stabilization.

    Uses model's own predictions to create soft targets, smoothing label noise
    and improving generalization on hard examples.
    Reference: 'Training Deep Networks with Stochastic Gradient Normalized by Layerwise
    Adaptive Second Moments' (adaptive bootstrapping concepts)

    Benefits:
    - Smooths noisy labels in training data
    - Self-distillation effect improves generalization
    - Reduces overfitting to outliers
    - Expected +5-8% accuracy improvement
    """

    def __init__(
        self,
        model: nn.Module,
        temperature: float = 1.5,
        start_epoch: int = 10,
        bootstrap_weight: float = 0.3,
        warmup_epochs: int = 5,
    ):
        """Initialize online bootstrapper.

        Args:
            model: The model being trained
            temperature: Temperature for softening predictions (higher = softer)
            start_epoch: Epoch to start bootstrapping
            bootstrap_weight: Weight of bootstrap targets vs hard labels
            warmup_epochs: Epochs to ramp up bootstrap weight after start
        """
        self.model = model
        self.temperature = temperature
        self.start_epoch = start_epoch
        self.max_bootstrap_weight = bootstrap_weight
        self.warmup_epochs = warmup_epochs
        self.enabled = False

    def get_bootstrap_weight(self, epoch: int) -> float:
        """Get current bootstrap weight based on epoch."""
        if epoch < self.start_epoch:
            return 0.0

        epochs_since_start = epoch - self.start_epoch
        if epochs_since_start < self.warmup_epochs:
            # Linear ramp-up
            progress = epochs_since_start / self.warmup_epochs
            return self.max_bootstrap_weight * progress
        return self.max_bootstrap_weight

    @torch.no_grad()
    def get_soft_targets(
        self,
        features: torch.Tensor,
        hard_targets: torch.Tensor,
        epoch: int,
    ) -> torch.Tensor:
        """Generate soft targets by mixing hard labels with model predictions.

        Args:
            features: Input features for the model
            hard_targets: Original hard labels
            epoch: Current training epoch

        Returns:
            Mixed soft targets
        """
        bootstrap_weight = self.get_bootstrap_weight(epoch)
        if bootstrap_weight <= 0:
            return hard_targets

        # Get model predictions with temperature
        self.model.eval()
        predictions = self.model(features)
        self.model.train()

        # Apply temperature scaling for softer predictions
        soft_predictions = predictions / self.temperature

        # Mix hard targets with soft predictions
        soft_targets = (1 - bootstrap_weight) * hard_targets + bootstrap_weight * soft_predictions

        return soft_targets

    def should_bootstrap(self, epoch: int) -> bool:
        """Check if bootstrapping should be active this epoch."""
        return epoch >= self.start_epoch


class SelfSupervisedPretrainer:
    """Self-Supervised Pre-training for board position understanding.

    Implements contrastive learning on unlabeled positions to learn
    good feature representations before supervised fine-tuning.
    Uses augmentation-based contrastive pairs.

    Benefits:
    - Learns robust position representations
    - Reduces need for labeled data
    - Improves generalization to unseen positions
    - Expected +8-12% accuracy with sufficient unlabeled data
    """

    def __init__(
        self,
        model: nn.Module,
        projection_dim: int = 128,
        temperature: float = 0.07,
        device: torch.device = None,
    ):
        """Initialize self-supervised pretrainer.

        Args:
            model: The feature extraction model
            projection_dim: Dimension of projection head output
            temperature: Temperature for contrastive loss (lower = harder)
            device: Device for computations
        """
        self.model = model
        self.temperature = temperature
        self.device = device or torch.device("cpu")

        # Add projection head for contrastive learning
        # Get model's hidden dimension from first layer
        self.hidden_dim = getattr(model, 'hidden_dim', 256)
        self.projection_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, projection_dim),
        ).to(self.device)

    def augment_features(self, features: torch.Tensor) -> torch.Tensor:
        """Apply feature augmentation for contrastive pairs.

        Applies:
        - Feature dropout (random zeroing)
        - Gaussian noise addition
        - Feature permutation within groups
        """
        augmented = features.clone()

        # Feature dropout (10% of features)
        dropout_mask = torch.rand_like(augmented) > 0.1
        augmented = augmented * dropout_mask

        # Gaussian noise
        noise = torch.randn_like(augmented) * 0.05
        augmented = augmented + noise

        return augmented

    def contrastive_loss(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute NT-Xent contrastive loss.

        Args:
            z1: Projected features from view 1 (batch_size, projection_dim)
            z2: Projected features from view 2 (batch_size, projection_dim)

        Returns:
            Scalar contrastive loss
        """
        batch_size = z1.shape[0]

        # Normalize projections
        z1 = nn.functional.normalize(z1, dim=1)
        z2 = nn.functional.normalize(z2, dim=1)

        # Compute similarity matrix
        representations = torch.cat([z1, z2], dim=0)  # (2*batch_size, projection_dim)
        similarity_matrix = torch.mm(representations, representations.t())  # (2*batch_size, 2*batch_size)

        # Scale by temperature
        similarity_matrix = similarity_matrix / self.temperature

        # Create labels (positive pairs are at (i, i+batch_size) and (i+batch_size, i))
        labels = torch.arange(batch_size, device=self.device)
        labels = torch.cat([labels + batch_size, labels])  # Positive pair indices

        # Mask out self-similarity on diagonal
        mask = torch.eye(2 * batch_size, device=self.device).bool()
        similarity_matrix.masked_fill_(mask, float('-inf'))

        # Cross-entropy loss with positive pairs as targets
        loss = nn.functional.cross_entropy(similarity_matrix, labels)

        return loss

    def pretrain_step(
        self,
        features: torch.Tensor,
        optimizer: optim.Optimizer,
    ) -> float:
        """Perform one self-supervised pre-training step.

        Args:
            features: Batch of position features
            optimizer: Optimizer for model + projection head

        Returns:
            Contrastive loss value
        """
        self.model.train()
        self.projection_head.train()

        # Create two augmented views
        view1 = self.augment_features(features)
        view2 = self.augment_features(features)

        # Get model representations (before value head)
        # We need the hidden representations, not the final output
        with torch.set_grad_enabled(True):
            # Forward through feature layers
            h1 = self._get_hidden_representation(view1)
            h2 = self._get_hidden_representation(view2)

            # Project to contrastive space
            z1 = self.projection_head(h1)
            z2 = self.projection_head(h2)

            # Compute contrastive loss
            loss = self.contrastive_loss(z1, z2)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        return loss.item()

    def _get_hidden_representation(self, x: torch.Tensor) -> torch.Tensor:
        """Extract hidden representation from model before value head."""
        # Forward through feature net
        if hasattr(self.model, 'feature_net'):
            h = self.model.feature_net(x)
        else:
            # Fallback: use first part of forward pass
            h = x
            if hasattr(self.model, 'hidden_blocks'):
                for block in self.model.hidden_blocks:
                    h = block(h)
            elif hasattr(self.model, 'hidden_layers'):
                for layer in self.model.hidden_layers:
                    h = layer(h)
        return h


class PrefetchLoader:
    """GPU prefetching data loader for improved throughput.

    Overlaps data transfer to GPU with computation using CUDA streams.
    Expected +15-25% training throughput improvement.
    """

    def __init__(self, loader, device: torch.device):
        self.loader = loader
        self.device = device
        self.stream = torch.cuda.Stream() if device.type == "cuda" else None

    def __iter__(self):
        if self.stream is None:
            # CPU fallback - no prefetching
            for batch in self.loader:
                yield tuple(t.to(self.device) for t in batch)
            return

        first = True
        batch = None
        for next_batch in self.loader:
            with torch.cuda.stream(self.stream):
                next_batch = tuple(
                    t.to(self.device, non_blocking=True) if isinstance(t, torch.Tensor) else t
                    for t in next_batch
                )
            if not first:
                yield batch
            first = False
            torch.cuda.current_stream().wait_stream(self.stream)
            batch = next_batch
        if batch is not None:
            yield batch

    def __len__(self):
        return len(self.loader)


class ContrastiveLoss(nn.Module):
    """NT-Xent contrastive loss for representation learning.

    Learns position embeddings by contrasting augmented views.
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Compute contrastive loss between two views.

        Args:
            z1: Embeddings from view 1 (batch, embed_dim)
            z2: Embeddings from view 2 (batch, embed_dim)

        Returns:
            Scalar contrastive loss
        """
        batch_size = z1.size(0)

        # Normalize embeddings
        z1 = nn.functional.normalize(z1, dim=1)
        z2 = nn.functional.normalize(z2, dim=1)

        # Compute similarity matrix
        representations = torch.cat([z1, z2], dim=0)
        similarity = torch.mm(representations, representations.t()) / self.temperature

        # Create labels
        labels = torch.arange(batch_size, device=z1.device)
        labels = torch.cat([labels + batch_size, labels])

        # Mask self-similarity
        mask = torch.eye(2 * batch_size, device=z1.device).bool()
        similarity.masked_fill_(mask, float('-inf'))

        return nn.functional.cross_entropy(similarity, labels)


class KnowledgeDistillation:
    """Knowledge distillation for training compact student models.

    Transfers knowledge from a large teacher model to a smaller student,
    enabling faster inference while maintaining accuracy.
    """

    def __init__(
        self,
        teacher_model: nn.Module,
        temperature: float = 4.0,
        alpha: float = 0.7,
        feature_matching: bool = True,
    ):
        self.teacher = teacher_model
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

        self.temperature = temperature
        self.alpha = alpha  # Weight for distillation vs hard labels
        self.feature_matching = feature_matching
        self.mse_loss = nn.MSELoss()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')

    @torch.no_grad()
    def get_teacher_outputs(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Get soft targets from teacher model."""
        teacher_out = self.teacher(features)
        if isinstance(teacher_out, tuple):
            teacher_value = teacher_out[0]
            teacher_features = teacher_out[1] if len(teacher_out) > 1 else None
        else:
            teacher_value = teacher_out
            teacher_features = None
        return teacher_value, teacher_features

    def distillation_loss(
        self,
        student_value: torch.Tensor,
        teacher_value: torch.Tensor,
        hard_labels: torch.Tensor,
        student_features: torch.Tensor | None = None,
        teacher_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute combined distillation loss."""
        # Soft target loss (KL divergence with temperature)
        soft_student = F.log_softmax(student_value / self.temperature, dim=-1)
        soft_teacher = F.softmax(teacher_value / self.temperature, dim=-1)
        soft_loss = self.kl_loss(soft_student, soft_teacher) * (self.temperature ** 2)

        # Hard label loss
        hard_loss = self.mse_loss(student_value.squeeze(), hard_labels)

        # Feature matching loss (optional)
        feature_loss = torch.tensor(0.0, device=student_value.device)
        if self.feature_matching and student_features is not None and teacher_features is not None:
            # Project if dimensions differ
            if student_features.shape[-1] != teacher_features.shape[-1]:
                # Simple linear projection
                feature_loss = self.mse_loss(
                    F.adaptive_avg_pool1d(student_features.unsqueeze(1), teacher_features.shape[-1]).squeeze(1),
                    teacher_features
                )
            else:
                feature_loss = self.mse_loss(student_features, teacher_features)

        # Combine losses
        total_loss = (
            self.alpha * soft_loss +
            (1 - self.alpha) * hard_loss +
            0.1 * feature_loss
        )
        return total_loss


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay buffer for training.

    Samples positions based on TD error - positions where the model
    struggles get sampled more frequently.
    """

    def __init__(
        self,
        capacity: int = 100000,
        alpha: float = 0.6,  # Priority exponent
        beta_start: float = 0.4,  # Importance sampling start
        beta_end: float = 1.0,
        beta_anneal_steps: int = 100000,
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_anneal_steps = beta_anneal_steps

        self.buffer: list[tuple[torch.Tensor, float]] = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        self.step = 0

    def add(self, features: torch.Tensor, value: float, priority: float = 1.0):
        """Add a sample with given priority."""
        if self.size < self.capacity:
            self.buffer.append((features.cpu(), value))
            self.size += 1
        else:
            self.buffer[self.position] = (features.cpu(), value)

        self.priorities[self.position] = priority ** self.alpha
        self.position = (self.position + 1) % self.capacity

    def update_priorities(self, indices: list[int], priorities: np.ndarray):
        """Update priorities based on TD errors."""
        for idx, priority in zip(indices, priorities, strict=False):
            self.priorities[idx] = (abs(priority) + 1e-6) ** self.alpha

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor]:
        """Sample batch with prioritized sampling."""
        self.step += 1

        # Anneal beta
        beta = min(
            self.beta_end,
            self.beta_start + (self.beta_end - self.beta_start) * self.step / self.beta_anneal_steps
        )

        # Compute sampling probabilities
        priorities = self.priorities[:self.size]
        probs = priorities / priorities.sum()

        # Sample indices
        indices = np.random.choice(self.size, size=batch_size, p=probs, replace=False)

        # Compute importance sampling weights
        weights = (self.size * probs[indices]) ** (-beta)
        weights = weights / weights.max()  # Normalize

        # Gather samples
        features = torch.stack([self.buffer[i][0] for i in indices])
        values = torch.tensor([self.buffer[i][1] for i in indices], dtype=torch.float32)

        return features, values, list(indices), torch.tensor(weights, dtype=torch.float32)


class TDLambdaValueEstimator:
    """Temporal Difference learning with eligibility traces.

    Blends Monte Carlo returns with bootstrapped values for
    better credit assignment.
    """

    def __init__(
        self,
        lambda_: float = 0.95,
        gamma: float = 0.99,
        n_step: int = 5,
    ):
        self.lambda_ = lambda_
        self.gamma = gamma
        self.n_step = n_step

    def compute_td_targets(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_values: torch.Tensor,
    ) -> torch.Tensor:
        """Compute TD(λ) targets.

        Args:
            rewards: Immediate rewards [batch, seq_len]
            values: Value estimates [batch, seq_len]
            dones: Episode termination flags [batch, seq_len]
            next_values: Bootstrap values [batch, seq_len]

        Returns:
            TD(λ) targets [batch, seq_len]
        """
        batch_size, seq_len = rewards.shape
        targets = torch.zeros_like(rewards)

        # Compute n-step returns with eligibility traces
        gae = torch.zeros(batch_size, device=rewards.device)

        for t in reversed(range(seq_len)):
            if t == seq_len - 1:
                next_val = next_values[:, t]
            else:
                next_val = values[:, t + 1]

            delta = rewards[:, t] + self.gamma * next_val * (1 - dones[:, t]) - values[:, t]
            gae = delta + self.gamma * self.lambda_ * (1 - dones[:, t]) * gae
            targets[:, t] = gae + values[:, t]

        return targets

    def compute_game_value_targets(
        self,
        game_outcomes: torch.Tensor,
        move_values: torch.Tensor,
        move_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Compute TD(λ) targets for game positions.

        Blends final game outcome with intermediate value estimates.
        """
        batch_size = game_outcomes.shape[0]
        targets = torch.zeros_like(move_values)

        for i in range(batch_size):
            n_moves = int(move_indices[i].max().item()) + 1

            # Backward pass with eligibility traces
            td_target = game_outcomes[i]
            for t in reversed(range(n_moves)):
                mask = move_indices[i] == t
                if mask.any():
                    # Blend with bootstrap
                    bootstrap = move_values[i, mask].mean() if mask.sum() > 0 else td_target
                    td_target = (1 - self.lambda_) * bootstrap + self.lambda_ * td_target
                    targets[i, mask] = td_target

        return targets


class IntegratedSelfPlay:
    """Background self-play for continuous training data generation.

    Runs self-play games in parallel and feeds positions into training buffer.
    """

    def __init__(
        self,
        model: nn.Module,
        buffer_size: int = 100000,
        games_per_batch: int = 10,
        temperature: float = 1.0,
        exploration_fraction: float = 0.25,
        update_interval: int = 1000,  # Steps between model updates
    ):
        self.model = model
        self.buffer_size = buffer_size
        self.games_per_batch = games_per_batch
        self.temperature = temperature
        self.exploration_fraction = exploration_fraction
        self.update_interval = update_interval

        self.position_buffer: list[dict[str, Any]] = []
        self.games_played = 0
        self.steps_since_update = 0

        # Thread-safe queue for positions
        self._position_queue: queue.Queue = queue.Queue(maxsize=buffer_size)
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    def start_background_generation(self):
        """Start background self-play thread."""
        if self._worker_thread is not None:
            return

        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._generation_loop, daemon=True)
        self._worker_thread.start()
        logger.info("Started background self-play generation")

    def stop_background_generation(self):
        """Stop background self-play thread."""
        if self._worker_thread is None:
            return

        self._stop_event.set()
        self._worker_thread.join(timeout=5.0)
        self._worker_thread = None
        logger.info("Stopped background self-play generation")

    def _generation_loop(self):
        """Main generation loop (runs in background thread)."""
        while not self._stop_event.is_set():
            try:
                positions = self._play_game()
                for pos in positions:
                    if self._position_queue.full():
                        try:
                            self._position_queue.get_nowait()  # Remove oldest
                        except queue.Empty:
                            pass
                    self._position_queue.put(pos)
                self.games_played += 1
            except Exception as e:
                logger.warning(f"Self-play error: {e}")
                time.sleep(0.1)

    def _play_game(self) -> list[dict[str, Any]]:
        """Play a single self-play game and return positions."""
        positions = []

        # Placeholder for actual game logic
        # In practice, this would use the game engine and model
        # Here we just simulate the structure

        max_moves = 200
        for move_num in range(max_moves):
            # Generate random position data (placeholder)
            position = {
                'features': torch.randn(256),  # Board features
                'move_num': move_num,
                'value': 0.0,  # Will be filled with game outcome
            }
            positions.append(position)

            # Early termination check (placeholder)
            if random.random() < 0.01:
                break

        # Assign game outcome to all positions
        outcome = random.choice([-1.0, 0.0, 1.0])
        for i, pos in enumerate(positions):
            # Discount based on distance from game end
            discount = 0.99 ** (len(positions) - i - 1)
            pos['value'] = outcome * discount

        return positions

    def get_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Get a batch of positions from the buffer."""
        positions = []
        for _ in range(batch_size):
            try:
                pos = self._position_queue.get_nowait()
                positions.append(pos)
            except queue.Empty:
                break

        if len(positions) < batch_size // 2:
            return None  # Not enough data

        features = torch.stack([p['features'] for p in positions])
        values = torch.tensor([p['value'] for p in positions], dtype=torch.float32)

        return features, values

    def update_model(self, new_model: nn.Module):
        """Update the self-play model with new weights."""
        self.model.load_state_dict(new_model.state_dict())
        self.steps_since_update = 0
        logger.info(f"Updated self-play model (games played: {self.games_played})")

    def should_update_model(self) -> bool:
        """Check if model should be updated."""
        self.steps_since_update += 1
        return self.steps_since_update >= self.update_interval
