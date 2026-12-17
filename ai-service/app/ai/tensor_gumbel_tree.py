"""GPU-accelerated Gumbel MCTS tree using tensors.

This module implements a Structure-of-Arrays (SoA) representation of the MCTS tree
for GPU-accelerated search. Instead of Python objects with dictionaries, we use
flat tensors that can be efficiently processed on GPU.

Key architectural patterns (from research):
1. **Object Pool Pattern**: All tree nodes pre-allocated as flat tensor arrays
2. **Structure of Arrays (SoA)**: Separate tensors for each attribute (visit counts, values, etc.)
3. **Precomputed Simulation Orchestration**: Sequential Halving budget pre-computed
4. **Lock-free Design**: No atomic operations, uses reduction patterns

Performance optimizations:
- Replace mask indexing with direct int indexing (1250% faster)
- Pre-compute indices rather than masks
- Use torch.no_grad() throughout (no gradients needed for search)

References:
- DeepMind MCTX: https://github.com/google-deepmind/mctx
- MCTS-NC: https://github.com/pklesk/mcts_numba_cuda
- AlphaZero.jl: 13x GPU speedup achieved

December 2025: Initial implementation for GPU Gumbel MCTS.
"""

from __future__ import annotations

import logging
import math
import os
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from ..utils.torch_utils import cuda_tree_enabled
from .inference_evidence import checked_values, record_fallback
from .legal_priors import LegalPrior, project_policy, uniform_prior
from .turn_budget import active_deadline, check_search_cancelled, decision_expired
from .multiplayer_value import root_value_from_mover_value

if TYPE_CHECKING:
    import numpy as np

    from ..models import GameState, Move
    from .gpu_batch_state import BatchGameState

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _halving_phases(budget: int, num_actions: int) -> list[tuple[int, int]]:
    """Keep ceil(n/2) per phase. Spend only on complete, equal-width rounds.

    If even one simulation per candidate would overflow the budget, callers
    with initial child values can still rank them without an extra simulation.
    """
    if budget < 0 or num_actions < 1:
        raise ValueError("Expected a nonnegative budget and at least one action")
    phases = []
    remaining = num_actions
    per_phase = budget // max(1, math.ceil(math.log2(num_actions)))
    while remaining > 1:
        count = min(budget // remaining, max(1, per_phase // remaining))
        if not count:
            break
        phases.append((remaining, count))
        budget -= remaining * count
        remaining = (remaining + 1) // 2
    return phases or [(num_actions, budget // num_actions)]


@dataclass
class SearchStats:
    """Rich statistics from GPU tree search for training.

    These statistics enable auxiliary training targets beyond just policy/value:
    - Q-values provide intermediate supervision
    - Visit counts show search focus
    - Uncertainty helps with exploration/exploitation balance
    - Prior policy shows NN output before search refinement

    Estimated Elo impact: +40-80 from Q-value auxiliary supervision.
    """

    # Per-move Q estimates (mean values from simulations)
    q_values: dict[str, float]

    # Raw visit counts per move
    visit_counts: dict[str, int]

    # Search depth reached
    search_depth: int

    # Value uncertainty (std dev of action values)
    uncertainty: float

    # Prior policy from NN before search (as dict for sparse storage)
    prior_policy: dict[str, float]

    # Root value estimate from NN
    root_value: float

    # Number of nodes explored (tree size)
    nodes_explored: int

    # Total simulations performed
    total_simulations: int

    # One observation per completed simulation, excluding the evaluation
    # of each root candidate. Forced bookkeeping is collapsed by the search.
    search_mode: str = "forced"
    depth_counts: dict[int, int] = field(default_factory=dict)
    opponent_turn_counts: dict[int, int] = field(default_factory=dict)
    inference_calls: int = 0
    inference_positions: int = 0
    legal_policy_mass: float | None = None
    ordinary_policy_mass: float | None = None
    prior_source: str | None = None

    def to_json_dict(self) -> dict:
        """Convert to JSON-serializable dict for database storage."""
        return {
            "q_values": self.q_values,
            "visit_counts": self.visit_counts,
            "search_depth": self.search_depth,
            "uncertainty": self.uncertainty,
            "prior_policy": self.prior_policy,
            "root_value": self.root_value,
            "nodes_explored": self.nodes_explored,
            "total_simulations": self.total_simulations,
            "search_mode": self.search_mode,
            "depth_counts": self.depth_counts,
            "opponent_turn_counts": self.opponent_turn_counts,
            "inference_calls": self.inference_calls,
            "inference_positions": self.inference_positions,
            "legal_policy_mass": self.legal_policy_mass,
            "ordinary_policy_mass": self.ordinary_policy_mass,
            "prior_source": self.prior_source,
        }


@dataclass
class TensorGumbelTree:
    """GPU-resident Gumbel MCTS tree as Structure of Arrays.

    This class stores all tree nodes as pre-allocated tensors, enabling
    efficient GPU operations for MCTS search.

    The tree is organized as:
    - batch_size: Number of parallel trees (usually 1 for single game search)
    - max_nodes: Maximum number of nodes per tree (pre-allocated)
    - num_actions: Maximum number of actions per node

    All tensors are stored on GPU and have shape (batch_size, max_nodes, ...).

    Attributes:
        device: GPU device for tensors
        batch_size: Number of parallel trees
        max_nodes: Maximum nodes per tree
        num_actions: Action space size
        board_height: Board height for move encoding
        board_width: Board width for move encoding

        # Tree structure tensors
        visit_counts: (batch_size, max_nodes, num_actions) - visits per child
        total_values: (batch_size, max_nodes, num_actions) - accumulated values
        prior_logits: (batch_size, max_nodes, num_actions) - policy logits
        parent_idx: (batch_size, max_nodes) - parent node index (-1 for root)
        children_idx: (batch_size, max_nodes, num_actions) - child node indices
        node_depth: (batch_size, max_nodes) - depth in tree
        is_expanded: (batch_size, max_nodes) - whether node is expanded

        # Gumbel-specific
        gumbel_noise: (batch_size, num_actions) - root Gumbel noise
        remaining_mask: (batch_size, num_actions) - actions still in consideration

        # Sequential Halving state
        action_values: (batch_size, num_actions) - accumulated values per action
        action_visits: (batch_size, num_actions) - visit counts per action
        current_phase: int - current Sequential Halving phase

        # Node allocation
        next_node_idx: (batch_size,) - next free node index per tree
    """

    device: torch.device
    batch_size: int
    max_nodes: int
    num_actions: int
    board_height: int
    board_width: int

    # Tree structure tensors (initialized in __post_init__)
    visit_counts: torch.Tensor = field(init=False)
    total_values: torch.Tensor = field(init=False)
    prior_logits: torch.Tensor = field(init=False)
    parent_idx: torch.Tensor = field(init=False)
    children_idx: torch.Tensor = field(init=False)
    node_depth: torch.Tensor = field(init=False)
    is_expanded: torch.Tensor = field(init=False)

    # Gumbel-specific
    gumbel_noise: torch.Tensor = field(init=False)
    remaining_mask: torch.Tensor = field(init=False)

    # Sequential Halving state
    action_values: torch.Tensor = field(init=False)
    action_visits: torch.Tensor = field(init=False)
    current_phase: int = field(init=False)

    # Node allocation
    next_node_idx: torch.Tensor = field(init=False)

    def __post_init__(self):
        """Initialize all tensors on GPU."""
        with torch.no_grad():
            # Tree structure tensors
            self.visit_counts = torch.zeros(
                self.batch_size, self.max_nodes, self.num_actions,
                dtype=torch.int32, device=self.device
            )
            self.total_values = torch.zeros(
                self.batch_size, self.max_nodes, self.num_actions,
                dtype=torch.float32, device=self.device
            )
            self.prior_logits = torch.zeros(
                self.batch_size, self.max_nodes, self.num_actions,
                dtype=torch.float32, device=self.device
            )
            self.parent_idx = torch.full(
                (self.batch_size, self.max_nodes),
                fill_value=-1, dtype=torch.int32, device=self.device
            )
            self.children_idx = torch.full(
                (self.batch_size, self.max_nodes, self.num_actions),
                fill_value=-1, dtype=torch.int32, device=self.device
            )
            self.node_depth = torch.zeros(
                self.batch_size, self.max_nodes,
                dtype=torch.int32, device=self.device
            )
            self.is_expanded = torch.zeros(
                self.batch_size, self.max_nodes,
                dtype=torch.bool, device=self.device
            )

            # Gumbel-specific (for root node only)
            self.gumbel_noise = torch.zeros(
                self.batch_size, self.num_actions,
                dtype=torch.float32, device=self.device
            )
            self.remaining_mask = torch.ones(
                self.batch_size, self.num_actions,
                dtype=torch.bool, device=self.device
            )

            # Sequential Halving state
            self.action_values = torch.zeros(
                self.batch_size, self.num_actions,
                dtype=torch.float32, device=self.device
            )
            self.action_visits = torch.zeros(
                self.batch_size, self.num_actions,
                dtype=torch.int32, device=self.device
            )
            self.current_phase = 0

            # Node allocation (start at 1, 0 is root)
            self.next_node_idx = torch.ones(
                self.batch_size, dtype=torch.int32, device=self.device
            )

    @classmethod
    def create(
        cls,
        batch_size: int = 1,
        max_nodes: int = 1024,
        num_actions: int = 256,  # max legal moves in RingRift
        board_height: int = 8,
        board_width: int = 8,
        device: torch.device | str | None = None,
    ) -> "TensorGumbelTree":
        """Create a new tensor tree.

        Args:
            batch_size: Number of parallel trees
            max_nodes: Maximum nodes per tree
            num_actions: Maximum actions per node
            board_height: Board height for move encoding
            board_width: Board width for move encoding
            device: GPU device (defaults to cuda if available)

        Returns:
            TensorGumbelTree instance
        """
        if device is None:
            device = torch.device("cuda" if cuda_tree_enabled() else "cpu")
        elif isinstance(device, str):
            device = torch.device(device)

        return cls(
            device=device,
            batch_size=batch_size,
            max_nodes=max_nodes,
            num_actions=num_actions,
            board_height=board_height,
            board_width=board_width,
        )

    def reset(self) -> None:
        """Reset tree for new search."""
        with torch.no_grad():
            self.visit_counts.zero_()
            self.total_values.zero_()
            self.prior_logits.zero_()
            self.parent_idx.fill_(-1)
            self.children_idx.fill_(-1)
            self.node_depth.zero_()
            self.is_expanded.zero_()
            self.gumbel_noise.zero_()
            self.remaining_mask.fill_(True)
            self.action_values.zero_()
            self.action_visits.zero_()
            self.current_phase = 0
            self.next_node_idx.fill_(1)

    def initialize_root(
        self,
        prior_logits: torch.Tensor,
        num_sampled_actions: int = 16,
        gumbel_scale: float = 1.0,
        use_root_noise: bool = True,
        dirichlet_epsilon: float = 0.25,
        dirichlet_alpha: float = 0.3,
    ) -> torch.Tensor:
        """Initialize root node with Gumbel-Top-K sampling.

        Args:
            prior_logits: (batch_size, num_actions) policy logits from NN
            num_sampled_actions: Number of actions to sample (k)
            gumbel_scale: Scale for Gumbel noise
            use_root_noise: Whether to apply Dirichlet noise to root policy (AlphaZero-style)
            dirichlet_epsilon: Mixing weight for Dirichlet noise (default 0.25)
            dirichlet_alpha: Dirichlet concentration parameter (default 0.3)

        Returns:
            (batch_size, num_sampled_actions) indices of sampled actions
        """
        with torch.no_grad():
            batch_size = prior_logits.shape[0]
            num_actions = prior_logits.shape[1]

            # Apply Dirichlet noise to root policy for exploration (AlphaZero-style)
            legal = ~torch.isneginf(prior_logits)
            if not torch.isfinite(prior_logits.masked_fill(~legal, 0)).all():
                raise ValueError("Invalid root logits")
            k = min(num_sampled_actions, num_actions)
            if k < 1 or (legal.sum(dim=1) < k).any():
                raise ValueError("Need at least k legal actions per root")
            if use_root_noise:
                # Convert logits to probabilities
                prior_probs = F.softmax(prior_logits, dim=-1)

                # Add Dirichlet noise
                noised_probs = add_dirichlet_noise(
                    prior_probs,
                    epsilon=dirichlet_epsilon,
                    alpha=dirichlet_alpha,
                    mask=legal,
                )

                # Convert back to logits for consistency with rest of tree
                prior_logits = torch.log(noised_probs.clamp(min=1e-10)).masked_fill(~legal, -torch.inf)

            # Store prior logits for root (node 0)
            self.prior_logits[:batch_size, 0, :num_actions] = prior_logits

            # Generate Gumbel noise: -log(-log(U)) where U ~ Uniform(0, 1)
            uniform = torch.rand_like(prior_logits).clamp(min=1e-10, max=1.0 - 1e-10)
            self.gumbel_noise[:batch_size, :num_actions] = (
                -torch.log(-torch.log(uniform)) * gumbel_scale
            )

            # Compute perturbed logits for action ranking
            perturbed_logits = prior_logits + self.gumbel_noise[:batch_size, :num_actions]

            # Sample top-K actions
            _, top_k_indices = torch.topk(perturbed_logits, k=k, dim=1)

            # Initialize remaining mask to only include sampled actions
            self.remaining_mask.zero_()
            for b in range(batch_size):
                self.remaining_mask[b, top_k_indices[b]] = True

            # Mark root as expanded
            self.is_expanded[:batch_size, 0] = True

            return top_k_indices

    def compute_sequential_halving_budget(
        self,
        total_budget: int,
        num_actions: int,
    ) -> list[tuple[int, int]]:
        """Compute budget allocation for Sequential Halving.

        Args:
            total_budget: Total simulation budget
            num_actions: Number of actions to consider

        Returns:
            List of (num_actions, sims_per_action) for each phase
        """
        return _halving_phases(total_budget, num_actions)

    def get_remaining_action_indices(self, tree_idx: int = 0) -> torch.Tensor:
        """Get indices of actions still in consideration.

        Uses direct indexing instead of mask indexing for performance.

        Args:
            tree_idx: Which tree in the batch

        Returns:
            (num_remaining,) int tensor of action indices
        """
        with torch.no_grad():
            # Direct indexing is 1250% faster than mask indexing
            return torch.nonzero(
                self.remaining_mask[tree_idx], as_tuple=True
            )[0]

    def update_action_values(
        self,
        action_indices: torch.Tensor,
        values: torch.Tensor,
        tree_idx: int = 0,
    ) -> None:
        """Update action values from simulation results.

        Args:
            action_indices: (num_actions,) action indices
            values: (num_actions, sims_per_action) or (num_actions,) values
            tree_idx: Which tree in the batch
        """
        with torch.no_grad():
            if values.dim() == 1:
                # Single value per action
                self.action_values[tree_idx, action_indices] += values
                self.action_visits[tree_idx, action_indices] += 1
            else:
                # Multiple values per action (from sims)
                self.action_values[tree_idx, action_indices] += values.sum(dim=1)
                self.action_visits[tree_idx, action_indices] += values.shape[1]

    def prune_actions(self, tree_idx: int = 0) -> None:
        """Prune bottom half of actions based on values.

        Called at end of each Sequential Halving phase.

        Args:
            tree_idx: Which tree in the batch
        """
        with torch.no_grad():
            # Get remaining action indices
            remaining_indices = self.get_remaining_action_indices(tree_idx)
            num_remaining = len(remaining_indices)

            if num_remaining <= 1:
                return

            # Compute mean values for remaining actions
            values = self.action_values[tree_idx, remaining_indices]
            visits = self.action_visits[tree_idx, remaining_indices].float()
            mean_values = values / visits.clamp(min=1)

            # Ties are frequent for forced outcomes. Break only exact ties by
            # perturbed prior, retaining precisely ceil(n/2) even for a draw.
            priority = (
                self.prior_logits[tree_idx, 0, remaining_indices]
                + self.gumbel_noise[tree_idx, remaining_indices]
            )
            order = torch.argsort(priority, descending=True, stable=True)
            by_value = torch.argsort(mean_values[order], descending=True, stable=True)
            prune = remaining_indices[order[by_value[(num_remaining + 1) // 2:]]]
            self.remaining_mask[tree_idx, prune] = False

    def get_best_action(self, tree_idx: int = 0) -> int:
        """Get the best action after Sequential Halving.

        Args:
            tree_idx: Which tree in the batch

        Returns:
            Index of best action
        """
        with torch.no_grad():
            # Get remaining actions
            remaining_indices = self.get_remaining_action_indices(tree_idx)

            if len(remaining_indices) == 0:
                logger.warning("No remaining actions, returning 0")
                return 0

            # Compute mean values
            values = self.action_values[tree_idx, remaining_indices]
            visits = self.action_visits[tree_idx, remaining_indices].float()
            mean_values = values / visits.clamp(min=1)

            # Add Gumbel + prior for tie-breaking (completed Q-value)
            gumbel = self.gumbel_noise[tree_idx, remaining_indices]
            prior = self.prior_logits[tree_idx, 0, remaining_indices]
            scores = mean_values + (gumbel + prior) / 10.0

            # Return action with highest score
            best_local_idx = torch.argmax(scores).item()
            return remaining_indices[best_local_idx].item()

    def get_policy_distribution(self, tree_idx: int = 0) -> torch.Tensor:
        """Get soft policy distribution from visit counts.

        Used for training targets.

        Args:
            tree_idx: Which tree in the batch

        Returns:
            (num_actions,) probability distribution
        """
        with torch.no_grad():
            visits = self.action_visits[tree_idx].float()
            total = visits.sum()
            if total > 0:
                return visits / total
            else:
                # Uniform over remaining actions
                remaining = self.remaining_mask[tree_idx].float()
                return remaining / remaining.sum()


def add_dirichlet_noise(
    policy_probs: torch.Tensor,
    epsilon: float = 0.25,
    alpha: float = 0.3,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Add AlphaZero-style Dirichlet noise to root policy.

    This injects exploration noise at the root node to encourage discovering
    moves that the policy might otherwise miss during self-play.

    The noised policy is: P'(a) = (1 - ε) * P(a) + ε * η(a)
    where η ~ Dir(α) is Dirichlet noise.

    Args:
        policy_probs: (batch_size, num_actions) policy probabilities (must sum to 1)
        epsilon: Mixing weight for noise (default 0.25 = 25% noise)
        alpha: Dirichlet concentration parameter (default 0.3)
               Lower alpha = more peaked noise, higher alpha = more uniform

    Returns:
        (batch_size, num_actions) noised policy probabilities
    """
    with torch.no_grad():
        batch_size, num_actions = policy_probs.shape

        # Generate Dirichlet noise on CPU (no GPU kernel for Dirichlet in PyTorch)
        import numpy as np
        noise = np.random.dirichlet([alpha] * num_actions, size=batch_size)
        noise_tensor = torch.from_numpy(noise).to(
            device=policy_probs.device, dtype=policy_probs.dtype
        )

        # Mix policy with noise: (1 - ε) * P + ε * η
        if mask is not None:
            noise_tensor.masked_fill_(~mask, 0)
            mass = noise_tensor.sum(dim=1, keepdim=True)
            noise_tensor = torch.where(
                mass > 0, noise_tensor / mass.clamp_min(1e-30), policy_probs
            )
        noised_probs = (1.0 - epsilon) * policy_probs + epsilon * noise_tensor

        # Renormalize to ensure valid probability distribution
        noised_probs = noised_probs / noised_probs.sum(dim=1, keepdim=True).clamp(min=1e-10)

        return noised_probs


class _RRNode:
    """Node of the real-rules search tree (search_mode "tree").

    ``w`` is the sum of backed-up values from the root player's view and ``n``
    the visit count; ``value`` is the node's own evaluation (None until the
    batch holding it has been evaluated).
    """

    __slots__ = ("state", "value", "moves", "raw_moves", "children", "n", "w")

    def __init__(self, state: GameState, value: float | None, raw_moves: list | None = None):
        self.state = state
        self.value = value
        self.moves: list | None = None
        # Legal moves already generated while building the node (see
        # GPUGumbelMCTS._advance_forced); saves a second generation.
        self.raw_moves = raw_moves
        self.children: dict[int, "_RRNode"] = {}
        if value is None:
            self.n, self.w = 0, 0.0
        else:
            self.n, self.w = 1, float(value)


@dataclass
class GPUGumbelMCTSConfig:
    """Configuration for GPU Gumbel MCTS search."""

    # Gumbel-Top-K parameters
    num_sampled_actions: int = 16
    gumbel_scale: float = 1.0

    # Sequential Halving
    simulation_budget: int = 800
    c_visit: float = 50.0
    c_scale: float = 1.0

    # Tree size limits
    max_nodes: int = 1024
    max_actions: int = 256

    # Rollout parameters
    max_rollout_depth: int = 10

    # Search below the root (see _sequential_halving_gpu):
    # - "reply": each surviving root move gets the opponent's best reply among
    #   its top replies (two decision steps deep; extra budget buys width).
    # - "tree": a real-rules PUCT tree under each root move, so extra budget
    #   (time) buys depth. Env RINGRIFT_GUMBEL_TREE_SEARCH.
    search_mode: str = field(
        default_factory=lambda: os.environ.get("RINGRIFT_GUMBEL_TREE_SEARCH", "reply").strip().lower()
    )
    # Root prior: "policy" (network policy, log-probabilities), "uniform"
    # (all legal moves equal) or "heuristic" (one-ply evaluation of each move,
    # see _heuristic_root_logits). The shipped networks' policies put most of
    # their mass on the skip/no-action slot and the rest on fixed cells, so
    # "policy" biases the root towards skipping. Env RINGRIFT_GUMBEL_TREE_PRIOR.
    prior_mode: str = field(
        default_factory=lambda: os.environ.get("RINGRIFT_GUMBEL_TREE_PRIOR", "policy").strip().lower()
    )
    # Temperature of the "heuristic" root prior (logit = value / temp); leaf
    # values of sibling moves differ by ~0.01-0.05.
    heuristic_prior_temp: float = 0.02
    tree_c_puct: float = field(
        default_factory=lambda: _env_float("RINGRIFT_GUMBEL_TREE_CPUCT", 1.5)
    )
    tree_fpu: float = 0.2
    # Simulations per batch of leaf evaluations (virtual loss spreads a
    # batch over different leaves). 0 = automatic: 32 when leaves are network
    # evaluations (batched), 1 otherwise. The heuristic is evaluated one
    # state at a time, so a wave buys no batching there, while virtual loss
    # (-1 against value gaps of ~0.02) makes each wave of 32 simulations take
    # 32 different paths chosen from statistics frozen at its start. Waves of
    # 1 go deeper along the best line (square8: depth 13 v 10 at 2000
    # simulations) but those positions cost ~25% more to generate, so equal
    # time buys fewer simulations; default stays 32 until a match decides.
    # Env RINGRIFT_GUMBEL_TREE_WAVE.
    tree_wave: int = field(default_factory=lambda: _env_int("RINGRIFT_GUMBEL_TREE_WAVE", 32))
    # Stop growing the tree after this many nodes (each holds a GameState,
    # ~10-60 KB); later simulations re-sample the existing leaves.
    tree_max_nodes: int = 20000
    # Root width: "fixed" keeps num_sampled_actions root moves (Gumbel top-k);
    # "budget" widens to as many legal moves as the budget can give at least
    # root_min_sims simulations each in the first halving phase (all of them
    # when it can). With the shipped policies the fixed 16 are the policy's
    # (or, uniform, a random) 16 of up to ~180 placements, so an immediate win
    # or the best placement is often never looked at.
    # Env RINGRIFT_GUMBEL_ROOT_WIDTH / RINGRIFT_GUMBEL_ROOT_MIN_SIMS.
    root_width: str = field(
        default_factory=lambda: os.environ.get("RINGRIFT_GUMBEL_ROOT_WIDTH", "fixed").strip().lower()
    )
    root_min_sims: int = field(
        default_factory=lambda: _env_int("RINGRIFT_GUMBEL_ROOT_MIN_SIMS", 4)
    )
    # sigma(q) in the halving ranks: "absolute" maps q in [-1, 1] to [0, 1];
    # "minmax" rescales the candidates' q to [0, 1] first (mctx's
    # rescale_values). Leaf values here (tanh heuristic, square8 network)
    # differ by 0.01-0.05 between moves, so "absolute" gives ~1 logit of
    # signal against Gumbel noise with a spread of ~4. Env RINGRIFT_GUMBEL_SIGMA.
    sigma_mode: str = field(
        default_factory=lambda: os.environ.get("RINGRIFT_GUMBEL_SIGMA", "absolute").strip().lower()
    )
    # Gumbel noise in the halving ranks and the final pick. Off ("0"), moves
    # are ranked by prior + sigma(q) only (mctx: gumbel_scale=0 for
    # evaluation); the noise still picks the root sample when the root is
    # narrower than the legal moves. Env RINGRIFT_GUMBEL_RANK_NOISE.
    rank_noise: bool = field(
        default_factory=lambda: os.environ.get("RINGRIFT_GUMBEL_RANK_NOISE", "1").strip().lower()
        not in ("0", "false", "no", "off")
    )

    # Evaluation mode:
    # - "heuristic": Fast GPU heuristic only (~100ms)
    # - "nn": Neural network only (~1-2s)
    # - "hybrid": Heuristic for early phases, NN for final phase (~300ms)
    eval_mode: str = "heuristic"

    # Legacy compatibility (deprecated, use eval_mode instead)
    use_nn_rollout: bool = False  # If True, equivalent to eval_mode="nn"

    # Dirichlet noise for root exploration (AlphaZero-style)
    use_root_noise: bool = True  # Enable Dirichlet noise at root by default
    dirichlet_epsilon: float = 0.25  # 25% noise weight
    dirichlet_alpha: float = 0.3  # Concentration parameter

    # Device
    device: str = "cuda"

    def __post_init__(self):
        """Handle legacy use_nn_rollout flag."""
        if self.use_nn_rollout and self.eval_mode == "heuristic":
            self.eval_mode = "nn"


def compute_gumbel_completed_q(
    values: torch.Tensor,
    visits: torch.Tensor,
    gumbel: torch.Tensor,
    prior: torch.Tensor,
    c_visit: float = 50.0,
) -> torch.Tensor:
    """Compute Gumbel-completed Q-values for action selection.

    From "Policy improvement by planning with Gumbel" (Danihelka et al., 2022):
    The completed Q-value mixes empirical Q with prior-based completion.

    Args:
        values: (batch, num_actions) accumulated values
        visits: (batch, num_actions) visit counts
        gumbel: (batch, num_actions) Gumbel noise
        prior: (batch, num_actions) prior policy logits
        c_visit: Mixing coefficient

    Returns:
        (batch, num_actions) completed Q-values
    """
    with torch.no_grad():
        # Empirical Q-value
        mean_q = values / visits.float().clamp(min=1)

        # Mixing coefficient based on visits
        max_visits = visits.float().max(dim=1, keepdim=True).values
        mix = c_visit / (c_visit + max_visits)

        # Prior-based value estimate (scaled logits)
        prior_value = prior / 10.0

        # Mixed value
        completed_q = (1 - mix) * mean_q + mix * prior_value

        # Add Gumbel for stochastic ranking
        return completed_q + gumbel


class GPUGumbelMCTS:
    """GPU-accelerated Gumbel MCTS search.

    This class orchestrates the full Gumbel MCTS search using GPU tensors
    and the existing gpu_parallel_games infrastructure for rollouts.

    The key innovation is treating tree branches as a batch of game states
    that can be processed in parallel on GPU.

    Example:
        searcher = GPUGumbelMCTS(config)
        best_move, policy = searcher.search(game_state, neural_net)
    """

    def __init__(self, config: GPUGumbelMCTSConfig):
        """Initialize GPU Gumbel MCTS searcher.

        Args:
            config: Configuration for the search
        """
        self.config = config
        self.device = torch.device(config.device)
        self.tree: TensorGumbelTree | None = None
        self._depth_counts: dict[int, int] = {}
        self._opponent_turn_counts: dict[int, int] = {}
        self._legal_policy_mass: float | None = None
        self._ordinary_policy_mass: float | None = None
        self._prior_source: str | None = None
        self._inference_calls = self._inference_positions = 0

    def _observe_path(self, depth: int, opponent_turns: int) -> None:
        depths = self._depth_counts
        turns = self._opponent_turn_counts
        depths[depth] = depths.get(depth, 0) + 1
        turns[opponent_turns] = turns.get(opponent_turns, 0) + 1

    def _observe_inference(self, positions: int) -> None:
        self._inference_calls = getattr(self, "_inference_calls", 0) + 1
        self._inference_positions = getattr(self, "_inference_positions", 0) + positions

    def _root_width(self, num_actions: int) -> int:
        """Root moves to sample (see GPUGumbelMCTSConfig.root_width)."""
        m = max(1, min(int(self.config.num_sampled_actions), num_actions))
        if getattr(self.config, "root_width", "fixed") != "budget" or m >= num_actions:
            return m
        budget = int(self.config.simulation_budget)
        k = max(1, int(getattr(self.config, "root_min_sims", 4)))
        w = num_actions
        while w > m and budget // max(1, math.ceil(math.log2(w))) // w < k:
            w -= 1
        return w

    @staticmethod
    def _find_phase_valid_move(
        game_state: "GameState",
        moves: list["Move"],
    ) -> "Move | None":
        """Find the first move that is valid for the current game phase.

        This is a defensive fallback when the GPU tree's best move doesn't
        match the expected phase. Rather than assuming moves[0] is valid,
        we search for a move that actually matches the phase contract.

        Args:
            game_state: Current game state (for phase check)
            moves: List of candidate moves

        Returns:
            First phase-valid move, or None if no valid move found
        """
        from ..models import GamePhase, MoveType

        phase = game_state.current_phase

        # Define allowed move types per phase (mirrors _assert_phase_move_invariant)
        phase_allowed: dict[GamePhase, set[MoveType]] = {
            GamePhase.RING_PLACEMENT: {
                MoveType.PLACE_RING, MoveType.SKIP_PLACEMENT, MoveType.NO_PLACEMENT_ACTION
            },
            GamePhase.MOVEMENT: {
                MoveType.MOVE_STACK, MoveType.MOVE_RING, MoveType.OVERTAKING_CAPTURE,
                MoveType.CONTINUE_CAPTURE_SEGMENT, MoveType.NO_MOVEMENT_ACTION,
                MoveType.RECOVERY_SLIDE, MoveType.SKIP_RECOVERY
            },
            GamePhase.CAPTURE: {
                MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT,
                MoveType.SKIP_CAPTURE
            },
            GamePhase.CHAIN_CAPTURE: {
                MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT
            },
            GamePhase.LINE_PROCESSING: {
                MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION,
                MoveType.CHOOSE_LINE_REWARD, MoveType.NO_LINE_ACTION,
                MoveType.ELIMINATE_RINGS_FROM_STACK
            },
            GamePhase.TERRITORY_PROCESSING: {
                MoveType.CHOOSE_TERRITORY_OPTION, MoveType.PROCESS_TERRITORY_REGION,
                MoveType.ELIMINATE_RINGS_FROM_STACK, MoveType.SKIP_TERRITORY_PROCESSING,
                MoveType.NO_TERRITORY_ACTION
            },
            GamePhase.FORCED_ELIMINATION: {
                MoveType.FORCED_ELIMINATION
            },
        }

        allowed = phase_allowed.get(phase, set())
        if not allowed:
            # Unknown phase - return first move as fallback
            return moves[0] if moves else None

        for move in moves:
            if move.type in allowed:
                return move

        # No phase-valid move found
        return None

    def search(
        self,
        game_state: "GameState",
        neural_net: Any,
        valid_moves: list["Move"] | None = None,
    ) -> tuple["Move", dict[str, float]]:
        """Run GPU Gumbel MCTS search from the given position.

        Args:
            game_state: Current game state
            neural_net: Neural network for policy/value evaluation
            valid_moves: Optional list of valid moves (computed if not provided)

        Returns:
            (best_move, policy_dict) tuple where policy_dict maps move keys to probabilities
        """
        from ..models import BoardType
        from ..rules.default_engine import DefaultRulesEngine
        from .gpu_batch_state import BatchGameState

        # Get valid moves if not provided
        if valid_moves is None:
            engine = DefaultRulesEngine()
            valid_moves = engine.get_valid_moves(game_state, game_state.current_player)

        if len(valid_moves) == 0:
            raise ValueError("No valid moves available")

        if len(valid_moves) == 1:
            # Only one move, no search needed
            move = valid_moves[0]
            move_key = self._move_to_key(move)
            return move, {move_key: 1.0}

        # Get board dimensions
        board_size = game_state.board.size
        num_actions = len(valid_moves)

        # Initialize tree - use full action space to handle all valid moves
        # The tree's num_actions must accommodate all valid moves
        tree_num_actions = max(num_actions, self.config.max_actions)

        self.tree = TensorGumbelTree.create(
            batch_size=1,
            max_nodes=self.config.max_nodes,
            num_actions=tree_num_actions,
            board_height=board_size,
            board_width=board_size,
            device=self.device,
        )
        self.tree.reset()

        # Get policy logits from neural network
        with torch.no_grad():
            # Evaluate root position
            policy_logits, root_value = self._evaluate_position(
                game_state, neural_net, valid_moves
            )

            # Initialize root with Gumbel-Top-K sampling
            num_sampled = self._root_width(num_actions)
            top_k_indices = self.tree.initialize_root(
                policy_logits.unsqueeze(0),
                num_sampled_actions=num_sampled,
                gumbel_scale=self.config.gumbel_scale,
                use_root_noise=self.config.use_root_noise,
                dirichlet_epsilon=self.config.dirichlet_epsilon,
                dirichlet_alpha=self.config.dirichlet_alpha,
            )

            # Map indices to moves
            top_k_moves = [valid_moves[idx] for idx in top_k_indices[0].tolist()]

            # Run Sequential Halving
            best_action_idx = self._sequential_halving_gpu(
                game_state,
                top_k_moves,
                top_k_indices[0],
                neural_net,
            )

            # Get best move
            best_move = top_k_moves[best_action_idx]

            # Defensive validation: ensure move is from original valid_moves
            # This catches indexing bugs that could return wrong moves
            if best_action_idx < 0 or best_action_idx >= len(top_k_moves):
                logger.error(
                    f"GPU tree returned invalid action index {best_action_idx} "
                    f"(valid range: 0-{len(top_k_moves)-1}), falling back to first move"
                )
                best_move = valid_moves[0]

            # Validate move type matches game phase (RR-GPU-TREE-001 debugging)
            from ..models import GamePhase, MoveType
            phase = game_state.current_phase
            move_type = best_move.type

            # Phase/move compatibility check (matches _assert_phase_move_invariant)
            phase_move_valid = True
            if phase == GamePhase.RING_PLACEMENT:
                allowed = {MoveType.PLACE_RING, MoveType.SKIP_PLACEMENT,
                          MoveType.NO_PLACEMENT_ACTION}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.MOVEMENT:
                allowed = {MoveType.MOVE_STACK, MoveType.MOVE_RING,
                          MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT,
                          MoveType.NO_MOVEMENT_ACTION, MoveType.RECOVERY_SLIDE,
                          MoveType.SKIP_RECOVERY}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.CAPTURE:
                allowed = {MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT,
                          MoveType.SKIP_CAPTURE}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.CHAIN_CAPTURE:
                allowed = {MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.LINE_PROCESSING:
                allowed = {MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION,
                          MoveType.CHOOSE_LINE_REWARD, MoveType.NO_LINE_ACTION,
                          MoveType.ELIMINATE_RINGS_FROM_STACK}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.TERRITORY_PROCESSING:
                allowed = {MoveType.CHOOSE_TERRITORY_OPTION, MoveType.PROCESS_TERRITORY_REGION,
                          MoveType.ELIMINATE_RINGS_FROM_STACK, MoveType.SKIP_TERRITORY_PROCESSING,
                          MoveType.NO_TERRITORY_ACTION}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.FORCED_ELIMINATION:
                phase_move_valid = move_type == MoveType.FORCED_ELIMINATION

            if not phase_move_valid:
                logger.error(
                    f"GPU tree phase/move mismatch: move_type={move_type.value} "
                    f"in phase={phase.value}. top_k had types: "
                    f"{[m.type.value for m in top_k_moves[:5]]}. "
                    f"valid_moves had types: {[m.type.value for m in valid_moves[:5]]}. "
                    f"Searching for phase-valid fallback move."
                )
                # Find a phase-valid move from valid_moves (don't assume [0] is valid)
                fallback = self._find_phase_valid_move(game_state, valid_moves)
                if fallback is not None:
                    best_move = fallback
                    logger.info(
                        f"GPU tree: found phase-valid fallback move type={fallback.type.value}"
                    )
                else:
                    # No phase-valid move found - this is a critical error
                    logger.critical(
                        f"GPU tree: NO phase-valid move found in valid_moves! "
                        f"Phase={phase.value}, move types={[m.type.value for m in valid_moves[:10]]}. "
                        f"Using best_move anyway (will likely fail validation)."
                    )

            # Build policy distribution
            # The policy tensor is indexed by tree action indices (from top_k_indices),
            # not by sequential valid_moves indices
            policy = self.tree.get_policy_distribution(tree_idx=0)
            policy_list = policy.tolist()
            policy_dict = {}
            for i, move in enumerate(valid_moves):
                move_key = self._move_to_key(move)
                policy_dict[move_key] = policy_list[i] if i < len(policy_list) else 0.0

            return best_move, policy_dict

    def search_with_stats(
        self,
        game_state: "GameState",
        neural_net: Any,
        valid_moves: list["Move"] | None = None,
    ) -> tuple["Move", dict[str, float], SearchStats]:
        """Run GPU Gumbel MCTS search and return rich statistics for training.

        This is an extended version of search() that also returns SearchStats
        for auxiliary training targets (Q-values, visit counts, uncertainty).

        Args:
            game_state: Current game state
            neural_net: Neural network for policy/value evaluation
            valid_moves: Optional list of valid moves (computed if not provided)

        Returns:
            (best_move, policy_dict, search_stats) tuple
        """
        from ..models import BoardType
        from ..rules.default_engine import DefaultRulesEngine
        from .gpu_batch_state import BatchGameState

        # Get valid moves if not provided
        if valid_moves is None:
            engine = DefaultRulesEngine()
            valid_moves = engine.get_valid_moves(game_state, game_state.current_player)

        if len(valid_moves) == 0:
            raise ValueError("No valid moves available")

        if len(valid_moves) == 1:
            # Only one move, no search needed
            move = valid_moves[0]
            move_key = self._move_to_key(move)
            stats = SearchStats(
                q_values={move_key: 0.0},
                visit_counts={move_key: 1},
                search_depth=0,
                uncertainty=0.0,
                prior_policy={move_key: 1.0},
                root_value=0.0,
                nodes_explored=1,
                total_simulations=0,
            )
            return move, {move_key: 1.0}, stats

        # Get board dimensions
        board_size = game_state.board.size
        num_actions = len(valid_moves)

        # Initialize tree
        tree_num_actions = max(num_actions, self.config.max_actions)

        self.tree = TensorGumbelTree.create(
            batch_size=1,
            max_nodes=self.config.max_nodes,
            num_actions=tree_num_actions,
            board_height=board_size,
            board_width=board_size,
            device=self.device,
        )
        self.tree.reset()

        # Get policy logits from neural network
        with torch.no_grad():
            # Evaluate root position
            policy_logits, root_value = self._evaluate_position(
                game_state, neural_net, valid_moves
            )

            # Store prior policy for stats
            prior_probs = F.softmax(policy_logits, dim=-1)
            prior_probs_list = prior_probs.tolist()
            prior_policy_dict = {}
            for i, move in enumerate(valid_moves):
                move_key = self._move_to_key(move)
                if i < len(prior_probs_list):
                    prior_policy_dict[move_key] = prior_probs_list[i]

            # Initialize root with Gumbel-Top-K sampling
            num_sampled = self._root_width(num_actions)
            top_k_indices = self.tree.initialize_root(
                policy_logits.unsqueeze(0),
                num_sampled_actions=num_sampled,
                gumbel_scale=self.config.gumbel_scale,
                use_root_noise=self.config.use_root_noise,
                dirichlet_epsilon=self.config.dirichlet_epsilon,
                dirichlet_alpha=self.config.dirichlet_alpha,
            )

            # Map indices to moves
            top_k_moves = [valid_moves[idx] for idx in top_k_indices[0].tolist()]

            # Run Sequential Halving
            best_action_idx = self._sequential_halving_gpu(
                game_state,
                top_k_moves,
                top_k_indices[0],
                neural_net,
            )

            # Get best move
            best_move = top_k_moves[best_action_idx]

            # Defensive validation (same as search())
            if best_action_idx < 0 or best_action_idx >= len(top_k_moves):
                logger.error(
                    f"GPU tree returned invalid action index {best_action_idx}, "
                    f"falling back to first move"
                )
                best_move = valid_moves[0]

            # Phase/move validation (RR-GPU-TREE-002: comprehensive validation)
            # This ensures the returned move is valid for the current game phase
            from ..models import GamePhase, MoveType
            phase = game_state.current_phase
            move_type = best_move.type

            # Comprehensive phase validation (matches _assert_phase_move_invariant and search())
            phase_move_valid = True
            if phase == GamePhase.RING_PLACEMENT:
                allowed = {MoveType.PLACE_RING, MoveType.SKIP_PLACEMENT,
                          MoveType.NO_PLACEMENT_ACTION}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.MOVEMENT:
                allowed = {MoveType.MOVE_STACK, MoveType.MOVE_RING,
                          MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT,
                          MoveType.NO_MOVEMENT_ACTION, MoveType.RECOVERY_SLIDE,
                          MoveType.SKIP_RECOVERY}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.CAPTURE:
                allowed = {MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT,
                          MoveType.SKIP_CAPTURE}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.CHAIN_CAPTURE:
                allowed = {MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.LINE_PROCESSING:
                allowed = {MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION,
                          MoveType.CHOOSE_LINE_REWARD, MoveType.NO_LINE_ACTION,
                          MoveType.ELIMINATE_RINGS_FROM_STACK}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.TERRITORY_PROCESSING:
                allowed = {MoveType.CHOOSE_TERRITORY_OPTION, MoveType.PROCESS_TERRITORY_REGION,
                          MoveType.ELIMINATE_RINGS_FROM_STACK, MoveType.SKIP_TERRITORY_PROCESSING,
                          MoveType.NO_TERRITORY_ACTION}
                phase_move_valid = move_type in allowed
            elif phase == GamePhase.FORCED_ELIMINATION:
                phase_move_valid = move_type == MoveType.FORCED_ELIMINATION

            if not phase_move_valid:
                logger.error(
                    f"GPU tree phase/move mismatch in search_with_stats: "
                    f"move_type={move_type.value} in phase={phase.value}. "
                    f"top_k had types: {[m.type.value for m in top_k_moves[:5]]}. "
                    f"valid_moves had types: {[m.type.value for m in valid_moves[:5]]}. "
                    f"Searching for phase-valid fallback move."
                )
                # Find a phase-valid move from valid_moves (don't assume [0] is valid)
                fallback = self._find_phase_valid_move(game_state, valid_moves)
                if fallback is not None:
                    best_move = fallback
                    logger.info(
                        f"GPU tree: found phase-valid fallback move type={fallback.type.value}"
                    )
                else:
                    # No phase-valid move found - this is a critical error
                    logger.critical(
                        f"GPU tree: NO phase-valid move found in valid_moves! "
                        f"Phase={phase.value}, move types={[m.type.value for m in valid_moves[:10]]}. "
                        f"Using best_move anyway (will likely fail validation)."
                    )

            # Build policy distribution
            policy = self.tree.get_policy_distribution(tree_idx=0)
            policy_list = policy.tolist()
            policy_dict = {}
            for i, move in enumerate(valid_moves):
                move_key = self._move_to_key(move)
                policy_dict[move_key] = policy_list[i] if i < len(policy_list) else 0.0

            # Extract rich statistics
            stats = self._extract_search_stats(
                valid_moves=valid_moves,
                root_value=root_value,
                prior_policy_dict=prior_policy_dict,
            )

            return best_move, policy_dict, stats

    def _extract_search_stats(
        self,
        valid_moves: list["Move"],
        root_value: float,
        prior_policy_dict: dict[str, float],
    ) -> SearchStats:
        """Extract rich statistics from tree after search.

        Args:
            valid_moves: List of valid moves (for key mapping)
            root_value: Root value from NN evaluation
            prior_policy_dict: Prior policy from NN

        Returns:
            SearchStats with Q-values, visit counts, uncertainty, etc.
        """
        q_values = {}
        visit_counts = {}

        # Get action values and visits from tree (batch to Python lists)
        action_values_list = self.tree.action_values[0].tolist()  # (num_actions,)
        action_visits_list = self.tree.action_visits[0].tolist()  # (num_actions,)

        values_for_uncertainty = []

        for i, move in enumerate(valid_moves):
            move_key = self._move_to_key(move)
            if i < len(action_values_list):
                visits = int(action_visits_list[i])
                total_value = action_values_list[i]

                visit_counts[move_key] = visits
                if visits > 0:
                    q_val = total_value / visits
                    q_values[move_key] = q_val
                    values_for_uncertainty.append(q_val)
                else:
                    q_values[move_key] = 0.0


        # Compute uncertainty as std dev of Q-values
        if len(values_for_uncertainty) > 1:
            import numpy as np
            uncertainty = float(np.std(values_for_uncertainty))
        else:
            uncertainty = 0.0

        # Tensor allocation is independent of the real-rules tree. A visit
        # includes each root candidate's initial value, while a simulation
        # counts a completed continuation below a candidate.
        search_depth = self._last_tree_depth
        total_sims = sum(self._depth_counts.values())
        nodes_explored = 1 + self._tree_nodes

        return SearchStats(
            q_values=q_values,
            visit_counts=visit_counts,
            search_depth=search_depth,
            uncertainty=uncertainty,
            prior_policy=prior_policy_dict,
            root_value=float(root_value),
            nodes_explored=nodes_explored,
            total_simulations=total_sims,
            search_mode=self.config.search_mode,
            depth_counts=dict(self._depth_counts),
            opponent_turn_counts=dict(self._opponent_turn_counts),
            inference_calls=self._inference_calls,
            inference_positions=self._inference_positions,
            legal_policy_mass=self._legal_policy_mass,
            ordinary_policy_mass=self._ordinary_policy_mass,
            prior_source=self._prior_source,
        )

    def _sequential_halving_gpu(
        self,
        root_state: "GameState",
        candidate_moves: list["Move"],
        candidate_indices: torch.Tensor,
        neural_net: Any,
    ) -> int:
        """Sequential Halving over the sampled root moves with a real-rules lookahead.

        Each candidate is applied once with the real rules engine (forced
        single-move steps such as bookkeeping are followed), then scored from
        the root player's view: exact +1/-1/0 for finished games, otherwise the
        network value (eval_mode "nn") or the hand-written heuristic. Every
        phase deepens the surviving candidates: the side to move in the child
        picks among its top replies (ordered by the network policy), up to
        ``sims_per_action`` replies, so a larger budget means wider replies.
        Candidates are ranked by Gumbel noise + prior logit + sigma(Q).

        Replaces a depth-1 loop that evaluated the same child many times,
        read every value from the side to move without a sign flip, and built
        children with the simplified make/unmake rules.

        Returns:
            Index of best move in candidate_moves (local index)
        """
        from ..models import GameStatus

        self._depth_counts = {}
        self._opponent_turn_counts = {}
        n = len(candidate_moves)
        self._tree_nodes = n
        budget = self.config.simulation_budget
        phases = _halving_phases(budget, n)
        root_player = root_state.current_player
        tree_ids = [int(t) for t in candidate_indices.tolist()]
        rules = self._rules()

        self._begin_mp_search(root_state, neural_net)
        built = [self._advance_forced_moves(rules.apply_move(root_state, m)) for m in candidate_moves]
        children = [st for st, _ in built]
        q, child_pols = self._values_root_view(
            children, neural_net, root_player, want_policy=neural_net is not None
        )
        q = list(q)
        visits = [1] * n
        replies: dict[int, dict] = {}
        gumbel = [float(self.tree.gumbel_noise[0, t]) for t in tree_ids]
        if not getattr(self.config, "rank_noise", True):
            gumbel = [0.0] * n
        logit = [float(self.tree.prior_logits[0, 0, t]) for t in tree_ids]
        remaining = list(range(n))
        c_visit, c_scale = 50.0, 1.0
        minmax = getattr(self.config, "sigma_mode", "absolute") == "minmax"

        def score(i: int) -> tuple[bool, float]:
            max_n = max(visits[j] for j in remaining)
            if minmax:
                lo, hi = min(q), max(q)
                qn = (q[i] - lo) / (hi - lo) if hi - lo > 1e-9 else 0.5
            else:
                qn = (q[i] + 1.0) / 2.0
            # The root and forced suffix were actually played. A proven win
            # outranks any predicted value, prior or noise, even before the
            # first halving. Keep the usual tie break within each class.
            solved = children[i].game_status == GameStatus.COMPLETED and children[i].winner == root_player
            return solved, gumbel[i] + logit[i] + (c_visit + max_n) * c_scale * qn

        tree_mode = getattr(self.config, "search_mode", "reply") == "tree"
        tree_roots: list[_RRNode] = []
        if tree_mode:
            tree_roots = [_RRNode(children[i], q[i], built[i][1]) for i in range(n)]
            seed = int(sum(abs(g) for g in gumbel) * 1e6) & 0x7FFFFFFF
            self._tree_rng = random.Random(seed)
            self._tree_max_depth = 0
            self._tree_nodes = len(tree_roots)

        for phase_idx, (_n_phase, sims_per_action) in enumerate(phases):
            # Only complete equal-width waves contribute on a timed cutoff.
            # Cancellation still discards the search immediately.
            if not sims_per_action or decision_expired():
                break
            if tree_mode:
                if len(remaining) <= 1:
                    break
                self._tree_phase(tree_roots, remaining, int(sims_per_action), neural_net, root_player)
                for i in remaining:
                    q[i] = tree_roots[i].w / tree_roots[i].n
                    visits[i] = tree_roots[i].n
                if phase_idx < len(phases) - 1 and len(remaining) > 1:
                    keep = max(1, (len(remaining) + 1) // 2)
                    remaining = sorted(remaining, key=score, reverse=True)[:keep]
                continue
            if len(remaining) <= 1:
                break
            # On CPU a single 96-position hex batch can take many seconds
            # past a soft deadline. Give all surviving actions the same number
            # of additional replies before ranking any of them. Untimed work
            # keeps the single batch used by self-play.
            width = int(sims_per_action)
            wave = width if active_deadline() is None else max(1, 16 // len(remaining))
            while not decision_expired():
                pending: list[tuple[int, Any]] = []
                for i in remaining:
                    if decision_expired():
                        break
                    child = children[i]
                    if child.game_status != GameStatus.ACTIVE:
                        continue
                    r = replies.get(i)
                    if r is None:
                        moves = self._ordered_replies(
                            child, child_pols[i], neural_net, moves=built[i][1]
                        )
                        r = replies[i] = {"moves": moves, "vals": []}
                    start = len(r["vals"])
                    for m in r["moves"][start:min(width, start + wave)]:
                        if decision_expired():
                            break
                        pending.append((i, self._advance_forced(rules.apply_move(child, m))))
                if not pending or decision_expired():
                    break
                vals, _ = self._values_root_view(
                    [s for _, s in pending], neural_net, root_player, want_policy=False
                )
                for (i, after), v in zip(pending, vals):
                    completed = (
                        children[i].current_player != root_player
                        and (after.current_player == root_player or after.game_status != GameStatus.ACTIVE)
                    )
                    self._observe_path(2, int(completed))
                    self._tree_nodes += 1
                    replies[i]["vals"].append(v)
                for i in {i for i, _ in pending}:
                    rv = replies[i]["vals"]
                    mover_is_root = children[i].current_player == root_player
                    q[i] = max(rv) if mover_is_root else min(rv)
                    visits[i] = 1 + len(rv)
            if decision_expired():
                break
            if phase_idx < len(phases) - 1 and len(remaining) > 1:
                keep = max(1, (len(remaining) + 1) // 2)
                remaining = sorted(remaining, key=score, reverse=True)[:keep]

        best_local = max(remaining, key=score)

        # Mirror the result into the tree tensors (stats and training policy).
        with torch.no_grad():
            self.tree.remaining_mask[0].zero_()
            for i, t in enumerate(tree_ids):
                self.tree.action_values[0, t] = q[i] * visits[i]
                self.tree.action_visits[0, t] = visits[i]
            for i in remaining:
                self.tree.remaining_mask[0, tree_ids[i]] = True
        if tree_mode:
            self._last_tree_depth = 1 + int(getattr(self, "_tree_max_depth", 0))
        else:
            self._last_tree_depth = 2 if any(r["vals"] for r in replies.values()) else 1
        return best_local

    # ------------------------------------------------------------------
    # Real-rules PUCT tree under the root moves (search_mode "tree")
    # ------------------------------------------------------------------
    def _tree_phase(
        self,
        roots: list["_RRNode"],
        remaining: list[int],
        sims_per_action: int,
        neural_net: Any,
        root_player: int,
    ) -> None:
        """Run ``sims_per_action`` simulations under each remaining root move.

        Simulations are collected in waves (virtual loss keeps a wave from
        piling onto one path), leaves are evaluated in one batch per wave, and
        values are backed up in the root player's view. Movers other than the
        root player minimise that value (two players: exact; 3-4: paranoid).
        """
        from ..models import GameStatus

        timed = active_deadline() is not None
        visits = max(1, sims_per_action)
        # An action-major task queue could spend the entire timed search on
        # the first sampled candidate. Finish each started round across all
        # remaining roots, even when a virtual-loss batch has to split.
        tasks = remaining * visits if timed else [i for i in remaining for _ in range(visits)]
        wave = int(self.config.tree_wave)
        if wave <= 0:
            wave = 32 if (self.config.eval_mode == "nn" and neural_net is not None) else 1
        pos = 0
        while pos < len(tasks):
            if (not timed or pos % len(remaining) == 0) and decision_expired():
                break
            batch = []  # (path, leaf)
            pending: set[int] = set()
            limit = min(wave, len(remaining) - pos % len(remaining)) if timed else wave
            while pos < len(tasks) and len(batch) < limit:
                check_search_cancelled()
                path, leaf = self._tree_select(roots[tasks[pos]], root_player)
                if leaf.value is None and id(leaf) in pending:
                    # Collision with a leaf already waiting in this wave:
                    # evaluate the wave first and retry this simulation.
                    break
                for node, vl in path:
                    node.n += 1
                    node.w += vl
                if leaf.value is None:
                    pending.add(id(leaf))
                batch.append((path, leaf))
                pos += 1
            need = [leaf for _, leaf in batch if leaf.value is None]
            if need:
                uniq = list({id(x): x for x in need}.values())
                vals, _ = self._values_root_view([x.state for x in uniq], neural_net, root_player)
                for x, v in zip(uniq, vals):
                    x.value = float(v)
            for path, leaf in batch:
                turns = 0
                previous = root_player
                for node, _ in path:
                    current = node.state.current_player
                    if previous != root_player and (
                        current == root_player or node.state.game_status != GameStatus.ACTIVE
                    ):
                        turns += 1
                    previous = current
                self._observe_path(len(path), turns)
                v = leaf.value if leaf.value is not None else 0.0
                for node, vl in path:
                    node.w += v - vl

    def _tree_select(self, top: "_RRNode", root_player: int) -> tuple[list, "_RRNode"]:
        """Descend from a root move's node to a leaf; returns [(node, vloss)], leaf."""
        from ..models import GameStatus

        rules = self._rules()
        c = float(self.config.tree_c_puct)
        fpu = float(self.config.tree_fpu)
        # The root player chose ``top``: its virtual loss is a loss for the root.
        path: list[tuple[_RRNode, float]] = [(top, -1.0)]
        node = top
        depth = 0
        while True:
            if node.value is None or node.state.game_status != GameStatus.ACTIVE:
                break  # unevaluated (pending) or finished
            if node.moves is None:
                raw = node.raw_moves
                if raw is None:
                    raw = rules.get_valid_moves(node.state, node.state.current_player)
                node.moves = list(raw)
                node.raw_moves = None
                self._tree_rng.shuffle(node.moves)
            if not node.moves:
                break
            sign = 1.0 if node.state.current_player == root_player else -1.0
            parent_q = sign * (node.w / max(1, node.n))
            sqrt_n = math.sqrt(max(1, node.n))
            prior = 1.0 / len(node.moves)
            best_j, best_s = 0, -1e18
            for j in range(len(node.moves)):
                ch = node.children.get(j)
                if ch is None or ch.n == 0:
                    qm = parent_q - fpu
                    cn = 0
                else:
                    qm = sign * (ch.w / ch.n)
                    cn = ch.n
                s = qm + c * prior * sqrt_n / (1 + cn)
                if s > best_s:
                    best_s, best_j = s, j
            ch = node.children.get(best_j)
            vl = -sign  # virtual loss: bad for the side choosing here
            if ch is None:
                if getattr(self, "_tree_nodes", 0) >= int(self.config.tree_max_nodes):
                    break  # tree is full: back up this node's own value
                self._tree_nodes = getattr(self, "_tree_nodes", 0) + 1
                st, st_moves = self._advance_forced_moves(
                    rules.apply_move(node.state, node.moves[best_j])
                )
                ch = _RRNode(st, None, st_moves)
                if st.game_status != GameStatus.ACTIVE:
                    ch.value = self._terminal_value(st, root_player)
                node.children[best_j] = ch
                path.append((ch, vl))
                depth += 1
                node = ch
                break
            path.append((ch, vl))
            depth += 1
            node = ch
        if depth > getattr(self, "_tree_max_depth", 0):
            self._tree_max_depth = depth
        return path, node

    # Real-rules helpers for the lookahead above
    # ------------------------------------------------------------------
    def _rules(self) -> Any:
        if getattr(self, "_rules_engine", None) is None:
            from ..rules.default_engine import DefaultRulesEngine

            self._rules_engine = DefaultRulesEngine()
        return self._rules_engine

    def _advance_forced(self, state: "GameState", limit: int = 8) -> "GameState":
        """Follow single-move (forced or bookkeeping) steps to the next real decision."""
        return self._advance_forced_moves(state, limit)[0]

    def _advance_forced_moves(
        self, state: GameState, limit: int = 8
    ) -> tuple[GameState, list | None]:
        """As _advance_forced, also returning the legal moves of the state
        reached when they were generated (None otherwise). Move generation is
        most of the search's time (~80% on square8), and the tree used to
        generate the same list again when it first selected from the node.
        """
        from ..models import GameStatus

        rules = self._rules()
        moves = None
        for _ in range(limit):
            check_search_cancelled()
            if state.game_status != GameStatus.ACTIVE:
                return state, None
            moves = rules.get_valid_moves(state, state.current_player)
            if len(moves) != 1:
                return state, moves
            state = rules.apply_move(state, moves[0])
            moves = None
        return state, moves

    def _ordered_replies(
        self, state: GameState, policy: Any, neural_net: Any, moves: list | None = None
    ) -> list[Move]:
        if moves is None:
            moves = self._rules().get_valid_moves(state, state.current_player)
        if policy is None or neural_net is None or len(moves) <= 1:
            return list(moves)
        prior = project_policy(policy, moves, state.board, neural_net)
        order = sorted(range(len(moves)), key=lambda k: -prior.probabilities[k])
        return [moves[k] for k in order]

    @staticmethod
    def _terminal_value(state: "GameState", root_player: int) -> float:
        winner = getattr(state, "winner", None)
        if winner is None:
            return 0.0
        return 1.0 if winner == root_player else -1.0

    def _begin_mp_search(self, root_state: "GameState", neural_net: Any) -> None:
        """Set the 3-4 player value reference for this search (multiplayer_value.py)."""
        from .multiplayer_value import mover_value_reference

        self._mp_value_ref = 0.0
        self._mp_num_players = len(root_state.players)
        if (
            self._mp_num_players > 2
            and neural_net is not None
            and self.config.eval_mode == "nn"
            and not getattr(neural_net, "per_player_value_heads_trained", False)
        ):
            self._observe_inference(1)
            self._mp_value_ref = mover_value_reference(neural_net.evaluate_batch, root_state)

    def _values_root_view(
        self,
        states: list["GameState"],
        neural_net: Any,
        root_player: int,
        want_policy: bool = False,
    ) -> tuple[list[float], list[Any]]:
        """Values in [-1, 1] from the root player's view (+ policies if asked)."""
        from ..models import GameStatus

        check_search_cancelled()
        vals = [0.0] * len(states)
        pols: list[Any] = [None] * len(states)
        live = [i for i, s in enumerate(states) if s.game_status == GameStatus.ACTIVE]
        for i, s in enumerate(states):
            if s.game_status != GameStatus.ACTIVE:
                vals[i] = self._terminal_value(s, root_player)
        if not live:
            return vals, pols
        live_states = [states[i] for i in live]
        use_nn = self.config.eval_mode == "nn" and neural_net is not None
        nn_vals = nn_pols = None
        value_head = None
        if neural_net is not None and (use_nn or want_policy):
            num_players = len(live_states[0].players)
            if num_players > 2 and getattr(neural_net, "per_player_value_heads_trained", False):
                value_head = root_player - 1
            try:
                self._observe_inference(len(live_states))
                v, p = neural_net.evaluate_batch(live_states, value_head=value_head)
                nn_vals, nn_pols = checked_values(v, len(live_states)), p
                if want_policy and (p is None or len(p) != len(live_states)):
                    raise ValueError("incomplete leaf policies")
            except Exception as e:  # keep searching on heuristic values
                record_fallback()
                logger.warning(f"GPU tree: network evaluation failed ({e}); using heuristic")
                nn_vals = nn_pols = None
        if not use_nn or nn_vals is None:
            fallback = self._heuristic_root_values(live_states, root_player)
        mp_players = getattr(self, "_mp_num_players", None) or len(live_states[0].players)
        mp_ref = getattr(self, "_mp_value_ref", 0.0)
        for k, i in enumerate(live):
            s = states[i]
            if use_nn and nn_vals is not None:
                x = float(nn_vals[k])
                # Column 0 is the value for the side to move: convert it to the
                # root player's value (2 players: negate for opponents).
                if value_head is None:
                    x = root_value_from_mover_value(
                        x, s.current_player == root_player, mp_players, mp_ref
                    )
            else:
                x = fallback[k]
            vals[i] = x
            if want_policy and nn_pols is not None:
                pols[i] = nn_pols[k]
        return vals, pols

    def _heuristic_root_values(self, states: list[GameState], root_player: int) -> list[float]:
        return [self._heuristic_root_value(s, root_player) for s in states]

    def _heuristic_root_value(self, state: "GameState", root_player: int) -> float:
        fn = getattr(self, "heuristic_fn", None)
        if fn is not None:
            return float(fn(state))
        # Fallback: CPU heuristic evaluator from the root player's seat.
        if getattr(self, "_fallback_heuristic", None) is None:
            from ..models import AIConfig
            from .heuristic_ai import HeuristicAI

            self._fallback_heuristic = HeuristicAI(
                root_player, AIConfig(difficulty=5, think_time=0, randomness=0.0)
            )
        h = self._fallback_heuristic
        h.player_number = root_player
        return math.tanh(float(h.evaluate_position(state)) / 1000.0)

    def _gpu_rollout(
        self,
        batch_state: "BatchGameState",
        neural_net: Any,
        use_nn: bool = False,
    ) -> torch.Tensor:
        """Run GPU rollouts and evaluate positions.

        Supports three evaluation modes via config.eval_mode:
        1. "heuristic": Fast GPU heuristic only (~100ms)
        2. "nn": Neural network only (~1-2s)
        3. "hybrid": Controlled by use_nn parameter

        Args:
            batch_state: Batch of game states to evaluate
            neural_net: Neural network (used if eval_mode="nn" or use_nn=True)
            use_nn: Override for hybrid mode - True uses NN, False uses heuristic

        Returns:
            (batch_size,) tensor of position values in [-1, 1]
        """
        with torch.no_grad():
            # Determine whether to use NN
            should_use_nn = False
            if self.config.eval_mode == "nn":
                should_use_nn = True
            elif self.config.eval_mode == "hybrid":
                should_use_nn = use_nn
            # "heuristic" mode: always use heuristic

            if should_use_nn and neural_net is not None:
                return self._nn_rollout(batch_state, neural_net)

            return self._heuristic_rollout(batch_state)

    def _heuristic_rollout(
        self,
        batch_state: "BatchGameState",
    ) -> torch.Tensor:
        """Evaluate positions using GPU heuristic.

        This is very fast (~1ms for 100 positions) but less accurate
        than neural network evaluation.

        Args:
            batch_state: Batch of game states to evaluate

        Returns:
            (batch_size,) tensor of position values in [-1, 1]
        """
        from .gpu_heuristic import evaluate_positions_batch
        from .heuristic_weights import BASE_V1_BALANCED_WEIGHTS

        scores = evaluate_positions_batch(batch_state, BASE_V1_BALANCED_WEIGHTS)

        # Get current player scores and normalize to [-1, 1]
        batch_size = batch_state.batch_size
        current_players = batch_state.current_player.long()  # (batch_size,) as long for indexing

        # Gather current player's score using advanced indexing
        batch_indices = torch.arange(batch_size, device=self.device)
        player_scores = scores[batch_indices, current_players]

        # Normalize to [-1, 1]
        values = torch.tanh(player_scores / 1000.0)

        return values

    def _nn_rollout(
        self,
        batch_state: "BatchGameState",
        neural_net: Any,
    ) -> torch.Tensor:
        """Evaluate positions using neural network.

        Uses GPU-native encoding to avoid Python object conversion overhead.
        Falls back to per-state evaluation if direct encoding fails.

        Args:
            batch_state: Batch of game states to evaluate
            neural_net: Neural network with evaluate_batch() method

        Returns:
            (batch_size,) tensor of position values in [-1, 1]
        """
        batch_size = batch_state.batch_size
        values = torch.zeros(batch_size, device=self.device)

        # Try GPU-native batch encoding (5-10x faster)
        try:
            return self._nn_rollout_gpu_native(batch_state, neural_net)
        except Exception as e:
            logger.debug(f"GPU-native NN rollout failed, using fallback: {e}")

        # Fallback: Convert BatchGameState to individual GameStates
        game_states = []
        for i in range(batch_size):
            try:
                state = batch_state.to_game_state(i)
                game_states.append(state)
            except Exception as e:
                logger.warning(f"Failed to convert batch state {i}: {e}")
                game_states.append(None)

        valid_states = []
        valid_indices = []
        for i, state in enumerate(game_states):
            if state is not None:
                valid_states.append(state)
                valid_indices.append(i)

        if not valid_states:
            return values

        try:
            nn_values, _ = neural_net.evaluate_batch(valid_states)
            for idx, val in zip(valid_indices, nn_values):
                values[idx] = float(val)
        except Exception as e:
            record_fallback()
            logger.warning(f"NN batch evaluation failed: {e}, using heuristic fallback")
            return self._heuristic_rollout(batch_state)

        return values

    def _nn_rollout_gpu_native(
        self,
        batch_state: "BatchGameState",
        neural_net: Any,
    ) -> torch.Tensor:
        """GPU-native NN rollout without Python object conversion.

        This is the optimized path that encodes BatchGameState directly
        to neural network input format, avoiding 5-10x overhead from
        creating Python GameState objects.

        Supports all model architectures (v2, v2_Lite, v3, v3_Lite, v4) by
        querying the model's expected input channels and adapting accordingly.

        Args:
            batch_state: Batch of game states to evaluate
            neural_net: Neural network model

        Returns:
            (batch_size,) tensor of position values in [-1, 1]
        """
        # Get the model
        model = neural_net.model if hasattr(neural_net, 'model') else neural_net

        # Query model's expected input channels to support all architectures
        # Square boards:
        #   v2/v3/v4: 56 channels (14 base × 4 frames)
        #   v2_Lite/v3_Lite: 36 channels (12 base × 3 frames)
        # Hex boards:
        #   HexStateEncoder (v2): 40 channels (10 base × 4 frames)
        #   HexStateEncoderV3: 64 channels (16 base × 4 frames)
        expected_channels = self._get_model_input_channels(model)
        history_length = getattr(neural_net, 'history_length', None)
        if history_length is None:
            history_length = getattr(model, 'history_length', None)

        # Detect board type from batch_state to determine if hex encoding needed
        is_hex = batch_state.board_size in (9, 25)  # hex8 = 9, hexagonal = 25

        # Infer base channels and history from expected total
        if expected_channels is not None and history_length is not None:
            base_channels = expected_channels // (history_length + 1)
        elif expected_channels == 56:
            base_channels, history_length = 14, 3  # Square v2/v3/v4
        elif expected_channels == 36:
            base_channels, history_length = 12, 2  # Square Lite
        elif expected_channels == 48:
            base_channels, history_length = 12, 3  # Square with 3 history
        elif expected_channels == 40:
            base_channels, history_length = 10, 3  # Hex V2
        elif expected_channels == 64:
            base_channels, history_length = 16, 3  # Hex V3
        else:
            # Default based on board type
            if is_hex:
                base_channels, history_length = 10, 3  # Default hex v2
            else:
                base_channels, history_length = 14, 3  # Default square v2/v3/v4

        # Encode with correct base channel count
        features, globals_vec = batch_state.encode_for_nn(base_channels=base_channels)

        # Expand for history frames (repeat current frame)
        if history_length > 0:
            features = features.repeat(1, history_length + 1, 1, 1)

        with torch.no_grad():
            # Move to model device if needed
            model_device = next(model.parameters()).device
            if features.device != model_device:
                features = features.to(model_device)
                globals_vec = globals_vec.to(model_device)

            # Run model forward pass - handle different return signatures
            # v2: (value, policy)
            # v3/v4: (value, policy, rank_dist) or (value, policy, rank_dist, features)
            outputs = model(features, globals_vec)
            if isinstance(outputs, tuple):
                value_out = outputs[0]
            else:
                value_out = outputs

            # Get value for current player
            batch_indices = torch.arange(batch_state.batch_size, device=model_device)
            player_indices = (batch_state.current_player - 1).clamp(0, value_out.shape[1] - 1)
            player_indices = player_indices.to(model_device)

            values = value_out[batch_indices, player_indices]

        return values.to(self.device)

    def _get_model_input_channels(self, model: Any) -> int | None:
        """Query model's expected input channels for architecture compatibility.

        Supports v2, v2_Lite, v3, v3_Lite, v4 and future architectures by
        inspecting the model's first convolution layer.

        Args:
            model: Neural network model

        Returns:
            Expected input channels or None if cannot determine
        """
        # Try to get from model attributes first
        if hasattr(model, 'total_in_channels'):
            return model.total_in_channels

        # Try to get from conv1 weight shape
        if hasattr(model, 'conv1') and hasattr(model.conv1, 'weight'):
            return model.conv1.weight.shape[1]

        # Handle torch.compile wrapped models
        if hasattr(model, '_orig_mod'):
            return self._get_model_input_channels(model._orig_mod)

        return None

    def _evaluate_position(
        self,
        game_state: "GameState",
        neural_net: Any,
        valid_moves: list["Move"],
    ) -> tuple[torch.Tensor, float]:
        """Evaluate position using neural network.

        Args:
            game_state: Game state to evaluate
            neural_net: Neural network
            valid_moves: List of valid moves

        Returns:
            (policy_logits, value) tuple
        """
        # Get policy logits for valid moves
        self._inference_calls = self._inference_positions = 0
        self._legal_policy_mass = self._ordinary_policy_mass = None
        self._prior_source = getattr(self.config, "prior_mode", "policy")
        num_moves = len(valid_moves)
        policy_logits = torch.zeros(num_moves, device=self.device)

        # Use neural network to get policy
        try:
            if hasattr(neural_net, 'evaluate_batch'):
                self._observe_inference(1)
                values, policies = neural_net.evaluate_batch([game_state])
                if values is None or len(values) != 1 or not math.isfinite(float(values[0])):
                    raise ValueError("invalid root value")
                value = float(values[0])
                if self._prior_source not in ("uniform", "heuristic"):
                    if policies is None or len(policies) != 1:
                        raise ValueError("missing or mismatched root policy")
                    prior = project_policy(policies[0], valid_moves, game_state.board, neural_net)
                    self._legal_policy_mass = prior.legal_mass
                    self._ordinary_policy_mass = prior.ordinary_mass
                    self._prior_source = prior.source
                    policy_logits = torch.as_tensor(prior.logits(), device=self.device)
            else:
                if neural_net is not None or self.config.eval_mode == "nn":
                    raise ValueError("network has no evaluate_batch")
                if self._prior_source == "policy":
                    self._prior_source = "uniform"
                value = 0.0
        except Exception as e:
            record_fallback()
            self._prior_source = "neural_inference_failed"
            logger.warning(f"NN evaluation failed: {e}, using uniform policy")
            value = 0.0
            policy_logits = torch.zeros(num_moves, device=self.device)

        if getattr(self.config, "prior_mode", "policy") == "heuristic":
            policy_logits = self._heuristic_root_logits(game_state, valid_moves)

        return policy_logits, value

    def _heuristic_root_logits(
        self, game_state: GameState, valid_moves: list[Move]
    ) -> torch.Tensor:
        """Root prior from a one-ply look: each move's resulting position,
        scored from the root player's view (exact for finished games), over
        heuristic_prior_temp. Gives the root sample the moves the evaluator
        likes instead of a random or policy-chosen subset (cf. the MCTS root
        widening in heuristic order, 91ae8b0c9)."""
        from ..models import GameStatus

        rules = self._rules()
        root_player = game_state.current_player
        temp = max(1e-6, float(getattr(self.config, "heuristic_prior_temp", 0.02)))
        vals = []
        for m in valid_moves:
            try:
                st = rules.apply_move(game_state, m)
                if st.game_status != GameStatus.ACTIVE:
                    vals.append(self._terminal_value(st, root_player))
                else:
                    vals.append(self._heuristic_root_value(st, root_player))
            except Exception:  # noqa: BLE001 - an unscorable move gets the lowest prior
                vals.append(None)
        known = [v for v in vals if v is not None]
        top = max(known) if known else 0.0
        fill = min(known) if known else 0.0
        return torch.tensor(
            [((v if v is not None else fill) - top) / temp for v in vals],
            dtype=torch.float32,
            device=self.device,
        )

    def _apply_move_cpu(self, state: "GameState", move: "Move") -> "GameState":
        """Apply move to game state using CPU rules engine.

        Args:
            state: Current game state
            move: Move to apply

        Returns:
            New game state after move
        """
        from ..rules.mutable_state import MutableGameState

        mstate = MutableGameState.from_immutable(state)
        mstate.make_move(move)
        return mstate.to_immutable()

    def _move_to_key(self, move: "Move") -> str:
        from .mcts_tree import policy_move_key

        return policy_move_key(move)


@dataclass
class MultiTreeMCTSConfig:
    """Configuration for multi-tree parallel MCTS.

    This extends GPUGumbelMCTSConfig with batch-specific settings.
    """
    # Gumbel-Top-K parameters
    num_sampled_actions: int = 16
    gumbel_scale: float = 1.0

    # Sequential Halving
    simulation_budget: int = 64  # Lower budget per tree, more trees
    c_visit: float = 50.0
    c_scale: float = 1.0

    # Tree size limits
    max_nodes: int = 256  # Smaller per tree
    max_actions: int = 256

    # Rollout parameters
    max_rollout_depth: int = 10
    eval_mode: str = "heuristic"

    # Dirichlet noise for root exploration (AlphaZero-style)
    use_root_noise: bool = True  # Enable Dirichlet noise at root by default
    dirichlet_epsilon: float = 0.25  # 25% noise weight
    dirichlet_alpha: float = 0.3  # Concentration parameter

    # Device
    device: str = "cuda"


class _BatchLeafSearch(GPUGumbelMCTS):
    """Same rules and perspective as real-tree search, with a tensor heuristic."""

    def _heuristic_root_values(self, states: list[GameState], root_player: int) -> list[float]:
        from .gpu_batch_state import BatchGameState
        from .gpu_heuristic import evaluate_positions_batch
        from .heuristic_weights import BASE_V1_BALANCED_WEIGHTS

        batch = BatchGameState.from_game_states(states, device=self.device)
        scores = evaluate_positions_batch(batch, BASE_V1_BALANCED_WEIGHTS)
        return torch.tanh(scores[:, root_player] / 1000.0).tolist()


class MultiTreeMCTS:
    """Batched root search. Group only compatible states for evaluation."""

    def __init__(self, config: MultiTreeMCTSConfig):
        """Initialize multi-tree MCTS searcher.

        Args:
            config: Configuration for the search
        """
        self.config = config
        self.device = torch.device(config.device)
        self.tree: TensorGumbelTree | None = None

    def search_batch(
        self,
        game_states: list["GameState"],
        neural_net: Any,
    ) -> tuple[list["Move | None"], list[dict[str, float]]]:
        """Keep one result per input, including completed games (None, {})."""
        from ..models import GameStatus
        from ..rules.default_engine import DefaultRulesEngine

        self.tree = None
        engine = DefaultRulesEngine()
        choices: list[Move | None] = [None] * len(game_states)
        policies: list[dict[str, float]] = [{} for _ in game_states]
        groups: dict[tuple, list] = {}
        width = min(self.config.num_sampled_actions, max(1, self.config.simulation_budget))
        if width < 1 or self.config.simulation_budget < 0:
            raise ValueError("Invalid batch search width or budget")
        for i, state in enumerate(game_states):
            if decision_expired():
                raise TimeoutError("batch search expired")
            if state.game_status != GameStatus.ACTIVE:
                continue
            moves = engine.get_valid_moves(state, state.current_player)
            if not moves:
                raise ValueError(f"Active game {i} has no move or phase requirement")
            if len(moves) == 1:
                choices[i] = moves[0]
                policies[i] = {self._move_to_key(moves[0]): 1.0}
                continue
            # Leaf values use the same seat across a group. Scalar multiplayer
            # models also need a reference value specific to each root position.
            scalar_mp = (
                len(state.players) > 2 and self.config.eval_mode == "nn"
                and neural_net is not None
                and not getattr(neural_net, "per_player_value_heads_trained", False)
            )
            key = (state.board.type, len(state.players), state.current_player,
                   i if scalar_mp else None, min(len(moves), width))
            groups.setdefault(key, []).append((i, state, moves))

        # Retain a bounded number of real positions across independent trees.
        # Every row still receives its own complete budget.
        chunk = max(1, 4096 // max(1, self.config.simulation_budget))
        for key, group in groups.items():
            for start in range(0, len(group), chunk):
                if decision_expired():
                    raise TimeoutError("batch search expired")
                rows = group[start:start + chunk]
                k = key[-1]
                indices, states, moves_by_state = zip(*rows)
                if self.config.simulation_budget <= 1:
                    results, priors = self._policy_only_search(
                        list(states), neural_net, engine, list(moves_by_state)
                    )
                else:
                    results, priors = self._search_group(list(states), list(moves_by_state), k, neural_net)
                for i, move, policy in zip(indices, results, priors, strict=True):
                    choices[i], policies[i] = move, policy
        return choices, policies

    def _search_group(self, game_states, all_valid_moves, num_sampled, neural_net):
        batch_size = len(game_states)
        tree_num_actions = max(len(moves) for moves in all_valid_moves)
        board_size = game_states[0].board.size
        self.tree = TensorGumbelTree.create(
            batch_size=batch_size,
            max_nodes=1,  # Real rules nodes live on the host, only root scores use tensors.
            num_actions=tree_num_actions,
            board_height=board_size,
            board_width=board_size,
            device=self.device,
        )
        self.tree.reset()

        with torch.no_grad():
            # Batch evaluate all root positions
            policy_logits_batch = self._evaluate_positions_batch(
                game_states, all_valid_moves, neural_net, tree_num_actions
            )

            # Initialize all roots with Gumbel-Top-K sampling
            top_k_indices = self.tree.initialize_root(
                policy_logits_batch,
                num_sampled_actions=num_sampled,
                gumbel_scale=self.config.gumbel_scale,
                use_root_noise=self.config.use_root_noise,
                dirichlet_epsilon=self.config.dirichlet_epsilon,
                dirichlet_alpha=self.config.dirichlet_alpha,
            )

            # Map indices to moves for each game
            all_top_k_moves: list[list["Move"]] = []
            for b in range(batch_size):
                valid_moves = all_valid_moves[b]
                indices = top_k_indices[b].tolist()
                top_k_moves = [valid_moves[idx] for idx in indices]
                all_top_k_moves.append(top_k_moves)

            # Run parallel Sequential Halving across all trees
            best_action_indices = self._parallel_sequential_halving(
                game_states,
                all_top_k_moves,
                top_k_indices,
                neural_net,
            )

            # Return only candidates from this root’s legal move list.
            result_moves = []
            result_policies = []
            for b in range(batch_size):
                best_move = all_top_k_moves[b][best_action_indices[b]]
                valid_moves = all_valid_moves[b]
                result_moves.append(best_move)

                # Build policy dict
                policy = self.tree.get_policy_distribution(tree_idx=b)
                policy_list = policy.tolist()
                policy_dict = {}
                for i, move in enumerate(valid_moves):
                    move_key = self._move_to_key(move)
                    policy_dict[move_key] = policy_list[i] if i < len(policy_list) else 0.0
                result_policies.append(policy_dict)

            return result_moves, result_policies

    def _policy_only_search(
        self,
        game_states: list["GameState"],
        neural_net: Any,
        engine: Any,
        moves_by_state: list[list[Move]] | None = None,
    ) -> tuple[list["Move | None"], list[dict[str, float]]]:
        """Fast path for policy-only mode (simulation_budget <= 1).

        Skips MCTS entirely and just samples from the neural network policy.
        This is much faster than running Sequential Halving with budget=1.

        Args:
            game_states: List of game states to search
            neural_net: Neural network for policy evaluation
            engine: Rules engine for getting valid moves

        Returns:
            (moves, policies) where:
            - moves: List of selected moves (one per game)
            - policies: List of policy dicts for each game
        """
        if moves_by_state is None:
            moves_by_state = [engine.get_valid_moves(gs, gs.current_player) for gs in game_states]
        priors = self._batch_priors(game_states, moves_by_state, neural_net)
        result_moves, result_policies = [], []
        for moves, prior in zip(moves_by_state, priors, strict=True):
            if not moves:
                result_moves.append(None)
                result_policies.append({})
                continue
            logits = torch.as_tensor(prior.logits(), device=self.device)
            if self.config.gumbel_scale:
                u = torch.rand(len(moves), device=self.device).clamp_min_(1e-10)
                logits = logits - torch.log(-torch.log(u)) * self.config.gumbel_scale
            result_moves.append(moves[int(logits.argmax().item())])
            result_policies.append({
                self._move_to_key(move): float(prob)
                for move, prob in zip(moves, prior.probabilities, strict=True)
            })
        return result_moves, result_policies

    @staticmethod
    def _batch_priors(
        states: list["GameState"], moves_by_state: list[list["Move"]], neural_net: Any
    ) -> list[LegalPrior]:
        """Never append a second batch of fallback results after a bad row."""
        if neural_net is None:
            return [uniform_prior(len(moves)) for moves in moves_by_state]
        try:
            _, rows = neural_net.evaluate_batch(states)
            if rows is None or len(rows) != len(states):
                raise ValueError("mismatched batch policy count")
        except Exception as exc:
            logger.warning("Batch policy inference failed: %s", exc)
            return [uniform_prior(len(moves), "neural_inference_failed") for moves in moves_by_state]
        return [
            project_policy(row, moves, state.board, neural_net)
            for row, moves, state in zip(rows, moves_by_state, states, strict=True)
        ]

    def _evaluate_positions_batch(
        self,
        game_states: list["GameState"],
        all_valid_moves: list[list["Move"]],
        neural_net: Any,
        tree_num_actions: int,
    ) -> torch.Tensor:
        """Root selection consumes log probabilities, with no mass on padding."""
        result = torch.full(
            (len(game_states), tree_num_actions), -torch.inf, device=self.device
        )
        priors = self._batch_priors(game_states, all_valid_moves, neural_net)
        for i, prior in enumerate(priors):
            result[i, :len(prior.probabilities)] = torch.as_tensor(prior.logits(), device=self.device)
        return result

    def _parallel_sequential_halving(
        self,
        root_states: list["GameState"],
        all_candidate_moves: list[list["Move"]],
        top_k_indices: torch.Tensor,
        neural_net: Any,
    ) -> list[int]:
        """Traverse independent real-rules trees, batching just the evaluations.

        Initial child assessments count against this batch API's budget. Each
        subsequent visit follows a tree path, including forced actions, instead
        of evaluating another copy of the initial child. Values always refer to
        the seat that made the root decision.
        """
        budget = self.config.simulation_budget
        tree = self.tree
        batch_size, k = top_k_indices.shape
        root_player = root_states[0].current_player
        cfg = GPUGumbelMCTSConfig(
            device=self.config.device, eval_mode=self.config.eval_mode,
            search_mode="tree", tree_max_nodes=batch_size * budget,
        )
        worker = _BatchLeafSearch(cfg)
        worker._begin_mp_search(root_states[0], neural_net)
        rules = worker._rules()
        built = [
            worker._advance_forced_moves(rules.apply_move(root, move))
            for root, moves in zip(root_states, all_candidate_moves, strict=True)
            for move in moves
        ]
        values, _ = worker._values_root_view(
            [state for state, _ in built], neural_net, root_player
        )
        roots = [
            _RRNode(state, value, moves)
            for (state, moves), value in zip(built, values, strict=True)
        ]
        worker._tree_nodes = len(roots)
        worker._tree_rng = random.Random(int(
            tree.gumbel_noise.gather(1, top_k_indices).abs().sum().item() * 1e6
        ))
        slots = top_k_indices.tolist()
        phases = _halving_phases(budget, k)
        for phase, (_, visits) in enumerate(phases):
            if decision_expired():
                raise TimeoutError("batch search expired")
            active = tree.remaining_mask.gather(1, top_k_indices).flatten().tolist()
            remaining = [i for i, keep in enumerate(active) if keep]
            extra = visits - int(phase == 0)
            if extra:
                worker._tree_phase(roots, remaining, extra, neural_net, root_player)
            totals = torch.tensor([node.w for node in roots], device=self.device)
            counts = torch.tensor(
                [node.n for node in roots], dtype=tree.action_visits.dtype, device=self.device
            )
            tree.action_values.scatter_(1, top_k_indices, totals.view(batch_size, k))
            tree.action_visits.scatter_(1, top_k_indices, counts.view(batch_size, k))
            if phase + 1 < len(phases):
                for b in range(batch_size):
                    tree.prune_actions(tree_idx=b)

        return [indices.index(tree.get_best_action(b)) for b, indices in enumerate(slots)]

    def _move_to_key(self, move: "Move") -> str:
        from .mcts_tree import policy_move_key

        return policy_move_key(move)
