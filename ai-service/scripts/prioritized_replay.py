#!/usr/bin/env python3
"""Prioritized Experience Replay for RingRift AI Training.

Implements prioritized experience replay (PER) where training samples are
weighted by their "surprise" - how much the model can learn from them.

Benefits:
- More efficient learning by focusing on informative samples
- Faster convergence on difficult positions
- Automatic curriculum through surprise weighting
- Reduces wasted compute on already-learned positions

Reference: Schaul et al., "Prioritized Experience Replay" (2015)

Usage:
    # Build prioritized buffer from game database
    python scripts/prioritized_replay.py --build \
        --db data/games/selfplay.db \
        --output data/replay_buffer.pkl

    # Sample batch from buffer
    python scripts/prioritized_replay.py --sample \
        --buffer data/replay_buffer.pkl \
        --batch-size 256

    # Update priorities after training
    python scripts/prioritized_replay.py --update \
        --buffer data/replay_buffer.pkl \
        --indices 0,1,2,3 \
        --priorities 0.5,0.2,0.8,0.1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]

# Unified logging setup
from scripts.lib.logging_config import setup_script_logging

logger = setup_script_logging("prioritized_replay")


# PER hyperparameters
DEFAULT_ALPHA = 0.6  # Priority exponent (0 = uniform, 1 = full prioritization)
DEFAULT_BETA = 0.4  # Importance sampling exponent (anneals to 1)
DEFAULT_BETA_INCREMENT = 0.001  # Beta increment per sampling
DEFAULT_EPSILON = 1e-6  # Small constant to prevent zero priorities
DEFAULT_MAX_PRIORITY = 1.0  # Initial priority for new samples


@dataclass
class ReplayExperience:
    """A single experience in the replay buffer."""
    game_id: str
    move_idx: int
    board_type: str
    num_players: int
    state_encoding: np.ndarray | None = None  # Board state features
    action: int = 0  # Move index
    value_target: float = 0.0  # Game outcome
    policy_target: np.ndarray | None = None  # MCTS policy
    priority: float = DEFAULT_MAX_PRIORITY
    td_error: float = 0.0  # Temporal difference error


class SumTree:
    """Sum tree data structure for efficient prioritized sampling.

    Each leaf contains a priority value. Parent nodes contain the sum of
    their children. Allows O(log n) sampling proportional to priority.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = [None] * capacity
        self.write_ptr = 0
        self.n_entries = 0

    def _propagate(self, idx: int, change: float):
        """Propagate priority change up the tree."""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx: int, s: float) -> int:
        """Find leaf node for a given cumulative priority."""
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self) -> float:
        """Return total priority sum."""
        return self.tree[0]

    def add(self, priority: float, data: Any):
        """Add experience with given priority."""
        idx = self.write_ptr + self.capacity - 1

        self.data[self.write_ptr] = data
        self.update(idx, priority)

        self.write_ptr = (self.write_ptr + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx: int, priority: float):
        """Update priority at given index."""
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s: float) -> tuple[int, float, Any]:
        """Sample leaf by cumulative priority.

        Returns (tree_index, priority, data).
        """
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

    def min_priority(self) -> float:
        """Return minimum priority in the tree."""
        leaf_start = self.capacity - 1
        leaf_end = leaf_start + self.n_entries
        if self.n_entries == 0:
            return 0.0
        return min(self.tree[leaf_start:leaf_end])


class PrioritizedReplayBuffer:
    """Prioritized experience replay buffer using sum tree."""

    def __init__(
        self,
        capacity: int,
        alpha: float = DEFAULT_ALPHA,
        beta: float = DEFAULT_BETA,
        beta_increment: float = DEFAULT_BETA_INCREMENT,
        epsilon: float = DEFAULT_EPSILON,
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon

        self.tree = SumTree(capacity)
        self.max_priority = DEFAULT_MAX_PRIORITY

    def add(self, experience: ReplayExperience):
        """Add experience with max priority (will be updated after training)."""
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, experience)

    def sample(self, batch_size: int) -> tuple[list[int], list[ReplayExperience], np.ndarray]:
        """Sample batch with priorities.

        Returns:
            (indices, experiences, importance_sampling_weights)
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        if self.tree.n_entries == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        total_priority = float(self.tree.total())
        if not math.isfinite(total_priority) or total_priority <= 0.0:
            raise ValueError(f"Invalid SumTree total priority: {total_priority!r}")

        indices = []
        experiences = []
        priorities = []

        # Divide priority range into segments for stratified sampling
        segment = total_priority / batch_size

        # Anneal beta
        self.beta = min(1.0, self.beta + self.beta_increment)

        for i in range(batch_size):
            # Sample from segment
            a = segment * i
            b = segment * (i + 1)
            s = np.random.uniform(a, b)

            idx, priority, experience = self.tree.get(s)

            if experience is not None:
                indices.append(idx)
                experiences.append(experience)
                priorities.append(priority)

        if not experiences:
            return [], [], np.empty(0, dtype=np.float32)

        # Compute importance sampling weights
        priorities_arr = np.array(priorities, dtype=np.float64) + self.epsilon
        min_prob = (self.tree.min_priority() + self.epsilon) / (total_priority + self.epsilon)
        max_weight = (min_prob * self.tree.n_entries) ** (-self.beta)

        probs = priorities_arr / (total_priority + self.epsilon)
        weights = (probs * self.tree.n_entries) ** (-self.beta)
        if math.isfinite(max_weight) and max_weight > 0.0:
            weights = weights / max_weight  # Normalize

        return indices, experiences, weights.astype(np.float32)

    def update_priorities(self, indices: list[int], td_errors: np.ndarray):
        """Update priorities based on TD errors (rejecting non-finite/bool/OOB inputs)."""
        leaf_start = self.capacity - 1
        leaf_end = len(self.tree.tree)
        for idx, error in zip(indices, td_errors, strict=False):
            if isinstance(idx, bool) or not isinstance(idx, int) or not (leaf_start <= idx < leaf_end):
                raise ValueError(f"Invalid SumTree leaf index: {idx!r}")
            if isinstance(error, bool):
                raise ValueError(f"Boolean TD error is not allowed: {error!r}")
            err_val = float(error)
            if not math.isfinite(err_val):
                raise ValueError(f"Non-finite TD error cannot update SumTree: {error!r}")
            priority = (abs(err_val) + self.epsilon) ** self.alpha
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)

    def __len__(self) -> int:
        return self.tree.n_entries

    def save(self, path: Path):
        """Save buffer to disk atomically."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "wb") as f:
                pickle.dump({
                    "capacity": self.capacity,
                    "alpha": self.alpha,
                    "beta": self.beta,
                    "beta_increment": self.beta_increment,
                    "epsilon": self.epsilon,
                    "tree": self.tree,
                    "max_priority": self.max_priority,
                }, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        logger.info(f"Saved buffer ({len(self)} experiences) to {path}")

    @classmethod
    def load(cls, path: Path) -> PrioritizedReplayBuffer:
        """Load buffer from disk.

        NOTE: Uses pickle for internal training data serialization.
        Only load files created by this application's save() method.
        """
        with open(path, "rb") as f:
            data = pickle.load(f)

        # Validate expected structure
        if not isinstance(data, dict):
            raise ValueError(f"Invalid buffer format: expected dict, got {type(data)}")
        required_keys = {"capacity", "alpha", "beta", "tree", "max_priority"}
        missing = required_keys - set(data.keys())
        if missing:
            raise ValueError(f"Invalid buffer format: missing keys {missing}")

        buffer = cls(
            capacity=data["capacity"],
            alpha=data["alpha"],
            beta=data["beta"],
            beta_increment=data["beta_increment"],
            epsilon=data["epsilon"],
        )
        buffer.tree = data["tree"]
        buffer.max_priority = data["max_priority"]
        return buffer


def compute_td_error(
    experience: ReplayExperience,
    model_value: float,
) -> float:
    """Compute TD error for prioritization.

    TD error = |target - predicted|
    Higher error = more to learn from this sample.
    """
    return abs(experience.value_target - model_value)


def build_buffer_from_database(
    db_path: Path,
    board_type: str | None = None,
    num_players: int | None = None,
    capacity: int = 100000,
    max_games: int = 1000,
) -> PrioritizedReplayBuffer:
    """Build prioritized replay buffer from game database."""
    buffer = PrioritizedReplayBuffer(capacity=capacity)

    if not db_path.exists():
        logger.warning(f"Database not found: {db_path}")
        return buffer

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(games)").fetchall()}
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        status_col = "game_status" if "game_status" in cols else "status"
        use_game_moves_table = "move_history" not in cols and "game_moves" in tables
        excluded_clause = (
            " AND COALESCE(excluded_from_training, 0) = 0"
            if "excluded_from_training" in cols
            else ""
        )

        select_cols = (
            "game_id, board_type, num_players, winner"
            if use_game_moves_table
            else "game_id, board_type, num_players, winner, move_history"
        )
        query = f"""
            SELECT {select_cols}
            FROM games
            WHERE {status_col} = 'completed'{excluded_clause}
        """
        params: list[Any] = []

        if board_type:
            query += " AND board_type = ?"
            params.append(board_type)
        if num_players:
            query += " AND num_players = ?"
            params.append(num_players)

        query += " ORDER BY RANDOM() LIMIT ?"
        params.append(max_games)

        cursor = conn.execute(query, params)
        total_experiences = 0
        unreadable_games = 0
        unencodable_moves = 0

        for row in cursor:
            winner = row["winner"]
            game_id = row["game_id"]
            row_board_type = row["board_type"]
            row_num_players = int(row["num_players"])
            if winner is not None and (
                isinstance(winner, bool)
                or not isinstance(winner, int)
                or not (1 <= winner <= row_num_players)
            ):
                continue

            if use_game_moves_table:
                move_rows = conn.execute(
                    "SELECT move_number, player, move_json FROM game_moves WHERE game_id = ? ORDER BY move_number",
                    (game_id,),
                ).fetchall()
                try:
                    move_entries = _stored_actions(move_rows, row_board_type, row_num_players)
                except (TypeError, ValueError):
                    # Never add a partial game if a stored record is corrupt.
                    unreadable_games += 1
                    continue
                unencodable_moves += len(move_rows) - len(move_entries)
            else:
                try:
                    move_history = json.loads(row["move_history"] or "[]")
                except json.JSONDecodeError:
                    continue
                move_entries = []
                for idx, move in enumerate(move_history):
                    if not isinstance(move, dict):
                        continue
                    raw_player = move.get("player")
                    # Use 1-based player number to match RingRift 1-based winner
                    player = (
                        int(raw_player)
                        if isinstance(raw_player, int) and not isinstance(raw_player, bool) and 1 <= raw_player <= row_num_players
                        else (idx % row_num_players) + 1
                    )
                    move_entries.append((idx, player, int(move.get("action_idx", 0) or 0)))

            for move_idx, player, action_idx in move_entries:
                # Compute value target (1.0 if won, 0.0 if lost, 0.5 if true draw)
                if winner is None:
                    value_target = 0.5
                elif winner == player:
                    value_target = 1.0
                else:
                    value_target = 0.0

                experience = ReplayExperience(
                    game_id=game_id,
                    move_idx=move_idx,
                    board_type=row_board_type,
                    num_players=row_num_players,
                    action=action_idx,
                    value_target=value_target,
                    priority=DEFAULT_MAX_PRIORITY,
                )

                buffer.add(experience)
                total_experiences += 1

                if total_experiences >= capacity:
                    break

            if total_experiences >= capacity:
                break
    finally:
        conn.close()
    if unreadable_games or unencodable_moves:
        logger.warning(
            "Skipped game_moves records (unreadable games=%d, unencodable moves=%d)",
            unreadable_games,
            unencodable_moves,
        )
    logger.info("Built buffer with %d experiences (game limit %d)", len(buffer), max_games)
    return buffer


def _stored_actions(rows: list[sqlite3.Row], board_name: str, players: int) -> list[tuple[int, int, int]]:
    """Use recorded policy labels or the board encoder, never a default placement."""
    from app.ai.canonical_move_encoding import encode_move_for_board
    from app.ai.neural_net.constants import INVALID_MOVE_INDEX, get_policy_size_for_board, get_spatial_size_for_board
    from app.db.replay_serialization import _unwrap_move_record
    from app.models import BoardState, BoardType, Move
    from app.rules.move_validation import validate_move_positions_strict

    board_type = BoardType(board_name)
    board = BoardState(type=board_type, size=get_spatial_size_for_board(board_type))
    policy_size = get_policy_size_for_board(board_type)
    entries = []
    for row in rows:
        raw = _unwrap_move_record(json.loads(row["move_json"]))
        if not isinstance(raw, dict):
            raise ValueError("Invalid saved move")
        player = row["player"] if row["player"] is not None else raw.get("player")
        if type(player) is not int or not 1 <= player <= players:
            raise ValueError("Invalid player")
        if "player" in raw and (type(raw["player"]) is not int or raw["player"] != player):
            raise ValueError("Contradictory player")

        if "action_idx" in raw:
            # Earlier exports stored just the policy index, including valid zero.
            action = raw["action_idx"]
            if isinstance(action, str) and action.isdecimal():
                action = int(action)
            if type(action) is not int or not 0 <= action < policy_size:
                raise ValueError("Invalid policy index")
        else:
            # GameReplayDB stores a serialized Move, not a policy index.
            move = Move.model_validate(raw)
            validate_move_positions_strict(move)
            # A standard policy cannot distinguish the two paths over joined
            # edges or which ring the player chose to leave behind.
            if raw.get("direction") is not None or move.leaves is not None:
                continue
            action = encode_move_for_board(move, board)
            if action == INVALID_MOVE_INDEX:
                continue
            if not 0 <= action < policy_size:
                raise ValueError("Encoded action outside board policy")
        entries.append((int(row["move_number"]), player, action))
    return entries


def demonstrate_prioritized_sampling(buffer: PrioritizedReplayBuffer, batch_size: int = 32):
    """Demonstrate prioritized sampling with importance weights."""
    if len(buffer) < batch_size:
        logger.warning(f"Buffer too small ({len(buffer)} < {batch_size})")
        return

    print("\n" + "=" * 70)
    print("PRIORITIZED SAMPLING DEMONSTRATION")
    print("=" * 70)

    indices, experiences, weights = buffer.sample(batch_size)

    print(f"\nSampled {len(experiences)} experiences")
    print(f"Weight range: [{weights.min():.4f}, {weights.max():.4f}]")
    print(f"Weight mean: {weights.mean():.4f}")

    # Show some samples
    print("\nSample experiences:")
    for i in range(min(5, len(experiences))):
        exp = experiences[i]
        print(f"  {i+1}. Game {exp.game_id[:8]}... move {exp.move_idx}, "
              f"value={exp.value_target:.1f}, weight={weights[i]:.4f}")

    # Simulate priority update
    print("\nSimulating priority update...")
    fake_td_errors = np.random.exponential(0.3, size=len(indices))
    buffer.update_priorities(indices, fake_td_errors)
    print(f"Updated {len(indices)} priorities")


def main():
    parser = argparse.ArgumentParser(
        description="Prioritized Experience Replay for RingRift AI"
    )

    parser.add_argument(
        "--build",
        action="store_true",
        help="Build buffer from database",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Sample batch from buffer",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update priorities",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Demonstrate prioritized sampling",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(AI_SERVICE_ROOT / "data" / "games" / "selfplay.db"),
        help="Game database path",
    )
    parser.add_argument(
        "--buffer",
        type=str,
        default=str(AI_SERVICE_ROOT / "data" / "replay_buffer.pkl"),
        help="Replay buffer path",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output path (for --build)",
    )
    parser.add_argument(
        "--board",
        type=str,
        help="Filter by board type",
    )
    parser.add_argument(
        "--players",
        type=int,
        help="Filter by player count",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=100000,
        help="Buffer capacity",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=1000,
        help="Maximum games to load",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for sampling",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Priority exponent",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=DEFAULT_BETA,
        help="Importance sampling exponent",
    )
    parser.add_argument(
        "--indices",
        type=str,
        help="Comma-separated indices for update",
    )
    parser.add_argument(
        "--priorities",
        type=str,
        help="Comma-separated priorities for update",
    )

    args = parser.parse_args()

    if args.build:
        output_path = Path(args.output or args.buffer)
        buffer = build_buffer_from_database(
            db_path=Path(args.db),
            board_type=args.board,
            num_players=args.players,
            capacity=args.capacity,
            max_games=args.max_games,
        )
        buffer.save(output_path)
        print(f"\nBuffer saved to {output_path}")
        return 0

    if args.sample or args.demo:
        buffer_path = Path(args.buffer)
        if not buffer_path.exists():
            logger.error(f"Buffer not found: {buffer_path}")
            return 1

        buffer = PrioritizedReplayBuffer.load(buffer_path)
        logger.info(f"Loaded buffer with {len(buffer)} experiences")

        demonstrate_prioritized_sampling(buffer, args.batch_size)
        return 0

    if args.update:
        if not args.indices or not args.priorities:
            logger.error("--indices and --priorities required for update")
            return 1

        buffer_path = Path(args.buffer)
        buffer = PrioritizedReplayBuffer.load(buffer_path)

        indices = [int(x) for x in args.indices.split(",")]
        priorities = np.array([float(x) for x in args.priorities.split(",")])

        buffer.update_priorities(indices, priorities)
        buffer.save(buffer_path)
        print(f"Updated {len(indices)} priorities")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
