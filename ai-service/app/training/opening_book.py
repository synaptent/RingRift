"""Opening Book for Diverse Selfplay Positions.

.. note:: Experimental Feature (2025-12-20)
    This module provides opening diversity for selfplay. Enable with:
    RINGRIFT_USE_OPENING_BOOK=1

    Integration point: app/training/parallel_selfplay.py for game initialization.
    Only enable after benchmarking impact on training diversity.

Generates and manages diverse opening positions to prevent mode collapse
during selfplay training. Instead of always starting from the initial
position, games can start from varied positions in the opening book.

Benefits:
1. Prevents overfitting to narrow opening lines
2. Exposes the model to diverse board patterns
3. Faster exploration of position space
4. Better generalization to varied play styles

Usage:
    from app.training.opening_book import OpeningBook, OpeningGenerator

    # Generate openings
    generator = OpeningGenerator(board_type="square8", num_players=2)
    openings = generator.generate_openings(count=1000, max_moves=8)

    # Use in selfplay
    book = OpeningBook("square8", 2)
    book.add_openings(openings)
    opening = book.sample_opening()
    game_state = opening.get_game_state()
"""

from __future__ import annotations

import json
import logging
import math
import random
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.utils.sqlite_utils import open_readonly_sqlite

logger = logging.getLogger(__name__)

# Default paths
DEFAULT_BOOK_DIR = "data/opening_books"


def _serialize_position(pos: Any) -> Any:
    """Convert a Position-like object into a JSON-serializable key or primitive."""
    if pos is None:
        return None
    if hasattr(pos, "to_key"):
        return pos.to_key()
    if isinstance(pos, (str, int, float, bool)):
        return pos
    if isinstance(pos, (list, tuple)):
        return list(pos)
    return str(pos)


def _serialize_move(move: Any, current_player: int) -> dict[str, Any]:
    """Serialize a canonical RingRift Move (or legacy duck-typed move) to a JSON-safe dict."""
    raw_from = getattr(move, "from_pos", None)
    if raw_from is None:
        raw_from = getattr(move, "from_position", None)
    raw_to = getattr(move, "to", None)
    if raw_to is None:
        raw_to = getattr(move, "to_position", None)

    raw_type = getattr(move, "type", None)
    if raw_type is not None:
        move_type = raw_type.value if hasattr(raw_type, "value") else str(raw_type)
    else:
        move_type = str(type(move).__name__)

    return {
        "player": getattr(move, "player", current_player),
        "from": _serialize_position(raw_from),
        "to": _serialize_position(raw_to),
        "move_type": move_type,
    }


@dataclass
class Opening:
    """Represents an opening sequence of moves."""
    opening_id: str
    board_type: str
    num_players: int
    moves: list[dict[str, Any]]  # List of move dicts
    move_count: int
    # Statistics from usage
    times_used: int = 0
    avg_game_length: float = 0.0
    win_rate_p1: float = 0.5
    diversity_score: float = 0.0  # How different from other openings

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary with defensive copy of moves."""
        return {
            "opening_id": self.opening_id,
            "board_type": self.board_type,
            "num_players": self.num_players,
            "moves": [dict(m) for m in self.moves],
            "move_count": self.move_count,
            "times_used": self.times_used,
            "avg_game_length": self.avg_game_length,
            "win_rate_p1": self.win_rate_p1,
            "diversity_score": self.diversity_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Opening:
        """Create from dictionary."""
        return cls(
            opening_id=data["opening_id"],
            board_type=data["board_type"],
            num_players=data["num_players"],
            moves=data["moves"],
            move_count=data["move_count"],
            times_used=data.get("times_used", 0),
            avg_game_length=data.get("avg_game_length", 0.0),
            win_rate_p1=data.get("win_rate_p1", 0.5),
            diversity_score=data.get("diversity_score", 0.0),
        )


class OpeningGenerator:
    """Generates diverse opening sequences for selfplay.

    Uses random rollouts to explore the opening space and create
    a diverse set of starting positions.
    """

    def __init__(
        self,
        board_type: str = "square8",
        num_players: int = 2,
        seed: int | None = None,
    ):
        """Initialize the opening generator.

        Args:
            board_type: Type of board
            num_players: Number of players
            seed: Random seed for reproducibility
        """
        self.board_type = board_type
        self.num_players = num_players
        self._rng = random.Random(seed)

    def generate_openings(
        self,
        count: int = 1000,
        min_moves: int = 4,
        max_moves: int = 10,
        unique_positions: bool = True,
    ) -> list[Opening]:
        """Generate diverse opening sequences.

        Args:
            count: Number of openings to generate
            min_moves: Minimum moves in opening
            max_moves: Maximum moves in opening
            unique_positions: Whether to ensure unique final positions

        Returns:
            List of Opening objects
        """
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative int, got {count!r}")
        if isinstance(min_moves, bool) or not isinstance(min_moves, int) or min_moves < 0:
            raise ValueError(f"min_moves must be a non-negative int, got {min_moves!r}")
        if isinstance(max_moves, bool) or not isinstance(max_moves, int) or max_moves < min_moves:
            raise ValueError(
                f"max_moves ({max_moves!r}) must be an int >= min_moves ({min_moves!r})"
            )
        if count == 0:
            return []

        try:
            from app.models import BoardType
            from app.training.env import RingRiftEnv
        except ImportError:
            logger.error("Could not import RingRiftEnv")
            return []

        openings = []
        seen_positions: set[str] = set()

        # Convert board type
        try:
            board_type_enum = BoardType(self.board_type)
        except ValueError:
            logger.error(f"Invalid board type: {self.board_type}")
            return []

        attempts = 0
        max_attempts = count * 10

        while len(openings) < count and attempts < max_attempts:
            attempts += 1

            # Create environment
            env = RingRiftEnv(
                board_type=board_type_enum,
                num_players=self.num_players,
            )

            env.reset()
            moves = []
            num_moves = self._rng.randint(min_moves, max_moves)

            for _ in range(num_moves):
                legal_moves = env.legal_moves()
                if not legal_moves:
                    break

                # Random move selection
                move = self._rng.choice(legal_moves)

                # Record canonical move fields
                moves.append(_serialize_move(move, env.state.current_player))

                # Apply move
                _, _, done, _ = env.step(move)
                if done:
                    break

            if len(moves) < min_moves:
                continue

            # Check uniqueness
            if unique_positions:
                # Create position hash (use env.state for board access)
                pos_hash = self._hash_position(env.state)
                if pos_hash in seen_positions:
                    continue
                seen_positions.add(pos_hash)

            # Create opening
            opening_id = f"{self.board_type}_{self.num_players}p_{len(openings):05d}"
            opening = Opening(
                opening_id=opening_id,
                board_type=self.board_type,
                num_players=self.num_players,
                moves=moves,
                move_count=len(moves),
            )
            openings.append(opening)

        logger.info(f"Generated {len(openings)} openings in {attempts} attempts")
        return openings

    def _hash_position(self, state: Any) -> str:
        """Create a hash of the board position."""
        # Simple hash based on board state
        if hasattr(state, "board") and hasattr(state.board, "tobytes"):
            return state.board.tobytes().hex()[:32]
        elif hasattr(state, "__str__"):
            return str(state)[:100]
        else:
            return str(hash(str(state)))

    def generate_systematic_openings(
        self,
        depth: int = 6,
        branch_factor: int = 3,
    ) -> list[Opening]:
        """Generate openings systematically by exploring the game tree.

        Args:
            depth: How many moves deep to explore
            branch_factor: How many moves to consider at each position

        Returns:
            List of Opening objects
        """
        try:
            from app.models import BoardType
            from app.training.env import RingRiftEnv
        except ImportError:
            logger.error("Could not import RingRiftEnv")
            return []

        openings = []

        try:
            board_type_enum = BoardType(self.board_type)
        except ValueError:
            return []

        def explore(env, moves_so_far, current_depth):
            if current_depth >= depth:
                # Create opening from this path
                if len(moves_so_far) >= 4:
                    opening_id = f"{self.board_type}_{self.num_players}p_sys_{len(openings):05d}"
                    opening = Opening(
                        opening_id=opening_id,
                        board_type=self.board_type,
                        num_players=self.num_players,
                        moves=moves_so_far.copy(),
                        move_count=len(moves_so_far),
                    )
                    openings.append(opening)
                return

            legal_moves = env.legal_moves()
            if not legal_moves:
                return

            # Sample moves to explore
            sample_size = min(branch_factor, len(legal_moves))
            selected_moves = self._rng.sample(legal_moves, sample_size)

            for move in selected_moves:
                # Record canonical move fields
                move_dict = _serialize_move(move, env.state.current_player)
                new_moves = [*moves_so_far, move_dict]

                # Apply move
                new_env = RingRiftEnv(
                    board_type=board_type_enum,
                    num_players=self.num_players,
                )
                new_env.reset()

                # Replay moves
                for m in new_moves:
                    legal = new_env.legal_moves()
                    # Find matching move
                    matched = None
                    for lm in legal:
                        lm_dict = _serialize_move(lm, new_env.state.current_player)
                        if (
                            lm_dict["move_type"] == m.get("move_type")
                            and lm_dict["to"] == m.get("to")
                            and lm_dict["from"] == m.get("from")
                        ):
                            matched = lm
                            break
                    if matched:
                        _, _, done, _ = new_env.step(matched)
                        if done:
                            break

                explore(new_env, new_moves, current_depth + 1)

        # Start exploration
        env = RingRiftEnv(
            board_type=board_type_enum,
            num_players=self.num_players,
        )
        env.reset()
        explore(env, [], 0)

        logger.info(f"Generated {len(openings)} systematic openings")
        return openings


class OpeningBook:
    """Database of opening positions for diverse selfplay.

    Stores and manages opening sequences with usage statistics
    and sampling weights for balanced exploration.
    """

    def __init__(
        self,
        board_type: str = "square8",
        num_players: int = 2,
        book_dir: str = DEFAULT_BOOK_DIR,
    ):
        """Initialize the opening book.

        Args:
            board_type: Type of board
            num_players: Number of players
            book_dir: Directory for book storage
        """
        self.board_type = board_type
        self.num_players = num_players
        self.config_key = f"{board_type}_{num_players}p"

        # Storage
        self.book_dir = Path(book_dir)
        self.book_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.book_dir / f"openings_{self.config_key}.db"

        # In-memory cache
        self.openings: list[Opening] = []
        self.weights: np.ndarray = np.array([])

        # Initialize database
        self._init_db()

    def _init_db(self):
        """Initialize SQLite database."""
        with closing(sqlite3.connect(str(self.db_path))) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS openings (
                    opening_id TEXT PRIMARY KEY,
                    board_type TEXT,
                    num_players INTEGER,
                    moves TEXT,
                    move_count INTEGER,
                    times_used INTEGER DEFAULT 0,
                    avg_game_length REAL DEFAULT 0,
                    win_rate_p1 REAL DEFAULT 0.5,
                    diversity_score REAL DEFAULT 0,
                    created_at REAL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_config
                ON openings(board_type, num_players)
            """)

        # Load into memory
        self._load_from_db()

    def _load_from_db(self):
        """Load openings from database into memory, skipping corrupt rows."""
        with closing(
            open_readonly_sqlite(
                self.db_path,
                recover_hot_journal=True,
                allow_empty=True,
            )
        ) as conn:
            conn.row_factory = sqlite3.Row

            cursor = conn.execute("""
                SELECT * FROM openings
                WHERE board_type = ? AND num_players = ?
                ORDER BY diversity_score DESC
            """, (self.board_type, self.num_players))

            self.openings = []
            for row in cursor:
                try:
                    parsed_moves = json.loads(row["moves"])
                    if not isinstance(parsed_moves, list):
                        raise ValueError("moves JSON must be a list")
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    logger.warning(
                        "Skipping corrupt opening row %r: %s",
                        row["opening_id"],
                        exc,
                    )
                    continue
                opening = Opening(
                    opening_id=row["opening_id"],
                    board_type=row["board_type"],
                    num_players=row["num_players"],
                    moves=parsed_moves,
                    move_count=row["move_count"],
                    times_used=row["times_used"] or 0,
                    avg_game_length=row["avg_game_length"] or 0.0,
                    win_rate_p1=row["win_rate_p1"] if row["win_rate_p1"] is not None else 0.5,
                    diversity_score=row["diversity_score"] or 0.0,
                )
                self.openings.append(opening)

        # Update weights
        self._update_weights()

        logger.info(f"Loaded {len(self.openings)} openings for {self.config_key}")

    def _update_weights(self):
        """Update sampling weights based on usage and diversity."""
        if not self.openings:
            self.weights = np.array([])
            return

        # Sanitize diversity_score and times_used so weights are always finite and >= 0
        diversity_scores = np.array(
            [
                (
                    max(0.0, float(o.diversity_score))
                    if math.isfinite(float(o.diversity_score))
                    else 0.0
                )
                + 0.1
                for o in self.openings
            ],
            dtype=np.float64,
        )
        usage_penalty = np.array(
            [1.0 / (1.0 + max(0, int(o.times_used)) * 0.1) for o in self.openings],
            dtype=np.float64,
        )

        weights = diversity_scores * usage_penalty
        total = float(weights.sum())
        if not math.isfinite(total) or total <= 0.0:
            self.weights = np.full(len(self.openings), 1.0 / len(self.openings), dtype=np.float64)
        else:
            self.weights = weights / total

    def add_openings(self, openings: list[Opening]):
        """Add openings to the book.

        Args:
            openings: List of Opening objects
        """
        timestamp = time.time()
        with closing(sqlite3.connect(str(self.db_path))) as conn, conn:
            for opening in openings:
                # Compute diversity score
                diversity = self._compute_diversity(opening)
                opening.diversity_score = diversity

                try:
                    conn.execute("""
                        INSERT OR REPLACE INTO openings
                        (opening_id, board_type, num_players, moves, move_count,
                         times_used, avg_game_length, win_rate_p1, diversity_score, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        opening.opening_id,
                        opening.board_type,
                        opening.num_players,
                        json.dumps(opening.moves),
                        opening.move_count,
                        opening.times_used,
                        opening.avg_game_length,
                        opening.win_rate_p1,
                        opening.diversity_score,
                        timestamp,
                    ))
                except (sqlite3.Error, TypeError, ValueError) as e:
                    logger.warning(f"Failed to add opening {opening.opening_id}: {e}")

        # Reload
        self._load_from_db()

        logger.info(f"Added {len(openings)} openings to book")

    def _compute_diversity(self, opening: Opening) -> float:
        """Compute diversity score for an opening.

        Higher score = more different from existing openings.
        """
        if not self.openings:
            return 1.0

        # Simple diversity: check how many existing openings share prefix
        prefix_len = min(4, opening.move_count)
        prefix = json.dumps(opening.moves[:prefix_len])

        matches = 0
        for existing in self.openings:
            existing_prefix = json.dumps(existing.moves[:prefix_len])
            if prefix == existing_prefix:
                matches += 1

        # Fewer matches = higher diversity
        diversity = 1.0 / (1 + matches * 0.5)
        return diversity

    def sample_opening(self) -> Opening | None:
        """Sample an opening weighted by diversity and usage.

        Returns:
            Selected Opening or None if book is empty
        """
        if not self.openings:
            return None

        idx = int(np.random.choice(len(self.openings), p=self.weights))
        opening = self.openings[idx]

        # Update usage count and recompute sampling weights
        opening.times_used += 1
        self._update_usage_in_db(opening.opening_id)
        self._update_weights()

        return opening

    def _update_usage_in_db(self, opening_id: str):
        """Update usage count in database."""
        with closing(sqlite3.connect(str(self.db_path))) as conn, conn:
            conn.execute("""
                UPDATE openings SET times_used = times_used + 1
                WHERE opening_id = ?
            """, (opening_id,))

    def update_stats(
        self,
        opening_id: str,
        game_length: int,
        p1_won: bool,
    ):
        """Update statistics after a game using this opening.

        Args:
            opening_id: Opening that was used
            game_length: Length of the completed game
            p1_won: Whether player 1 won
        """
        # Find opening
        opening = None
        for o in self.openings:
            if o.opening_id == opening_id:
                opening = o
                break

        if not opening:
            return

        # Guard times_used == 0 (e.g., opening used without sample_opening)
        if opening.times_used <= 0:
            opening.times_used = 1
        n = opening.times_used
        old_avg = opening.avg_game_length
        opening.avg_game_length = (old_avg * (n - 1) + game_length) / n

        # Update win rate
        old_wr = opening.win_rate_p1
        opening.win_rate_p1 = (old_wr * (n - 1) + (1.0 if p1_won else 0.0)) / n

        # Update in database
        with closing(sqlite3.connect(str(self.db_path))) as conn, conn:
            conn.execute("""
                UPDATE openings
                SET times_used = ?, avg_game_length = ?, win_rate_p1 = ?
                WHERE opening_id = ?
            """, (opening.times_used, opening.avg_game_length, opening.win_rate_p1, opening_id))
        self._update_weights()

    def get_stats(self) -> dict[str, Any]:
        """Get statistics about the opening book."""
        if not self.openings:
            return {"count": 0}

        return {
            "count": len(self.openings),
            "total_uses": sum(o.times_used for o in self.openings),
            "avg_moves": float(np.mean([o.move_count for o in self.openings])),
            "avg_diversity": float(np.mean([o.diversity_score for o in self.openings])),
            "balanced_openings": len([o for o in self.openings if 0.4 < o.win_rate_p1 < 0.6]),
        }

    def get_unused_openings(self, limit: int = 100) -> list[Opening]:
        """Get openings that haven't been used yet."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"limit must be a non-negative int, got {limit!r}")
        if limit == 0:
            return []
        unused = [o for o in self.openings if o.times_used == 0]
        return unused[:limit]


def generate_default_book(
    board_type: str = "square8",
    num_players: int = 2,
    count: int = 1000,
) -> OpeningBook:
    """Generate a default opening book for a configuration.

    Args:
        board_type: Board type
        num_players: Number of players
        count: Number of openings to generate

    Returns:
        Populated OpeningBook
    """
    logger.info(f"Generating {count} openings for {board_type}_{num_players}p")

    generator = OpeningGenerator(board_type, num_players)
    openings = generator.generate_openings(count=count)

    book = OpeningBook(board_type, num_players)
    book.add_openings(openings)

    return book


def get_opening_book(
    board_type: str = "square8",
    num_players: int = 2,
    auto_generate: bool = True,
    min_openings: int = 100,
) -> OpeningBook:
    """Get or create an opening book for a configuration.

    Args:
        board_type: Board type
        num_players: Number of players
        auto_generate: Whether to generate openings if book is empty
        min_openings: Minimum openings to generate

    Returns:
        OpeningBook instance
    """
    book = OpeningBook(board_type, num_players)

    if auto_generate and len(book.openings) < min_openings:
        logger.info(f"Auto-generating {min_openings} openings for {board_type}_{num_players}p")
        generator = OpeningGenerator(board_type, num_players)
        openings = generator.generate_openings(count=min_openings)
        book.add_openings(openings)

    return book
