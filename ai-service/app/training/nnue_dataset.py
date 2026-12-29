"""NNUE Training Dataset for RingRift Minimax.

This module provides dataset classes for training the NNUE (Efficiently
Updatable Neural Network) evaluator used by Minimax at difficulty 4+.

Training data is extracted from self-play game databases (SQLite), where
each position is labeled with the game outcome from that player's perspective.

Key classes:
- NNUESQLiteDataset: PyTorch Dataset that loads from SQLite game DBs
- NNUEDataGenerator: Utility for generating training data NPZ files

The NNUE model predicts game outcome (win/loss/draw) from position features,
providing a learned evaluation function for alpha-beta search.
"""
from __future__ import annotations

import gzip
import json
import logging
import math
import os
import random
import sqlite3
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, Sampler

from app.db.replay_serialization import UnreadableMovesError, read_all_moves
from app.game_engine import GameEngine
from app.training.checked_games import VERSION, failing_games, file_problem
from app.training.replay_filter import REPLAY_FILTER_VERSION
from app.training.training_exclusions import TrainingExclusion
from app.training.training_rules import other_rules_games
from app.utils.numpy_utils import safe_load_npz

from ..ai.nnue import (
    FEATURE_PLANES,
    extract_features_from_gamestate,
    get_board_size,
    get_feature_dim,
)
from ..models import BoardType, GameState
from ..rules.legacy.replay_compatibility import CANONICAL_SCHEMA_VERSION

logger = logging.getLogger(__name__)


def _decompress_state_json(raw: bytes | bytearray | memoryview | str, compressed: bool) -> str:
    """Decode a stored state_json value, handling both bytes BLOBs and str."""
    if compressed:
        raw_bytes = bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else raw.encode("latin-1")
        return gzip.decompress(raw_bytes).decode("utf-8")
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw).decode("utf-8")
    return raw


# =============================================================================
# Database Schema Migration
# =============================================================================


def _ensure_training_columns(conn: sqlite3.Connection) -> None:
    """Ensure the games table has the excluded_from_training column.

    This migrates older databases that were created before this column existed.
    Uses ALTER TABLE which is safe for concurrent reads.
    """
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(games)")
    columns = {row[1] for row in cursor.fetchall()}

    if "excluded_from_training" not in columns:
        try:
            cursor.execute(
                "ALTER TABLE games ADD COLUMN excluded_from_training INTEGER DEFAULT 0"
            )
            conn.commit()
            logger.info("Added excluded_from_training column to games table")
        except sqlite3.OperationalError as e:
            if "duplicate column name" not in str(e).lower():
                logger.warning(f"Could not add excluded_from_training column: {e}")


# =============================================================================
# GPU-Accelerated Feature Extraction
# =============================================================================

def _parse_state_to_arrays(
    state: GameState,
    board_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse GameState into numpy arrays for batch GPU processing.

    Returns:
        Tuple of (stack_owner, stack_height, territory_owner) arrays,
        each of shape (board_size, board_size)
    """
    stack_owner = np.zeros((board_size, board_size), dtype=np.int32)
    stack_height = np.zeros((board_size, board_size), dtype=np.int32)
    territory_owner = np.zeros((board_size, board_size), dtype=np.int32)

    board = state.board

    # Parse stacks
    for pos_key, ring_stack in (board.stacks or {}).items():
        try:
            parts = pos_key.split(",")
            if len(parts) >= 2:
                x, y = int(parts[0]), int(parts[1])
                if 0 <= x < board_size and 0 <= y < board_size:
                    owner = getattr(ring_stack, 'controlling_player', 0)
                    height = getattr(ring_stack, 'stack_height', 0)
                    stack_owner[y, x] = owner
                    stack_height[y, x] = height
        except (ValueError, AttributeError):
            continue

    # Parse territories
    for _territory_key, territory in (board.territories or {}).items():
        try:
            pnum = getattr(territory, 'player', 0)
            if pnum > 0:
                for pos in (getattr(territory, 'spaces', None) or []):
                    if 0 <= pos.x < board_size and 0 <= pos.y < board_size:
                        territory_owner[pos.y, pos.x] = pnum
        except (ValueError, AttributeError):
            continue

    return stack_owner, stack_height, territory_owner


def extract_features_batch_gpu(
    states: list[GameState],
    player_numbers: list[int],
    board_type: BoardType,
    num_players: int = 2,
    device: torch.device | None = None,
) -> np.ndarray:
    """Extract NNUE features for a batch of states using GPU acceleration.

    This function batches multiple game states and processes them on GPU
    for significantly faster feature extraction during dataset generation.

    Args:
        states: List of GameState objects
        player_numbers: List of player perspectives for each state
        board_type: Board type
        num_players: Number of players
        device: GPU device (uses CUDA if available, falls back to CPU)

    Returns:
        (batch, feature_dim) numpy array of features
    """
    if len(states) != len(player_numbers):
        raise ValueError(
            f"states and player_numbers must have the same length "
            f"({len(states)} != {len(player_numbers)})"
        )

    if not states:
        return np.empty((0, get_feature_dim(board_type)), dtype=np.float32)

    batch_size = len(states)
    board_size = get_board_size(board_type)

    # Determine device
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

    # Parse all states to numpy arrays
    stack_owners = np.zeros((batch_size, board_size, board_size), dtype=np.int32)
    stack_heights = np.zeros((batch_size, board_size, board_size), dtype=np.int32)
    territory_owners = np.zeros((batch_size, board_size, board_size), dtype=np.int32)
    current_players = np.array(player_numbers, dtype=np.int64)

    for i, state in enumerate(states):
        so, sh, to = _parse_state_to_arrays(state, board_size)
        stack_owners[i] = so
        stack_heights[i] = sh
        territory_owners[i] = to

    # Move to device
    stack_owner_t = torch.from_numpy(stack_owners).to(device)
    stack_height_t = torch.from_numpy(stack_heights).to(device)
    territory_owner_t = torch.from_numpy(territory_owners).to(device)
    current_player_t = torch.from_numpy(current_players).to(device)

    # Use vectorized GPU extraction
    features_t = _extract_features_batch_vectorized(
        stack_owner_t, stack_height_t, territory_owner_t,
        current_player_t, num_players
    )

    # Move back to CPU and return numpy
    return features_t.cpu().numpy()


def _extract_features_batch_vectorized(
    stack_owner: torch.Tensor,      # (batch, H, W)
    stack_height: torch.Tensor,     # (batch, H, W)
    territory_owner: torch.Tensor,  # (batch, H, W)
    current_player: torch.Tensor,   # (batch,)
    num_players: int = 2,
) -> torch.Tensor:
    """Fully vectorized batch feature extraction.

    Feature planes (12 total) - PERSPECTIVE ROTATED:
    - Planes 0-3: Ring/stack presence (plane 0 = current player)
    - Planes 4-7: Stack height normalized (plane 4 = current player)
    - Planes 8-11: Territory ownership (plane 8 = current player)
    """
    batch_size = stack_owner.shape[0]
    H, W = stack_owner.shape[1], stack_owner.shape[2]
    device = stack_owner.device

    # Initialize features: (batch, 12, H, W)
    features = torch.zeros(batch_size, FEATURE_PLANES, H, W, device=device, dtype=torch.float32)

    # Current player expanded: (batch, 1, 1)
    current_player.view(batch_size, 1, 1)

    # Process each player's features with perspective rotation
    for p in range(1, num_players + 1):
        # Masks for this player: (batch, H, W)
        owner_mask = (stack_owner == p).float()
        height_feature = torch.clamp((stack_height.float() * owner_mask) / 5.0, 0, 1)
        territory_mask = (territory_owner == p).float()

        # Compute rotation: (batch,) - 0 for current player, 1-3 for opponents
        is_current = (torch.tensor(p, device=device) == current_player)
        rotation = torch.where(
            is_current,
            torch.zeros(batch_size, dtype=torch.long, device=device),
            (torch.tensor(p, device=device) - current_player) % num_players
        )

        # Scatter to appropriate planes
        torch.arange(batch_size, device=device)

        # Use advanced indexing to place features in rotated planes
        for b in range(batch_size):
            rot = rotation[b].item()
            features[b, rot] = owner_mask[b]
            features[b, 4 + rot] = height_feature[b]
            features[b, 8 + rot] = territory_mask[b]

    # Flatten to (batch, feature_dim)
    return features.view(batch_size, -1)


@dataclass
class NNUESample:
    """A single training sample for NNUE."""
    features: np.ndarray  # Shape: (feature_dim,)
    value: float  # Game outcome from player perspective: +1 win, -1 loss, 0 draw
    player_number: int
    game_id: str
    move_number: int


@dataclass
class DataValidationResult:
    """Result of data validation."""
    is_valid: bool
    total_samples: int = 0
    valid_samples: int = 0
    invalid_samples: int = 0
    nan_count: int = 0
    inf_count: int = 0
    value_out_of_range: int = 0
    zero_feature_count: int = 0
    class_balance: dict[str, int] = None  # wins/losses/draws
    feature_stats: dict[str, float] = None  # mean, std, min, max
    errors: list[str] = None

    def __post_init__(self):
        if self.class_balance is None:
            self.class_balance = {}
        if self.feature_stats is None:
            self.feature_stats = {}
        if self.errors is None:
            self.errors = []


def validate_nnue_sample(sample: NNUESample, feature_dim: int) -> tuple[bool, str | None]:
    """Validate a single NNUE training sample.

    Args:
        sample: The sample to validate
        feature_dim: Expected feature dimension

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check feature shape (must be 1D with exact expected length)
    if sample.features.ndim != 1 or sample.features.shape[0] != feature_dim:
        return False, f"Feature dim mismatch: expected ({feature_dim},), got {sample.features.shape}"

    # Check for NaN
    if np.isnan(sample.features).any():
        return False, "Features contain NaN"

    # Check for Inf
    if np.isinf(sample.features).any():
        return False, "Features contain Inf"

    # Check value finiteness and range
    if math.isnan(sample.value):
        return False, "Value is NaN"
    if math.isinf(sample.value):
        return False, f"Value is Inf: {sample.value}"
    if not -1.0 <= sample.value <= 1.0:
        return False, f"Value out of range: {sample.value}"

    # Check player number
    if sample.player_number < 1 or sample.player_number > 8:
        return False, f"Invalid player number: {sample.player_number}"

    # Check for all-zero features (likely extraction failure)
    if np.allclose(sample.features, 0):
        return False, "All-zero features"

    return True, None


def validate_nnue_dataset(
    samples: list[NNUESample],
    feature_dim: int,
    log_errors: bool = True,
) -> DataValidationResult:
    """Validate an entire NNUE dataset.

    Args:
        samples: List of samples to validate
        feature_dim: Expected feature dimension
        log_errors: Whether to log validation errors

    Returns:
        DataValidationResult with validation statistics
    """
    result = DataValidationResult(is_valid=True, total_samples=len(samples))
    class_counts = {"wins": 0, "losses": 0, "draws": 0}
    all_features = []
    errors = []

    for i, sample in enumerate(samples):
        is_valid, error = validate_nnue_sample(sample, feature_dim)

        if is_valid:
            result.valid_samples += 1
            all_features.append(sample.features)

            # Track class balance
            if sample.value > 0.5:
                class_counts["wins"] += 1
            elif sample.value < -0.5:
                class_counts["losses"] += 1
            else:
                class_counts["draws"] += 1
        else:
            result.invalid_samples += 1
            errors.append(f"Sample {i} ({sample.game_id}:{sample.move_number}): {error}")

            # Categorize error
            if "NaN" in error:
                result.nan_count += 1
            elif "Inf" in error:
                result.inf_count += 1
            elif "out of range" in error:
                result.value_out_of_range += 1
            elif "zero" in error.lower():
                result.zero_feature_count += 1

    result.class_balance = class_counts
    result.errors = errors[:100]  # Limit to first 100 errors

    # Compute feature statistics if we have valid samples
    if all_features:
        features_array = np.stack(all_features)
        result.feature_stats = {
            "mean": float(np.mean(features_array)),
            "std": float(np.std(features_array)),
            "min": float(np.min(features_array)),
            "max": float(np.max(features_array)),
            "sparsity": float(np.mean(np.abs(features_array) < 1e-6)),
        }

    # Check class imbalance (warn if > 2:1 ratio)
    if class_counts["wins"] > 0 and class_counts["losses"] > 0:
        ratio = max(class_counts["wins"], class_counts["losses"]) / min(class_counts["wins"], class_counts["losses"])
        if ratio > 2.0:
            result.errors.append(f"Warning: Class imbalance detected (ratio: {ratio:.1f})")

    # Mark as invalid if too many errors
    if result.invalid_samples > result.total_samples * 0.1:
        result.is_valid = False
        result.errors.insert(0, f"Too many invalid samples: {result.invalid_samples}/{result.total_samples}")

    if log_errors and result.errors:
        for error in result.errors[:10]:
            logger.warning(error)
        if len(result.errors) > 10:
            logger.warning(f"... and {len(result.errors) - 10} more validation errors")

    return result


def validate_database_integrity(db_path: str) -> tuple[bool, dict[str, Any]]:
    """Validate SQLite database integrity for training.

    Args:
        db_path: Path to SQLite database

    Returns:
        Tuple of (is_valid, stats_dict)
    """
    stats = {
        "path": db_path,
        "exists": os.path.exists(db_path),
        "total_games": 0,
        "completed_games": 0,
        "games_with_snapshots": 0,
        "total_snapshots": 0,
        "integrity_ok": False,
        "errors": [],
    }

    if not stats["exists"]:
        stats["errors"].append("Database file does not exist")
        return False, stats

    try:
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()

            # Check SQLite integrity
            cursor.execute("PRAGMA integrity_check")
            integrity = cursor.fetchone()[0]
            stats["integrity_ok"] = integrity == "ok"
            if integrity != "ok":
                stats["errors"].append(f"SQLite integrity check failed: {integrity}")

            # Count games
            cursor.execute("SELECT COUNT(*) FROM games")
            stats["total_games"] = cursor.fetchone()[0]

            # Count completed games
            cursor.execute("SELECT COUNT(*) FROM games WHERE game_status = 'completed'")
            stats["completed_games"] = cursor.fetchone()[0]

            # Count games with snapshots (if table exists)
            cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='game_state_snapshots'"
            )
            if cursor.fetchone():
                cursor.execute("SELECT COUNT(DISTINCT game_id) FROM game_state_snapshots")
                stats["games_with_snapshots"] = cursor.fetchone()[0]

                cursor.execute("SELECT COUNT(*) FROM game_state_snapshots")
                stats["total_snapshots"] = cursor.fetchone()[0]

        # Validate stats
        if stats["completed_games"] == 0:
            stats["errors"].append("No completed games in database")

        return len(stats["errors"]) == 0, stats

    except (sqlite3.DatabaseError, sqlite3.OperationalError) as e:
        stats["errors"].append(f"Database error: {e!s}")
        return False, stats


@dataclass
class NNUEDatasetConfig:
    """Configuration for NNUE dataset generation."""
    board_type: BoardType = BoardType.SQUARE8
    num_players: int = 2
    sample_every_n_moves: int = 1  # Sample every Nth position
    min_game_length: int = 10  # Skip very short games
    include_draws: bool = True
    late_game_weight: float = 1.0  # Weight for positions near end of game
    balance_outcomes: bool = False  # Balance wins/losses in dataset
    dual_perspective: bool = True  # Extract from both player perspectives (fixes P1/P2 bias)
    # RR-CANON compliance: only use games from canonical schema version (Dec 2025)
    require_canonical_schema: bool = True
    min_schema_version: int = CANONICAL_SCHEMA_VERSION  # Default: only canonical games
    # Only a person should set this: also use games that don't pass the replay check
    allow_unchecked_games: bool = False


_OPTIONAL_SOURCE_COLUMNS = ("source", "metadata_json", "excluded_from_training", "parity_status")


def _optional_source_columns_sql(conn: sqlite3.Connection, prefix: str = "") -> str:
    """Select optional source-policy columns when present, or NULL on minimal schemas."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(games)")}
    return ", ".join(
        f"{prefix}{name}" if name in cols else f"NULL AS {name}"
        for name in _OPTIONAL_SOURCE_COLUMNS
    )


def _game_is_eligible_training_source(
    game_id: str,
    num_players: int,
    source: Any,
    metadata_json: Any,
    excluded_from_training: Any,
    parity_status: Any,
    reserved_ids: set[str] | None = None,
) -> bool:
    """Apply the shared training source policy so rating and reserved games stay out."""
    from app.training.export_source_policy import _metadata_dict_from_game_meta, source_is_eligible

    if reserved_ids and str(game_id) in reserved_ids:
        return False
    meta = {
        "game_id": game_id,
        "num_players": num_players,
        "source": source,
        "metadata_json": metadata_json,
        "excluded_from_training": excluded_from_training,
        "parity_status": parity_status,
    }
    metadata = _metadata_dict_from_game_meta(meta)
    return source_is_eligible(meta, metadata, {"selfplay"}, None)


def _training_games(
    conn: sqlite3.Connection,
    config: NNUEDatasetConfig,
    *,
    reserved_ids: set[str] | None = None,
) -> list[Any]:
    """The finished games of a database that the configuration allows for training.

    Games from another source than self-play are left out, and so are those that don't pass the
    replay check or have other rules (training_rules.py). Those that canonical doesn't have as
    checked are checked here, the first time they are listed.
    """
    _ensure_training_columns(conn)  # Migrate schema if needed
    optional_cols = _optional_source_columns_sql(conn)
    params: list[Any] = [config.board_type.value.lower(), config.num_players, config.min_game_length]
    # RR-CANON compliance: filter by schema_version if require_canonical_schema
    schema_filter = ""
    if config.require_canonical_schema:
        schema_filter = "AND COALESCE(schema_version, 0) >= ?"
        params.append(config.min_schema_version)
    rows = conn.execute(f"""
        SELECT game_id, winner, total_moves, {optional_cols}
        FROM games
        WHERE game_status = 'completed'
          AND winner IS NOT NULL
          AND board_type = ?
          AND num_players = ?
          AND total_moves >= ?
          AND COALESCE(excluded_from_training, 0) = 0
          {schema_filter}
        ORDER BY game_id
    """, params).fetchall()
    games = [
        (game_id, winner, total_moves)
        for game_id, winner, total_moves, source, metadata_json, excluded, parity_status in rows
        if _game_is_eligible_training_source(
            game_id,
            config.num_players,
            source,
            metadata_json,
            excluded,
            parity_status,
            reserved_ids=reserved_ids,
        )
    ]
    other = other_rules_games(conn, [game[0] for game in games])
    games = [game for game in games if game[0] not in other]
    if config.allow_unchecked_games:
        return games
    failing = failing_games(conn, [game[0] for game in games])
    return [game for game in games if game[0] not in failing]


def _parse_state(raw: bytes | str, compressed: object) -> GameState | None:
    """Read a stored position, or return None if it can't be read."""
    try:
        return GameState(**json.loads(_decompress_state_json(raw, bool(compressed))))
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _replay_positions(
    conn: sqlite3.Connection, game_id: str, total_moves: int, every_n: int, stored: dict[int, tuple[Any, Any]],
) -> list[tuple[int, GameState]]:
    """The position before every Nth move, made by playing the recorded moves again.

    Raises UnreadableMovesError if that can't be done for the whole game, or if it leads to
    another board than a stored position shows. So no one uses just the first part of a game.
    """
    try:
        start = conn.execute(
            "SELECT initial_state_json, compressed FROM game_initial_state WHERE game_id = ?", (game_id,)
        ).fetchone()
        rows = conn.execute(
            "SELECT move_number, move_json FROM game_moves WHERE game_id = ? ORDER BY move_number", (game_id,)
        ).fetchall()
    except sqlite3.OperationalError as e:  # A table or column that this database doesn't have
        raise UnreadableMovesError(game_id, e) from e
    moves = read_all_moves(game_id, [row[1] for row in rows], total_moves)
    if [row[0] for row in rows] != list(range(total_moves)):
        raise UnreadableMovesError(
            game_id, f"it should have moves 0 to {total_moves - 1}, but has {len(rows)}, "
            f"numbered from {rows[0][0]} to {rows[-1][0]}"
        )
    state = _parse_state(*start) if start else None
    if state is None:
        raise UnreadableMovesError(game_id, "its start position is missing or can't be read")

    positions = []
    for (number, _), move in zip(rows, moves, strict=True):
        if number % every_n == 0:
            positions.append((number, state))
        try:
            # Recorded games hold their forced eliminations as moves, so the engine must not add its own
            state = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
        except (ValueError, TypeError, KeyError, RuntimeError) as e:
            raise UnreadableMovesError(game_id, f"move {number} can't be played: {e}") from e
        # A stored position has the number of the move that led to it
        expected = _parse_state(*stored[number]) if number in stored else None
        if expected is not None and expected.board != state.board:
            raise UnreadableMovesError(game_id, f"move {number} leads to another board than the stored one")
    return positions


def _game_positions(
    conn: sqlite3.Connection, game_id: str, total_moves: int, every_n: int,
) -> tuple[list[tuple[int, GameState]], str | None]:
    """Every Nth position of a game with its number, and why the moves couldn't be used, if so.

    Most databases store only every 20th position and the last one. So the moves are played
    again, unless all wanted positions are stored. If the moves can't be used, the stored
    positions are all there is.
    """
    stored = {
        number: (state_json, compressed)
        for number, state_json, compressed in conn.execute(
            "SELECT move_number, state_json, compressed FROM game_state_snapshots "
            "WHERE game_id = ? ORDER BY move_number",
            (game_id,),
        )
    }
    reason = None
    if not stored.keys() >= set(range(0, total_moves, every_n)):
        try:
            return _replay_positions(conn, game_id, total_moves, every_n, stored), None
        except UnreadableMovesError as e:
            reason = e.reason
    parsed = ((number, _parse_state(*row)) for number, row in stored.items() if number % every_n == 0)
    return [(number, state) for number, state in parsed if state is not None], reason


def _warn_about_games(unreadable: dict[str, str], stored_only: dict[str, str]) -> None:
    """Say how many games gave no positions, or only the few stored ones, each with an example."""
    if unreadable:
        game_id, reason = next(iter(unreadable.items()))
        logger.warning(f"Left out {len(unreadable)} games whose moves can't be read, such as {game_id}: {reason}")
    if stored_only:
        game_id, reason = next(iter(stored_only.items()))
        logger.warning(
            f"Used only the few stored positions of {len(stored_only)} games, as their "
            f"moves can't be used, such as {game_id}: {reason}"
        )


def _labels(state: GameState, winner: int | None, config: NNUEDatasetConfig) -> list[tuple[int, float]]:
    """The players from whose view a position is used, each with the game's result for them."""
    # All players for balanced training, or only the one to move
    players = range(1, config.num_players + 1) if config.dual_perspective else [max(state.current_player or 1, 1)]
    if not winner:  # Draw
        return [(player, 0.0) for player in players] if config.include_draws else []
    return [(player, 1.0 if player == winner else -1.0) for player in players]


def list_training_games(db_paths: list[str], config: NNUEDatasetConfig) -> list[str]:
    """The ids of all games that the databases hold for training."""
    from app.training.training_exclusions import reserved_in_sources

    reserved = reserved_in_sources(db_paths)
    game_ids: set[str] = set()
    for db_path in db_paths:
        if not os.path.exists(db_path):
            continue
        conn = sqlite3.connect(db_path)
        try:
            game_ids.update(row[0] for row in _training_games(conn, config, reserved_ids=reserved))
        except sqlite3.DatabaseError as e:
            logger.error(f"Error listing games in {db_path}: {e}")
        finally:
            conn.close()
    return sorted(game_ids)


def choose_validation_games(game_ids: Sequence[str], share: float, seed: int) -> set[str]:
    """Choose whole games for validation, so that no game is on both sides.

    Positions of one game are alike and share their result. Split by position, the check would
    mostly ask for results the network has already seen.

    Args:
        game_ids: The game of each position. A game may be named many times
        share: The share of the positions to hold out, met as closely as whole games allow
        seed: The same seed chooses the same games
    """
    if share <= 0:
        return set()
    positions = Counter(game_ids)
    if len(positions) < 2:
        raise ValueError(f"Validation needs whole games of its own, so at least 2 games; found {len(positions)}")
    order = sorted(positions)
    random.Random(seed).shuffle(order)
    chosen: set[str] = set()
    held_out = 0
    for game_id in order[:-1]:  # At least one game stays for training
        if chosen and held_out + positions[game_id] / 2 > share * len(game_ids):
            break
        chosen.add(game_id)
        held_out += positions[game_id]
    return chosen


class NNUESQLiteDataset(Dataset):
    """PyTorch Dataset that loads NNUE training samples from SQLite game DBs.

    This dataset:
    1. Loads completed games from SQLite databases
    2. Plays each game's moves again to get its positions
    3. Labels each position with the game outcome
    4. Extracts NNUE features from each position

    For efficiency, positions can be cached to NPZ files.
    """

    def __init__(
        self,
        db_paths: list[str],
        config: NNUEDatasetConfig | None = None,
        cache_path: str | None = None,
        max_samples: int | None = None,
        use_gpu_extraction: bool = False,
        gpu_batch_size: int = 256,
        only_games: set[str] | None = None,
    ):
        """Initialize the NNUE dataset.

        Args:
            db_paths: List of paths to SQLite game databases
            config: Dataset configuration
            cache_path: Optional path to cache extracted features as NPZ
            max_samples: Optional limit on number of samples
            use_gpu_extraction: Use GPU-accelerated batch feature extraction
            gpu_batch_size: Batch size for GPU extraction
            only_games: Use only the games with these ids (default: all)
        """
        self.db_paths = db_paths
        self.config = config or NNUEDatasetConfig()
        self.cache_path = cache_path
        self.max_samples = max_samples
        self.use_gpu_extraction = use_gpu_extraction and torch.cuda.is_available()
        self.gpu_batch_size = gpu_batch_size
        self.only_games = only_games

        self.feature_dim = get_feature_dim(self.config.board_type)
        self.samples: list[NNUESample] = []
        # Games left out as their moves can't be read or played, with the reason
        self.unreadable_games: dict[str, str] = {}
        # The same, but with some stored positions, which are used instead
        self.stored_positions_only: dict[str, str] = {}

        # Load from cache if available
        if cache_path and os.path.exists(cache_path):
            self._load_from_cache(cache_path)
        else:
            if self.use_gpu_extraction:
                logger.info("Using GPU-accelerated feature extraction")
            self._extract_samples()
            if cache_path:
                self._save_to_cache(cache_path)

    def _extract_samples(self) -> None:
        """Extract training samples from SQLite databases."""
        from app.training.training_exclusions import reserved_in_sources

        logger.info(f"Extracting NNUE samples from {len(self.db_paths)} databases")
        reserved = reserved_in_sources(self.db_paths)

        for db_path in self.db_paths:
            if not os.path.exists(db_path):
                logger.warning(f"Database not found: {db_path}")
                continue

            try:
                samples = self._extract_from_db(db_path, reserved_ids=reserved)
                self.samples.extend(samples)
                logger.info(f"Extracted {len(samples)} samples from {db_path}")
            except (sqlite3.DatabaseError, ValueError, KeyError, RuntimeError) as e:
                logger.error(f"Failed to extract from {db_path}: {e}")

        if self.max_samples and len(self.samples) > self.max_samples:
            # Shuffle and truncate
            np.random.shuffle(self.samples)
            self.samples = self.samples[:self.max_samples]

        logger.info(f"Total NNUE samples: {len(self.samples)}")
        _warn_about_games(self.unreadable_games, self.stored_positions_only)
        self._log_positions_per_game()

        # Validate the extracted samples
        if self.samples:
            validation = validate_nnue_dataset(self.samples, self.feature_dim, log_errors=True)
            logger.info(
                f"Validation: {validation.valid_samples}/{validation.total_samples} valid "
                f"(wins={validation.class_balance.get('wins', 0)}, "
                f"losses={validation.class_balance.get('losses', 0)}, "
                f"draws={validation.class_balance.get('draws', 0)})"
            )
            if validation.feature_stats:
                logger.info(
                    f"Feature stats: mean={validation.feature_stats.get('mean', 0):.4f}, "
                    f"std={validation.feature_stats.get('std', 0):.4f}, "
                    f"sparsity={validation.feature_stats.get('sparsity', 0):.2%}"
                )
            if not validation.is_valid:
                logger.warning("Dataset validation failed - training may have issues")

    def _log_positions_per_game(self) -> None:
        if self.samples:
            positions = Counter(game_id for game_id, _ in {(s.game_id, s.move_number) for s in self.samples})
            logger.info(f"{len(positions)} games, {positions.total() / len(positions):.1f} positions a game")

    def _extract_from_cached_features(
        self,
        db_path: str,
        *,
        reserved_ids: set[str] | None = None,
    ) -> list[NNUESample] | None:
        """Try to extract samples from cached NNUE features table.

        Returns None if no cached features exist, otherwise returns the samples.
        This is much faster than replay-based extraction.
        """
        samples: list[NNUESample] = []
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            # Check if the game_nnue_features table exists
            cursor.execute("""
                SELECT name FROM sqlite_master
                WHERE type='table' AND name='game_nnue_features'
            """)
            if not cursor.fetchone():
                return None

            board_type_str = self.config.board_type.value.lower()
            optional_cols = _optional_source_columns_sql(conn, prefix="g.")

            # Query cached features matching our criteria
            # RR-CANON compliance: filter by schema_version if require_canonical_schema
            schema_filter = ""
            params = [
                board_type_str,
                self.config.num_players,
                self.config.min_game_length,
            ]
            if self.config.require_canonical_schema:
                schema_filter = "AND COALESCE(g.schema_version, 0) >= ?"
                params.append(self.config.min_schema_version)

            query = f"""
                SELECT f.game_id, f.move_number, f.player_perspective, f.features, f.value, f.feature_dim,
                       {optional_cols}
                FROM game_nnue_features f
                JOIN games g ON f.game_id = g.game_id
                WHERE f.board_type = ?
                  AND g.num_players = ?
                  AND g.game_status = 'completed'
                  AND g.winner IS NOT NULL
                  AND g.total_moves >= ?
                  AND COALESCE(g.excluded_from_training, 0) = 0
                  {schema_filter}
            """
            try:
                cursor.execute(query, params)
            except sqlite3.OperationalError:
                # Table might not have proper joins, fallback
                return None

            listed = {str(row[0]) for row in conn.execute("SELECT DISTINCT game_id FROM game_nnue_features")}
            eligible_cache: dict[str, bool] = dict.fromkeys(other_rules_games(conn, sorted(listed)), False)
            count = 0
            for row in cursor:
                try:
                    game_id = str(row['game_id'])
                    eligible = eligible_cache.get(game_id)
                    if eligible is None:
                        eligible = _game_is_eligible_training_source(
                            game_id,
                            self.config.num_players,
                            row['source'],
                            row['metadata_json'],
                            row['excluded_from_training'],
                            row['parity_status'],
                            reserved_ids=reserved_ids,
                        )
                        eligible_cache[game_id] = eligible
                    if not eligible:
                        continue

                    # Decompress features
                    features = np.frombuffer(
                        gzip.decompress(row['features']), dtype=np.float32
                    ).copy()

                    # Validate feature dimension
                    if len(features) != row['feature_dim']:
                        continue

                    # Apply sampling rate
                    if row['move_number'] % self.config.sample_every_n_moves != 0:
                        continue
                    if self.only_games is not None and row['game_id'] not in self.only_games:
                        continue

                    samples.append(NNUESample(
                        features=features,
                        value=row['value'],
                        player_number=row['player_perspective'],
                        game_id=row['game_id'],
                        move_number=row['move_number'],
                    ))
                    count += 1
                except (OSError, ValueError, KeyError, TypeError):
                    continue

        if count > 0:
            logger.info(f"Loaded {count} cached NNUE features from {db_path}")
            return samples
        return None

    def _extract_from_db(
        self,
        db_path: str,
        *,
        reserved_ids: set[str] | None = None,
    ) -> list[NNUESample]:
        """Extract samples from a single SQLite database."""
        # Stored features are instant, but don't say which record of the game they were made from,
        # so the replay check can't tell anything about them
        if self.config.allow_unchecked_games:
            cached_samples = self._extract_from_cached_features(db_path, reserved_ids=reserved_ids)
            if cached_samples is not None:
                return cached_samples

        # Fall back to playing the games again
        samples: list[NNUESample] = []
        batch: list[tuple[GameState, int, float, str, int]] = []
        with sqlite3.connect(db_path) as conn:
            games = [
                game for game in _training_games(conn, self.config, reserved_ids=reserved_ids)
                if self.only_games is None or game[0] in self.only_games
            ]
            if self.max_samples:
                # The cap may be reached before the last game. Ids can start with the name of their source,
                # so in their order only some sources would be used
                random.Random(0).shuffle(games)
            for done, (game_id, winner, total_moves) in enumerate(games, start=1):
                positions, reason = _game_positions(conn, game_id, total_moves, self.config.sample_every_n_moves)
                if self.max_samples:
                    # Spread the capped samples over many games, with at least 8 positions of each
                    views = self.config.num_players if self.config.dual_perspective else 1
                    room = max(8, math.ceil(self.max_samples / (len(games) * views)))
                    if len(positions) > room:
                        positions = [positions[i * len(positions) // room] for i in range(room)]
                if reason is not None:
                    (self.stored_positions_only if positions else self.unreadable_games)[game_id] = reason
                batch.extend(
                    (state, player, value, game_id, number)
                    for number, state in positions
                    for player, value in _labels(state, winner, self.config)
                )
                enough = bool(self.max_samples) and len(samples) + len(batch) >= self.max_samples
                if len(batch) >= self.gpu_batch_size or done == len(games) or enough:
                    samples.extend(self._make_samples(batch))
                    batch = []
                if done % 1000 == 0:
                    logger.info(f"Read {done} of {len(games)} games")
                if enough:
                    break
        return samples

    def _make_samples(self, batch: list[tuple[GameState, int, float, str, int]]) -> list[NNUESample]:
        """Turn positions with their labels into samples."""
        if not batch:
            return []
        if self.use_gpu_extraction:
            return self._process_gpu_batch(*(list(column) for column in zip(*batch, strict=True)))
        samples = []
        for state, player, value, game_id, number in batch:
            try:
                features = extract_features_from_gamestate(state, player)
            except (ValueError, RuntimeError, IndexError, KeyError) as e:
                logger.debug(f"Feature extraction failed for {game_id}:{number}:P{player}: {e}")
                continue
            samples.append(NNUESample(
                features=features, value=value, player_number=player, game_id=game_id, move_number=number,
            ))
        return samples

    def _process_gpu_batch(
        self,
        states: list[GameState],
        players: list[int],
        values: list[float],
        game_ids: list[str],
        move_nums: list[int],
    ) -> list[NNUESample]:
        """Process a batch of states using GPU feature extraction."""
        try:
            features = extract_features_batch_gpu(
                states, players,
                self.config.board_type,
                self.config.num_players,
            )

            samples = []
            for i in range(len(states)):
                sample = NNUESample(
                    features=features[i],
                    value=values[i],
                    player_number=players[i],
                    game_id=game_ids[i],
                    move_number=move_nums[i],
                )
                samples.append(sample)
            return samples

        except (RuntimeError, ValueError, torch.cuda.CudaError) as e:
            # Fall back to CPU extraction on error
            logger.warning(f"GPU batch extraction failed, falling back to CPU: {e}")
            samples = []
            for i, state in enumerate(states):
                try:
                    features = extract_features_from_gamestate(state, players[i])
                    sample = NNUESample(
                        features=features,
                        value=values[i],
                        player_number=players[i],
                        game_id=game_ids[i],
                        move_number=move_nums[i],
                    )
                    samples.append(sample)
                except (ValueError, RuntimeError, IndexError, KeyError):
                    continue
            return samples

    def _load_from_cache(self, cache_path: str) -> None:
        """Load samples from NPZ cache file with memory-mapped loading for large files."""
        problem = None if self.config.allow_unchecked_games else file_problem(cache_path)
        if problem:
            raise TrainingExclusion(
                f"Not used for training. {cache_path}: {problem}. Name a new cache file, which is then made from the "
                f"databases, or delete this one"
            )
        logger.info(f"Loading NNUE dataset from cache: {cache_path}")

        # Use memory-mapped mode for large files (>100MB)
        file_size_mb = os.path.getsize(cache_path) / (1024 * 1024)
        mmap_mode = 'r' if file_size_mb > 100 else None

        if mmap_mode:
            logger.info(f"Using memory-mapped loading for {file_size_mb:.1f}MB cache file")

        with safe_load_npz(cache_path, mmap_mode=mmap_mode) as data:
            features = np.array(data['features'], dtype=np.float32)
            values = np.array(data['values'], dtype=np.float32)
            player_numbers = np.array(data['player_numbers'], dtype=np.int32)
            game_ids = np.array(data['game_ids'], dtype=object)
            move_numbers = np.array(data['move_numbers'], dtype=np.int32)
            if 'moves_replayed' not in data:
                logger.warning(
                    "This cache is from before the reader played the moves again, so it may hold only a few "
                    "positions of each game. For all of them, name a new cache file"
                )

        # For large datasets, store as contiguous arrays for faster access
        if len(values) > 100000:
            logger.info("Converting to tensor-backed storage for fast access")
            self._features_array = np.array(features, dtype=np.float32)
            self._values_array = np.array(values, dtype=np.float32)
            self._player_numbers_array = np.array(player_numbers, dtype=np.int32)
            self._game_ids_array = np.array(game_ids, dtype=object)
            self._move_numbers_array = np.array(move_numbers, dtype=np.int32)
            self._use_tensor_cache = True

            # Still create sample objects for metadata access
            for i in range(len(values)):
                sample = NNUESample(
                    features=self._features_array[i],
                    value=float(self._values_array[i]),
                    player_number=int(self._player_numbers_array[i]),
                    game_id=str(self._game_ids_array[i]),
                    move_number=int(self._move_numbers_array[i]),
                )
                self.samples.append(sample)
        else:
            self._use_tensor_cache = False
            for i in range(len(values)):
                sample = NNUESample(
                    features=features[i],
                    value=float(values[i]),
                    player_number=int(player_numbers[i]),
                    game_id=str(game_ids[i]),
                    move_number=int(move_numbers[i]),
                )
                self.samples.append(sample)

        if self.max_samples and len(self.samples) > self.max_samples:
            self.samples = self.samples[:self.max_samples]

        logger.info(f"Loaded {len(self.samples)} samples from cache")
        self._log_positions_per_game()

    def _save_to_cache(self, cache_path: str) -> None:
        """Save samples to NPZ cache file."""
        logger.info(f"Saving NNUE dataset to cache: {cache_path}")

        if self.samples:
            features = np.stack([s.features for s in self.samples])
        else:
            features = np.empty(
                (0, get_feature_dim(self.config.board_type)),
                dtype=np.float32,
            )
        values = np.array([s.value for s in self.samples], dtype=np.float32)
        player_numbers = np.array([s.player_number for s in self.samples], dtype=np.int32)
        game_ids = np.array([s.game_id for s in self.samples], dtype=object)
        move_numbers = np.array([s.move_number for s in self.samples], dtype=np.int32)

        parent_dir = os.path.dirname(cache_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        # Read with allow_unchecked_games, the games may have failed the check
        marks = {} if self.config.allow_unchecked_games else {VERSION: REPLAY_FILTER_VERSION}
        np.savez_compressed(
            cache_path,
            features=features,
            values=values,
            player_numbers=player_numbers,
            game_ids=game_ids,
            move_numbers=move_numbers,
            board_type=self.config.board_type.value,
            num_players=self.config.num_players,
            moves_replayed=True,
            **marks,
        )

        logger.info(f"Saved {len(self.samples)} samples to {cache_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a single sample as (features, value) tensors."""
        # Fast path: use cached arrays directly
        if getattr(self, '_use_tensor_cache', False):
            features = torch.from_numpy(self._features_array[idx]).float()
            value = torch.tensor([self._values_array[idx]], dtype=torch.float32)
            return features, value

        # Standard path
        sample = self.samples[idx]
        features = torch.from_numpy(sample.features).float()
        value = torch.tensor([sample.value], dtype=torch.float32)
        return features, value

    def get_game_ids(self) -> list[str]:
        """The game of each sample, in the order of the samples."""
        return [sample.game_id for sample in self.samples]

    def get_move_numbers(self) -> np.ndarray:
        """Get move numbers for all samples (for phase-based weighting)."""
        return np.array([s.move_number for s in self.samples], dtype=np.int32)

    def compute_phase_balanced_weights(
        self,
        early_end: int = 40,
        mid_end: int = 80,
        target_balance: tuple[float, float, float] = (0.25, 0.35, 0.40),
    ) -> np.ndarray:
        """Compute sample weights to balance early/mid/late game phases.

        This enables training on a more balanced distribution of game phases,
        counteracting the natural bias toward late-game positions.

        Args:
            early_end: Move number where early game ends (default 40)
            mid_end: Move number where mid game ends (default 80)
            target_balance: Target proportion (early, mid, late) that should
                           sum to 1.0. Default (0.25, 0.35, 0.40) gives more
                           weight to early/mid game positions.

        Returns:
            Array of sample weights for use with WeightedRandomSampler
        """
        move_numbers = self.get_move_numbers()
        n_samples = len(move_numbers)

        if n_samples == 0:
            return np.array([])

        # Classify samples by phase
        early_mask = move_numbers < early_end
        mid_mask = (move_numbers >= early_end) & (move_numbers < mid_end)
        late_mask = move_numbers >= mid_end

        n_early = np.sum(early_mask)
        n_mid = np.sum(mid_mask)
        n_late = np.sum(late_mask)

        logger.info(f"Phase counts - Early: {n_early}, Mid: {n_mid}, Late: {n_late}")

        # Compute weights to achieve target balance
        weights = np.ones(n_samples, dtype=np.float64)

        target_early, target_mid, target_late = target_balance

        # Weight = (target_proportion * total) / actual_count
        # This makes expected samples per phase proportional to target
        if n_early > 0:
            weights[early_mask] = (target_early * n_samples) / n_early
        if n_mid > 0:
            weights[mid_mask] = (target_mid * n_samples) / n_mid
        if n_late > 0:
            weights[late_mask] = (target_late * n_samples) / n_late

        # Normalize to sum to 1 (for sampling probabilities)
        weights = weights / weights.sum()

        # Log effective balance
        eff_early = weights[early_mask].sum() if n_early > 0 else 0
        eff_mid = weights[mid_mask].sum() if n_mid > 0 else 0
        eff_late = weights[late_mask].sum() if n_late > 0 else 0
        logger.info(
            f"Effective phase balance - Early: {eff_early:.1%}, "
            f"Mid: {eff_mid:.1%}, Late: {eff_late:.1%}"
        )

        return weights

    def get_balanced_sampler(
        self,
        early_end: int = 40,
        mid_end: int = 80,
        target_balance: tuple[float, float, float] = (0.25, 0.35, 0.40),
    ) -> torch.utils.data.WeightedRandomSampler:
        """Get a WeightedRandomSampler that balances game phases.

        Args:
            early_end: Move number where early game ends
            mid_end: Move number where mid game ends
            target_balance: Target (early, mid, late) proportions

        Returns:
            WeightedRandomSampler for use with DataLoader
        """
        from torch.utils.data import WeightedRandomSampler

        weights = self.compute_phase_balanced_weights(
            early_end=early_end,
            mid_end=mid_end,
            target_balance=target_balance,
        )

        return WeightedRandomSampler(
            weights=torch.from_numpy(weights).double(),
            num_samples=len(self.samples),
            replacement=True,
        )


class NNUEStreamingDataset(IterableDataset):
    """Streaming dataset for large-scale NNUE training.

    Streams samples from SQLite databases without loading all into memory.
    Suitable for training on very large game databases.

    Features:
    - Memory-efficient streaming from SQLite
    - Multi-worker support with database sharding
    - Buffered shuffling for randomization
    - Epoch-based reseeding for different shuffles each epoch
    """

    def __init__(
        self,
        db_paths: list[str],
        config: NNUEDatasetConfig | None = None,
        shuffle_games: bool = True,
        seed: int | None = None,
        buffer_size: int = 10000,
        epoch: int = 0,
        skip_games: set[str] | None = None,
    ):
        self.db_paths = db_paths
        self.config = config or NNUEDatasetConfig()
        self.shuffle_games = shuffle_games
        self.base_seed = seed if seed is not None else 42
        self.buffer_size = buffer_size
        self.epoch = epoch
        self.skip_games = skip_games or set()  # Held out for validation
        # As in NNUESQLiteDataset, from the last pass
        self.unreadable_games: dict[str, str] = {}
        self.stored_positions_only: dict[str, str] = {}
        self.feature_dim = get_feature_dim(self.config.board_type)
        # Listed once, before the workers start, as listing them checks them
        from app.training.training_exclusions import reserved_in_sources

        reserved = reserved_in_sources(db_paths)
        self._games: dict[str, list[tuple]] = {}
        for db_path in db_paths:
            if not os.path.exists(db_path):
                continue
            try:
                with closing(sqlite3.connect(db_path)) as conn:
                    self._games[db_path] = _training_games(conn, self.config, reserved_ids=reserved)
            except sqlite3.DatabaseError as e:
                logger.error(f"Error listing games in {db_path}: {e}")

    def set_epoch(self, epoch: int) -> None:
        """Set current epoch for shuffling variance across epochs."""
        self.epoch = epoch

    def _get_worker_info(self) -> tuple[int, int]:
        """Get worker ID and total workers for sharding."""
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            return 0, 1
        return worker_info.id, worker_info.num_workers

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Iterate over training samples with multi-worker sharding and buffered shuffle."""
        worker_id, num_workers = self._get_worker_info()

        # Create RNG with epoch-based seed for different shuffles each epoch
        rng = np.random.default_rng(self.base_seed + self.epoch + worker_id * 1000)

        # Shard databases across workers
        db_paths = [p for i, p in enumerate(self.db_paths) if i % num_workers == worker_id]

        if self.shuffle_games:
            rng.shuffle(db_paths)

        self.unreadable_games.clear()
        self.stored_positions_only.clear()

        # Use buffer for shuffling samples within a window
        buffer: list[tuple[torch.Tensor, torch.Tensor]] = []

        for db_path in db_paths:
            if not os.path.exists(db_path):
                continue

            try:
                for sample in self._stream_from_db(db_path):
                    buffer.append(sample)

                    # When buffer is full, shuffle and yield half
                    if len(buffer) >= self.buffer_size:
                        rng.shuffle(buffer)
                        # Yield first half of buffer
                        yield from buffer[:self.buffer_size // 2]
                        # Keep second half
                        buffer = buffer[self.buffer_size // 2:]
            except (sqlite3.DatabaseError, ValueError, KeyError, RuntimeError) as e:
                logger.error(f"Error streaming from {db_path}: {e}")

        if self.epoch == 0:  # The same games again in later epochs
            _warn_about_games(self.unreadable_games, self.stored_positions_only)

        # Yield remaining samples in buffer
        if buffer:
            rng.shuffle(buffer)
            yield from buffer

    def _stream_from_db(self, db_path: str) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Stream samples from a single database."""
        conn = sqlite3.connect(db_path)
        try:
            for game_id, winner, total_moves in self._games.get(db_path, []):
                if game_id in self.skip_games:
                    continue
                positions, reason = _game_positions(conn, game_id, total_moves, self.config.sample_every_n_moves)
                if reason is not None:
                    (self.stored_positions_only if positions else self.unreadable_games)[game_id] = reason
                for _, state in positions:
                    for player, value in _labels(state, winner, self.config):
                        try:
                            features = extract_features_from_gamestate(state, player)
                        except (ValueError, RuntimeError, IndexError, KeyError):
                            continue
                        yield torch.from_numpy(features).float(), torch.tensor([value], dtype=torch.float32)
        finally:
            conn.close()


class PrioritizedExperienceSampler(Sampler):
    """Prioritized Experience Replay (PER) sampler for NNUE training.

    Samples training examples based on prediction error priority.
    Samples with higher errors are sampled more frequently.

    Uses proportional prioritization: P(i) = p_i^alpha / sum(p_j^alpha)
    With importance sampling weights: w_i = (N * P(i))^(-beta)

    Args:
        dataset_size: Number of samples in the dataset
        alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
        beta: Importance sampling correction (0 = no correction, 1 = full)
        beta_schedule: Whether to anneal beta during training
        epsilon: Small constant to ensure non-zero priority
        initial_priority: Initial priority for unseen samples
    """

    def __init__(
        self,
        dataset_size: int,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_schedule: bool = True,
        epsilon: float = 1e-6,
        initial_priority: float = 1.0,
    ):
        self.dataset_size = dataset_size
        self.alpha = alpha
        self.beta = beta
        self.beta_start = beta
        self.beta_schedule = beta_schedule
        self.epsilon = epsilon

        # Initialize priorities to initial_priority
        self.priorities = np.full(dataset_size, initial_priority, dtype=np.float64)

        # Track which samples have been seen
        self.seen = np.zeros(dataset_size, dtype=bool)

        # Current epoch for beta annealing
        self.epoch = 0
        self.total_epochs = 100

        logger.info(f"PER sampler initialized: {dataset_size} samples, alpha={alpha}, beta={beta}")

    def __len__(self) -> int:
        return self.dataset_size

    def __iter__(self) -> Iterator[int]:
        """Generate sample indices based on priority."""
        if self.dataset_size == 0:
            return iter([])

        # Compute sampling probabilities
        probs = self._compute_probabilities()

        # Sample indices
        indices = np.random.choice(
            self.dataset_size,
            size=self.dataset_size,
            replace=True,  # With replacement for prioritized sampling
            p=probs,
        )

        return iter(indices.tolist())

    def _compute_probabilities(self) -> np.ndarray:
        """Compute sampling probabilities from priorities."""
        if self.dataset_size == 0:
            return np.empty(0, dtype=np.float64)
        priorities_alpha = np.power(self.priorities + self.epsilon, self.alpha)
        total = float(priorities_alpha.sum())
        if not math.isfinite(total) or total <= 0.0:
            return np.full(self.dataset_size, 1.0 / self.dataset_size, dtype=np.float64)
        return priorities_alpha / total

    def update_priorities(self, indices: list[int], errors: np.ndarray) -> None:
        """Update priorities based on prediction errors.

        Args:
            indices: List of sample indices that were used
            errors: Corresponding prediction errors (|predicted - target|)
        """
        for idx, error in zip(indices, errors, strict=False):
            err_val = float(error)
            if not math.isfinite(err_val):
                continue
            self.priorities[idx] = abs(err_val) + self.epsilon
            self.seen[idx] = True

    def get_importance_weights(self, indices: list[int]) -> torch.Tensor:
        """Compute importance sampling weights for a batch.

        Args:
            indices: Batch sample indices

        Returns:
            Tensor of importance sampling weights
        """
        if len(indices) == 0 or self.dataset_size == 0:
            return torch.empty(0, dtype=torch.float32)

        # Current beta (annealed if scheduled)
        beta = self.beta
        if self.beta_schedule and self.total_epochs > 0:
            beta = min(1.0, self.beta_start + (1.0 - self.beta_start) * (self.epoch / self.total_epochs))

        probs = self._compute_probabilities()
        batch_probs = probs[indices]

        # w_i = (N * P(i))^(-beta)
        weights = np.power(self.dataset_size * batch_probs, -beta)

        # Normalize by max weight for stability
        max_weight = float(weights.max())
        if math.isfinite(max_weight) and max_weight > 0.0:
            weights = weights / max_weight

        return torch.from_numpy(weights).float()

    def set_epoch(self, epoch: int, total_epochs: int = 100) -> None:
        """Set current epoch for beta annealing."""
        self.epoch = epoch
        self.total_epochs = total_epochs

    def get_stats(self) -> dict[str, Any]:
        """Get sampler statistics."""
        current_beta = self.beta if not self.beta_schedule else min(
            1.0, self.beta_start + (1.0 - self.beta_start) * (self.epoch / max(1, self.total_epochs))
        )
        if self.dataset_size == 0:
            return {
                "mean_priority": 0.0,
                "max_priority": 0.0,
                "min_priority": 0.0,
                "std_priority": 0.0,
                "seen_ratio": 0.0,
                "current_beta": current_beta,
            }
        return {
            "mean_priority": float(self.priorities.mean()),
            "max_priority": float(self.priorities.max()),
            "min_priority": float(self.priorities.min()),
            "std_priority": float(self.priorities.std()),
            "seen_ratio": float(self.seen.sum() / self.dataset_size),
            "current_beta": current_beta,
        }


def generate_nnue_dataset(
    db_paths: list[str],
    output_path: str,
    config: NNUEDatasetConfig | None = None,
    max_samples: int | None = None,
) -> int:
    """Generate an NPZ dataset file for NNUE training.

    Args:
        db_paths: List of SQLite database paths
        output_path: Path for output NPZ file
        config: Dataset configuration
        max_samples: Maximum samples to extract

    Returns:
        Number of samples extracted
    """
    dataset = NNUESQLiteDataset(
        db_paths=db_paths,
        config=config,
        cache_path=output_path,
        max_samples=max_samples,
    )
    return len(dataset)


def count_available_samples(
    db_paths: list[str],
    config: NNUEDatasetConfig | None = None,
) -> dict[str, int]:
    """Count the positions available for training without loading them.

    Args:
        db_paths: List of SQLite database paths
        config: Dataset configuration

    Returns:
        Dict with counts per database and total
    """
    from app.training.training_exclusions import reserved_in_sources

    config = config or NNUEDatasetConfig()
    reserved = reserved_in_sources(db_paths)
    counts = {}
    total = 0

    for db_path in db_paths:
        if not os.path.exists(db_path):
            counts[db_path] = 0
            continue

        conn = None
        try:
            conn = sqlite3.connect(db_path)
            games = _training_games(conn, config, reserved_ids=reserved)
            every_n = config.sample_every_n_moves
            try:
                with_moves = {row[0] for row in conn.execute("SELECT DISTINCT game_id FROM game_moves")}
            except sqlite3.OperationalError:  # No such table
                with_moves = set()
            stored = dict(conn.execute(
                "SELECT game_id, COUNT(*) FROM game_state_snapshots WHERE move_number % ? = 0 GROUP BY game_id",
                (every_n,),
            ).fetchall())
            count = sum(
                math.ceil(total_moves / every_n) if game_id in with_moves else stored.get(game_id, 0)
                for game_id, _, total_moves in games
            )
            counts[db_path] = count
            total += count
        except (sqlite3.DatabaseError, sqlite3.OperationalError, TypeError) as e:
            logger.error(f"Error counting samples in {db_path}: {e}")
            counts[db_path] = 0
        finally:
            if conn is not None:
                conn.close()

    counts['total'] = total
    return counts


def extract_features_from_state(
    state_dict: dict[str, Any],
    board_type: str,
    num_players: int,
    current_player: int = 1,
) -> np.ndarray:
    """Extract NNUE features from a JSON state dictionary.

    This function converts a dictionary representation of a game state
    (as stored in holdout databases) into NNUE feature vectors.

    Args:
        state_dict: Dictionary representation of board state
        board_type: Board type string (e.g., "square8", "hexagonal")
        num_players: Number of players in the game
        current_player: Current player number (1-indexed)

    Returns:
        numpy array of NNUE features
    """
    from ..models import BoardType as BT

    # Parse board type (check hex8 before hexagonal since "hex8" contains "hex")
    board_type_lower = board_type.lower()
    if "hex8" in board_type_lower:
        bt = BT.HEX8
    elif "hex" in board_type_lower:
        bt = BT.HEXAGONAL
    elif "19" in board_type_lower:
        bt = BT.SQUARE19
    else:
        bt = BT.SQUARE8

    # Get feature dimension for this board
    feature_dim = get_feature_dim(bt)

    try:
        # Try to reconstruct a minimal GameState from the dict
        # The state_dict may be a full GameState or just board data
        if "board" in state_dict or "boardType" in state_dict:
            # Full game state format - use pydantic to parse
            from ..models import GameState
            game_state = GameState.model_validate(state_dict)
            return extract_features_from_gamestate(game_state, current_player)

        # Otherwise, try to extract from board-only format
        # This handles legacy formats where only board data is stored
        rings = state_dict.get("rings", state_dict.get("cells", {}))
        stacks = state_dict.get("stacks", {})
        state_dict.get("territories", state_dict.get("territory", {}))

        # Build feature vector manually for simple board formats
        # This is a simplified extraction for compatibility
        features = np.zeros(feature_dim, dtype=np.float32)
        player_count = max(1, int(num_players))
        half_dim = feature_dim // 2
        ring_stride = max(1, half_dim // max(player_count, 2))
        stack_avail = feature_dim - half_dim
        stack_stride = max(1, stack_avail // max(player_count, 2))

        # Encode ring positions
        for pos_key, ring_data in rings.items():
            if isinstance(ring_data, dict):
                owner = ring_data.get("owner", ring_data.get("player", 0))
            else:
                owner = ring_data if isinstance(ring_data, int) else 0

            if owner > 0:
                # Simple encoding: hash position to feature index within player slice
                pos_hash = hash(pos_key) % ring_stride
                # Rotate perspective to current player
                rotated_owner = ((owner - current_player) % player_count) + 1
                idx = pos_hash + (rotated_owner - 1) * ring_stride
                if 0 <= idx < feature_dim:
                    features[idx] = 1.0

        # Encode stack positions
        for pos_key, stack_data in stacks.items():
            if isinstance(stack_data, dict):
                owner = stack_data.get("owner", stack_data.get("player", 0))
                height = stack_data.get("height", stack_data.get("count", 1))
            elif isinstance(stack_data, list):
                owner = stack_data[0] if stack_data else 0
                height = len(stack_data)
            else:
                owner = stack_data if isinstance(stack_data, int) else 0
                height = 1

            if owner > 0:
                pos_hash = hash(pos_key) % stack_stride
                rotated_owner = ((owner - current_player) % player_count) + 1
                idx = half_dim + pos_hash + (rotated_owner - 1) * stack_stride
                if 0 <= idx < feature_dim:
                    features[idx] = height / 5.0

        return features

    except (ValueError, TypeError, KeyError, AttributeError) as e:
        logger.warning(f"Failed to extract features from state dict: {e}")
        return np.zeros(feature_dim, dtype=np.float32)
