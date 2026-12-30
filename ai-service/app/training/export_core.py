"""Core export utilities for training data generation.

This module consolidates common patterns across the 7+ export scripts:
- Value computation (rank-aware, binary, multiplayer)
- State encoding with history stacking
- NPZ dataset I/O operations
- Progress tracking

Usage:
    from app.training.export_core import (
        compute_value,  # Simple (winner, perspective) → float
        value_from_final_winner,  # GameState-based
        value_from_final_ranking,  # Rank-aware for multiplayer
        compute_multi_player_values,
        resolve_multiplayer_outcome,  # Keep-or-skip rule for 3p/4p replays
        encode_state_with_history,
        NPZDatasetWriter,
    )
"""

from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from app.rules.final_ranking import final_ranking
from app.utils.numpy_utils import safe_load_npz

if TYPE_CHECKING:
    from app.models.core import GameState

logger = logging.getLogger(__name__)


# =============================================================================
# Value Computation Functions
# =============================================================================


def compute_value(winner: int | None, perspective: int) -> float:
    """Compute scalar value from winner and perspective player.

    This is the fundamental value computation used across all export scripts.
    For GameState-based computation, use value_from_final_winner instead.

    Args:
        winner: Player number who won (1-indexed), 0 for draw, None for incomplete
        perspective: Player number (1-indexed) to compute value for

    Returns:
        +1.0 if perspective player won, -1.0 if lost, 0.0 if draw/incomplete
    """
    if winner is None or winner == 0:
        return 0.0
    if winner == perspective:
        return 1.0
    return -1.0


def value_from_final_winner(final_state: GameState, perspective: int) -> float:
    """Map final winner to a scalar value from the perspective of `perspective`.

    This is a convenience wrapper around compute_value() that extracts
    the winner from a GameState. For 2-player games.
    For multiplayer support, use value_from_final_ranking.

    Args:
        final_state: The completed game state with a winner attribute
        perspective: Player number (1-indexed) to compute value for

    Returns:
        +1.0 if perspective player won, -1.0 if lost, 0.0 if no winner
    """
    winner = getattr(final_state, "winner", None)
    return compute_value(winner, perspective)


def final_places(final_state: GameState) -> dict[int, int]:
    """Place of every seat in a decided game, 1 = winner, ties shared (1, 2, 2, 4).

    Follows the written ranking (RR-CANON-R175 to R179). Without a winner there
    is none, so eliminated rings and then territory decide.
    """
    ranking = final_ranking(final_state)
    if ranking is not None:
        return ranking.ranks
    keys = {
        p.player_number: (
            p.player_number == final_state.winner,
            p.eliminated_rings,
            p.territory_spaces,
        )
        for p in final_state.players
    }
    return {seat: 1 + sum(k > key for k in keys.values()) for seat, key in keys.items()}


def _rank_values_by_player(final_state: GameState, num_players: int) -> dict[int, float]:
    """Map every seat to a rank value in [-1, +1] for a decided game.

    Players who share a place get the average of the places they span, so seat
    order never decides a tie. Players missing from ``final_state.players`` were
    eliminated and get last place (-1.0).
    """
    if num_players == 2:
        return {seat: compute_value(final_state.winner, seat) for seat in (1, 2)}
    places = final_places(final_state)
    values = dict.fromkeys(range(1, num_players + 1), -1.0)
    for seat, place in places.items():
        average = place + (sum(other == place for other in places.values()) - 1) / 2.0
        values[seat] = 1.0 - 2.0 * (average - 1.0) / (num_players - 1)
    return values


def value_from_final_ranking(
    final_state: GameState,
    perspective: int,
    num_players: int,
) -> float:
    """Compute rank-aware value from final game state.

    Maps final ranking to a scalar value in [-1, +1] using linear interpolation:
      - 1st place: +1
      - Last place: -1
      - Intermediate positions: linearly interpolated

    Formula: value = 1 - 2 * (rank - 1) / (num_players - 1)
      - 2-player: 1st=+1, 2nd=-1
      - 3-player: 1st=+1, 2nd=0, 3rd=-1
      - 4-player: 1st=+1, 2nd=+0.333, 3rd=-0.333, 4th=-1

    Places follow RR-CANON-R175 to R179 (see ``final_places``). Players who share
    a place get the average of the places they span.

    IMPORTANT: Handles eliminated players correctly - if the perspective player
    is not in final_state.players, they were eliminated and get worst rank (-1.0).

    Args:
        final_state: The completed game state
        perspective: Player number (1-indexed) to compute value for
        num_players: Total number of players in the game

    Returns:
        Value in [-1, +1] representing expected outcome for this player
    """
    winner = getattr(final_state, "winner", None)

    # Handle incomplete games or draws
    if winner is None or winner == 0 or not final_state.players:
        return 0.0

    # For 2-player games, use simple winner/loser logic
    if num_players == 2:
        if winner == perspective:
            return 1.0
        return -1.0

    if num_players <= 1:
        return 0.0

    return float(_rank_values_by_player(final_state, num_players).get(perspective, -1.0))


def compute_multi_player_values(
    final_state: GameState,
    num_players: int,
    max_players: int = 4,
) -> list[float]:
    """Compute value vector for all player positions.

    This is used with RingRiftCNN_MultiPlayer which outputs values for all
    players simultaneously instead of just the current player's perspective.

    IMPORTANT: This iterates over ALL expected players (1 to num_players), not
    just those remaining in final_state.players. Eliminated players are assigned
    the worst rank (last place = -1.0 value).

    Args:
        final_state: The completed game state
        num_players: Number of players in the game (2, 3, or 4)
        max_players: Maximum players the model supports (default: 4)

    Returns:
        List of values of length max_players, where:
        - Players 1 to num_players have values in [-1, +1]
        - Inactive slots (num_players+1 to max_players) are filled with 0.0

    Examples:
        >>> # 2-player game where P1 wins
        >>> values = compute_multi_player_values(state, num_players=2)
        >>> # values = [1.0, -1.0, 0.0, 0.0]

        >>> # 3-player game where P3 wins, P2 eliminated mid-game
        >>> values = compute_multi_player_values(state, num_players=3)
        >>> # values = [-1.0, -1.0, 1.0, 0.0]  (P1=loser, P2=eliminated, P3=winner)
    """
    # Initialize with zeros for inactive slots
    values = [0.0] * max_players

    winner = getattr(final_state, "winner", None)

    # Handle incomplete games or draws
    if winner is None or winner == 0 or not final_state.players:
        return values

    if num_players <= 1:
        return values

    # Rank ALL expected players, not just active ones
    for player_num, value in _rank_values_by_player(final_state, num_players).items():
        if 1 <= player_num <= min(num_players, max_players):
            values[player_num - 1] = float(value)

    return values


def _policy_weight(raw: object) -> float:
    """Reject corrupt JSON weights before filtering zeroes or unmapped actions."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("Expected a numeric policy weight")
    try:
        weight = float(raw)
    except OverflowError as exc:
        raise ValueError("Policy weight exceeds float range") from exc
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Expected a finite, nonnegative policy weight")
    return weight


def positive_policy_weights(policy: object) -> list[tuple[str, float]]:
    """Validate the whole distribution before sampling or mapping its actions."""
    if not isinstance(policy, dict):
        raise ValueError("Expected a policy object")
    positive = []
    for key, raw in policy.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Expected a nonempty policy key")
        weight = _policy_weight(raw)
        if weight > 0:
            positive.append((key, weight))
    if not positive:
        raise ValueError("Policy has no positive weight")
    return positive


def merge_policy_targets(
    indices: list[int], values: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Combine overlapping policy slots and normalize before narrowing to float32."""
    merged: dict[int, float] = {}
    for index, value in zip(indices, values, strict=True):
        slot = int(index)
        merged[slot] = merged.get(slot, 0.0) + _policy_weight(value)
    total = sum(merged.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Expected a positive finite policy total")
    probabilities = np.fromiter((v / total for v in merged.values()), dtype=np.float32, count=len(merged))
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not math.isclose(float(probabilities.sum(dtype=np.float64)), 1.0, abs_tol=1e-6)
    ):
        raise ValueError("Invalid normalized policy after float32 conversion")
    return np.fromiter(merged, dtype=np.int32, count=len(merged)), probabilities


def finish_if_last_with_rings(state: GameState, seat: int | None) -> GameState | None:
    """The finished game if only ``seat`` has rings left, else None.

    Older records end at that point. That player now needs three more rounds
    first (R172), so the replay itself is still active there.
    """
    from app.models import GamePhase, GameStatus
    from app.rules.core import count_rings_in_play_for_player

    # A pending move or capture can still change the result.
    if state.game_status != GameStatus.ACTIVE or state.current_phase not in (
        GamePhase.LINE_PROCESSING, GamePhase.TERRITORY_PROCESSING, GamePhase.RING_PLACEMENT,
    ):
        return None
    with_rings = [
        p.player_number for p in state.players if count_rings_in_play_for_player(state, p.player_number) > 0
    ]
    if with_rings != [seat]:
        return None
    return state.model_copy(update={"game_status": GameStatus.COMPLETED, "winner": seat})


def _finish_turn_if_won(state: GameState, seat: int) -> GameState | None:
    """The finished game if ``seat`` has won with only end-of-turn steps left, else None."""
    from app.game_engine import GameEngine
    from app.models import GamePhase

    # A pending move or capture can still change the result.
    if state.current_phase not in (GamePhase.LINE_PROCESSING, GamePhase.TERRITORY_PROCESSING):
        return None

    finished = state.model_copy(deep=True)
    try:
        GameEngine._check_victory(finished)
    except ValueError:  # a stalemate tie the engine cannot break
        return None
    return finished if finished.winner == seat else None


def resolve_multiplayer_outcome(
    state: GameState,
    stored_winner: int | None,
    num_players: int,
    *,
    stopped_by: str | None = None,
) -> tuple[GameState | None, str | None]:
    """Decide whether a replayed 3p/4p game has a result that can label samples.

    Losing seats are ranked from the final position, so a stored winner alone is
    not enough: a replay that stops early ranks the losers from the wrong
    position. A game is kept when

    - the replay reached the end of the game: its own winner is used, even if an
      older ruleset stored another one; or
    - every move replayed and the stored winner has already won, with only the
      end of the turn missing. Older records declared the win before the turn's
      last mandatory payment or "nothing to do" step.

    Args:
        state: State after the last move that was replayed
        stored_winner: Winner from the game record, if any
        num_players: Number of seats in the game
        stopped_by: Why the replay stopped before the last recorded move
            (e.g. "illegal_move"), or None if every move was replayed

    Returns:
        (state with its winner set, None) to keep the game, or (None, reason).
    """
    from app.models import GameStatus

    seats = range(1, num_players + 1)
    if stored_winner is not None and stored_winner not in seats:
        return None, "invalid_winner"
    if state.game_status == GameStatus.COMPLETED and state.winner in seats:
        return state, None
    if stopped_by is not None:
        return None, stopped_by
    if stored_winner is not None and state.game_status == GameStatus.ACTIVE:
        finished = finish_if_last_with_rings(state, stored_winner) or _finish_turn_if_won(state, stored_winner)
        if finished is not None:
            return finished, None
    return None, "undecided"


# =============================================================================
# State Encoding Functions
# =============================================================================


def encode_state_with_history(
    encoder: Any,
    state: GameState,
    history_frames: list[np.ndarray],
    history_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a GameState + history into (stacked_features, globals_vec).

    This mirrors the stacking logic in NeuralNetAI.evaluate_batch /
    encode_state_for_model: current features followed by up to history_length
    previous feature frames, newest-first, padded with zeros as needed.

    For hex boards with attached _hex_encoder, uses the specialized encoder
    (HexStateEncoder or HexStateEncoderV3) for proper channel count.

    Args:
        encoder: NeuralNetAI instance or similar with _extract_features method
        state: Current game state to encode
        history_frames: List of previous feature frames (oldest first)
        history_length: Number of history frames to include

    Returns:
        Tuple of (stacked_features, globals_vec) as float32 arrays
    """
    if (
        isinstance(history_length, bool)
        or not isinstance(history_length, int)
        or history_length < 0
    ):
        raise ValueError(
            f"history_length must be a non-negative integer, got {history_length!r}"
        )

    # Check if we have a specialized hex encoder attached
    hex_encoder = getattr(encoder, "_hex_encoder", None)
    if hex_encoder is not None:
        # Use the hex-specific encoder
        features, globals_vec = hex_encoder.encode_state(state)
    else:
        # Use the internal feature extractor; this is stable tooling code.
        features, globals_vec = encoder._extract_features(state)

    hist = history_frames[::-1][:history_length]
    while len(hist) < history_length:
        hist.append(np.zeros_like(features))

    stacked = np.concatenate([features, *hist], axis=0)
    return stacked.astype(np.float32), globals_vec.astype(np.float32)


# =============================================================================
# NPZ Dataset I/O
# =============================================================================


def validate_sample_counts(
    features: np.ndarray,
    arrays: dict[str, np.ndarray],
    optional_arrays: dict[str, np.ndarray | None] | None = None,
) -> int:
    """Check row alignment before combining positions, labels or metadata."""

    def rows(name: str, array: np.ndarray) -> int:
        try:
            return len(array)
        except TypeError as exc:
            raise ValueError(f"Sample count mismatch: {name} has no sample axis") from exc

    expected = rows("features", features)
    mismatches = []
    checks = dict(arrays)
    if optional_arrays:
        checks.update({key: array for key, array in optional_arrays.items() if array is not None})
    for name, array in checks.items():
        count = rows(name, array)
        if count != expected:
            mismatches.append(f"{name}={count}")
    if mismatches:
        raise ValueError(f"Sample count mismatch: features={expected}, " + ", ".join(mismatches))
    return expected


class NPZDatasetWriter:
    """Unified NPZ dataset writer with consistent metadata handling.

    Provides a single interface for:
    - Writing new datasets
    - Appending to existing datasets
    - Loading existing datasets
    - Managing dataset metadata

    The output format is compatible with all training scripts.
    """

    # Standard array names in NPZ files
    STANDARD_ARRAYS = [
        "features",
        "globals",
        "values",
        "policy_indices",
        "policy_values",
    ]

    # Optional arrays that may be present
    OPTIONAL_ARRAYS = [
        "values_mp",
        "num_players",
        "move_numbers",
        "total_game_moves",
        "phases",
        "victory_types",
    ]

    # Standard metadata fields
    METADATA_FIELDS = [
        "board_type",
        "board_size",
        "history_length",
        "feature_version",
        "policy_encoding",
        "encoding_version",
        "hex_validity_checked",
        "encoder_version",
        "in_channels",
    ]

    @staticmethod
    def _validate_sample_counts(
        features: np.ndarray,
        globals_: np.ndarray,
        values: np.ndarray,
        policy_indices: np.ndarray,
        policy_values: np.ndarray,
        optional_arrays: dict[str, np.ndarray | None] | None = None,
    ) -> int:
        """Validate that all sample-indexed arrays share the same leading dimension."""
        return validate_sample_counts(
            features,
            {
                "globals": globals_,
                "values": values,
                "policy_indices": policy_indices,
                "policy_values": policy_values,
            },
            optional_arrays,
        )

    @staticmethod
    def save(
        output_path: str | Path,
        features: np.ndarray,
        globals_: np.ndarray,
        values: np.ndarray,
        policy_indices: np.ndarray,
        policy_values: np.ndarray,
        *,
        board_type: str,
        board_size: int,
        history_length: int = 3,
        feature_version: int = 2,
        policy_encoding: str = "legacy_max_n",
        encoding_version: str = "2025.12",
        hex_validity_checked: bool = True,
        encoder_version: str = "v2",
        in_channels: int | None = None,
        values_mp: np.ndarray | None = None,
        num_players: np.ndarray | None = None,
        move_numbers: np.ndarray | None = None,
        total_game_moves: np.ndarray | None = None,
        phases: np.ndarray | None = None,
        victory_types: np.ndarray | None = None,
        archive_existing: bool = True,
    ) -> None:
        """Save a training dataset to NPZ format.

        Args:
            output_path: Destination file path
            features: Feature arrays, shape (N, C, H, W)
            globals_: Global feature vectors, shape (N, G)
            values: Value targets, shape (N,)
            policy_indices: Policy target indices
            policy_values: Policy target values
            board_type: Board type string (e.g., "square8")
            board_size: Board size (e.g., 8, 19, 25)
            history_length: Number of history frames
            feature_version: Feature encoding version
            policy_encoding: Policy encoding type
            encoding_version: Encoding version string (e.g., "2025.12")
            hex_validity_checked: Whether hex cell validity was enforced
            encoder_version: Encoder version ("v2" or "v3") for model selection
            in_channels: Actual input channel count (inferred from features if None)
            values_mp: Multi-player values (optional)
            num_players: Number of players per sample (optional)
            move_numbers: Move number within game (optional)
            total_game_moves: Total moves in source game (optional)
            phases: Game phase strings (optional)
            victory_types: Victory type strings (optional)
            archive_existing: If True, archive existing file before overwriting
        """
        NPZDatasetWriter._validate_sample_counts(
            features,
            globals_,
            values,
            policy_indices,
            policy_values,
            optional_arrays={
                "values_mp": values_mp,
                "num_players": num_players,
                "move_numbers": move_numbers,
                "total_game_moves": total_game_moves,
                "phases": phases,
                "victory_types": victory_types,
            },
        )

        output_path = Path(output_path)
        os.makedirs(output_path.parent, exist_ok=True)

        # Archive existing file if present (collision-safe for same-second writes)
        if archive_existing and output_path.exists():
            ts = time.strftime("%Y%m%d_%H%M%S")
            archive_path = output_path.with_suffix(f".archived_{ts}.npz")
            counter = 1
            while archive_path.exists():
                archive_path = output_path.with_suffix(f".archived_{ts}_{counter}.npz")
                counter += 1
            try:
                output_path.rename(archive_path)
                logger.info(f"Archived existing file to {archive_path}")
            except OSError as e:
                logger.warning(f"Failed to archive existing file: {e}")

        # Build save arguments
        save_kwargs: dict[str, Any] = {
            "features": features.astype(np.float32),
            "globals": globals_.astype(np.float32),
            "values": values.astype(np.float32),
            "policy_indices": policy_indices,
            "policy_values": policy_values,
            # Metadata
            "board_type": np.asarray(board_type),
            "board_size": np.asarray(int(board_size)),
            "history_length": np.asarray(int(history_length)),
            "feature_version": np.asarray(int(feature_version)),
            "policy_encoding": np.asarray(policy_encoding),
            # Encoding validation metadata (Dec 2025)
            "encoding_version": np.asarray(encoding_version),
            "hex_validity_checked": np.asarray(hex_validity_checked),
            # Encoder version and channel count (Dec 2025 - permanent fix for V3 confusion)
            "encoder_version": np.asarray(encoder_version),
            "in_channels": np.asarray(in_channels if in_channels is not None else features.shape[1]),
        }

        # Add optional arrays
        if values_mp is not None:
            save_kwargs["values_mp"] = values_mp.astype(np.float32)
        if num_players is not None:
            save_kwargs["num_players"] = num_players.astype(np.int32)
        if move_numbers is not None:
            save_kwargs["move_numbers"] = move_numbers.astype(np.int32)
        if total_game_moves is not None:
            save_kwargs["total_game_moves"] = total_game_moves.astype(np.int32)
        if phases is not None:
            save_kwargs["phases"] = phases
        if victory_types is not None:
            save_kwargs["victory_types"] = victory_types

        # Feb 28, 2026: Atomic write — temp file + rename to prevent corruption
        # when concurrent processes write to the same output path.
        import tempfile as _tempfile
        _fd, _tmp = _tempfile.mkstemp(suffix=".npz", dir=str(Path(output_path).parent))
        os.close(_fd)
        try:
            np.savez_compressed(_tmp, **save_kwargs)
            os.replace(_tmp, str(output_path))
        except BaseException:
            if os.path.exists(_tmp):
                os.unlink(_tmp)
            raise
        logger.info(f"Saved {len(values)} samples to {output_path}")

    @staticmethod
    def append(
        output_path: str | Path,
        features: np.ndarray,
        globals_: np.ndarray,
        values: np.ndarray,
        policy_indices: np.ndarray,
        policy_values: np.ndarray,
        *,
        values_mp: np.ndarray | None = None,
        num_players: np.ndarray | None = None,
        victory_types: np.ndarray | None = None,
    ) -> int:
        """Append samples to an existing NPZ dataset.

        Args:
            output_path: Path to existing NPZ file
            features: New feature arrays to append
            globals_: New global feature vectors to append
            values: New value targets to append
            policy_indices: New policy indices to append
            policy_values: New policy values to append
            values_mp: New multi-player values to append (optional)
            num_players: New num_players array to append (optional)
            victory_types: New victory types to append (optional)

        Returns:
            Total sample count after appending

        Raises:
            FileNotFoundError: If output_path doesn't exist
        """
        NPZDatasetWriter._validate_sample_counts(
            features,
            globals_,
            values,
            policy_indices,
            policy_values,
            optional_arrays={
                "values_mp": values_mp,
                "num_players": num_players,
                "victory_types": victory_types,
            },
        )

        output_path = Path(output_path)
        if not output_path.exists():
            raise FileNotFoundError(f"Cannot append to non-existent file: {output_path}")

        with safe_load_npz(str(output_path)) as data:
            # Load existing arrays
            existing_features = data["features"]
            existing_globals = data["globals"]
            existing_values = data["values"]
            existing_policy_indices = data["policy_indices"]
            existing_policy_values = data["policy_values"]

            # Concatenate
            new_features = np.concatenate([existing_features, features], axis=0)
            new_globals = np.concatenate([existing_globals, globals_], axis=0)
            new_values = np.concatenate([existing_values, values], axis=0)
            new_policy_indices = np.concatenate([existing_policy_indices, policy_indices], axis=0)
            new_policy_values = np.concatenate([existing_policy_values, policy_values], axis=0)

            # Preserve metadata
            save_kwargs: dict[str, Any] = {
                "features": new_features.astype(np.float32),
                "globals": new_globals.astype(np.float32),
                "values": new_values.astype(np.float32),
                "policy_indices": new_policy_indices,
                "policy_values": new_policy_values,
            }

            # Copy metadata fields
            for field in NPZDatasetWriter.METADATA_FIELDS:
                if field in data:
                    save_kwargs[field] = data[field]

            # Handle optional arrays
            has_mp = "values_mp" in data and "num_players" in data
            if has_mp and values_mp is not None and num_players is not None:
                save_kwargs["values_mp"] = np.concatenate([data["values_mp"], values_mp], axis=0)
                save_kwargs["num_players"] = np.concatenate([data["num_players"], num_players], axis=0)

            if "victory_types" in data and victory_types is not None:
                save_kwargs["victory_types"] = np.concatenate([data["victory_types"], victory_types], axis=0)

        # Feb 28, 2026: Atomic write for append too
        import tempfile as _tempfile
        _fd, _tmp = _tempfile.mkstemp(suffix=".npz", dir=str(Path(output_path).parent))
        os.close(_fd)
        try:
            np.savez_compressed(_tmp, **save_kwargs)
            os.replace(_tmp, str(output_path))
        except BaseException:
            if os.path.exists(_tmp):
                os.unlink(_tmp)
            raise
        return len(new_values)

    @staticmethod
    def load(
        path: str | Path,
    ) -> dict[str, np.ndarray]:
        """Load an NPZ dataset.

        Args:
            path: Path to NPZ file

        Returns:
            Dictionary containing all arrays from the file
        """
        path = Path(path)
        with safe_load_npz(str(path)) as data:
            return {key: data[key] for key in data.files}

    @staticmethod
    def get_sample_count(path: str | Path) -> int:
        """Get the number of samples in an NPZ dataset.

        Args:
            path: Path to NPZ file

        Returns:
            Number of samples in the dataset
        """
        path = Path(path)
        with safe_load_npz(str(path)) as data:
            if "values" in data:
                return len(data["values"])
            if "features" in data:
                return len(data["features"])
            return 0


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    "NPZDatasetWriter",
    "compute_multi_player_values",
    "compute_value",
    "encode_state_with_history",
    "merge_policy_targets",
    "resolve_multiplayer_outcome",
    "validate_sample_counts",
    "value_from_final_ranking",
    "value_from_final_winner",
]
