"""Model Preservation Service - Prevents deletion of high-Elo checkpoints.

January 2026: Closes the gap where checkpoint cleanup deletes models that have
earned high Elo ratings but haven't been promoted yet.

Problem: Training checkpoints with high Elo are being deleted by cleanup routines
that only consider validation loss, not Elo performance. This loses models that
should be promoted to "best" status.

Solution: Before deleting any checkpoint, check if it has significant Elo ratings
in the database. If so, preserve it to a dedicated directory.

Preservation Threshold Logic:
- Uses RELATIVE thresholds based on existing model distribution
- If >10 models in top decile (top 10%), preserves models in the top decile
- If <20 models exist, preserves models in top half (50%)
- Otherwise, preserves models in top quartile (top 25%)
- Falls back to 800 Elo if <3 models exist for comparison

This adaptive approach ensures:
- Early training: preserves relatively best models even at lower absolute Elo
- Mature training: threshold rises naturally with population quality
- Different configs: each board/player config has its own threshold

Usage:
    from app.training.model_preservation import (
        ModelPreservationService,
        get_preservation_service,
    )

    # Check before deleting
    service = get_preservation_service()
    if service.should_preserve(checkpoint_path, "hex8", 2):
        service.preserve_checkpoint(checkpoint_path, "hex8", 2)
    else:
        checkpoint_path.unlink()

    # Get current threshold for monitoring
    info = service.get_current_threshold("hex8", 2)
    print(f"Threshold: {info['elo_threshold']}, using {info['percentile_used']}")
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SAFE_BOARD_TYPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a finite real number (excluding bool)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_board_type(board_type: str) -> str:
    """Validate board_type as a safe path component without traversal characters."""
    if not isinstance(board_type, str) or not _SAFE_BOARD_TYPE_RE.match(board_type):
        raise ValueError(
            f"board_type must be a safe identifier (alphanumeric/underscore/hyphen), got {board_type!r}"
        )
    return board_type

# Lazy imports to avoid circular dependencies
_elo_service = None


def _get_elo_service():
    """Lazy import of EloService to avoid circular dependency."""
    global _elo_service
    if _elo_service is None:
        try:
            from app.training.elo_service import get_elo_service
            _elo_service = get_elo_service()
        except ImportError:
            logger.warning("EloService not available, preservation disabled")
            return None
    return _elo_service


@dataclass
class PreservationConfig:
    """Configuration for model preservation.

    Attributes:
        use_relative_threshold: If True, use percentile-based threshold instead of fixed Elo.
        top_decile_min_count: Minimum models in top decile to use decile threshold.
            If fewer than this, falls back to quartile threshold.
        min_games_for_preservation: Minimum games played for reliable Elo estimate.
        preservation_dir: Directory to store preserved models.
        max_preserved_per_config: Maximum preserved models per board/player config.
            Oldest (by preservation time) are removed when limit exceeded.
        enabled: Whether preservation is active. Set to False to disable.
        fallback_min_elo: Fallback Elo threshold when no existing models to compare against.
    """
    use_relative_threshold: bool = True
    top_decile_min_count: int = 10  # If >10 in top decile, use decile; else use quartile
    min_games_for_preservation: int = 50
    preservation_dir: Path = field(default_factory=lambda: Path("models/preserved"))
    max_preserved_per_config: int = 25
    enabled: bool = True
    fallback_min_elo: float = 800.0  # Only used when <3 models exist for comparison

    def __post_init__(self) -> None:
        if isinstance(self.top_decile_min_count, bool) or self.top_decile_min_count <= 0:
            raise ValueError(
                f"top_decile_min_count must be > 0, got {self.top_decile_min_count!r}"
            )
        if isinstance(self.min_games_for_preservation, bool) or self.min_games_for_preservation < 0:
            raise ValueError(
                f"min_games_for_preservation must be >= 0, got {self.min_games_for_preservation!r}"
            )
        if isinstance(self.max_preserved_per_config, bool) or self.max_preserved_per_config <= 0:
            raise ValueError(
                f"max_preserved_per_config must be > 0, got {self.max_preserved_per_config!r}"
            )
        if not _is_finite_number(self.fallback_min_elo):
            raise ValueError(
                f"fallback_min_elo must be finite, got {self.fallback_min_elo!r}"
            )


@dataclass
class PreservedModel:
    """Record of a preserved model."""
    original_path: str
    preserved_path: str
    board_type: str
    num_players: int
    content_hash: str
    elo_rating: float
    games_played: int
    preserved_at: float
    participant_id: str | None = None


class ModelPreservationService:
    """Service to prevent deletion of high-Elo models.

    Before checkpoint cleanup deletes a model, this service checks if the model
    has earned significant Elo ratings. If so, it preserves the model to a
    dedicated directory.

    The service uses content hash (SHA256) to identify models in the Elo database,
    matching the identity tracking in EloService.
    """

    _instance: ModelPreservationService | None = None
    _singleton_lock = threading.Lock()

    def __init__(self, config: PreservationConfig | None = None):
        self.config = config or PreservationConfig()
        self._lock = threading.RLock()
        self._preserved_models: list[PreservedModel] = []
        self._preservation_dir = Path(self.config.preservation_dir)

        if self.config.enabled:
            self._preservation_dir.mkdir(parents=True, exist_ok=True)
            self._load_preserved_registry()

    @classmethod
    def get_instance(cls, config: PreservationConfig | None = None) -> ModelPreservationService:
        """Get singleton instance."""
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = cls(config)
            return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton (for testing)."""
        with cls._singleton_lock:
            cls._instance = None

    def _load_preserved_registry(self) -> None:
        """Load registry of preserved models from disk."""
        registry_path = self._preservation_dir / "registry.json"
        if not registry_path.exists():
            return

        try:
            with open(registry_path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                logger.warning("Preservation registry root is not a JSON object; ignoring")
                self._preserved_models = []
                return

            entries = data.get("preserved", [])
            if not isinstance(entries, list):
                logger.warning("Preservation registry 'preserved' field is not a list; ignoring")
                self._preserved_models = []
                return

            loaded: list[PreservedModel] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    logger.warning("Skipping non-dict entry in preservation registry")
                    continue
                try:
                    loaded.append(PreservedModel(**entry))
                except (TypeError, ValueError, KeyError) as entry_err:
                    logger.warning(f"Skipping malformed preservation registry entry: {entry_err}")
            self._preserved_models = loaded
        except (json.JSONDecodeError, OSError, TypeError, ValueError, KeyError, AttributeError) as e:
            logger.warning(f"Could not load preservation registry: {e}")

    def _save_preserved_registry(self) -> None:
        """Save registry of preserved models to disk atomically."""
        registry_path = self._preservation_dir / "registry.json"
        self._preservation_dir.mkdir(parents=True, exist_ok=True)
        data = {
            "preserved": [
                {
                    "original_path": m.original_path,
                    "preserved_path": m.preserved_path,
                    "board_type": m.board_type,
                    "num_players": m.num_players,
                    "content_hash": m.content_hash,
                    "elo_rating": float(m.elo_rating) if _is_finite_number(m.elo_rating) else 0.0,
                    "games_played": m.games_played,
                    "preserved_at": m.preserved_at,
                    "participant_id": m.participant_id,
                }
                for m in self._preserved_models
            ]
        }
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._preservation_dir),
            prefix=".registry.json.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, registry_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _compute_model_hash(self, model_path: Path) -> str | None:
        """Compute SHA256 hash of model file content.

        Uses the same algorithm as EloService for identity matching.
        """
        if not model_path.is_file():
            return None

        try:
            sha256 = hashlib.sha256()
            with open(model_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha256.update(chunk)
            return sha256.hexdigest()
        except OSError as e:
            logger.warning(f"Could not compute hash for {model_path}: {e}")
            return None

    def _get_elo_for_hash(
        self,
        content_hash: str,
        board_type: str,
        num_players: int,
    ) -> tuple[float | None, int, str | None]:
        """Look up Elo rating for a model by its content hash.

        Returns:
            Tuple of (elo_rating, games_played, participant_id) or (None, 0, None)
        """
        elo_service = _get_elo_service()
        if elo_service is None:
            return None, 0, None

        # Use EloService's hash-based identity lookup
        try:
            # Find participant ID by hash
            participant_id = elo_service._find_participant_by_hash(content_hash)
            if participant_id is None:
                return None, 0, None

            # Get rating for this participant
            rating = elo_service.get_rating(participant_id, board_type, num_players)
            if rating is None:
                return None, 0, participant_id

            return rating.rating, rating.games_played, participant_id
        except (
            RuntimeError,
            OSError,
            sqlite3.Error,
            AttributeError,
            ValueError,
            TypeError,
            KeyError,
        ) as e:
            logger.warning(f"Error looking up Elo for hash {content_hash[:16]}...: {e}")
            return None, 0, None

    def _get_preservation_threshold(
        self,
        board_type: str,
        num_players: int,
    ) -> float:
        """Compute the Elo threshold for preservation based on existing model distribution.

        Feb 2026: Simplified to always use 50th percentile (top half) for
        consistent top-50% model protection across all population sizes.

        Returns:
            Elo threshold for preservation, or fallback_min_elo if no models exist
        """
        if not self.config.use_relative_threshold:
            return self.config.fallback_min_elo

        elo_service = _get_elo_service()
        if elo_service is None:
            return self.config.fallback_min_elo

        try:
            # Get all ratings for this config
            conn = elo_service._get_connection()
            cursor = conn.execute("""
                SELECT rating FROM elo_ratings
                WHERE board_type = ? AND num_players = ?
                AND games_played >= ?
                ORDER BY rating DESC
            """, (board_type, num_players, self.config.min_games_for_preservation))

            ratings = [
                float(row[0])
                for row in cursor.fetchall()
                if row and _is_finite_number(row[0])
            ]

            if len(ratings) < 3:
                logger.debug(
                    f"Only {len(ratings)} models with sufficient games for {board_type}_{num_players}p, "
                    f"using fallback threshold {self.config.fallback_min_elo}"
                )
                return self.config.fallback_min_elo

            ratings.sort(reverse=True)
            # Always use 50th percentile (top half) for top-50% protection
            half_idx = max(0, len(ratings) // 2)
            threshold = ratings[half_idx] if half_idx < len(ratings) else ratings[0]

            logger.debug(
                f"Preservation threshold for {board_type}_{num_players}p: "
                f"{threshold:.0f} (50th percentile, {len(ratings)} models)"
            )
            return threshold

        except (
            RuntimeError,
            OSError,
            sqlite3.Error,
            AttributeError,
            ValueError,
            TypeError,
            KeyError,
        ) as e:
            logger.warning(f"Error computing preservation threshold: {e}")
            return self.config.fallback_min_elo

    def should_preserve(
        self,
        checkpoint_path: Path,
        board_type: str,
        num_players: int,
    ) -> bool:
        """Check if checkpoint should be preserved based on Elo rating.

        Uses 50th-percentile relative threshold based on the distribution of existing models.

        Args:
            checkpoint_path: Path to the checkpoint file
            board_type: Board type (e.g., "hex8", "square8")
            num_players: Number of players (2, 3, or 4)

        Returns:
            True if checkpoint has high enough Elo and should be preserved
        """
        if not self.config.enabled:
            return False

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            return False

        # Compute content hash
        content_hash = self._compute_model_hash(checkpoint_path)
        if content_hash is None:
            return False

        # Check if already preserved for this config (and preserved file still exists)
        with self._lock:
            for m in self._preserved_models:
                if (
                    m.content_hash == content_hash
                    and m.board_type == board_type
                    and m.num_players == num_players
                    and Path(m.preserved_path).is_file()
                ):
                    logger.debug(f"Model already preserved: {checkpoint_path.name}")
                    return False

        # Look up Elo rating
        elo_rating, games_played, _ = self._get_elo_for_hash(
            content_hash, board_type, num_players
        )

        if not _is_finite_number(elo_rating):
            return False

        # Check minimum games threshold first
        if games_played < self.config.min_games_for_preservation:
            logger.debug(
                f"Games {games_played} below threshold {self.config.min_games_for_preservation} "
                f"for {checkpoint_path.name}"
            )
            return False

        # Compute relative Elo threshold based on existing model distribution
        elo_threshold = self._get_preservation_threshold(board_type, num_players)

        if float(elo_rating) < elo_threshold:
            logger.debug(
                f"Elo {elo_rating:.0f} below relative threshold {elo_threshold:.0f} "
                f"for {checkpoint_path.name}"
            )
            return False

        # A lower-ranked copy would be evicted before preserve_checkpoint
        # returns. A tie still qualifies because the newer copy wins.
        with self._lock:
            higher_rated = sum(
                1 for m in self._archived_for_config(board_type, num_players)
                if _is_finite_number(m.elo_rating) and float(m.elo_rating) > float(elo_rating)
            )
            if higher_rated >= self.config.max_preserved_per_config:
                return False

        logger.info(
            f"Model qualifies for preservation: {checkpoint_path.name} "
            f"(Elo={elo_rating:.0f} >= threshold {elo_threshold:.0f}, games={games_played})"
        )
        return True

    def preserve_checkpoint(
        self,
        checkpoint_path: Path,
        board_type: str,
        num_players: int,
    ) -> Path | None:
        """Preserve a high-Elo checkpoint to the preservation directory.

        Args:
            checkpoint_path: Path to the checkpoint file
            board_type: Board type
            num_players: Number of players

        Returns:
            Path to preserved file, or None if preservation failed
        """
        if not self.config.enabled:
            return None

        safe_board_type = _validate_board_type(board_type)
        if isinstance(num_players, bool) or num_players <= 0:
            raise ValueError(f"num_players must be > 0, got {num_players!r}")

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            logger.warning(f"Cannot preserve non-existent file: {checkpoint_path}")
            return None

        # Compute hash and get Elo info
        content_hash = self._compute_model_hash(checkpoint_path)
        if content_hash is None:
            return None

        with self._lock:
            # Return existing preserved file if identical content_hash already preserved
            for existing in self._preserved_models:
                if (
                    existing.content_hash == content_hash
                    and existing.board_type == safe_board_type
                    and existing.num_players == num_players
                ):
                    existing_path = Path(existing.preserved_path)
                    if existing_path.is_file():
                        return existing_path

        elo_rating, games_played, participant_id = self._get_elo_for_hash(
            content_hash, safe_board_type, num_players
        )
        effective_elo = float(elo_rating) if _is_finite_number(elo_rating) else 0.0

        # Generate collision-resistant preserved filename containing short content hash
        config_key = f"{safe_board_type}_{num_players}p"
        now = time.time()
        timestamp = int(now)
        elo_str = f"elo{int(effective_elo)}"
        preserved_name = f"preserved_{config_key}_{elo_str}_{timestamp}_{content_hash[:12]}.pth"
        preserved_path = self._preservation_dir / config_key / preserved_name

        # Defense-in-depth containment check against path traversal
        resolved_root = self._preservation_dir.resolve()
        resolved_target = preserved_path.resolve()
        if not resolved_target.is_relative_to(resolved_root):
            raise ValueError(f"Preserved path escapes preservation_dir: {preserved_path}")

        # Create config subdirectory
        preserved_path.parent.mkdir(parents=True, exist_ok=True)

        tmp_path: Path | None = None
        try:
            # Atomic copy via temp file in target directory
            fd, tmp_name = tempfile.mkstemp(
                dir=str(preserved_path.parent),
                prefix=f".{preserved_name}.",
                suffix=".tmp",
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            shutil.copy2(checkpoint_path, tmp_path)
            os.replace(tmp_path, preserved_path)
            tmp_path = None

            with self._lock:
                # Record preservation
                record = PreservedModel(
                    original_path=str(checkpoint_path),
                    preserved_path=str(preserved_path),
                    board_type=safe_board_type,
                    num_players=num_players,
                    content_hash=content_hash,
                    elo_rating=effective_elo,
                    games_played=games_played,
                    preserved_at=now,
                    participant_id=participant_id,
                )
                self._preserved_models.append(record)
                self._save_preserved_registry()

                logger.info(
                    f"Preserved high-Elo checkpoint: {checkpoint_path.name} -> {preserved_path} "
                    f"(Elo={effective_elo:.0f}, games={games_played})"
                )

                # Cleanup old preserved models if over limit
                self._cleanup_preserved(safe_board_type, num_players)

            return preserved_path

        except (OSError, shutil.Error) as e:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            logger.error(f"Failed to preserve checkpoint {checkpoint_path}: {e}")
            return None

    def _archived_for_config(self, board_type: str, num_players: int) -> list[PreservedModel]:
        """Count only existing copies against the archive cap. Caller holds the lock."""
        return [
            m for m in self._preserved_models
            if m.board_type == board_type and m.num_players == num_players
            and Path(m.preserved_path).is_file()
        ]

    def _cleanup_preserved(self, board_type: str, num_players: int) -> None:
        """Remove oldest preserved models when over limit for a config.

        Keeps highest-Elo models, removes oldest by preservation time.
        """
        config_models = self._archived_for_config(board_type, num_players)

        if len(config_models) <= self.config.max_preserved_per_config:
            return

        # Sort by finite Elo descending, then by preserved_at descending (non-finite last)
        config_models.sort(
            key=lambda m: (
                0 if _is_finite_number(m.elo_rating) else 1,
                -float(m.elo_rating) if _is_finite_number(m.elo_rating) else 0.0,
                -m.preserved_at,
            )
        )

        # Remove oldest/lowest-Elo models over the limit
        to_remove = config_models[self.config.max_preserved_per_config:]

        for model in to_remove:
            try:
                preserved_path = Path(model.preserved_path)
                if preserved_path.exists():
                    preserved_path.unlink()
                    logger.info(f"Removed old preserved model: {preserved_path.name}")
                self._preserved_models.remove(model)
            except (OSError, ValueError) as e:
                logger.warning(f"Failed to cleanup preserved model: {e}")

        self._save_preserved_registry()

    def get_preserved_models(
        self,
        board_type: str | None = None,
        num_players: int | None = None,
    ) -> list[PreservedModel]:
        """Get list of preserved models, optionally filtered by config.

        Args:
            board_type: Filter by board type (optional)
            num_players: Filter by player count (optional)

        Returns:
            List of PreservedModel records
        """
        with self._lock:
            models = list(self._preserved_models)

        if board_type is not None:
            models = [m for m in models if m.board_type == board_type]

        if num_players is not None:
            models = [m for m in models if m.num_players == num_players]

        return models

    def get_best_preserved(
        self,
        board_type: str,
        num_players: int,
    ) -> PreservedModel | None:
        """Get the highest-Elo preserved model for a config.

        Args:
            board_type: Board type
            num_players: Number of players

        Returns:
            PreservedModel with highest Elo, or None if none preserved
        """
        models = self.get_preserved_models(board_type, num_players)
        if not models:
            return None
        finite_models = [m for m in models if _is_finite_number(m.elo_rating)]
        if not finite_models:
            return models[0]
        return max(finite_models, key=lambda m: (float(m.elo_rating), m.preserved_at))

    def get_current_threshold(
        self,
        board_type: str,
        num_players: int,
    ) -> dict[str, Any]:
        """Get the current preservation threshold for a config.

        Useful for monitoring and debugging the relative threshold logic.

        Args:
            board_type: Board type
            num_players: Number of players

        Returns:
            Dict with threshold info: elo_threshold, percentile_used, model_count
        """
        threshold = self._get_preservation_threshold(board_type, num_players)

        elo_service = _get_elo_service()
        model_count = 0
        percentile_used = "fixed" if not self.config.use_relative_threshold else "fallback"

        if elo_service is not None:
            try:
                conn = elo_service._get_connection()
                cursor = conn.execute("""
                    SELECT COUNT(*) FROM elo_ratings
                    WHERE board_type = ? AND num_players = ?
                    AND games_played >= ?
                """, (board_type, num_players, self.config.min_games_for_preservation))
                row = cursor.fetchone()
                model_count = int(row[0]) if row and row[0] is not None else 0

                if self.config.use_relative_threshold and model_count >= 3:
                    # Matches _get_preservation_threshold(), which uses the 50th percentile (top half)
                    percentile_used = "half (50th)"
            except (
                RuntimeError,
                OSError,
                sqlite3.Error,
                AttributeError,
                ValueError,
                TypeError,
                KeyError,
            ) as e:
                logger.debug(f"Could not query model count for threshold info: {e}")

        return {
            "elo_threshold": threshold,
            "percentile_used": percentile_used,
            "model_count": model_count,
            "min_games_required": self.config.min_games_for_preservation,
            "use_relative_threshold": self.config.use_relative_threshold,
        }


# Module-level accessor
_service_instance: ModelPreservationService | None = None


def get_preservation_service(
    config: PreservationConfig | None = None
) -> ModelPreservationService:
    """Get the singleton preservation service instance.

    Args:
        config: Optional configuration (only used on first call)

    Returns:
        ModelPreservationService instance
    """
    return ModelPreservationService.get_instance(config)


def should_preserve_checkpoint(
    checkpoint_path: Path,
    board_type: str,
    num_players: int,
) -> bool:
    """Convenience function to check if checkpoint should be preserved.

    Args:
        checkpoint_path: Path to checkpoint file
        board_type: Board type
        num_players: Number of players

    Returns:
        True if checkpoint has high Elo and should be preserved
    """
    service = get_preservation_service()
    return service.should_preserve(checkpoint_path, board_type, num_players)


def preserve_checkpoint(
    checkpoint_path: Path,
    board_type: str,
    num_players: int,
) -> Path | None:
    """Convenience function to preserve a checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        board_type: Board type
        num_players: Number of players

    Returns:
        Path to preserved file, or None if not preserved
    """
    service = get_preservation_service()
    return service.preserve_checkpoint(checkpoint_path, board_type, num_players)
