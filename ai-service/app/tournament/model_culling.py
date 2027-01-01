"""Per-config model culling to manage model proliferation.

When the number of models for a specific config (e.g., square8_2p) exceeds
a threshold (default 100), this module archives the bottom 50% based on
Elo rating, keeping the top half.

This prevents unbounded model growth while preserving the best performers.

After culling, automatically triggers cluster-wide Elo sync to propagate
the archive markers to all nodes.

Usage:
    from app.tournament.model_culling import ModelCullingController

    culler = ModelCullingController(elo_db_path, model_dir)

    # Check and cull if needed
    result = culler.check_and_cull("square8_2p")
    print(f"Culled {result.culled} models, kept {result.kept}")
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config.cluster_auth import AUTH_TOKEN_ENV, load_cluster_auth_token
from app.utils.sqlite_utils import open_readonly_sqlite

logger = logging.getLogger(__name__)

_CONFIG_KEY_RE = re.compile(r"^([A-Za-z0-9]+)_([1-9]\d*)p$")


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a finite real number (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse_config_key(config_key: str) -> tuple[str, int]:
    """Parse and validate a config key like 'square8_2p' into (board_type, num_players)."""
    if not isinstance(config_key, str):
        raise ValueError(f"Invalid config_key {config_key!r}: must be a string")
    match = _CONFIG_KEY_RE.match(config_key)
    if match is None:
        raise ValueError(
            f"Invalid config_key {config_key!r}: expected '<board_type>_<num_players>p'"
        )
    board_type, players_str = match.group(1), match.group(2)
    return board_type, int(players_str)


def _coerce_elo(value: Any, default: float = 0.0) -> float:
    """Coerce a raw DB rating to a finite float."""
    if _is_finite_number(value):
        return float(value)
    return default


def _coerce_games_played(value: Any) -> int:
    """Coerce a raw DB games_played value to a non-negative int."""
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0

# All 12 config keys
CONFIG_KEYS = [
    "hex8_2p", "hex8_3p", "hex8_4p",
    "square8_2p", "square8_3p", "square8_4p",
    "square19_2p", "square19_3p", "square19_4p",
    "hexagonal_2p", "hexagonal_3p", "hexagonal_4p",
]


@dataclass
class ModelInfo:
    """Information about a model for culling decisions."""

    model_id: str
    filename: str
    elo: float
    games_played: int
    config_key: str


@dataclass
class CullResult:
    """Result of a culling operation."""

    config_key: str
    culled: int
    kept: int
    archived_models: list[str]
    preserved_models: list[str]
    timestamp: float


class ModelCullingController:
    """Controls per-config model culling to keep top half.

    When model count exceeds CULL_THRESHOLD for a config, archives bottom
    50% of models by Elo rating. Models are moved to archived/ subdirectory
    and marked in the database.

    Protections:
    - Always keeps at least MIN_KEEP models
    - Never culls baselines (top 4 by Elo)
    - Never culls models with < MIN_GAMES_FOR_CULL games (high uncertainty)
    - Archives to recoverable location, doesn't delete
    """

    CULL_THRESHOLD = 100  # Trigger culling when > 100 models
    KEEP_FRACTION = 0.50  # Keep top 50%
    MIN_KEEP = 25         # Always keep at least 25 models
    MIN_GAMES_FOR_CULL = 20  # Don't cull models with < 20 games (high uncertainty)

    def __init__(
        self,
        elo_db_path: Path,
        model_dir: Path,
        cull_threshold: int = 100,
        keep_fraction: float = 0.25,
    ):
        """Initialize culling controller.

        Args:
            elo_db_path: Path to unified Elo database
            model_dir: Directory containing model .pth files
            cull_threshold: Number of models before culling triggers
            keep_fraction: Fraction of models to keep (0.25 = top 25%)
        """
        # Validate parameters
        if isinstance(cull_threshold, bool) or not isinstance(cull_threshold, int) or cull_threshold < 0:
            raise ValueError(
                f"cull_threshold must be an integer >= 0, got {cull_threshold!r}"
            )
        if not _is_finite_number(keep_fraction) or not (0.0 < keep_fraction <= 1.0):
            raise ValueError(
                f"keep_fraction must be a finite number in (0.0, 1.0], got {keep_fraction!r}"
            )

        # Convert to Path objects if strings were passed
        self.elo_db_path = Path(elo_db_path) if isinstance(elo_db_path, str) else elo_db_path
        self.model_dir = Path(model_dir) if isinstance(model_dir, str) else model_dir
        self.CULL_THRESHOLD = cull_threshold
        self.KEEP_FRACTION = float(keep_fraction)

        # Track last cull time per config
        self._last_cull: dict[str, float] = {}
        self._cull_cooldown = 3600  # 1 hour between culls per config

    def _get_db_connection(self) -> sqlite3.Connection:
        """Get database connection."""
        conn = sqlite3.connect(str(self.elo_db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _get_readonly_db_connection(self) -> sqlite3.Connection:
        """Get a read-only database connection without modifying sidecars."""
        conn = open_readonly_sqlite(
            self.elo_db_path,
            timeout=30.0,
            recover_hot_journal=True,
            allow_empty=True,
        )
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_archive_columns(self) -> None:
        """Ensure elo_ratings has archive tracking columns."""
        try:
            with closing(self._get_db_connection()) as conn, conn:
                # Check existing columns
                cursor = conn.execute("PRAGMA table_info(elo_ratings)")
                columns = {row[1] for row in cursor.fetchall()}

                # Add archived_at if missing
                if "archived_at" not in columns:
                    conn.execute("""
                        ALTER TABLE elo_ratings ADD COLUMN archived_at REAL
                    """)

                # Add archive_reason if missing
                if "archive_reason" not in columns:
                    conn.execute("""
                        ALTER TABLE elo_ratings ADD COLUMN archive_reason TEXT
                    """)
        except sqlite3.OperationalError as e:
            # Column might already exist in some edge cases
            if "duplicate column" not in str(e).lower():
                raise

    def get_models_for_config(self, config_key: str) -> list[ModelInfo]:
        """Get all models for a config, sorted by Elo descending.

        Args:
            config_key: Config like "square8_2p"

        Returns:
            List of ModelInfo, highest Elo first
        """
        board_type, num_players = _parse_config_key(config_key)
        if not self.elo_db_path.exists():
            return []

        with closing(self._get_readonly_db_connection()) as conn:
            # Determine column name
            cursor = conn.execute("PRAGMA table_info(elo_ratings)")
            columns = {row[1] for row in cursor.fetchall()}
            if not columns:
                return []
            id_col = "model_id" if "model_id" in columns else "participant_id"

            # Get non-archived models
            archived_filter = ""
            if "archived_at" in columns:
                archived_filter = "AND (archived_at IS NULL OR archived_at = 0)"

            cursor = conn.execute(f"""
                SELECT {id_col} as model_id, rating, games_played
                FROM elo_ratings
                WHERE board_type = ? AND num_players = ?
                {archived_filter}
                ORDER BY rating DESC
            """, (board_type, num_players))

            models = []
            for row in cursor.fetchall():
                # Construct filename from model_id
                model_id = row["model_id"]
                if not model_id:
                    continue
                filename = f"{model_id}.pth" if not model_id.endswith(".pth") else model_id

                models.append(ModelInfo(
                    model_id=model_id,
                    filename=filename,
                    elo=_coerce_elo(row["rating"]),
                    games_played=_coerce_games_played(row["games_played"]) if _is_finite_number(row["rating"]) else 0,
                    config_key=config_key,
                ))

            models.sort(key=lambda m: m.elo, reverse=True)
            return models

    def count_models(self, config_key: str) -> int:
        """Count models for a config."""
        return len(self.get_models_for_config(config_key))

    def needs_culling(self, config_key: str) -> bool:
        """Check if config needs culling.

        Args:
            config_key: Config to check

        Returns:
            True if model count > threshold and cooldown elapsed
        """
        # Check cooldown
        last = self._last_cull.get(config_key, 0)
        if time.time() - last < self._cull_cooldown:
            return False

        return self.count_models(config_key) > self.CULL_THRESHOLD

    def check_and_cull(self, config_key: str) -> CullResult:
        """Check if culling needed and perform if so.

        Args:
            config_key: Config to check/cull

        Returns:
            CullResult with operation details
        """
        models = self.get_models_for_config(config_key)
        model_count = len(models)

        # Not enough to cull
        if model_count <= self.CULL_THRESHOLD:
            return CullResult(
                config_key=config_key,
                culled=0,
                kept=model_count,
                archived_models=[],
                preserved_models=[m.model_id for m in models],
                timestamp=time.time(),
            )

        # Calculate how many to keep
        keep_count = max(
            self.MIN_KEEP,
            int(model_count * self.KEEP_FRACTION)
        )

        # Split into keep and cull lists
        to_keep = models[:keep_count]
        candidates_for_cull = models[keep_count:]

        # Filter out models with high uncertainty (too few games)
        # These models haven't been properly evaluated yet
        to_cull = [
            m for m in candidates_for_cull
            if m.games_played >= self.MIN_GAMES_FOR_CULL
        ]
        protected_by_uncertainty = [
            m for m in candidates_for_cull
            if m.games_played < self.MIN_GAMES_FOR_CULL
        ]

        if protected_by_uncertainty:
            logger.info(
                f"[Culling] {config_key}: Protecting {len(protected_by_uncertainty)} "
                f"models with < {self.MIN_GAMES_FOR_CULL} games (high uncertainty)"
            )

        logger.info(
            f"[Culling] {config_key}: {model_count} models, "
            f"keeping {len(to_keep)}, culling {len(to_cull)}"
        )

        # Archive culled models
        archived = []
        failed_to_archive = []
        for model in to_cull:
            success = self._archive_model(model, config_key)
            if success:
                archived.append(model.model_id)
            else:
                failed_to_archive.append(model)

        # Update last cull time
        self._last_cull[config_key] = time.time()

        # Export cull manifest so sync respects the culled models
        if archived:
            self.export_cull_manifest()
            # Trigger cluster sync to propagate archive markers
            self._trigger_cluster_sync(config_key, len(archived))

        # Count all kept models: top quartile + uncertainty-protected + failed archives
        all_kept = to_keep + protected_by_uncertainty + failed_to_archive

        return CullResult(
            config_key=config_key,
            culled=len(archived),
            kept=len(all_kept),
            archived_models=archived,
            preserved_models=[m.model_id for m in all_kept],
            timestamp=time.time(),
        )

    def _trigger_cluster_sync(self, config_key: str, culled_count: int) -> None:
        """Trigger cluster-wide Elo sync after culling.

        Pushes the updated Elo database (with archive markers) to all
        reachable nodes in the cluster.
        """
        logger.info(
            f"[Culling] Triggering cluster sync after archiving {culled_count} models "
            f"for {config_key}"
        )

        # Try using the elo_db_sync script
        sync_script = Path(__file__).parent.parent.parent / "scripts" / "elo_db_sync.py"
        if sync_script.exists():
            # This process may know the token from its command line only
            token = load_cluster_auth_token()
            try:
                result = subprocess.run(
                    [sys.executable, str(sync_script), "--mode", "cluster-sync"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    cwd=str(sync_script.parent.parent),
                    env={
                        **os.environ,
                        "PYTHONPATH": str(sync_script.parent.parent),
                        **({AUTH_TOKEN_ENV: token} if token else {}),
                    },
                )
                if result.returncode == 0:
                    logger.info(f"[Culling] Cluster sync completed: {result.stdout.strip()[-200:]}")
                else:
                    logger.warning(f"[Culling] Cluster sync failed: {result.stderr.strip()[-200:]}")
            except subprocess.TimeoutExpired:
                logger.warning("[Culling] Cluster sync timed out after 120s")
            except (OSError, subprocess.SubprocessError) as e:
                logger.warning(f"[Culling] Cluster sync error: {e}")
        else:
            # Fallback: push directly to coordinator
            try:
                from app.sync.cluster_hosts import check_http_endpoint, get_coordinator_address
                coord_ip, coord_port = get_coordinator_address()

                # Read new matches since last sync and push
                status = check_http_endpoint(coord_ip, coord_port, "/status", timeout=10)
                if status is None:
                    logger.debug("[Culling] Could not reach coordinator")
                else:
                    logger.info(f"[Culling] Coordinator status: {status.get('matches', 0)} matches")
            except (
                ImportError,
                OSError,
                urllib.error.URLError,
                json.JSONDecodeError,
                ValueError,
                TypeError,
            ) as e:
                logger.debug(f"[Culling] Could not reach coordinator: {e}")

    def _safe_model_path(self, relative_name: str) -> Path | None:
        """Resolve a candidate model file path only if it stays strictly inside model_dir."""
        if not relative_name or Path(relative_name).is_absolute():
            return None
        model_dir_resolved = self.model_dir.resolve()
        path = self.model_dir / relative_name
        if path.name in ("", ".."):
            return None
        # Resolve the folder only: following a ringrift_best_* symlink here would
        # archive the canonical file it points to.
        candidate = path.parent.resolve() / path.name
        if not candidate.is_relative_to(model_dir_resolved) or candidate == model_dir_resolved:
            return None
        return candidate

    def _active_protected_symlink_targets(self) -> set[Path]:
        """Return resolved targets of active canonical/best symlinks in model_dir."""
        targets: set[Path] = set()
        if not self.model_dir.exists():
            return targets
        for pattern in ("canonical_*.pth", "canonical_*.pt", "ringrift_best_*.pth", "ringrift_best_*.pt"):
            for link in self.model_dir.glob(pattern):
                if link.is_symlink():
                    try:
                        targets.add(link.resolve())
                    except OSError:
                        continue
        return targets

    @staticmethod
    def _allocate_unique_archive_path(archive_dir: Path, stem: str, suffix: str) -> Path:
        """Pick an unused destination path inside archive_dir without overwriting."""
        candidate = archive_dir / f"{stem}{suffix}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        counter = 1
        while True:
            numbered = archive_dir / f"{stem}_{counter}{suffix}"
            if not numbered.exists() and not numbered.is_symlink():
                return numbered
            counter += 1

    def _archive_model(self, model: ModelInfo, config_key: str) -> bool:
        """Archive a single model.

        Moves model file to archived/ subdirectory and updates database.

        Args:
            model: Model to archive
            config_key: Config this model belongs to

        Returns:
            True if archive succeeded
        """
        _parse_config_key(config_key)
        self._ensure_archive_columns()

        # Create archive directory
        archive_dir = self.model_dir / "archived" / config_key
        archive_dir.mkdir(parents=True, exist_ok=True)
        archive_dir_resolved = archive_dir.resolve()

        # Find and move model file safely within self.model_dir
        src = self._safe_model_path(model.filename)
        alt_src = self._safe_model_path(f"{model.model_id}.pth")

        moved_from: Path | None = None
        moved_to: Path | None = None

        source_path: Path | None = None
        if src is not None and src.exists():
            source_path = src
        elif alt_src is not None and alt_src.exists():
            source_path = alt_src

        if source_path is not None:
            if (
                not source_path.is_symlink()
                and source_path.resolve() in self._active_protected_symlink_targets()
            ):
                logger.warning(
                    f"[Culling] Refusing to archive {source_path.name}: "
                    "targeted by an active canonical/best symlink"
                )
                return False

            dst = self._allocate_unique_archive_path(
                archive_dir_resolved, source_path.stem, source_path.suffix
            ).resolve()
            if dst.is_relative_to(archive_dir_resolved):
                try:
                    shutil.move(str(source_path), str(dst))
                    moved_from = source_path
                    moved_to = dst
                    logger.debug(f"[Culling] Archived {source_path} -> {dst}")
                except (OSError, shutil.Error) as e:
                    logger.warning(f"[Culling] Failed to move {source_path}: {e}")
        else:
            # File not found or rejected by path safety check
            logger.debug(f"[Culling] Model file not found or unsafe path: {model.filename}")

        # Update database; roll back file move if DB update fails
        try:
            self._mark_archived(model, config_key)
        except sqlite3.Error as e:
            logger.warning(f"[Culling] Failed to mark {model.model_id} archived in DB: {e}")
            if moved_from is not None and moved_to is not None and moved_to.exists():
                try:
                    shutil.move(str(moved_to), str(moved_from))
                except (OSError, shutil.Error) as rollback_err:
                    logger.warning(
                        f"[Culling] Failed to roll back archive move {moved_to} -> {moved_from}: "
                        f"{rollback_err}"
                    )
            return False

        return True

    def _mark_archived(self, model: ModelInfo, config_key: str) -> None:
        """Mark model as archived in database."""
        board_type, num_players = _parse_config_key(config_key)

        with closing(self._get_db_connection()) as conn, conn:
            # Determine column name
            cursor = conn.execute("PRAGMA table_info(elo_ratings)")
            columns = {row[1] for row in cursor.fetchall()}
            id_col = "model_id" if "model_id" in columns else "participant_id"

            conn.execute(f"""
                UPDATE elo_ratings
                SET archived_at = ?, archive_reason = ?
                WHERE {id_col} = ? AND board_type = ? AND num_players = ?
            """, (
                time.time(),
                f"culled_below_top_{int(self.KEEP_FRACTION * 100)}pct",
                model.model_id,
                board_type,
                num_players,
            ))

    def get_protected_model_set(self, config_key: str) -> set[str]:
        """Get the set of model IDs (composite and bare) protected from archival.

        Queries all non-archived elo_ratings for this config, extracts the base
        model (nn_id part), takes the MAX rating across all harnesses per base
        model, then protects the top 50%.

        Args:
            config_key: Config like "square8_2p"

        Returns:
            Set of all participant_ids (composite and bare) for protected models
        """
        models = self.get_models_for_config(config_key)
        if not models:
            return set()

        # Group by base nn_id (strip harness/config_hash suffix)
        base_models: dict[str, list[ModelInfo]] = defaultdict(list)
        for m in models:
            # Extract nn_id from composite ID: "nn_id:harness:config" -> "nn_id"
            if ":" in m.model_id:
                nn_id = m.model_id.split(":")[0]
            else:
                nn_id = m.model_id
            base_models[nn_id].append(m)

        # For each base model, take its MAX finite rating across all harnesses
        base_best: list[tuple[str, float, list[str]]] = []
        for nn_id, entries in base_models.items():
            best_elo = max(
                (_coerce_elo(e.elo, default=float("-inf")) for e in entries),
                default=float("-inf"),
            )
            all_ids = [e.model_id for e in entries]
            base_best.append((nn_id, best_elo, all_ids))

        # Sort by best rating descending
        base_best.sort(key=lambda x: x[1], reverse=True)

        # Protect top 50%
        keep_count = max(1, int(len(base_best) * self.KEEP_FRACTION))
        protected = set()
        for nn_id, _, all_ids in base_best[:keep_count]:
            protected.add(nn_id)  # bare nn_id
            for pid in all_ids:
                protected.add(pid)  # all composite variants

        return protected

    def cull_all_configs(self) -> dict[str, CullResult]:
        """Check and cull all 12 configs.

        Returns:
            Dict mapping config_key to CullResult
        """
        results = {}
        for config_key in CONFIG_KEYS:
            if self.needs_culling(config_key):
                results[config_key] = self.check_and_cull(config_key)
            else:
                # Return status without culling
                count = self.count_models(config_key)
                results[config_key] = CullResult(
                    config_key=config_key,
                    culled=0,
                    kept=count,
                    archived_models=[],
                    preserved_models=[],
                    timestamp=time.time(),
                )
        return results

    def get_archive_stats(self) -> dict[str, dict]:
        """Get statistics about archived models.

        Returns:
            Dict with per-config archive counts and total
        """
        if not self.elo_db_path.exists():
            return {"total_archived": 0, "by_config": {}}

        with closing(self._get_readonly_db_connection()) as conn:
            # Check if archived_at column exists
            cursor = conn.execute("PRAGMA table_info(elo_ratings)")
            columns = {row[1] for row in cursor.fetchall()}

            if "archived_at" not in columns:
                return {"total_archived": 0, "by_config": {}}

            cursor = conn.execute("""
                SELECT board_type, num_players, COUNT(*) as count
                FROM elo_ratings
                WHERE archived_at IS NOT NULL AND archived_at > 0
                GROUP BY board_type, num_players
            """)

            by_config = {}
            total = 0
            for row in cursor.fetchall():
                config_key = f"{row['board_type']}_{row['num_players']}p"
                by_config[config_key] = row["count"]
                total += row["count"]

            return {"total_archived": total, "by_config": by_config}


    def export_cull_manifest(self) -> Path:
        """Export list of archived model IDs to a manifest file.

        This manifest is used by sync_models.py to skip re-syncing culled models.
        The manifest is synced between nodes before model sync.

        Returns:
            Path to the manifest file
        """
        manifest_path = self.model_dir / "cull_manifest.json"
        manifest: dict[str, Any] = {
            "archived_models": [],
            "archived_ids": [],
            "updated_at": time.time(),
            "total_count": 0,
        }

        if self.elo_db_path.exists():
            with closing(self._get_readonly_db_connection()) as conn:
                cursor = conn.execute("PRAGMA table_info(elo_ratings)")
                columns = {row[1] for row in cursor.fetchall()}

                if "archived_at" in columns:
                    id_col = "model_id" if "model_id" in columns else "participant_id"
                    cursor = conn.execute(f"""
                        SELECT {id_col}, board_type, num_players, archived_at, archive_reason
                        FROM elo_ratings
                        WHERE archived_at IS NOT NULL AND archived_at > 0
                    """)

                    archived = []
                    for row in cursor.fetchall():
                        archived.append({
                            "model_id": row[0],
                            "board_type": row[1],
                            "num_players": row[2],
                            "archived_at": row[3],
                            "reason": row[4],
                        })

                    manifest = {
                        "archived_models": archived,
                        "archived_ids": [m["model_id"] for m in archived],
                        "updated_at": time.time(),
                        "total_count": len(archived),
                    }

        # Write manifest atomically
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(manifest_path.parent),
            prefix=f".{manifest_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
            os.replace(tmp_path, manifest_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        logger.info(
            f"[Culling] Exported cull manifest with {len(manifest.get('archived_ids', []))} models"
        )
        return manifest_path

    def load_cull_manifest(self) -> set[str]:
        """Load archived model IDs from manifest file.

        Returns:
            Set of archived model IDs
        """
        manifest_path = self.model_dir / "cull_manifest.json"
        if not manifest_path.exists():
            return set()

        try:
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
            if not isinstance(manifest, dict):
                return set()
            archived_ids = manifest.get("archived_ids", [])
            if not isinstance(archived_ids, list):
                return set()
            return {mid for mid in archived_ids if isinstance(mid, str)}
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning(f"[Culling] Failed to load cull manifest: {e}")
            return set()


def get_culling_controller(
    elo_db_path: Path | None = None,
    model_dir: Path | None = None,
) -> ModelCullingController:
    """Get culling controller instance.

    Args:
        elo_db_path: Path to Elo database (default: data/unified_elo.db)
        model_dir: Path to models directory (default: data/models)

    Returns:
        Configured ModelCullingController instance
    """
    project_root = Path(__file__).parent.parent.parent

    if elo_db_path is None:
        elo_db_path = project_root / "data" / "unified_elo.db"
    if model_dir is None:
        model_dir = project_root / "data" / "models"

    return ModelCullingController(elo_db_path, model_dir)
