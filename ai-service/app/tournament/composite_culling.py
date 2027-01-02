#!/usr/bin/env python3
"""Hierarchical Culling System for Composite (NN, Algorithm) participants.

This module implements a three-level culling strategy for the Composite ELO System:

Level 1: Cull Weak NNs
    - Condition: ALL (NN, *) combinations are in bottom 50%
    - Action: Archive the NN entirely (all algorithm variants)
    - Impact: Removes ~40% of NNs

Level 2: Cull Weak Algorithm Combinations
    - For surviving NNs, rank algorithm pairings
    - Keep top 2 algorithms per NN
    - Archive remaining combinations
    - Ensures diversity while reducing clutter

Level 3: Standard Elo Culling
    - Apply to remaining participants
    - Standard 75% culling rule
    - Based on absolute Elo ranking

Safeguards:
    - min_games_for_cull: 30 (don't cull high-uncertainty)
    - min_participants_keep: 25 (always keep at least 25)
    - protect_baselines: True (never cull baselines)
    - protect_best_per_algo: True (keep best NN per algorithm)
    - diversity_min_algos: 3 (keep at least 3 algorithm types)

Usage:
    from app.tournament.composite_culling import (
        HierarchicalCullingController,
        run_hierarchical_culling,
    )

    controller = HierarchicalCullingController(board_type="square8", num_players=2)
    report = controller.run_culling(dry_run=True)
    print(report)
"""

from __future__ import annotations

import asyncio
import logging
import math
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.training.composite_participant import (
    extract_ai_type,
    extract_nn_id,
    is_baseline_participant,
)
from app.training.elo_service import get_elo_service

# Event emission for culling (Sprint 5)
try:
    from app.training.event_integration import publish_composite_nn_culled
    HAS_EVENTS = True
except ImportError:
    HAS_EVENTS = False
    publish_composite_nn_culled = None

logger = logging.getLogger(__name__)


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a finite real number (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_non_negative_int(value: Any) -> bool:
    """Return True if value is a non-negative integer (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _safe_rating(participant: dict[str, Any], default: float = float("-inf")) -> float:
    """Extract a finite float rating from a participant dict, or return default."""
    raw = participant.get("rating")
    if _is_finite_number(raw):
        return float(raw)
    return default


def _safe_games_played(participant: dict[str, Any]) -> int:
    """Extract a non-negative games_played count from a participant dict."""
    raw = participant.get("games_played")
    if isinstance(raw, bool) or raw is None:
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


@dataclass
class CullingConfig:
    """Configuration for hierarchical culling."""
    min_games_for_cull: int = 30           # Don't cull high-uncertainty
    min_participants_keep: int = 25         # Always keep at least 25
    protect_baselines: bool = True          # Never cull baselines
    protect_best_per_algo: bool = True      # Keep best NN per algorithm
    diversity_min_algos: int = 3            # Keep at least 3 algorithm types
    nn_cull_threshold: float = 0.5          # Cull NNs in bottom 50%
    algo_keep_per_nn: int = 2               # Keep top 2 algorithms per NN
    standard_keep_fraction: float = 0.25    # Keep top 25% in final pass

    def __post_init__(self) -> None:
        if not _is_non_negative_int(self.min_games_for_cull):
            raise ValueError(
                f"min_games_for_cull must be an integer >= 0, got {self.min_games_for_cull!r}"
            )
        if not _is_non_negative_int(self.min_participants_keep):
            raise ValueError(
                f"min_participants_keep must be an integer >= 0, got {self.min_participants_keep!r}"
            )
        if not _is_non_negative_int(self.diversity_min_algos):
            raise ValueError(
                f"diversity_min_algos must be an integer >= 0, got {self.diversity_min_algos!r}"
            )
        if not _is_finite_number(self.nn_cull_threshold) or not (0.0 <= self.nn_cull_threshold <= 1.0):
            raise ValueError(
                f"nn_cull_threshold must be a finite number in [0.0, 1.0], got {self.nn_cull_threshold!r}"
            )
        if isinstance(self.algo_keep_per_nn, bool) or not isinstance(self.algo_keep_per_nn, int) or self.algo_keep_per_nn < 1:
            raise ValueError(
                f"algo_keep_per_nn must be an integer >= 1, got {self.algo_keep_per_nn!r}"
            )
        if not _is_finite_number(self.standard_keep_fraction) or not (0.0 < self.standard_keep_fraction <= 1.0):
            raise ValueError(
                "standard_keep_fraction must be a finite number in (0.0, 1.0], "
                f"got {self.standard_keep_fraction!r}"
            )


@dataclass
class CullingReport:
    """Detailed report of a culling operation."""
    board_type: str
    num_players: int
    timestamp: float = field(default_factory=time.time)
    dry_run: bool = True

    # Level 1: NN culling
    level1_nns_evaluated: int = 0
    level1_nns_culled: int = 0
    level1_culled_nn_ids: list[str] = field(default_factory=list)

    # Level 2: Algorithm combination culling
    level2_combinations_evaluated: int = 0
    level2_combinations_culled: int = 0
    level2_culled_participant_ids: list[str] = field(default_factory=list)

    # Level 3: Standard Elo culling
    level3_participants_evaluated: int = 0
    level3_participants_culled: int = 0
    level3_culled_participant_ids: list[str] = field(default_factory=list)

    # Summary
    total_participants_before: int = 0
    total_participants_after: int = 0
    total_culled: int = 0

    # Protected
    protected_baselines: list[str] = field(default_factory=list)
    protected_best_per_algo: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "board_type": self.board_type,
            "num_players": self.num_players,
            "timestamp": self.timestamp,
            "dry_run": self.dry_run,
            "level1": {
                "nns_evaluated": self.level1_nns_evaluated,
                "nns_culled": self.level1_nns_culled,
                "culled_nn_ids": self.level1_culled_nn_ids,
            },
            "level2": {
                "combinations_evaluated": self.level2_combinations_evaluated,
                "combinations_culled": self.level2_combinations_culled,
                "culled_ids": self.level2_culled_participant_ids,
            },
            "level3": {
                "participants_evaluated": self.level3_participants_evaluated,
                "participants_culled": self.level3_participants_culled,
                "culled_ids": self.level3_culled_participant_ids,
            },
            "summary": {
                "before": self.total_participants_before,
                "after": self.total_participants_after,
                "culled": self.total_culled,
            },
            "protected": {
                "baselines": self.protected_baselines,
                "best_per_algo": self.protected_best_per_algo,
            },
        }

    def __str__(self) -> str:
        """Human-readable report."""
        lines = [
            f"Culling Report: {self.board_type}/{self.num_players}p",
            f"{'[DRY RUN]' if self.dry_run else '[EXECUTED]'}",
            "",
            "Level 1 (NN Culling):",
            f"  Evaluated: {self.level1_nns_evaluated} NNs",
            f"  Culled: {self.level1_nns_culled} NNs (all their algorithm variants)",
            "",
            "Level 2 (Algorithm Combination Culling):",
            f"  Evaluated: {self.level2_combinations_evaluated} combinations",
            f"  Culled: {self.level2_combinations_culled} combinations",
            "",
            "Level 3 (Standard Elo Culling):",
            f"  Evaluated: {self.level3_participants_evaluated} participants",
            f"  Culled: {self.level3_participants_culled} participants",
            "",
            "Summary:",
            f"  Before: {self.total_participants_before}",
            f"  After: {self.total_participants_after}",
            f"  Total Culled: {self.total_culled}",
            "",
            "Protected:",
            f"  Baselines: {len(self.protected_baselines)}",
            f"  Best per Algorithm: {len(self.protected_best_per_algo)}",
        ]
        return "\n".join(lines)


class HierarchicalCullingController:
    """Controller for hierarchical culling of composite participants.

    Implements three-level culling strategy:
    1. Cull weak NNs (all variants in bottom 50%)
    2. Cull weak algorithm combinations (keep top 2 per NN)
    3. Standard Elo culling on remainder
    """

    def __init__(
        self,
        board_type: str = "square8",
        num_players: int = 2,
        config: CullingConfig | None = None,
        model_dir: Path | None = None,
    ):
        """Initialize culling controller.

        Args:
            board_type: Board type
            num_players: Number of players
            config: Culling configuration
            model_dir: Directory for model archival
        """
        if not isinstance(board_type, str) or not board_type.strip():
            raise ValueError(f"board_type must be a non-empty string, got {board_type!r}")
        if isinstance(num_players, bool) or not isinstance(num_players, int) or num_players < 2:
            raise ValueError(f"num_players must be an integer >= 2, got {num_players!r}")

        self.board_type = board_type.strip()
        self.num_players = num_players
        self.config = config or CullingConfig()
        self.model_dir = Path(model_dir) if model_dir is not None else Path("models")
        self.elo_service = get_elo_service()

    def run_culling(self, dry_run: bool = True) -> CullingReport:
        """Run hierarchical culling.

        Args:
            dry_run: If True, simulate culling without making changes

        Returns:
            CullingReport with detailed results
        """
        report = CullingReport(
            board_type=self.board_type,
            num_players=self.num_players,
            dry_run=dry_run,
        )

        # Get all participants
        all_participants = self._get_all_participants()
        report.total_participants_before = len(all_participants)

        if len(all_participants) < self.config.min_participants_keep:
            logger.info("Not enough participants to cull")
            report.total_participants_after = len(all_participants)
            return report

        # Identify protected participants
        protected = self._identify_protected(all_participants)
        report.protected_baselines = protected["baselines"]
        report.protected_best_per_algo = protected["best_per_algo"]
        protected_set = set(protected["baselines"] + protected["best_per_algo"])

        # Level 1: Cull weak NNs
        nn_groups = self._group_by_nn(all_participants)
        surviving_participants, level1_culled = self._level1_nn_culling(
            all_participants, protected_set
        )
        level1_culled_set = set(level1_culled)
        level1_culled_participant_ids = [
            p["participant_id"]
            for nn_id in level1_culled
            for p in nn_groups.get(nn_id, [])
        ]
        report.level1_nns_evaluated = len(nn_groups)
        report.level1_nns_culled = len(level1_culled)
        report.level1_culled_nn_ids = level1_culled

        # Level 2: Cull weak algorithm combinations
        surviving_participants, level2_culled = self._level2_algo_culling(
            surviving_participants, protected_set
        )
        report.level2_combinations_evaluated = len(surviving_participants) + len(level2_culled)
        report.level2_combinations_culled = len(level2_culled)
        report.level2_culled_participant_ids = level2_culled

        # Level 3: Standard Elo culling
        final_participants, level3_culled = self._level3_elo_culling(
            surviving_participants, protected_set
        )
        report.level3_participants_evaluated = len(surviving_participants)
        report.level3_participants_culled = len(level3_culled)
        report.level3_culled_participant_ids = level3_culled

        # Compute totals (counting actual participants removed across all 3 levels)
        report.total_participants_after = len(final_participants)
        report.total_culled = (
            len(level1_culled_participant_ids)
            + len(level2_culled)
            + len(level3_culled)
        )

        # Execute culling if not dry run
        if not dry_run:
            all_culled = level1_culled_participant_ids + level2_culled + level3_culled
            self._execute_culling(all_culled, culled_nn_ids=level1_culled_set)

        return report

    def _get_all_participants(self) -> list[dict[str, Any]]:
        """Get all participants with ratings."""
        return self.elo_service.get_composite_leaderboard(
            board_type=self.board_type,
            num_players=self.num_players,
            min_games=0,
            limit=10000,
        )

    def _identify_protected(
        self,
        participants: list[dict[str, Any]],
    ) -> dict[str, list[str]]:
        """Identify protected participants."""
        protected = {
            "baselines": [],
            "best_per_algo": [],
        }

        if self.config.protect_baselines:
            protected["baselines"] = [
                p["participant_id"] for p in participants
                if is_baseline_participant(p["participant_id"])
            ]

        if self.config.protect_best_per_algo:
            # Group by algorithm and find best NN for each (ignoring non-finite/None ratings)
            algo_best: dict[str, tuple[str, float]] = {}
            for p in participants:
                algo = p.get("ai_algorithm")
                if not algo:
                    continue
                rating = _safe_rating(p, default=float("-inf"))
                if not math.isfinite(rating):
                    continue
                if algo not in algo_best or rating > algo_best[algo][1]:
                    algo_best[algo] = (p["participant_id"], rating)

            protected["best_per_algo"] = [pid for pid, _ in algo_best.values()]

        return protected

    def _group_by_nn(
        self,
        participants: list[dict[str, Any]],
    ) -> dict[str, list[dict[str, Any]]]:
        """Group participants by NN ID."""
        groups: dict[str, list[dict[str, Any]]] = {}
        for p in participants:
            nn_id = p.get("nn_model_id") or extract_nn_id(p["participant_id"])
            if nn_id and nn_id != "none":
                if nn_id not in groups:
                    groups[nn_id] = []
                groups[nn_id].append(p)
        return groups

    def _level1_nn_culling(
        self,
        participants: list[dict[str, Any]],
        protected: set[str],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Level 1: Cull NNs where ALL variants are below the configured Elo quantile."""
        # Group by NN
        nn_groups = self._group_by_nn(participants)

        # Calculate cutoff Elo using finite ratings and config.nn_cull_threshold
        finite_ratings = sorted(
            r for r in (_safe_rating(p) for p in participants) if math.isfinite(r)
        )
        if not finite_ratings or self.config.nn_cull_threshold <= 0.0:
            return participants, []

        cutoff_idx = min(
            len(finite_ratings) - 1,
            max(0, int(len(finite_ratings) * self.config.nn_cull_threshold)),
        )
        cutoff_rating = finite_ratings[cutoff_idx]

        # Separate cullable candidate NNs from non-cullable ones
        candidate_nns: list[tuple[float, str, list[dict[str, Any]]]] = []
        surviving_participants: list[dict[str, Any]] = []

        for nn_id, nn_participants in nn_groups.items():
            # Check if all variants have finite ratings strictly below cutoff
            all_below_cutoff = all(
                math.isfinite(_safe_rating(p)) and _safe_rating(p) < cutoff_rating
                for p in nn_participants
            )

            # Check if any are protected
            any_protected = any(
                p["participant_id"] in protected
                for p in nn_participants
            )

            # Check if enough games
            enough_games = all(
                _safe_games_played(p) >= self.config.min_games_for_cull
                for p in nn_participants
            )

            if all_below_cutoff and not any_protected and enough_games:
                best_nn_rating = max(_safe_rating(p) for p in nn_participants)
                candidate_nns.append((best_nn_rating, nn_id, nn_participants))
            else:
                surviving_participants.extend(nn_participants)

        # Add back any participants not in nn_groups (e.g., baselines)
        nn_participant_ids = {p["participant_id"] for g in nn_groups.values() for p in g}
        for p in participants:
            if p["participant_id"] not in nn_participant_ids:
                surviving_participants.append(p)

        # Cull weakest NNs first while strictly honoring min_participants_keep floor
        candidate_nns.sort(key=lambda item: item[0])
        remaining_count = len(participants)
        culled_nns: list[str] = []
        for _, nn_id, nn_participants in candidate_nns:
            if remaining_count - len(nn_participants) >= self.config.min_participants_keep:
                culled_nns.append(nn_id)
                remaining_count -= len(nn_participants)
            else:
                surviving_participants.extend(nn_participants)

        return surviving_participants, culled_nns

    def _level2_algo_culling(
        self,
        participants: list[dict[str, Any]],
        protected: set[str],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Level 2: Keep top N algorithms per NN."""
        # Group by NN
        nn_groups = self._group_by_nn(participants)

        surviving: list[dict[str, Any]] = []
        cull_candidates: list[dict[str, Any]] = []

        for _nn_id, nn_participants in nn_groups.items():
            # Sort by rating (highest first; non-finite ratings last)
            sorted_variants = sorted(
                nn_participants,
                key=lambda p: _safe_rating(p, default=float("-inf")),
                reverse=True,
            )

            kept = 0
            for p in sorted_variants:
                pid = p["participant_id"]
                is_protected = pid in protected
                enough_games = (
                    _safe_games_played(p) >= self.config.min_games_for_cull
                    and math.isfinite(_safe_rating(p))
                )

                if kept < self.config.algo_keep_per_nn or is_protected or not enough_games:
                    surviving.append(p)
                    if not is_protected:
                        kept += 1
                else:
                    cull_candidates.append(p)

        # Add back non-NN participants (baselines)
        nn_participant_ids = {p["participant_id"] for g in nn_groups.values() for p in g}
        for p in participants:
            if p["participant_id"] not in nn_participant_ids:
                surviving.append(p)

        # Honor min_participants_keep floor by culling lowest-rated excess variants first
        cull_candidates.sort(key=lambda p: _safe_rating(p, default=float("-inf")))
        remaining_count = len(participants)
        culled_ids: list[str] = []
        for p in cull_candidates:
            if remaining_count - 1 >= self.config.min_participants_keep:
                culled_ids.append(p["participant_id"])
                remaining_count -= 1
            else:
                surviving.append(p)

        return surviving, culled_ids

    def _level3_elo_culling(
        self,
        participants: list[dict[str, Any]],
        protected: set[str],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Level 3: Standard Elo-based culling."""
        # Ensure we keep minimum participants
        keep_count = max(
            self.config.min_participants_keep,
            int(len(participants) * self.config.standard_keep_fraction),
        )

        # Sort by rating (highest first; non-finite ratings last)
        sorted_participants = sorted(
            participants,
            key=lambda p: _safe_rating(p, default=float("-inf")),
            reverse=True,
        )

        # Ensure diversity (at least N algorithm types)
        algo_counts: dict[str, int] = {}
        surviving = []
        culled_ids = []

        for p in sorted_participants:
            pid = p["participant_id"]
            algo = p.get("ai_algorithm") or "unknown"
            is_protected = pid in protected
            enough_games = (
                _safe_games_played(p) >= self.config.min_games_for_cull
                and math.isfinite(_safe_rating(p))
            )

            # Check if we need this for algorithm diversity
            need_for_diversity = (
                algo_counts.get(algo, 0) == 0 and
                len(algo_counts) < self.config.diversity_min_algos
            )

            if (
                len(surviving) < keep_count or
                is_protected or
                need_for_diversity or
                not enough_games
            ):
                surviving.append(p)
                algo_counts[algo] = algo_counts.get(algo, 0) + 1
            else:
                culled_ids.append(pid)

        return surviving, culled_ids

    def _safe_model_path(self, nn_id: str) -> Path | None:
        """Resolve <model_dir>/<nn_id>.pth only if it stays strictly inside model_dir."""
        if not nn_id:
            return None
        filename = nn_id if nn_id.endswith(".pth") else f"{nn_id}.pth"
        if Path(filename).is_absolute():
            return None
        model_dir_resolved = self.model_dir.resolve()
        path = self.model_dir / filename
        if path.name in ("", ".."):
            return None
        # Resolve the folder only, so a symlink is archived instead of its target.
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
    def _allocate_unique_archive_path(archive_dir: Path, base_stem: str, suffix: str) -> Path:
        """Pick an unused destination path inside archive_dir without overwriting."""
        candidate = archive_dir / f"{base_stem}{suffix}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        counter = 1
        while True:
            numbered = archive_dir / f"{base_stem}_{counter}{suffix}"
            if not numbered.exists() and not numbered.is_symlink():
                return numbered
            counter += 1

    def _execute_culling(
        self,
        participant_ids: list[str],
        culled_nn_ids: set[str] | None = None,
    ) -> None:
        """Execute the actual culling by archiving participants.

        Args:
            participant_ids: Participant IDs to mark archived in elo_ratings.
            culled_nn_ids: Set of NN IDs fully culled at Level 1 whose shared
                .pth checkpoint file may be archived. When provided, Level-2/3
                participant archival will NOT move .pth files still used by
                surviving algorithm variants.
        """
        logger.info(f"Archiving {len(participant_ids)} participants")

        # Mark as archived in database
        conn = self.elo_service._get_connection()
        archived_nn_files: set[str] = set()
        moved_files: list[tuple[Path, Path]] = []
        protected_targets = self._active_protected_symlink_targets()

        for pid in participant_ids:
            try:
                # Get rating before archiving for event
                rating_info = self.elo_service.get_rating(
                    pid, self.board_type, self.num_players
                )
                final_elo = rating_info.rating if rating_info else 1500.0
                games_played = rating_info.games_played if rating_info else 0

                # Only archive the shared .pth model file for fully culled NNs (Level 1)
                nn_id = extract_nn_id(pid)
                ai_type = extract_ai_type(pid)
                should_archive_file = (
                    nn_id is not None
                    and nn_id not in archived_nn_files
                    and (culled_nn_ids is None or nn_id in culled_nn_ids)
                )
                model_path: Path | None = None
                if should_archive_file and nn_id is not None:
                    candidate_path = self._safe_model_path(nn_id)
                    if candidate_path is not None and candidate_path.exists():
                        if (
                            not candidate_path.is_symlink()
                            and candidate_path.resolve() in protected_targets
                        ):
                            logger.warning(
                                f"Refusing to cull {pid}: {candidate_path.name} is "
                                "targeted by an active canonical/best symlink"
                            )
                            continue
                        model_path = candidate_path

                # Update elo_ratings to mark as archived
                conn.execute("""
                    UPDATE elo_ratings
                    SET archived_at = ?, archive_reason = 'hierarchical_culling'
                    WHERE participant_id = ? AND board_type = ? AND num_players = ?
                """, (time.time(), pid, self.board_type, self.num_players))

                if model_path is not None and nn_id is not None:
                    archive_dir = (self.model_dir / "archived").resolve()
                    archive_dir.mkdir(parents=True, exist_ok=True)
                    archive_path = self._allocate_unique_archive_path(
                        archive_dir,
                        f"{model_path.stem}_{int(time.time())}",
                        ".pth",
                    ).resolve()
                    if archive_path.is_relative_to(archive_dir):
                        shutil.move(str(model_path), str(archive_path))
                        moved_files.append((model_path, archive_path))
                        archived_nn_files.add(nn_id)
                        logger.debug(f"Archived model: {model_path} -> {archive_path}")

                # Emit culling event (Sprint 5)
                if HAS_EVENTS and publish_composite_nn_culled is not None:
                    coro = None
                    try:
                        coro = publish_composite_nn_culled(
                            nn_id=nn_id or pid,
                            reason="hierarchical_culling",
                            final_elo=final_elo,
                            games_played=games_played,
                            cull_level=1 if (culled_nn_ids is None or nn_id in culled_nn_ids) else 2,
                            algorithms_tested=[ai_type] if ai_type else [],
                            board_type=self.board_type,
                            num_players=self.num_players,
                        )
                        try:
                            loop = asyncio.get_running_loop()
                            asyncio.ensure_future(coro, loop=loop)
                        except RuntimeError:
                            asyncio.run(coro)
                    except (RuntimeError, OSError, TypeError, ValueError):
                        if coro is not None:
                            coro.close()

            except (sqlite3.Error, OSError, shutil.Error, RuntimeError, ValueError, TypeError) as e:
                logger.error(f"Failed to archive {pid}: {e}")

        try:
            conn.commit()
        except sqlite3.Error:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            for original_path, archived_path in reversed(moved_files):
                if archived_path.exists() and not original_path.exists():
                    try:
                        shutil.move(str(archived_path), str(original_path))
                    except (OSError, shutil.Error) as rollback_err:
                        logger.warning(
                            f"Failed to roll back archived model {archived_path} -> {original_path}: "
                            f"{rollback_err}"
                        )
            raise


def run_hierarchical_culling(
    board_type: str = "square8",
    num_players: int = 2,
    dry_run: bool = True,
) -> CullingReport:
    """Run hierarchical culling for a configuration.

    Args:
        board_type: Board type
        num_players: Number of players
        dry_run: If True, simulate without changes

    Returns:
        CullingReport with results
    """
    controller = HierarchicalCullingController(
        board_type=board_type,
        num_players=num_players,
    )
    return controller.run_culling(dry_run=dry_run)


def check_culling_needed(
    board_type: str = "square8",
    num_players: int = 2,
    threshold: int = 100,
) -> tuple[bool, int]:
    """Check if culling is needed for a configuration.

    Args:
        board_type: Board type
        num_players: Number of players
        threshold: Participant count threshold

    Returns:
        Tuple of (needs_culling, current_count)
    """
    elo_service = get_elo_service()
    leaderboard = elo_service.get_composite_leaderboard(
        board_type=board_type,
        num_players=num_players,
        limit=10000,
    )
    count = len(leaderboard)
    return count > threshold, count
