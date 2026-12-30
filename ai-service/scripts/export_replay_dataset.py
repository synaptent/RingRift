#!/usr/bin/env python
"""
Export training samples from existing GameReplayDB replays.

This script walks one or more GameReplayDB SQLite files and converts completed
games into a neural-net training dataset in the same NPZ format used by
app.training.generate_data:

    - features: (N, C, H, W) float32
    - globals:  (N, G)       float32
    - values:   (N,)         float32   (from final ranking, per-state perspective)
    - policy_indices: (N,)   object    → np.ndarray[int32] of indices per sample
    - policy_values:  (N,)   object    → np.ndarray[float32] of probs per sample

Each sample corresponds to a (state_before_move, move_taken) pair drawn from
recorded games, with an outcome label derived from the final player ranking.

**Value Target Encoding (rank-aware for multiplayer):**
  - 2-player: winner=+1, loser=-1 (unchanged)
  - 3-player: 1st=+1, 2nd=0, 3rd=-1
  - 4-player: 1st=+1, 2nd=+0.33, 3rd=-0.33, 4th=-1

**Quality Filtering:**
  - Use --require-completed to only include games with normal termination
  - Use --min-moves N to exclude trivially short games
  - Use --max-moves N to exclude abnormally long games

Usage examples (from ai-service/):

    # Basic: export square8 2p samples (parallel by default, uses CPU_COUNT-1 workers)
    python scripts/export_replay_dataset.py \\
        --db data/games/selfplay_square8_2p.db \\
        --board-type square8 \\
        --num-players 2 \\
        --output data/training/from_replays.square8_2p.npz

    # Quality-filtered export with explicit worker count
    python scripts/export_replay_dataset.py \\
        --db data/games/selfplay_square8_3p.db \\
        --board-type square8 \\
        --num-players 3 \\
        --workers 16 \\
        --require-completed \\
        --min-moves 20 \\
        --output data/training/from_replays.square8_3p.npz

    # Single-threaded mode (for debugging or when parallel causes issues)
    python scripts/export_replay_dataset.py \\
        --db data/games/selfplay_square8_2p.db \\
        --board-type square8 \\
        --num-players 2 \\
        --single-threaded \\
        --output data/training/debug.npz

    # Incremental export with caching (skip if DBs unchanged)
    python scripts/export_replay_dataset.py \\
        --db data/games/consolidated.db \\
        --board-type square8 --num-players 2 \\
        --output data/training/square8_2p.npz \\
        --use-cache

    # Force re-export even with valid cache
    python scripts/export_replay_dataset.py \\
        --db data/games/consolidated.db \\
        --board-type square8 --num-players 2 \\
        --output data/training/square8_2p.npz \\
        --use-cache --force-export
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

# A direct invocation (also from a sibling wrapper) starts in scripts/.
if not __package__:
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

from app.config.s3_switch import S3_SWITCH, s3_enabled
from app.db import GameReplayDB
from app.models import BoardType
from app.training.canonical_sources import enforce_canonical_sources
from app.training.export_cache import get_export_cache
from app.training.export_core import (
    compute_multi_player_values,
    encode_state_with_history,
    merge_policy_targets,
    positive_policy_weights,
    resolve_multiplayer_outcome,
    value_from_final_ranking,
    value_from_final_winner,
)
from app.training.export_source_policy import (
    _categorize_game_source,
    _human_or_sandbox_game_is_training_ready,
    _is_truthy_db_value,
    _metadata_dict_from_game_meta,
    source_is_eligible,
)

# Keep the established CLI and Python import paths while sharing the implementation.
from app.training.replay_export import (
    DB_LOCK_INITIAL_WAIT,
    DB_LOCK_MAX_RETRIES,
    DB_LOCK_MAX_WAIT,
    DISK_SPACE_SAFETY_MARGIN_MB,
    HAS_FULL_HEURISTIC_EXTRACTOR,
    HAS_HEURISTIC_EXTRACTOR,
    HAS_QUALITY_SCORER,
    HAS_SOURCE_WEIGHTING,
    NPZ_COMPRESSION_RATIO,
    _check_disk_space_for_export,
    _estimate_npz_size,
    _is_db_locked_error,
    _normalize_db_move_key,
    _normalize_hex_board_size,
    _normalize_hex_move_coords,
    _open_db_with_retry,
    build_encoder,
    compute_combined_weights,
    compute_game_quality_from_params,
    export_replay_dataset_multi,
)
from app.training.replay_filter import REPLAY_FILTER_VERSION
from scripts.lib.cli import BOARD_TYPE_MAP

if HAS_HEURISTIC_EXTRACTOR:
    from app.training.replay_export import extract_full_heuristic_features, extract_heuristic_features

logger = logging.getLogger(__name__)

# Unified game discovery
try:
    from app.utils.game_discovery import GameDiscovery
    HAS_GAME_DISCOVERY = True
except ImportError:
    HAS_GAME_DISCOVERY = False
    GameDiscovery = None


def _enforce_canonical_db_policy(
    db_paths: list[str],
    output_path: str,
    *,
    allow_noncanonical: bool,
) -> None:
    """Refuse to label outputs as canonical when source DBs are non-canonical."""
    if allow_noncanonical:
        return

    if not os.path.basename(output_path).startswith("canonical_"):
        return

    noncanonical = [path for path in db_paths if not os.path.basename(path).startswith("canonical_")]
    if noncanonical:
        joined = ", ".join(noncanonical)
        raise SystemExit(
            "[export-replay-dataset] Refusing to export canonical_* dataset from non-canonical DB(s): "
            f"{joined}\n"
            "Use an experimental_ output for diagnostic exports."
        )


def _check_remote_data_sources(
    board_type: str, num_players: int, local_db_paths: list[str]
) -> None:
    """Check remote sources for additional game data (January 2026).

    This is informational only - it logs what data is available remotely
    so users know if they should run sync before export.

    Args:
        board_type: Board type (e.g., "hex8")
        num_players: Number of players
        local_db_paths: List of local database paths already discovered
    """
    config_key = f"{board_type}_{num_players}p"
    remote_sources: list[tuple[str, int]] = []

    # 1. Check OWC external drive for databases
    try:
        import subprocess

        owc_host = os.environ.get("OWC_HOST", "mac-studio")
        owc_path = os.environ.get("OWC_BASE_PATH", "/Volumes/RingRift-Data")

        # Quick SSH check for OWC databases
        result = subprocess.run(
            [
                "ssh",
                "-o",
                "ConnectTimeout=5",
                owc_host,
                f"find {owc_path}/games -name '*{config_key}*.db' 2>/dev/null | wc -l",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            owc_count = int(result.stdout.strip())
            if owc_count > 0:
                remote_sources.append((f"OWC ({owc_host})", owc_count))
    except Exception:
        pass  # OWC not available, skip silently

    # 2. Check S3 for archived databases
    try:
        import subprocess

        s3_bucket = os.environ.get("RINGRIFT_S3_BUCKET", "ringrift-models-20251214")
        result = subprocess.run(
            [
                "aws",
                "s3",
                "ls",
                f"s3://{s3_bucket}/consolidated/games/",
                "--recursive",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode == 0:
            # Count matching files
            s3_count = sum(
                1 for line in result.stdout.splitlines() if config_key in line
            )
            if s3_count > 0:
                remote_sources.append(("S3", s3_count))
    except Exception:
        pass  # S3 not available, skip silently

    # 3. Check ClusterManifest for games on other nodes
    try:
        from app.distributed.cluster_manifest import get_cluster_manifest

        manifest = get_cluster_manifest()
        remote_games = manifest.get_game_count(config_key)
        if remote_games > 0:
            remote_sources.append(("P2P Cluster", remote_games))
    except Exception:
        pass  # Manifest not available, skip silently

    # Report findings
    if remote_sources:
        print(f"\n[REMOTE DATA] Additional data available for {config_key}:")
        for source, count in remote_sources:
            if "games" in source.lower() or "P2P" in source:
                print(f"  - {source}: ~{count:,} games")
            else:
                print(f"  - {source}: {count} database(s)")
        print(
            "  Tip: Run 'python scripts/master_loop.py' or sync daemons to fetch remote data.\n"
        )


def _row_value(row: sqlite3.Row, key: str, default: Any = None) -> Any:
    """Return a row value without assuming every legacy DB has every column."""
    try:
        return row[key]
    except (IndexError, KeyError):
        return default


def _game_metadata_from_row(row: sqlite3.Row) -> dict:
    raw = _row_value(row, "metadata_json")
    if not raw:
        return {}
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def build_provenance_report(
    db_paths: list[str],
    *,
    board_type: str | None = None,
    num_players: int | None = None,
    include_sources: set[str] | None = None,
    exclude_sources: set[str] | None = None,
) -> dict[str, Any]:
    """Summarize replay data provenance without exporting samples."""
    totals = {
        "total_games_found": 0,
        "games_by_source": Counter(),
        "games_by_parity_status": Counter(),
        "games_excluded": 0,
        "games_excluded_by_reason": Counter(),
        "games_with_quarantine_source": 0,
    }
    date_min: str | None = None
    date_max: str | None = None
    db_reports: list[dict[str, Any]] = []

    for db_path in db_paths:
        db_report = {
            "db_path": db_path,
            "total_games_found": 0,
            "games_by_source": Counter(),
            "games_by_parity_status": Counter(),
            "games_excluded": 0,
            "games_excluded_by_reason": Counter(),
            "games_with_quarantine_source": 0,
            "date_range": {"created_at_min": None, "created_at_max": None},
            "error": None,
        }

        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            conditions: list[str] = []
            params: list[Any] = []
            if board_type is not None:
                conditions.append("board_type = ?")
                params.append(board_type)
            if num_players is not None:
                conditions.append("num_players = ?")
                params.append(num_players)
            where_clause = " AND ".join(conditions) if conditions else "1=1"
            rows = conn.execute(
                f"SELECT * FROM games WHERE {where_clause} ORDER BY created_at ASC",
                params,
            ).fetchall()
        except sqlite3.Error as exc:
            db_report["error"] = str(exc)
            db_reports.append(db_report)
            continue
        finally:
            try:
                conn.close()
            except (NameError, sqlite3.Error):
                pass

        for row in rows:
            metadata_dict = _game_metadata_from_row(row)
            meta = dict(row)
            source_raw = str(_row_value(row, "source") or metadata_dict.get("source") or "unknown")
            source_key = _categorize_game_source(source_raw)
            parity_status = str(
                _row_value(row, "parity_status")
                or metadata_dict.get("parity_status")
                or "pending"
            )
            created_at = _row_value(row, "created_at")

            db_report["total_games_found"] += 1
            totals["total_games_found"] += 1
            db_report["games_by_source"][source_key] += 1
            totals["games_by_source"][source_key] += 1
            db_report["games_by_parity_status"][parity_status] += 1
            totals["games_by_parity_status"][parity_status] += 1

            if created_at:
                created_str = str(created_at)
                db_min = db_report["date_range"]["created_at_min"]
                db_max = db_report["date_range"]["created_at_max"]
                db_report["date_range"]["created_at_min"] = (
                    created_str if db_min is None or created_str < db_min else db_min
                )
                db_report["date_range"]["created_at_max"] = (
                    created_str if db_max is None or created_str > db_max else db_max
                )
                date_min = created_str if date_min is None or created_str < date_min else date_min
                date_max = created_str if date_max is None or created_str > date_max else date_max

            exclusion_reasons: list[str] = []
            if "quarantine" in source_raw.lower():
                exclusion_reasons.append("quarantine_source")
                db_report["games_with_quarantine_source"] += 1
                totals["games_with_quarantine_source"] += 1
            if _is_truthy_db_value(_row_value(row, "excluded_from_training", 0)) or _is_truthy_db_value(
                metadata_dict.get("excluded_from_training", False)
            ):
                exclusion_reasons.append("excluded_from_training")
            if not _human_or_sandbox_game_is_training_ready(meta, metadata_dict):
                exclusion_reasons.append("human_or_sandbox_not_training_ready")
            if include_sources is not None and "all" not in include_sources and source_key not in include_sources:
                exclusion_reasons.append("source_not_included")
            if exclude_sources is not None and source_key in exclude_sources:
                exclusion_reasons.append("source_excluded")

            if exclusion_reasons:
                db_report["games_excluded"] += 1
                totals["games_excluded"] += 1
                for reason in sorted(set(exclusion_reasons)):
                    db_report["games_excluded_by_reason"][reason] += 1
                    totals["games_excluded_by_reason"][reason] += 1

        db_reports.append(db_report)

    def _plain(report: dict[str, Any]) -> dict[str, Any]:
        return {
            **report,
            "games_by_source": dict(sorted(report["games_by_source"].items())),
            "games_by_parity_status": dict(sorted(report["games_by_parity_status"].items())),
            "games_excluded_by_reason": dict(sorted(report["games_excluded_by_reason"].items())),
        }

    return {
        "db_paths": db_paths,
        "filters": {
            "board_type": board_type,
            "num_players": num_players,
            "include_sources": sorted(include_sources) if include_sources else None,
            "exclude_sources": sorted(exclude_sources) if exclude_sources else None,
        },
        "total_games_found": totals["total_games_found"],
        "games_by_source": dict(sorted(totals["games_by_source"].items())),
        "games_by_parity_status": dict(sorted(totals["games_by_parity_status"].items())),
        "games_excluded": totals["games_excluded"],
        "games_excluded_by_reason": dict(sorted(totals["games_excluded_by_reason"].items())),
        "games_with_quarantine_source": totals["games_with_quarantine_source"],
        "date_range": {"created_at_min": date_min, "created_at_max": date_max},
        "databases": [_plain(report) for report in db_reports],
    }


def _build_source_filters_from_args(args: argparse.Namespace) -> tuple[set[str] | None, set[str] | None]:
    """Build include/exclude source sets using the exporter's CLI contract."""
    include_sources: set[str] | None = None
    exclude_sources: set[str] | None = None

    if args.include_gauntlet or args.include_tournaments or args.include_human or args.sources:
        include_sources = {"selfplay"}
        if args.include_gauntlet:
            include_sources.add("gauntlet")
        if args.include_tournaments:
            include_sources.add("tournament")
        if args.include_human:
            include_sources.update({"human", "human_vs_ai", "sandbox"})
        if args.sources:
            for source in args.sources.split(","):
                source = source.strip().lower()
                if source:
                    include_sources.add(source)

    if args.exclude_sources:
        exclude_sources = set()
        for source in args.exclude_sources.split(","):
            source = source.strip().lower()
            if source:
                exclude_sources.add(source)

    return include_sources, exclude_sources


def export_replay_dataset(
    db_path: str,
    board_type: BoardType,
    num_players: int,
    output_path: str,
    *,
    history_length: int = 3,
    feature_version: int = 2,
    sample_every: int = 1,
    max_games: int | None = None,
    max_samples: int | None = None,
    require_completed: bool = False,
    min_moves: int | None = None,
    max_moves: int | None = None,
    max_move_index: int | None = None,
    use_rank_aware_values: bool = True,
    parity_fixtures_dir: str | None = None,
    exclude_recovery: bool = False,
    use_board_aware_encoding: bool = True,  # Default to board-aware encoding (not legacy MAX_N)
    append: bool = False,
    encoder_version: str = "default",
    require_moves: bool = True,
    min_quality: float | None = None,
    min_elo: float | None = None,  # January 2026: Elo-gated training
    fail_on_orphans: bool = True,
    quality_tier: str | None = None,  # January 2026: Quality tier filtering
    policy_targets: str = "all",
    learn_from: str = "all",
) -> None:
    """
    Export training samples from a single GameReplayDB into an NPZ dataset.

    This is a convenience wrapper around export_replay_dataset_multi for
    single-database exports. For multi-source exports with deduplication,
    use export_replay_dataset_multi directly.
    """
    # Delegate to multi-source function with single DB
    export_replay_dataset_multi(
        db_paths=[db_path],
        board_type=board_type,
        num_players=num_players,
        output_path=output_path,
        history_length=history_length,
        feature_version=feature_version,
        sample_every=sample_every,
        max_games=max_games,
        max_samples=max_samples,
        require_completed=require_completed,
        min_moves=min_moves,
        max_moves=max_moves,
        max_move_index=max_move_index,
        use_rank_aware_values=use_rank_aware_values,
        parity_fixtures_dir=parity_fixtures_dir,
        exclude_recovery=exclude_recovery,
        use_board_aware_encoding=use_board_aware_encoding,
        append=append,
        require_moves=require_moves,
        encoder_version=encoder_version,
        min_quality=min_quality,
        min_elo=min_elo,
        fail_on_orphans=fail_on_orphans,
        quality_tier=quality_tier,
        policy_targets=policy_targets,
        learn_from=learn_from,
    )


def _fetch_remote_databases(
    board_type: str,
    num_players: int,
    include_remote: bool,
    include_s3: bool,
    include_owc: bool,
    target_dir: str,
) -> list[str]:
    """Fetch game databases from remote sources.

    January 2026: Enables cluster-wide data aggregation for export.

    Args:
        board_type: Board type (hex8, square8, etc.)
        num_players: Number of players (2, 3, 4)
        include_remote: Fetch from P2P cluster nodes
        include_s3: Fetch from S3
        include_owc: Fetch from OWC drive
        target_dir: Directory to store fetched databases

    Returns:
        List of paths to fetched database files
    """
    if include_s3 and not s3_enabled():
        print(f"[REMOTE] Not fetching from S3, as {S3_SWITCH} is off")
        include_s3 = False

    if not (include_remote or include_s3 or include_owc):
        return []

    try:
        import asyncio
        from pathlib import Path

        from app.utils.remote_game_fetcher import FetchConfig, RemoteGameFetcher

        config_key = f"{board_type}_{num_players}p"
        print(f"[REMOTE] Fetching databases from remote sources for {config_key}...")

        # Configure fetcher
        config = FetchConfig(
            fetch_from_p2p=include_remote,
            fetch_from_s3=include_s3,
            fetch_from_owc=include_owc,
            default_target_dir=Path(target_dir),
        )
        fetcher = RemoteGameFetcher(config)

        # Run async fetch
        async def do_fetch():
            return await fetcher.fetch_all_for_config(
                config_key=config_key,
                target_dir=Path(target_dir),
            )

        paths = asyncio.run(do_fetch())

        fetched_paths = [str(p) for p in paths]
        if fetched_paths:
            print(f"[REMOTE] Fetched {len(fetched_paths)} databases from remote sources")
            for p in fetched_paths:
                print(f"  {p}")
        else:
            print("[REMOTE] No remote databases found")

        return fetched_paths

    except ImportError as e:
        print(f"[REMOTE] RemoteGameFetcher not available: {e}")
        return []
    except Exception as e:
        print(f"[REMOTE] Error fetching remote databases: {e}")
        return []


def _check_remote_data_sources(board_type: str, num_players: int, db_paths: list[str]) -> None:
    """Check and log remote data source availability (informational only).

    This is a legacy function that logs available remote sources.
    Use --include-remote/--include-s3/--include-owc to actually fetch data.
    """
    try:
        import asyncio

        from app.utils.unified_game_aggregator import get_unified_game_aggregator

        async def check():
            aggregator = get_unified_game_aggregator()
            counts = await aggregator.get_total_games(
                board_type, num_players,
                include_remote=True,
                include_s3=True,
                include_owc=True,
            )
            return counts

        counts = asyncio.run(check())

        # Only log if there's significant remote data not in local paths
        local_count = counts.sources.get("local", 0)
        remote_total = counts.total_games - local_count

        if remote_total > 0:
            print("\n[INFO] Additional games available from remote sources:")
            for source, count in counts.sources.items():
                if source != "local" and count > 0:
                    print(f"  {source}: {count:,} games")
            print("  Use --include-remote/--include-s3/--include-owc to fetch\n")

    except ImportError:
        pass  # Aggregator not available
    except Exception as e:
        print(f"[DEBUG] Error checking remote sources: {e}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export NN training samples from existing GameReplayDB replays.",
    )
    parser.add_argument(
        "--db",
        type=str,
        action="append",
        dest="db_paths",
        help=(
            "Path to a GameReplayDB SQLite file. Can be specified multiple times "
            "for multi-source export. Each game is used once, even if copies have other ids. "
            "Example: --db db1.db --db db2.db. "
            "Required unless --use-discovery is specified."
        ),
    )
    parser.add_argument(
        "--use-discovery",
        action="store_true",
        help=(
            "Use unified GameDiscovery to automatically find all databases "
            "for the specified board-type and num-players. "
            "When enabled, --db is optional."
        ),
    )
    parser.add_argument(
        "--skip-remote-check",
        action="store_true",
        help=(
            "Skip the remote data source check when using --use-discovery. "
            "This avoids file handle exhaustion with many databases (500+). "
            "Use this flag for local-only exports or when remote sources are unavailable."
        ),
    )
    parser.add_argument(
        "--board-type",
        type=str,
        choices=["square8", "square19", "hex8", "hexagonal"],
        default=None,
        help="Board type to filter games by. Required for NPZ export; optional for --provenance-report.",
    )
    parser.add_argument(
        "--num-players",
        type=int,
        choices=[2, 3, 4],
        default=None,
        help="Number of players to filter games by. Required for NPZ export; optional for --provenance-report.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output .npz dataset. Required unless --provenance-report is used.",
    )
    parser.add_argument(
        "--provenance-report",
        action="store_true",
        help=(
            "Print a JSON provenance summary for the selected replay DBs and exit. "
            "Does not create an NPZ file or modify source databases."
        ),
    )
    parser.add_argument(
        "--provenance-report-output",
        type=str,
        default=None,
        help="Optional path to write the --provenance-report JSON instead of stdout.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help=(
            "Append to an existing output NPZ if present (legacy behavior). "
            "Default is to archive any existing output and rebuild from scratch."
        ),
    )
    parser.add_argument(
        "--history-length",
        type=int,
        default=3,
        help="Number of past feature frames to stack (default: 3).",
    )
    parser.add_argument(
        "--feature-version",
        type=int,
        default=2,
        help=(
            "Feature encoding version for global feature layout (default: 2). "
            "Use 1 to keep legacy hex globals without chain/FE flags."
        ),
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=1,
        help="Use every Nth move as a training sample (default: 1 = every move).",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Positive cap on games to process (default: all).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Positive cap on new samples, including a partial last game "
             "(default: RINGRIFT_MAX_EXPORT_SAMPLES when set, otherwise unlimited).",
    )
    parser.add_argument(
        "--require-completed",
        action="store_true",
        help="Only include games that completed normally (not timeout/disconnect).",
    )
    parser.add_argument(
        "--min-moves",
        type=int,
        default=None,
        help="Minimum move count to include a game (filters out trivially short games).",
    )
    parser.add_argument(
        "--max-moves",
        type=int,
        default=None,
        help="Maximum move count to include a game (filters out abnormally long games).",
    )
    parser.add_argument(
        "--min-elo",
        type=float,
        default=None,
        help=(
            "Minimum generator model Elo to include a game. Games from weaker models are "
            "filtered out. This implements Elo-gated training for quality-focused improvement. "
            "Default: None (include all games). Recommended: 1050 for iterative improvement."
        ),
    )
    parser.add_argument(
        "--max-move-index",
        type=int,
        default=None,
        help=(
            "Maximum move index to sample within each game (limits replay depth). "
            "Use this to speed up export for games with many moves by only sampling "
            "early-game positions where replay is fast. E.g., --max-move-index 100 "
            "only samples moves 0-100 regardless of game length."
        ),
    )
    parser.add_argument(
        "--no-rank-aware-values",
        action="store_true",
        help="Use binary winner/loser values instead of rank-aware values for multiplayer.",
    )
    parser.add_argument(
        "--parity-fixtures-dir",
        type=str,
        default=None,
        help=(
            "Optional directory containing TS↔Python replay parity fixtures "
            "(as produced by scripts/check_ts_python_replay_parity.py "
            "with --emit-fixtures-dir). When provided, export only uses "
            "pre-divergence states per game."
        ),
    )
    parser.add_argument(
        "--exclude-recovery",
        action="store_true",
        help=(
            "Exclude games that contain recovery slide moves. "
            "Use this for training data purity when recovery rules have changed."
        ),
    )
    parser.add_argument(
        "--min-quality",
        type=float,
        default=None,
        help=(
            "Minimum quality score (0.0-1.0) to include a game. Uses UnifiedQualityScorer "
            "to evaluate game quality based on completion status, move count, and source. "
            "Recommended: 0.5 for adequate+ quality, 0.7 for good+ quality."
        ),
    )
    parser.add_argument(
        "--quality-tier",
        type=str,
        choices=["bootstrap", "standard", "quality", "ultimate"],
        default=None,
        help=(
            "Filter games by quality tier based on engine mode (Jan 2026). "
            "bootstrap: All data (no filtering). "
            "standard: Exclude gpu_heuristic and heuristic-only (no tree search). "
            "quality: Only mcts/gumbel-mcts/mixed games (tree search enabled). "
            "ultimate: Only gumbel-mcts games (highest quality data)."
        ),
    )
    parser.add_argument(
        "--policy-targets",
        type=str,
        choices=["all", "search"],
        default="all",
        help=(
            "Which stored moves provide a policy target (default: all, unchanged). "
            "'search' teaches move targets only from search probabilities or search-chosen "
            "moves, storing empty policy targets on other positions so they still teach value. "
            "Note: with --filter-empty-policies, and in loaders whose own default filters "
            "empty policies, positions with empty targets disappear for the value too."
        ),
    )
    parser.add_argument(
        "--learn-from",
        type=str,
        choices=["all", "measured"],
        default="all",
        help=(
            "Which self-play games may enter training (default: all, unchanged). "
            "With 'all', a game's weight in training can depend on words in its 'source' "
            "(for simulator games, the name of the imported file). "
            "'measured' admits only games from measured players listed in "
            "app/training/learnable_games.py with equal source weight 1, and requires "
            "--policy-targets search."
        ),
    )
    parser.add_argument(
        "--board-aware-encoding",
        action="store_true",
        default=True,  # Now the default - flag kept for backwards compatibility
        help=(
            "[DEFAULT] Use board-specific policy encoding (compact action space). "
            "square8: 7000 actions, square19: 67000 actions. "
            "This is now the default. Use --legacy-max-n-encoding for old behavior."
        ),
    )
    parser.add_argument(
        "--legacy-max-n-encoding",
        action="store_true",
        help=(
            "DEPRECATED: Use legacy MAX_N=19 policy encoding (~59000 actions for all boards). "
            "This produces training data incompatible with v3/v4 models. "
            "Only use for reproducing old experiments."
        ),
    )
    parser.add_argument(
        "--encoder-version",
        type=str,
        choices=["default", "v2", "v3"],
        default="default",
        help=(
            "Encoder version for hex boards. "
            "'default' maps to 'v3' (recommended), "
            "'v2' uses HexStateEncoder (10 channels for HexNeuralNet_v2), "
            "'v3' uses HexStateEncoderV3 (16 channels for HexNeuralNet_v3). "
            "Hex boards ALWAYS use specialized encoders for consistent shapes. "
            "NOTE: Use --canonical-model to auto-detect from existing model."
        ),
    )
    parser.add_argument(
        "--canonical-model",
        type=str,
        default=None,
        help=(
            "Path to canonical model to match encoder version. "
            "Auto-detects the correct encoder version from the model's architecture. "
            "This ensures training data is compatible with the target model. "
            "Example: --canonical-model models/canonical_hex8_2p.pth. "
            "If not specified, falls back to config-based canonical model lookup."
        ),
    )
    parser.add_argument(
        "--no-require-moves",
        action="store_true",
        help=(
            "Disable the require_moves filter. By default, only games with "
            "actual move data in the game_moves table are included. Use this "
            "flag to include games without move data (they will be skipped "
            "anyway, but without this optimization the query is slower)."
        ),
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help=(
            "Enable incremental export caching. Skips export if source DBs "
            "haven't changed since last export. Significantly speeds up "
            "repeated training runs."
        ),
    )
    parser.add_argument(
        "--force-export",
        action="store_true",
        help=(
            "Force re-export even if cache indicates no changes. "
            "Use with --use-cache to rebuild cache."
        ),
    )
    parser.add_argument(
        "--single-threaded",
        action="store_true",
        help=(
            "Disable parallel encoding and use single-threaded mode. "
            "Default is parallel mode which is 10-20x faster on multi-core systems."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Number of worker processes for parallel mode (default: CPU count - 1). "
            "Set to 1 for single-threaded mode (same as --single-threaded)."
        ),
    )
    parser.add_argument(
        "--allow-noncanonical",
        action="store_true",
        help=(
            "Allow exporting from non-canonical DBs even when the output name "
            "starts with canonical_. Use for legacy/experimental datasets only."
        ),
    )
    parser.add_argument(
        "--allow-pending-gate",
        action="store_true",
        help=(
            "Allow DBs marked pending_gate in TRAINING_DATA_REGISTRY.md "
            "(still requires gate summary to be canonical_ok when present)."
        ),
    )
    parser.add_argument(
        "--strict/--no-strict",
        dest="strict",
        action="store_true",
        default=True,
        help=(
            "Strict mode (default: on): Reject databases with games that have "
            "insufficient move data (< 5 moves). This prevents exporting training "
            "data from databases with incomplete or corrupted game records. "
            "Use --no-strict to export anyway with a warning (NOT RECOMMENDED)."
        ),
    )
    parser.add_argument(
        "--no-strict",
        dest="strict",
        action="store_false",
        help="Disable strict mode - allow databases with incomplete move data (NOT RECOMMENDED).",
    )
    parser.add_argument(
        "--registry",
        type=str,
        default=None,
        help="Path to TRAINING_DATA_REGISTRY.md (default: repo root)",
    )
    parser.add_argument(
        "--include-heuristics",
        action="store_true",
        help=(
            "Include heuristic features for v5/v5-heavy model training. "
            "Extracts 21 component scores per state from the heuristic AI "
            "(territory, threats, connectivity, mobility, etc). Fast O(1) extraction. "
            "Adds 'heuristics' array to NPZ output. Works in both parallel and single-threaded mode."
        ),
    )
    parser.add_argument(
        "--full-heuristics",
        action="store_true",
        help=(
            "Use full 49-feature heuristic extraction (maximum strength mode). "
            "Requires --include-heuristics. Uses linear weight decomposition "
            "instead of fast component scores. Slower (O(50) vs O(1) per state) "
            "but captures all heuristic knowledge including line patterns, swap "
            "evaluation, and recovery mechanics. Best for training maximum-strength models."
        ),
    )
    parser.add_argument(
        "--quality-weighted",
        action="store_true",
        help=(
            "Export sample weights based on source quality and data freshness. "
            "Adds 'sample_weights' array to NPZ output for use in weighted training. "
            "High-quality engines (gumbel, mcts) get 3x weight, recent games get "
            "higher weight via exponential decay (half-life=3 days). "
            "December 2025: Improves training convergence by 15-25%%."
        ),
    )
    # Source filtering flags (December 2025 - Phase 5 Unified NN/NNUE training)
    parser.add_argument(
        "--include-gauntlet",
        action="store_true",
        help=(
            "Include games from gauntlet evaluations in addition to selfplay. "
            "Gauntlet games have higher search quality (longer time controls) "
            "and diverse opponents. Adds ~5-20%% more training data per config. "
            "December 2025: Enables training from evaluation games."
        ),
    )
    parser.add_argument(
        "--include-tournaments",
        action="store_true",
        help=(
            "Include games from tournament play in addition to selfplay. "
            "Tournament games feature strong opponents and varied playstyles. "
            "Use for training robust models that generalize well. "
            "December 2025: Part of unified NN/NNUE training pipeline."
        ),
    )
    parser.add_argument(
        "--include-human",
        action="store_true",
        help=(
            "Include sandbox sources in the selection. The registry excludes human games. "
            "Only independently checked AI-only sandbox games can pass this filter."
        ),
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=None,
        help=(
            "Comma-separated list of source types to include. "
            "Options: selfplay, gauntlet, tournament, human, all. "
            "Default (None) includes only selfplay. "
            "Example: --sources selfplay,gauntlet,tournament"
        ),
    )
    parser.add_argument(
        "--exclude-sources",
        type=str,
        default=None,
        help=(
            "Comma-separated list of source types to exclude. "
            "Applied after --sources filtering. "
            "Example: --exclude-sources human"
        ),
    )
    # January 2026: Remote source fetching flags
    parser.add_argument(
        "--include-remote",
        action="store_true",
        help=(
            "Fetch game databases from P2P cluster nodes before export. "
            "Uses RemoteGameFetcher to download from other nodes in the cluster. "
            "Fetched DBs are stored in data/games/fetched/ and included in export. "
            "January 2026: Enables cluster-wide data aggregation."
        ),
    )
    parser.add_argument(
        "--include-s3",
        action="store_true",
        help=(
            "Fetch game databases from AWS S3 before export. "
            "Downloads from s3://ringrift-models-20251214/consolidated/games/. "
            "Requires AWS credentials configured. "
            "January 2026: Enables S3 data integration."
        ),
    )
    parser.add_argument(
        "--include-owc",
        action="store_true",
        help=(
            "Fetch game databases from OWC external drive before export. "
            "Downloads from mac-studio:/Volumes/RingRift-Data/selfplay_repository/. "
            "Requires SSH key access to OWC host. "
            "January 2026: Enables OWC data integration."
        ),
    )
    parser.add_argument(
        "--fetch-target-dir",
        type=str,
        default="data/games/fetched",
        help="Directory to store fetched remote databases (default: data/games/fetched)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, archive_existing: bool = False) -> int:
    args = _parse_args(argv)
    from app.coordination.event_router import send_only

    send_only()  # The cluster manifest listens for new games, which is for the master loop

    # Automation, cluster topology and environment variables cannot promote data.
    from app.training.training_exclusions import check_export_path

    if not args.provenance_report:
        check_export_path(args.output, noncanonical=args.allow_noncanonical)

    include_sources, exclude_sources = _build_source_filters_from_args(args)

    if args.provenance_report:
        db_paths = args.db_paths or []
        if not db_paths:
            raise ValueError("--provenance-report requires at least one --db path")
        report = build_provenance_report(
            db_paths,
            board_type=args.board_type,
            num_players=args.num_players,
            include_sources=include_sources,
            exclude_sources=exclude_sources,
        )
        output = json.dumps(report, indent=2, sort_keys=True)
        if args.provenance_report_output:
            Path(args.provenance_report_output).write_text(output + "\n")
        else:
            print(output)
        return 0

    if args.board_type is None:
        raise ValueError("--board-type is required unless --provenance-report is used")
    if args.num_players is None:
        raise ValueError("--num-players is required unless --provenance-report is used")
    if args.output is None:
        raise ValueError("--output is required unless --provenance-report is used")

    board_type = BOARD_TYPE_MAP[args.board_type]
    if args.history_length < 0:
        raise ValueError("--history-length must be >= 0")
    if args.sample_every < 1:
        raise ValueError("--sample-every must be >= 1")

    from app.training.export_source_policy import resolve_sample_limit
    from app.training.learnable_games import validate_learn_from_options

    args.max_samples = resolve_sample_limit(args.max_games, getattr(args, "max_samples", None))

    validate_learn_from_options(
        args.learn_from,
        policy_targets=args.policy_targets,
        quality_tier=args.quality_tier,
        quality_weighted=args.quality_weighted,
    )

    # Handle encoding flag logic: --legacy-max-n-encoding overrides default
    use_board_aware = not getattr(args, 'legacy_max_n_encoding', False)
    if not use_board_aware:
        print("[WARNING] Using deprecated legacy_max_n encoding - data will be incompatible with v3/v4 models")
    # Override args.board_aware_encoding for downstream code
    args.board_aware_encoding = use_board_aware

    # January 2026: Auto-detect encoder version from canonical model (FAIL-FAST)
    # This prevents architecture mismatches between training data and target model
    canonical_model_path = getattr(args, 'canonical_model', None)
    if canonical_model_path is None:
        # Try to find canonical model automatically
        config_key = f"{args.board_type}_{args.num_players}p"
        auto_canonical = f"models/canonical_{config_key}.pth"
        if os.path.exists(auto_canonical):
            canonical_model_path = auto_canonical
            print(f"[ARCHITECTURE] Auto-detected canonical model: {canonical_model_path}")

    if canonical_model_path:
        try:
            from app.ai.neural_net.architecture_registry import (
                get_encoder_version_from_checkpoint,
                validate_export_architecture_match,
            )
            detected_version = get_encoder_version_from_checkpoint(canonical_model_path)
            if detected_version:
                print(f"[ARCHITECTURE] Canonical model requires encoder: {detected_version}")
                # If user explicitly specified a conflicting version, fail fast
                if args.encoder_version not in ("default", detected_version):
                    print("[ARCHITECTURE ERROR] Encoder mismatch!")
                    print(f"  Canonical model: {canonical_model_path}")
                    print(f"  Model requires: {detected_version}")
                    print(f"  You specified: {args.encoder_version}")
                    print(f"  SOLUTION: Use --encoder-version {detected_version} or remove --encoder-version")
                    return 1
                # Auto-set the encoder version to match canonical model
                args.encoder_version = detected_version
                print(f"[ARCHITECTURE] Using encoder version: {args.encoder_version}")
        except Exception as e:
            print(f"[ARCHITECTURE WARNING] Could not detect encoder from {canonical_model_path}: {e}")
            print("  Proceeding with specified encoder version...")

    if board_type in (BoardType.HEXAGONAL, BoardType.HEX8) and args.encoder_version == "default":
        print("=" * 70)
        print("[ENCODER WARNING] No --encoder-version was given and none was found in a canonical model.")
        print("  This export writes v3 inputs (16 channels per position). A v2 network can't learn from them.")
        print("  For a v2 network: --encoder-version v2")
        print("=" * 70)

    # Handle database discovery
    # Discovery may add optional candidates. An explicit --db is a required input.
    required_sources = set(args.db_paths or [])
    db_paths = list(args.db_paths or [])

    if args.use_discovery:
        if not HAS_GAME_DISCOVERY:
            raise RuntimeError("--use-discovery requires GameDiscovery module")
        print(f"[DISCOVERY] Finding databases for {args.board_type} {args.num_players}p...")
        discovery = GameDiscovery()
        discovered_dbs = discovery.find_databases_for_config(args.board_type, args.num_players)
        for db_info in discovered_dbs:
            if db_info.game_count > 0 and str(db_info.path) not in db_paths:
                db_paths.append(str(db_info.path))
                print(f"  Found: {db_info.path} ({db_info.game_count:,} games)")
        if not db_paths:
            print("[DISCOVERY] No databases found for this configuration")
            return 1
        print(f"[DISCOVERY] Total: {len(db_paths)} databases")

        # Check remote sources for additional data (January 2026 enhancement)
        # Skip if --skip-remote-check is set (avoids file handle exhaustion with 500+ DBs)
        if not getattr(args, 'skip_remote_check', False):
            _check_remote_data_sources(args.board_type, args.num_players, db_paths)
        else:
            print("[DISCOVERY] Skipping remote data source check (--skip-remote-check)")

    # January 2026: Fetch from remote sources if requested
    if getattr(args, 'include_remote', False) or getattr(args, 'include_s3', False) or getattr(args, 'include_owc', False):
        remote_dbs = _fetch_remote_databases(
            board_type=args.board_type,
            num_players=args.num_players,
            include_remote=getattr(args, 'include_remote', False),
            include_s3=getattr(args, 'include_s3', False),
            include_owc=getattr(args, 'include_owc', False),
            target_dir=getattr(args, 'fetch_target_dir', 'data/games/fetched'),
        )
        for remote_db in remote_dbs:
            if remote_db not in db_paths:
                db_paths.append(remote_db)

    if not db_paths:
        raise ValueError("Either --db or --use-discovery must be specified")

    # Pre-export validation: Check each database for games with move data
    # This prevents silent export failures from databases without move data
    from app.training.data_quality import validate_database_for_export

    print("\n[PRE-EXPORT VALIDATION] Checking databases for move data...")
    valid_db_paths = []
    for db_path in db_paths:
        valid, msg = validate_database_for_export(
            db_path,
            board_type=args.board_type,
            num_players=args.num_players,
        )
        if not valid:
            if db_path in required_sources:
                raise ValueError(f"Required replay source failed validation: {db_path}: {msg}")
            print(f"  SKIP: {os.path.basename(db_path)}")
            print(f"        {msg}")
        else:
            if "WARNING" in msg:
                print(f"  WARN: {os.path.basename(db_path)}")
                print(f"        {msg}")
            else:
                print(f"  OK:   {os.path.basename(db_path)}")
            valid_db_paths.append(db_path)

    if not valid_db_paths:
        print("\n[ERROR] No valid databases found for export!")
        print("All databases either have no games or no move data in game_moves table.")
        print("\nCommon causes:")
        print("  1. JSONL-to-DB import didn't populate game_moves table")
        print("  2. Selfplay ran without move recording")
        print("\nTo fix, re-run selfplay with proper move recording, or use")
        print("scripts/jsonl_to_npz.py to convert JSONL directly to NPZ format.")
        return 1

    # Update db_paths to only include valid databases
    db_paths = valid_db_paths
    print(f"[PRE-EXPORT VALIDATION] {len(db_paths)} database(s) passed validation\n")

    # January 2026: Strict mode - validate move data completeness using MoveDataValidator
    # This enforces MIN_MOVES_REQUIRED across all export operations
    if args.strict:
        from app.db.move_data_validator import MIN_MOVES_REQUIRED, MoveDataValidator

        print(f"[STRICT MODE] Validating move data completeness (min {MIN_MOVES_REQUIRED} moves/game)...")
        strict_failures = []
        for db_path in db_paths:
            try:
                result = MoveDataValidator.validate_database(db_path)
                if not result.has_any_move_data:
                    strict_failures.append(
                        f"  {os.path.basename(db_path)}: No move data (metadata-only database)"
                    )
                elif result.has_inline_moves and not result.has_game_moves_table:
                    # Inline moves only - not a failure, just informational
                    print(f"  INFO: {os.path.basename(db_path)} ({result.inline_moves_count} games with inline moves)")
                elif result.invalid_count > 0:
                    strict_failures.append(
                        f"  {os.path.basename(db_path)}: {result.invalid_count}/{result.total_games} games "
                        f"have insufficient move data (<{MIN_MOVES_REQUIRED} moves)"
                    )
                else:
                    print(f"  OK:   {os.path.basename(db_path)} ({result.total_games} games, all have sufficient moves)")
            except Exception as e:
                strict_failures.append(f"  {os.path.basename(db_path)}: Validation error: {e}")

        if strict_failures:
            print("\n[STRICT MODE] FAILED - The following databases have incomplete move data:")
            for failure in strict_failures:
                print(failure)
            print(
                f"\nExport BLOCKED. Games without at least {MIN_MOVES_REQUIRED} moves are useless for training.\n"
                "Options:\n"
                "  1. Fix the source data (re-run selfplay with proper move recording)\n"
                "  2. Use --no-strict to export anyway (NOT RECOMMENDED - training will fail or produce poor models)\n"
            )
            return 1
        print(f"[STRICT MODE] All {len(db_paths)} database(s) passed strict validation\n")
    else:
        print("[WARNING] Running with --no-strict: Databases with incomplete move data may be included.")
        print("          This is NOT RECOMMENDED for production training.\n")

    _enforce_canonical_db_policy(
        db_paths,
        args.output,
        allow_noncanonical=bool(args.allow_noncanonical),
    )
    if not args.allow_noncanonical:
        if include_sources is not None and include_sources != {"selfplay"}:
            raise SystemExit("Only selfplay can enter canonical training. Use an experimental export for other sources.")
        include_sources = {"selfplay"}
    # Use central canonical source validation
    allowed_statuses = ["canonical"]
    enforce_canonical_sources(
        [Path(p) for p in db_paths],
        registry_path=Path(args.registry) if args.registry else None,
        allowed_statuses=allowed_statuses,
        allow_noncanonical=bool(args.allow_noncanonical),
        error_prefix="export-replay-dataset",
    )

    # Parse source filters (December 2025 - Phase 5 Unified NN/NNUE training)
    if include_sources is not None:
        if args.include_gauntlet:
            print("[SOURCE FILTER] Including gauntlet games")
        if args.include_tournaments:
            print("[SOURCE FILTER] Including tournament games")
        if args.include_human:
            print("[SOURCE FILTER] Considering sandbox AI games. Human games remain excluded.")
        if args.sources:
            print(f"[SOURCE FILTER] Sources: {', '.join(sorted(include_sources))}")

    # Build exclude set from --exclude-sources
    if exclude_sources:
        print(f"[SOURCE FILTER] Excluding: {', '.join(sorted(exclude_sources))}")

    # Determine parallelism: default is parallel unless --single-threaded or --workers=1
    use_parallel = not args.single_threaded and (args.workers is None or args.workers > 1)

    from app.training.export_source_policy import needs_serial_options

    if use_parallel and needs_serial_options(args) and not args.append:
        if not os.fspath(args.output).endswith(".npz"):
            args.output = os.fspath(args.output) + ".npz"
        print("[EXPORT] Using serial encoding to preserve requested filters and targets.")
        use_parallel = False
    elif use_parallel and needs_serial_options(args):
        raise ValueError("Use --workers 1 for append with serial filters")

    if use_parallel:
        if args.append:
            # NumPy adds a lowercase suffix even when the supplied name ends in .NPZ.
            name = os.fspath(args.output)
            target = Path(name if name.endswith(".npz") else name + ".npz")
            if target.exists():
                raise SystemExit(f"Parallel export cannot append to {target}. Choose a new --output path.")

        from scripts.export_replay_dataset_parallel import export_parallel
        num_workers = args.workers
        if num_workers is None:
            num_workers = max(1, (os.cpu_count() or 4) - 1)
        print(f"[PARALLEL] Using {num_workers} worker processes for encoding")
        from app.training.export_source_policy import RequiresSerialPolicy

        try:
            result = export_parallel(
                archive_existing=archive_existing,
                require_absent=args.append,
                include_sources=include_sources,
                exclude_sources=exclude_sources,
                db_paths=db_paths,
                board_type=board_type,
                num_players=args.num_players,
                output_path=args.output,
                num_workers=num_workers,
                encoder_version=args.encoder_version,
                history_length=args.history_length,
                feature_version=args.feature_version,
                sample_every=args.sample_every,
                max_games=args.max_games,
                max_samples=getattr(args, "max_samples", None),
                require_completed=args.require_completed,
                min_moves=args.min_moves,
                max_moves=args.max_moves,
                use_board_aware_encoding=args.board_aware_encoding,
                require_moves=not args.no_require_moves,
                use_cache=args.use_cache,
                force_export=args.force_export,
                include_heuristics=args.include_heuristics,
                full_heuristics=args.full_heuristics,
            )
        except RequiresSerialPolicy:
            # No workers or output writes have begun. Preserve the requested target.
            if args.append:
                raise
            print("[EXPORT] Using serial encoding to preserve stored search probabilities.")
            if not os.fspath(args.output).endswith(".npz"):
                args.output = os.fspath(args.output) + ".npz"
        else:
            # The exporter returns a sample count, including zero for a cache hit.
            return 0 if type(result) is int and result >= 0 else 1

    # Single-threaded mode (legacy, for debugging or when parallelism causes issues)
    print("[SINGLE-THREADED] Using sequential encoding (use --workers N for parallel mode)")

    # The cache and exporter must agree on every selection and encoding option.
    options = {
        "history_length": args.history_length,
        "feature_version": args.feature_version,
        "sample_every": args.sample_every,
        "max_games": args.max_games,
        "max_samples": getattr(args, "max_samples", None),
        "require_completed": args.require_completed,
        "min_moves": args.min_moves,
        "max_moves": args.max_moves,
        "max_move_index": args.max_move_index,
        "use_rank_aware_values": not args.no_rank_aware_values,
        "parity_fixtures_dir": args.parity_fixtures_dir,
        "exclude_recovery": args.exclude_recovery,
        "use_board_aware_encoding": args.board_aware_encoding,
        "append": bool(args.append),
        "encoder_version": args.encoder_version,
        "require_moves": not args.no_require_moves,
        "min_quality": args.min_quality,
        "min_elo": args.min_elo,
        "include_heuristics": args.include_heuristics,
        "full_heuristics": args.full_heuristics,
        # Source filtering (December 2025 - Phase 5 Unified NN/NNUE training)
        "include_sources": include_sources,
        "exclude_sources": exclude_sources,
        # Move data validation (January 2026 - Phase 6 Data Integrity)
        "fail_on_orphans": args.strict,
        # Quality-weighted sampling
        "quality_weighted": args.quality_weighted,
        # Quality tier filtering (January 2026 - Training Quality Fix)
        "quality_tier": args.quality_tier,
    }
    if getattr(args, "policy_targets", "all") != "all":
        options["policy_targets"] = args.policy_targets
    if getattr(args, "learn_from", "all") != "all":
        options["learn_from"] = args.learn_from

    # Check cache if enabled
    if args.use_cache:
        cache = get_export_cache()
        source_snapshot = cache.capture_sources(db_paths)
        export_context = {
            **options,
            "exporter": "serial",
            # Older entries can silently include a different environment cap.
            "publication_identity_version": 6,
            "evaluation_exclusions_version": 2,
            "replay_filter_version": REPLAY_FILTER_VERSION,
            "include_sources": sorted(include_sources) if include_sources is not None else None,
            "exclude_sources": sorted(exclude_sources) if exclude_sources is not None else None,
        }
        if getattr(args, "learn_from", "all") == "measured":
            from app.training.learnable_games import learn_from_spec

            export_context["learn_from"] = learn_from_spec()
        if not cache.needs_export(
            export_context=export_context,
            db_paths=db_paths,
            output_path=args.output,
            board_type=args.board_type,
            num_players=args.num_players,
            history_length=args.history_length,
            feature_version=args.feature_version,
            policy_encoding="board_aware" if args.board_aware_encoding else "legacy_max_n",
            # Parity fixture contents can change without modifying the DB.
            force=args.force_export or args.parity_fixtures_dir is not None,
            # Quality filter params - critical for cache key uniqueness (Dec 28, 2025)
            min_quality=args.min_quality,
            require_completed=args.require_completed,
            encoder_version=args.encoder_version,
            include_heuristics=args.include_heuristics,
            full_heuristics=args.full_heuristics,
        ):
            from app.training.training_exclusions import screen_existing

            screen_existing(args.output)
            cache_info = cache.get_cache_info(
                args.output,
                args.board_type,
                args.num_players,
                history_length=args.history_length,
                feature_version=args.feature_version,
                policy_encoding="board_aware" if args.board_aware_encoding else "legacy_max_n",
                # Quality filter params - critical for cache key uniqueness (Dec 28, 2025)
                min_quality=args.min_quality,
                require_completed=args.require_completed,
                encoder_version=args.encoder_version,
                include_heuristics=args.include_heuristics,
                full_heuristics=args.full_heuristics,
            )
            samples = cache_info.get("samples_exported", "?") if cache_info else "?"
            print("[CACHE HIT] Skipping export - source DBs unchanged since last export")
            print(f"  Output: {args.output}")
            print(f"  Cached samples: {samples}")
            return 0
        print("[CACHE MISS] Export needed - source DBs have changed")

        output_identity: list[int] | None = None

        def capture(info: os.stat_result) -> None:
            nonlocal output_identity
            output_identity = [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino]

        # Add the callback only after copying the serializable cache context.
        options["on_published"] = capture

    # Use multi-source export with deduplication
    published = export_replay_dataset_multi(
        db_paths=db_paths,
        board_type=board_type,
        num_players=args.num_players,
        output_path=args.output,
        **options,
    )

    # An empty selection leaves any earlier output intact. Never certify or
    # announce those bytes as the result of this request.
    if not published:
        return 1

    # Update cache if enabled
    if args.use_cache:
        # Read sample count from output file
        samples_exported = 0
        games_exported = 0
        try:
            with np.load(args.output, allow_pickle=True) as data:
                if "values" in data:
                    samples_exported = len(data["values"])
        except (FileNotFoundError, PermissionError, OSError, ValueError, KeyError):
            pass

        if output_identity is None:
            print("[CACHE] Skipping record because the published file identity is unavailable", file=sys.stderr)
        else:
            cache.record_export(
                output_identity=output_identity,
                source_snapshot=source_snapshot,
                export_context=export_context,
                db_paths=db_paths,
                output_path=args.output,
                board_type=args.board_type,
                num_players=args.num_players,
                history_length=args.history_length,
                feature_version=args.feature_version,
                policy_encoding="board_aware" if args.board_aware_encoding else "legacy_max_n",
                samples_exported=samples_exported,
                games_exported=games_exported,
                # Quality filter params - critical for cache key uniqueness (Dec 28, 2025)
                min_quality=args.min_quality,
                require_completed=args.require_completed,
                encoder_version=args.encoder_version,
                include_heuristics=args.include_heuristics,
                full_heuristics=args.full_heuristics,
            )
            print(f"[CACHE] Submitted export for caching: {samples_exported} samples")

    # Emit NPZ_EXPORT_COMPLETE event to trigger training
    try:
        import asyncio

        from app.coordination.event_emission_helpers import safe_emit_event_async

        # Read sample count from output file if not already done
        if not args.use_cache:
            samples_exported = 0
            try:
                with np.load(args.output, allow_pickle=True) as data:
                    if "values" in data:
                        samples_exported = len(data["values"])
            except (FileNotFoundError, PermissionError, OSError, ValueError, KeyError):
                pass

        async def _emit():
            await safe_emit_event_async(
                "NPZ_EXPORT_COMPLETE",
                {
                    "board_type": args.board_type,
                    "num_players": args.num_players,
                    "samples_exported": samples_exported,
                    "games_exported": games_exported if 'games_exported' in dir() else 0,
                    "output_path": args.output,
                    "success": True,
                    "feature_version": args.feature_version,
                    "encoder_version": args.encoder_version,
                },
                context="export_replay_dataset",
            )

        # Run async emission
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_emit())
        except RuntimeError:
            asyncio.run(_emit())

        print(f"[Event] Emitted NPZ_EXPORT_COMPLETE: {args.board_type}_{args.num_players}p, {samples_exported} samples")
    except ImportError:
        pass  # Event system not available
    except Exception as e:
        print(f"[Warning] Failed to emit export event: {e}")

    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
