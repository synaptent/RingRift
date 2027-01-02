#!/usr/bin/env python
"""
Parallel export of training samples from GameReplayDB replays.

NOTE: This is now the default behavior in export_replay_dataset.py.
You can use either script - export_replay_dataset.py now uses parallel
encoding by default (use --single-threaded to disable).

This module provides the ParallelEncoder class and export_parallel() function
that are used by export_replay_dataset.py for its default parallel mode.

Performance improvement: ~10-20x faster on multi-core systems.

Recommended usage (via main script):
    python scripts/export_replay_dataset.py \\
        --db data/games/jsonl_aggregated.db \\
        --board-type hexagonal \\
        --num-players 2 \\
        --output data/training/hex_2p_parallel.npz \\
        --workers 16

Direct usage (still supported):
    python scripts/export_replay_dataset_parallel.py \\
        --db data/games/jsonl_aggregated.db \\
        --board-type hexagonal \\
        --num-players 2 \\
        --output data/training/hex_2p_parallel.npz \\
        --encoder-version v3 \\
        --max-games 10000 \\
        --workers 16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

# Setup path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("RINGRIFT_FORCE_CPU", "1")

# Unified logging setup
from app.training.canonical_sources import enforce_canonical_sources
from scripts.lib.logging_config import setup_script_logging

logger = setup_script_logging("export_replay_dataset_parallel")

from app.db import GameReplayDB
from app.models import BoardType
from app.training.equal_games import Tally
from app.training.export_cache import get_export_cache
from app.training.replay_filter import REPLAY_FILTER_VERSION, filter_marks, left_out_report
from scripts.lib.cli import BOARD_TYPE_MAP


def load_games_from_db(
    db_paths: list[str],
    board_type: BoardType,
    num_players: int,
    max_games: int | None = None,
    require_completed: bool = False,
    min_moves: int | None = None,
    max_moves: int | None = None,
    require_moves: bool = True,
    *,
    include_sources: set[str] | None = None,
    exclude_sources: set[str] | None = None,
    strict_sources: bool = False,
    tally: Tally | None = None,
) -> list[dict[str, Any]]:
    """
    Load games from database(s) into memory for parallel processing.

    With strict_sources, raise on missing or unopenable inputs. Direct callers retain
    best-effort loading by default. All databases are read even with max_games, as a later
    one can hold a better copy of a game.

    Returns list of dicts with 'initial_state', 'moves', 'game_id'. All records of the same
    game are one entry, even under different ids, with the best first in 'copies'. A game
    equal to one that is kept for evaluation is not in the list, but counted in tally.
    NOTE: final_state is NOT computed here - workers compute it during encoding.
    This keeps the loading phase fast.
    """
    from app.training.equal_games import EQUALS_EVALUATION, evaluation_keys, game_key, make_copy
    from app.training.export_source_policy import _metadata_dict_from_game_meta, source_is_eligible
    from app.training.replay_filter import unreadable_report, with_right_board_size

    if max_games is not None and max_games <= 0:
        return []

    from app.training.training_exclusions import reserved_in_sources

    reserved = reserved_in_sources(db_paths) if include_sources == {"selfplay"} else set()
    kept_out = evaluation_keys(db_paths, reserved, board_type, num_players)
    loaded: dict[str, dict[str, Any]] = {}  # By the key of the game
    refused = set()

    query_filters = {
        "board_type": board_type,
        "num_players": num_players,
        "require_moves": require_moves,
        "limit": max(500_000, max_games or 0),
    }
    if min_moves is not None:
        query_filters["min_moves"] = min_moves
    if max_moves is not None:
        query_filters["max_moves"] = max_moves

    def rows(db, **filters):
        if strict_sources:
            from app.training.export_source_policy import RequiresSerialPolicy

            for meta, state, moves, probabilities in db.iterate_games_with_probs(**filters):
                if any(probabilities.values()):
                    raise RequiresSerialPolicy(
                        "Stored search probabilities require the serial exporter. Use --workers 1."
                    )
                yield meta, state, moves
        else:
            yield from db.iterate_games(**filters)

    for db_path in db_paths:
        if not os.path.exists(db_path):
            if strict_sources:
                raise FileNotFoundError(f"Missing replay source: {db_path}")
            logger.warning(f"Skipping missing: {db_path}")
            continue

        logger.info(f"Loading from: {os.path.basename(db_path)}")

        try:
            db = GameReplayDB(db_path)
        except Exception as e:
            if strict_sources:
                raise
            logger.warning(f"Error opening {db_path}: {e}")
            continue

        try:
            for meta, initial_state, moves in rows(db, **query_filters):
                game_id = meta.get("game_id")

                if game_id in refused:
                    continue
                metadata = _metadata_dict_from_game_meta(meta)
                if game_id in reserved or not source_is_eligible(meta, metadata, include_sources, exclude_sources):
                    refused.add(game_id)
                    continue

                if require_completed:
                    status = str(meta.get("game_status", ""))
                    if status != "completed":
                        continue

                initial_state = with_right_board_size(initial_state)
                key = game_key(initial_state, moves)
                copy = make_copy(db_path, meta)
                if key in kept_out:
                    if tally is not None:
                        tally.left_out([copy], EQUALS_EVALUATION)
                    continue
                if key in loaded:
                    loaded[key]["copies"].append(copy)
                    continue
                if max_games is not None and len(loaded) >= max_games:
                    continue

                # Don't replay here - let workers compute final_state during encoding
                # This is the key optimization that makes loading fast
                # IMPORTANT: Pass winner from DB metadata so workers can set it on final_state
                # (GameEngine.apply_move doesn't detect game end and set winner automatically)
                loaded[key] = {
                    "key": key,
                    "game_id": game_id,
                    "initial_state": initial_state,
                    "moves": moves,
                    "final_state": None,  # Computed by worker
                    "winner": meta.get("winner"),  # From DB - used for value computation
                    "copies": [copy],  # The worker checks the game against its records
                    "loaded": copy,  # The one that the position and the moves are from
                }

            if db.unreadable_games:
                message = unreadable_report(db_path, db.unreadable_games, None if strict_sources else tally)
                if strict_sources:
                    raise ValueError(message)
                logger.warning("%s", message)
        finally:
            db.close()

    games = []
    for game in loaded.values():
        # An id refused in one database is refused everywhere, whatever their order
        game["copies"] = sorted((c for c in game["copies"] if c.game_id not in refused), key=lambda c: c.rank)
        if game["copies"]:
            games.append(game)
    logger.info(f"Loaded {len(games)} games from {len(db_paths)} database(s)")
    return games


def export_parallel(
    db_paths: list[str],
    board_type: BoardType,
    num_players: int,
    output_path: str,
    *,
    num_workers: int | None = None,
    encoder_version: str = "v3",
    history_length: int = 3,
    feature_version: int = 2,
    sample_every: int = 1,
    max_games: int | None = None,
    require_completed: bool = False,
    min_moves: int | None = None,
    max_moves: int | None = None,
    use_board_aware_encoding: bool = False,
    require_moves: bool = True,
    use_cache: bool = False,
    force_export: bool = False,
    include_heuristics: bool = False,
    full_heuristics: bool = False,
    max_samples: int | None = None,
    include_sources: set[str] | None = None,
    exclude_sources: set[str] | None = None,
    archive_existing: bool = False,
    require_absent: bool = False,
) -> int | None:
    """
    Export training samples using parallel encoding.

    If a required source is missing or cannot be opened, raise before publishing
    any output or recording a cache entry for an incomplete batch.

    With require_absent, refuse to replace a target that appeared after the
    caller checked it. Explicit replacements keep their existing behavior.

    This is the main export function that:
    1. Optionally checks cache to skip if unchanged
    2. Loads games from database(s)
    3. Encodes them in parallel using ProcessPoolExecutor
    4. Saves to NPZ format
    5. Updates cache if enabled

    Returns:
        Number of samples exported, 0 for a cache hit, or None if encoding reported errors
        or there were no games or samples to publish.
    """
    from app.training.export_source_policy import resolve_sample_limit
    from app.training.parallel_encoding import (
        ParallelEncoder,
        samples_to_arrays,
    )

    if isinstance(history_length, bool) or not isinstance(history_length, int) or history_length < 0:
        raise ValueError(f"history_length must be an int >= 0, got {history_length!r}")
    if isinstance(sample_every, bool) or not isinstance(sample_every, int) or sample_every < 1:
        raise ValueError(f"sample_every must be an int >= 1, got {sample_every!r}")
    if num_workers is not None and (
        isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 1
    ):
        raise ValueError(f"num_workers must be an int >= 1 or None, got {num_workers!r}")

    max_samples = resolve_sample_limit(max_games, max_samples)

    # January 2026 fix: full_heuristics implies include_heuristics
    # Same logic as export_replay_dataset_multi() to ensure consistent behavior
    if full_heuristics and not include_heuristics:
        logger.info("Note: --full-heuristics implies --include-heuristics")
        include_heuristics = True

    # Match NumPy's case-sensitive suffix rule before looking up or recording
    # the output. An unsuffixed sibling may be a completely unrelated file.
    output_path = os.fspath(output_path)
    if not output_path.endswith(".npz"):
        output_path += ".npz"

    from app.training.training_exclusions import analysis_output, check_original

    check_original(output_path)
    if not analysis_output(output_path):
        include_sources = {"selfplay"} if include_sources is None else include_sources & {"selfplay"}
    # Check cache if enabled
    if use_cache:
        cache = get_export_cache()
        source_snapshot = cache.capture_sources(db_paths)
        export_context = {
            "exporter": "parallel",
            # Earlier entries could describe a different writer's file.
            "publication_identity_version": 2,
            "evaluation_exclusions_version": 2,
            "replay_filter_version": REPLAY_FILTER_VERSION,
            "include_sources": sorted(include_sources) if include_sources is not None else None,
            "exclude_sources": sorted(exclude_sources) if exclude_sources is not None else None,
            "require_completed": require_completed,
            "require_moves": require_moves,
            "min_moves": min_moves,
            "max_moves": max_moves,
            "max_games": max_games,
            "max_samples": max_samples,
            "sample_every": sample_every,
            "encoder_version": encoder_version,
            "history_length": history_length,
            "feature_version": feature_version,
            "use_board_aware_encoding": use_board_aware_encoding,
            "include_heuristics": include_heuristics,
            "full_heuristics": full_heuristics,
        }
        if max_samples is not None:
            # Older capped outputs could list keys for games past the cutoff.
            export_context["sample_limit_version"] = 1
        if not cache.needs_export(
            export_context=export_context,
            db_paths=db_paths,
            output_path=output_path,
            board_type=board_type.value,
            num_players=num_players,
            history_length=history_length,
            feature_version=feature_version,
            policy_encoding="board_aware" if use_board_aware_encoding else "legacy_max_n",
            force=force_export,
            require_completed=require_completed,
            encoder_version=encoder_version,
            include_heuristics=include_heuristics,
            full_heuristics=full_heuristics,
        ):
            from app.training.training_exclusions import screen_existing

            screen_existing(output_path)
            cache_info = cache.get_cache_info(
                output_path,
                board_type.value,
                num_players,
                history_length=history_length,
                feature_version=feature_version,
                policy_encoding="board_aware" if use_board_aware_encoding else "legacy_max_n",
                require_completed=require_completed,
                encoder_version=encoder_version,
                include_heuristics=include_heuristics,
                full_heuristics=full_heuristics,
            )
            samples = cache_info.get("samples_exported", "?") if cache_info else "?"
            logger.info("[CACHE HIT] Skipping export - source DBs unchanged")
            logger.info(f"  Output: {output_path}")
            logger.info(f"  Cached samples: {samples}")
            return 0
        logger.info("[CACHE MISS] Export needed - source DBs have changed")

    start_time = time.time()

    # Load games
    logger.info("Loading games from database(s)...")
    tally = Tally()
    games = load_games_from_db(
        strict_sources=True,
        tally=tally,
        include_sources=include_sources,
        exclude_sources=exclude_sources,
        db_paths=db_paths,
        board_type=board_type,
        num_players=num_players,
        max_games=max_games,
        require_completed=require_completed,
        min_moves=min_moves,
        max_moves=max_moves,
        require_moves=require_moves,
    )

    if not games:
        logger.warning("No games found!")
        return

    load_time = time.time() - start_time
    logger.info(f"Loaded {len(games)} games in {load_time:.1f}s")

    # Encode in parallel
    logger.info(f"Encoding with {num_workers or 'auto'} workers...")
    encode_start = time.time()

    with ParallelEncoder(
        board_type=board_type,
        num_workers=num_workers,
        encoder_version=encoder_version,
        feature_version=feature_version,
        history_length=history_length,
        sample_every=sample_every,
        use_board_aware_encoding=use_board_aware_encoding,
        include_heuristics=include_heuristics,
        full_heuristics=full_heuristics,
        tally=tally,
    ) as encoder:
        samples, errors = encoder.encode_games_batch(
            games, num_players, show_progress=True, max_samples=max_samples
        )
    games_left_out, copies_left_out = tally.games, tally.copies

    encode_time = time.time() - encode_start
    logger.info(f"Encoded {len(samples)} samples in {encode_time:.1f}s")
    logger.info(left_out_report(games_left_out, tally.games_used + games_left_out.total(), copies_left_out))
    if max_games is not None and games_left_out:
        logger.info("With several workers, --max-games counts games before the replay filter")

    if errors:
        # The batch omits failed games or entire chunks. Don't replace a
        # complete output or turn that omission into a cache hit on retry.
        examples = "; ".join(" ".join(error[:160].split()) for error in errors[:3])
        logger.error("Encoding failed (%d reported). No output published. %s", len(errors), examples)
        return None

    if not samples:
        logger.warning("No samples generated!")
        return

    # Convert to arrays
    arrays = samples_to_arrays(samples)
    if analysis_output(output_path):
        arrays["analysis_only"] = np.asarray(True)

    # Add metadata
    arrays["board_type"] = np.asarray(board_type.value)
    arrays["board_size"] = np.asarray(int(arrays["features"].shape[-1]))
    arrays["history_length"] = np.asarray(int(history_length))
    arrays["feature_version"] = np.asarray(int(feature_version))
    arrays["policy_encoding"] = np.asarray(
        "board_aware" if use_board_aware_encoding else "legacy_max_n"
    )
    # V2.1 encoder metadata (Dec 2025) - for V3 encoder fix
    effective_encoder = encoder_version if encoder_version in ("v2", "v3") else "v3"
    arrays["encoder_version"] = np.asarray(effective_encoder)
    arrays["in_channels"] = np.asarray(int(arrays["features"].shape[1]))
    arrays["export_version"] = np.asarray("2.1")
    arrays.update(filter_marks(games_left_out, copies_left_out))
    row_ids = set(arrays["game_ids"].tolist())
    keys = {game["key"]: game["used_id"] for game in games if game.get("used_id") in row_ids}
    arrays["game_keys"] = np.asarray(json.dumps(keys, sort_keys=True))

    # Heuristic metadata (Dec 2025 - v5_heavy training)
    if include_heuristics and "heuristics" in arrays:
        num_heuristics = 49 if full_heuristics else 21
        arrays["num_heuristic_features"] = np.asarray(int(num_heuristics))
        logger.info(f"Included {num_heuristics} heuristic features per sample")

    # Save
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    import zipfile

    from app.utils.npz_publication import publish_npz

    # Follow symlinks for replacement while retaining the requested alias in the cache.
    target = Path(output_path).resolve()
    if target.exists():
        if not target.is_file():
            raise ValueError(f"Not a regular NPZ output: {target}")
        # Replacement checks directory permissions. Preserve the original file write check.
        os.close(os.open(target, os.O_WRONLY))

    def write(temp: Path) -> None:
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)

    def validate(temp: Path) -> None:
        # Check the directory without inflating large arrays or loading object data.
        with zipfile.ZipFile(temp) as archive:
            names = archive.namelist()
        if len(names) != len(arrays) or set(names) != {f"{key}.npy" for key in arrays}:
            raise ValueError("Unexpected array names in staged replay export")

    output_identity: list[int] | None = None

    def capture(info: os.stat_result) -> None:
        nonlocal output_identity
        output_identity = [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino]

    archived = publish_npz(
        target,
        write,
        validate,
        archive_existing=archive_existing,
        require_absent=require_absent,
        on_published=capture if use_cache else None,
    )
    if archived is not None:
        logger.info("Archived previous export at %s", archived)

    total_time = time.time() - start_time
    elapsed = max(total_time, 1e-6)
    logger.info(
        f"Exported {len(samples)} samples from {tally.games_used} games "
        f"to {output_path} in {total_time:.1f}s"
    )
    logger.info(
        f"Performance: {len(games) / elapsed:.1f} games/s, "
        f"{len(samples) / elapsed:.1f} samples/s"
    )

    # Update cache if enabled
    if use_cache and output_identity is None:
        logger.warning("Skipping cache record: published file identity unavailable")
    elif use_cache:
        cache.record_export(
            output_identity=output_identity,
            source_snapshot=source_snapshot,
            export_context=export_context,
            db_paths=db_paths,
            output_path=output_path,
            board_type=board_type.value,
            num_players=num_players,
            history_length=history_length,
            feature_version=feature_version,
            policy_encoding="board_aware" if use_board_aware_encoding else "legacy_max_n",
            samples_exported=len(samples),
            games_exported=tally.games_used,
            require_completed=require_completed,
            encoder_version=encoder_version,
            include_heuristics=include_heuristics,
            full_heuristics=full_heuristics,
        )

    return len(samples)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parallel export of training samples from GameReplayDB.",
    )
    parser.add_argument(
        "--db",
        type=str,
        action="append",
        dest="db_paths",
        required=True,
        help="Path to GameReplayDB (can specify multiple)",
    )
    parser.add_argument(
        "--board-type",
        type=str,
        choices=["square8", "square19", "hex8", "hexagonal"],
        required=True,
    )
    parser.add_argument(
        "--num-players",
        type=int,
        choices=[2, 3, 4],
        required=True,
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: CPU count - 1)",
    )
    parser.add_argument(
        "--encoder-version",
        type=str,
        choices=["v2", "v3"],
        default="v3",
    )
    parser.add_argument(
        "--history-length",
        type=int,
        default=3,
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
        help="Positive cap on output rows (default: RINGRIFT_MAX_EXPORT_SAMPLES when set).",
    )
    parser.add_argument(
        "--require-completed",
        action="store_true",
    )
    parser.add_argument(
        "--min-moves",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--max-moves",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--board-aware-encoding",
        action="store_true",
    )
    parser.add_argument(
        "--no-require-moves",
        action="store_true",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Enable incremental caching (skip if DBs unchanged)",
    )
    parser.add_argument(
        "--force-export",
        action="store_true",
        help="Force re-export even with valid cache",
    )
    parser.add_argument(
        "--allow-noncanonical",
        action="store_true",
        help="Allow exporting from non-canonical DBs for legacy/experimental runs.",
    )
    parser.add_argument(
        "--allow-pending-gate",
        action="store_true",
        help="Allow DBs marked pending_gate in TRAINING_DATA_REGISTRY.md.",
    )
    parser.add_argument(
        "--registry",
        type=str,
        default=None,
        help="Path to TRAINING_DATA_REGISTRY.md (default: repo root)",
    )

    args = parser.parse_args()

    if args.allow_noncanonical:
        from app.training.training_exclusions import check_export_path

        check_export_path(args.output, noncanonical=True)
    board_type = BOARD_TYPE_MAP[args.board_type]

    # Use central canonical source validation
    allowed_statuses = ["canonical", "pending_gate"] if args.allow_pending_gate else ["canonical"]
    enforce_canonical_sources(
        [Path(p) for p in args.db_paths],
        registry_path=Path(args.registry) if args.registry else None,
        allowed_statuses=allowed_statuses,
        allow_noncanonical=bool(args.allow_noncanonical),
        error_prefix="export-replay-dataset-parallel",
    )

    result = export_parallel(
        include_sources=None if args.allow_noncanonical else {"selfplay"},
        db_paths=args.db_paths,
        board_type=board_type,
        num_players=args.num_players,
        output_path=args.output,
        num_workers=args.workers,
        encoder_version=args.encoder_version,
        history_length=args.history_length,
        feature_version=args.feature_version,
        sample_every=args.sample_every,
        max_games=args.max_games,
        max_samples=args.max_samples,
        require_completed=args.require_completed,
        min_moves=args.min_moves,
        max_moves=args.max_moves,
        use_board_aware_encoding=args.board_aware_encoding,
        require_moves=not args.no_require_moves,
        use_cache=args.use_cache,
        force_export=args.force_export,
    )
    return 0 if type(result) is int and result >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
