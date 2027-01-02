"""Serial replay selection, encoding and publication shared by the package and CLI."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import sys
import time
import zipfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from app.ai.neural_net import INVALID_MOVE_INDEX, NeuralNetAI, encode_move_for_board
from app.db import GameReplayDB
from app.models import AIConfig, BoardState, BoardType, Move, Position
from app.training.data_quality import embed_checksums_in_save_kwargs
from app.training.encoding import get_encoder_for_board_type
from app.training.equal_games import (
    EQUALS_EVALUATION,
    IN_FILE,
    Copy,
    Tally,
    evaluation_keys,
    game_key,
    make_copy,
)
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
    _metadata_dict_from_game_meta,
    source_is_eligible,
)
from app.training.replay_filter import (
    filter_marks,
    first_good_copy,
    left_out_report,
    unreadable_report,
    with_right_board_size,
)
from app.training.search_policy import policy_moves, policy_slots

if TYPE_CHECKING:
    from app.training.export import ExportProgress, ExportResult

logger = logging.getLogger(__name__)

# Quality scoring for filtering (December 2025)
try:
    from app.quality.unified_quality import compute_game_quality_from_params
    HAS_QUALITY_SCORER = True
except ImportError:
    HAS_QUALITY_SCORER = False
    compute_game_quality_from_params = None

# Heuristic feature extraction for v5 training (December 2025)
# Fast mode (21 features): O(1) component scores
# Full mode (49 features): Linear weight decomposition for maximum strength
try:
    from app.training.fast_heuristic_features import (
        NUM_HEURISTIC_FEATURES,
        NUM_HEURISTIC_FEATURES_FULL,
        extract_full_heuristic_features,
        extract_heuristic_features,
    )
    HAS_HEURISTIC_EXTRACTOR = True
    HAS_FULL_HEURISTIC_EXTRACTOR = True
except ImportError:
    HAS_HEURISTIC_EXTRACTOR = False
    HAS_FULL_HEURISTIC_EXTRACTOR = False
    NUM_HEURISTIC_FEATURES = 21  # Fallback (fast mode)
    NUM_HEURISTIC_FEATURES_FULL = 49  # Fallback (full mode)

# Quality-weighted sampling with freshness (December 2025)
try:
    from app.training.source_weighting import compute_combined_weights
    HAS_SOURCE_WEIGHTING = True
except ImportError:
    HAS_SOURCE_WEIGHTING = False
    compute_combined_weights = None


# Dec 28, 2025: Disk space reservation to prevent partial writes
# Dec 29, 2025: Increased from 500MB to 2GB for safety margin after corruption incidents
DISK_SPACE_SAFETY_MARGIN_MB = 2048  # Keep 2GB free after write (was 500MB)
# January 2026: Made compression ratio configurable via env var for easier tuning
# Typical observed ratios: float16 features ~0.25-0.35, int8 policy ~0.40-0.50
# Default 0.35 is conservative (overestimates size slightly for safety)
NPZ_COMPRESSION_RATIO = float(os.getenv("RINGRIFT_NPZ_COMPRESSION_RATIO", "0.35"))


def _estimate_npz_size(save_kwargs: dict) -> int:
    """Estimate the compressed NPZ file size in bytes.

    Uses NPZ_COMPRESSION_RATIO (configurable via RINGRIFT_NPZ_COMPRESSION_RATIO env var).
    Typical observed values:
    - float16 features: ~0.25-0.35 (high entropy, compresses well)
    - int8 policy targets: ~0.40-0.50 (sparse, less compressible)
    - Mixed data: ~0.30-0.40

    Args:
        save_kwargs: Dictionary of arrays to save

    Returns:
        Estimated file size in bytes
    """
    total_bytes = 0
    for key, arr in save_kwargs.items():
        if isinstance(arr, np.ndarray):
            total_bytes += arr.nbytes
    # Apply compression ratio estimate
    return int(total_bytes * NPZ_COMPRESSION_RATIO)


def _check_disk_space_for_export(output_path: str, save_kwargs: dict) -> tuple[bool, str]:
    """Check if there's enough disk space for NPZ export.

    Args:
        output_path: Path where NPZ will be written
        save_kwargs: Dictionary of arrays to save

    Returns:
        Tuple of (has_space, message)
    """
    try:
        # Get destination directory
        output_dir = os.path.dirname(os.path.abspath(output_path))
        if not output_dir:
            output_dir = os.getcwd()

        # Ensure directory exists for disk_usage check
        os.makedirs(output_dir, exist_ok=True)

        # Check available space
        usage = shutil.disk_usage(output_dir)
        available_mb = usage.free / (1024 * 1024)

        # Estimate required space
        estimated_bytes = _estimate_npz_size(save_kwargs)
        estimated_mb = estimated_bytes / (1024 * 1024)
        required_mb = estimated_mb + DISK_SPACE_SAFETY_MARGIN_MB

        if available_mb < required_mb:
            return False, (
                f"Insufficient disk space for export: "
                f"need {required_mb:.1f}MB (estimated {estimated_mb:.1f}MB + "
                f"{DISK_SPACE_SAFETY_MARGIN_MB}MB safety margin), "
                f"available {available_mb:.1f}MB at {output_dir}"
            )

        return True, f"Disk space OK: {available_mb:.1f}MB available, need ~{required_mb:.1f}MB"

    except OSError as e:
        # If we can't check, log warning but don't block
        return True, f"Could not check disk space: {e}"


# Database lock retry configuration (Dec 2025: configurable via env vars)
# January 2026: Increased default retries from 5 to 10 to better handle cluster sync
# which can take 1-2 minutes. With exponential backoff: 0.5+1+2+4+8+16+30+30+30+30 = ~150s max
DB_LOCK_MAX_RETRIES = int(os.getenv("RINGRIFT_DB_LOCK_MAX_RETRIES", "10"))
DB_LOCK_INITIAL_WAIT = float(os.getenv("RINGRIFT_DB_LOCK_INITIAL_WAIT", "0.5"))  # seconds
DB_LOCK_MAX_WAIT = float(os.getenv("RINGRIFT_DB_LOCK_MAX_WAIT", "30.0"))  # seconds


def _is_db_locked_error(e: Exception) -> bool:
    """Check if exception is a database lock error."""
    error_str = str(e).lower()
    return (
        "database is locked" in error_str
        or ("locked" in error_str and "database" in error_str)
        or (isinstance(e, sqlite3.OperationalError) and "locked" in error_str)
    )


def _open_db_with_retry(
    db_path: str,
    max_retries: int = DB_LOCK_MAX_RETRIES,
    initial_wait: float = DB_LOCK_INITIAL_WAIT,
) -> "GameReplayDB":
    """Open GameReplayDB with retry logic for database lock errors.

    Uses exponential backoff when the database is locked (e.g., during cluster sync).

    Dec 27, 2025: Added to prevent export failures during cluster data sync.

    Args:
        db_path: Path to the SQLite database
        max_retries: Maximum number of retry attempts
        initial_wait: Initial wait time in seconds (doubles each retry)

    Returns:
        GameReplayDB instance

    Raises:
        Exception: If database cannot be opened after all retries
    """
    last_error: Exception | None = None
    wait_time = initial_wait

    for attempt in range(max_retries + 1):
        try:
            return GameReplayDB(db_path)
        except Exception as e:
            last_error = e
            if not _is_db_locked_error(e):
                # Not a lock error - don't retry
                raise

            if attempt < max_retries:
                # Calculate wait with exponential backoff, capped at max
                actual_wait = min(wait_time, DB_LOCK_MAX_WAIT)
                logger.warning(
                    f"Database locked, retrying in {actual_wait:.1f}s "
                    f"(attempt {attempt + 1}/{max_retries}): {db_path}"
                )
                time.sleep(actual_wait)
                wait_time *= 2  # Exponential backoff

    # All retries exhausted
    logger.error(
        f"Failed to open database after {max_retries} retries: {db_path}"
    )
    raise last_error


def _normalize_hex_board_size(board: "BoardState") -> "BoardState":
    """Normalize hex board size from legacy Convention A to Convention B.

    Legacy hexagonal games stored board.size=13 (radius+1), but the encoder
    expects board.size=25 (2*radius+1 = bounding box). This function creates
    a normalized board with the correct size for encoding.

    Note: This modifies only the size attribute. Position data in board.stacks
    should already be in cube coordinates [-12, 12].
    """
    if board.type != BoardType.HEXAGONAL:
        return board

    # Convention A: size = radius + 1 = 13
    # Convention B: size = 2*radius + 1 = 25
    if board.size == 13:
        return board.model_copy(update={"size": 25})

    return board


def _parse_optional_elo(*candidates: Any, default: float = 1500.0) -> float:
    """Return the first finite numeric Elo value among candidates, else default."""
    for value in candidates:
        if value is None or isinstance(value, bool):
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed):
            return parsed
    return default


class _OwnedDBCloser:
    """Track GameReplayDB handles opened by export_replay_dataset_multi and close them safely."""

    def __init__(self) -> None:
        self._handles: list[GameReplayDB] = []

    def track(self, db: GameReplayDB) -> None:
        self._handles.append(db)

    def close(self) -> None:
        handles = self._handles
        self._handles = []
        for db in handles:
            with contextlib.suppress(Exception):
                db.close()

    def __del__(self) -> None:
        self.close()


def _normalize_hex_move_coords(move: Move, board_type: BoardType, board_size: int) -> Move:
    """Normalize move positions from canvas to cube coords for hex boards.

    Legacy GPU selfplay stored hexagonal positions in canvas coords [0, board_size).
    The encoder expects cube coords [-radius, radius]. This function detects and
    converts canvas coords to cube coords for hex boards.

    Detection heuristic: If any coord > radius, it's likely canvas coords.
    For unambiguous cases (coords in [0, radius]), we assume cube coords.
    """
    if board_type not in (BoardType.HEXAGONAL, BoardType.HEX8):
        return move

    radius = (board_size - 1) // 2

    def maybe_convert(pos: Position | None) -> Position | None:
        if pos is None:
            return None

        # Check if coords look like canvas (any coord > radius means canvas)
        x, y = pos.x, pos.y
        if x > radius or y > radius or x < -radius or y < -radius:
            # These are definitely canvas coords [0, board_size) - convert to cube
            cube_x = x - radius
            cube_y = y - radius
            cube_z = -cube_x - cube_y
            return Position(x=cube_x, y=cube_y, z=cube_z)
        else:
            # Ambiguous or already cube coords - assume cube (z might need fixing)
            if pos.z is None:
                z = -x - y
                return Position(x=x, y=y, z=z)
            return pos

    # Create new Move with normalized positions
    return Move(
        id=move.id,
        type=move.type,
        player=move.player,
        from_pos=maybe_convert(move.from_pos),
        to=maybe_convert(move.to),
        capture_target=move.capture_target,
        captured_stacks=move.captured_stacks,
        capture_chain=move.capture_chain,
        overtaken_rings=move.overtaken_rings,
        placed_on_stack=move.placed_on_stack,
        placement_count=move.placement_count,
        stack_moved=move.stack_moved,
        minimum_distance=move.minimum_distance,
        actual_distance=move.actual_distance,
        marker_left=move.marker_left,
        line_index=move.line_index,
        formed_lines=move.formed_lines,
        collapsed_markers=move.collapsed_markers,
        claimed_territory=move.claimed_territory,
        disconnected_regions=move.disconnected_regions,
        recovery_option=move.recovery_option,
        recovery_mode=move.recovery_mode,
        collapse_positions=move.collapse_positions,
        extraction_stacks=move.extraction_stacks,
        eliminated_rings=move.eliminated_rings,
        elimination_context=move.elimination_context,
        timestamp=move.timestamp,
        think_time=move.think_time,
        move_number=move.move_number,
        phase=move.phase,
    )


# Regex patterns for parsing full repr move_probs keys (from descent_ai's str(m) format)
_RE_PLACEMENT_COUNT = re.compile(r"\bplacement_count=(\d+)\b")
_RE_MOVE_TYPE = re.compile(r"type=<MoveType\.\w+:\s*'(\w+)'>")
_RE_FROM_POS = re.compile(r"from_pos=Position\(x=(-?\d+),\s*y=(-?\d+)")
_RE_TO_POS = re.compile(r"\bto=Position\(x=(-?\d+),\s*y=(-?\d+)")


def _normalize_db_move_key(key: str) -> str:
    """Normalize a move_probs DB key to build_move_key format for matching.

    Handles two formats:
    1. Short format (from build_move_key): "place_ring_-4,4" -> unchanged
    2. Full repr format (from str(m)): "id='simulated' type=<MoveType.PLACE_RING: 'place_ring'>
       ... to=Position(x=-4, y=4, z=0) ..." -> "place_ring_-4,4"
    """
    if not key.startswith("id="):
        return key  # Already in short format

    type_match = _RE_MOVE_TYPE.search(key)
    if not type_match:
        return key
    type_val = type_match.group(1)

    from_match = _RE_FROM_POS.search(key)
    to_match = _RE_TO_POS.search(key)

    result = type_val
    if from_match:
        result += f"_{from_match.group(1)},{from_match.group(2)}"
    if to_match:
        result += f"_{to_match.group(1)},{to_match.group(2)}"
    return result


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


def build_encoder(
    board_type: BoardType,
    encoder_version: str = "default",
    feature_version: int = 2,
) -> NeuralNetAI:
    """
    Construct a NeuralNetAI instance for feature and policy encoding.

    This uses a lightweight AIConfig and treats player_number=1 purely as a
    placeholder; we never call select_move(), only the encoding helpers.

    For hexagonal boards, encoder_version can be:
      - "default": Maps to "v3" (HexStateEncoderV3, 16 channels)
      - "v2": Use HexStateEncoder (10 channels) for HexNeuralNet_v2
      - "v3": Use HexStateEncoderV3 (16 channels) for HexNeuralNet_v3

    feature_version controls the global feature layout for encoders.

    IMPORTANT: Hex boards ALWAYS use specialized encoders to ensure consistent
    feature shapes across all games. The "default" option maps to v3.
    """
    # Prefer CPU by default to avoid accidental MPS/OMP issues; callers can
    # override via env (e.g. RINGRIFT_FORCE_CPU=0) if they want GPU.
    config = AIConfig(
        difficulty=5,
        think_time=0,
        randomness=0.0,
        rngSeed=None,
        heuristic_profile_id=None,
        nn_model_id=None,
        heuristic_eval_mode=None,
        use_neural_net=True,
    )
    previous = os.environ.get("RINGRIFT_FORCE_CPU")
    os.environ.setdefault("RINGRIFT_FORCE_CPU", "1")
    try:
        encoder = NeuralNetAI(player_number=1, config=config)
    finally:
        if previous is None:
            os.environ.pop("RINGRIFT_FORCE_CPU", None)
    encoder.feature_version = int(feature_version)
    # Ensure the encoder's board_size hint is consistent with the dataset.
    encoder.board_size = {
        BoardType.SQUARE8: 8,
        BoardType.SQUARE19: 19,
        BoardType.HEX8: 9,
        BoardType.HEXAGONAL: 25,
    }.get(board_type, 8)

    # For hex boards, ALWAYS attach a specialized encoder to ensure consistent
    # feature shapes. Default to v3 (newest, 16 channels).
    if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
        effective_version = encoder_version if encoder_version in ("v2", "v3") else "v3"
        encoder._hex_encoder = get_encoder_for_board_type(
            board_type,
            effective_version,
            feature_version=feature_version,
        )
        encoder._hex_encoder_version = effective_version

    return encoder


def export_replay_dataset_multi(
    db_paths: list[str],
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
    min_quality: float | None = None,  # December 2025: Quality filtering
    min_elo: float | None = None,  # January 2026: Elo-gated training (filter by generator Elo)
    include_heuristics: bool = False,  # December 2025: Extract heuristic features for v5
    full_heuristics: bool = False,  # December 2025: Use full 49-feature extraction
    # Source filtering (December 2025 - Phase 5 Unified NN/NNUE training)
    include_sources: set[str] | None = None,  # Source types to include (None=selfplay only)
    exclude_sources: set[str] | None = None,  # Source types to exclude
    # Move data validation (January 2026 - Phase 6 Data Integrity)
    fail_on_orphans: bool = True,  # Fail export if orphan games found (no move data)
    # Quality-weighted sampling (December 2025)
    quality_weighted: bool = False,  # Use quality-weighted sample weights
    # Quality tier filtering (January 2026 - Training Quality Fix)
    quality_tier: str | None = None,  # Filter by engine mode: bootstrap, standard, quality, ultimate
    policy_targets: str = "all",  # "all" (legacy) or "search" (only search-backed move targets)
    learn_from: str = "all",  # "all" (legacy) or "measured" (only listed measured players)
    on_published: Callable[[os.stat_result], None] | None = None,
    progress_callback: Callable[[ExportProgress], None] | None = None,
    report: ExportResult | None = None,
    register_with_manifest: bool = True,
    readers: dict[str, GameReplayDB] | None = None,
) -> bool:
    """
    Export training samples from multiple GameReplayDB files into an NPZ dataset
    using each game once, however many copies and ids it has.

    Return True only after publishing a new output. The optional on_published
    callback receives the committed file stat under the publication lock when available.
    Offline callers can request progress and a fresh report without reloading
    the output or registering it with the cluster. When supplied, readers are
    owned by the caller and reused for all copies, including evaluation games.

    This function processes databases in order, tracking game_ids to skip
    duplicates that appear in multiple sources. This enables aggregated training
    from siloed data across multiple nodes without double-counting games.

    Args:
        db_paths: List of paths to GameReplayDB SQLite files
        board_type: Board type to filter games by
        num_players: Number of players to filter games by
        output_path: Path to output .npz dataset
        history_length: Number of past feature frames to stack (default: 3)
        feature_version: Feature encoding version for global feature layout
        sample_every: Use every Nth move as a training sample (default: 1)
        max_games: Positive cap on games processed across all DBs
        max_samples: Positive cap on new samples, including a partial last game
        require_completed: If True, only include games with normal termination
        min_moves: Minimum move count to include a game
        max_moves: Maximum move count to include a game
        use_rank_aware_values: If True, use rank-based values for multiplayer
        use_board_aware_encoding: If True, use board-specific policy encoding
        append: If True, append to existing output NPZ
        encoder_version: Encoder version for hex boards ('default', 'v2', 'v3')
        require_moves: If True, only include games with move data (default: True)
        fail_on_orphans: If True (default), fail export if any database contains
            orphan games (games with total_moves > 0 but no game_moves records).
            This prevents corrupt training data. Set to False to warn and continue.

    Raises:
        MoveDataValidationError: If fail_on_orphans=True and orphan games are found.
    """
    owned_dbs = _OwnedDBCloser()
    with contextlib.closing(owned_dbs):
        return _export_replay_dataset_multi(
            db_paths,
            board_type,
            num_players,
            output_path,
            owned_dbs=owned_dbs,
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
            encoder_version=encoder_version,
            require_moves=require_moves,
            min_quality=min_quality,
            min_elo=min_elo,
            include_heuristics=include_heuristics,
            full_heuristics=full_heuristics,
            include_sources=include_sources,
            exclude_sources=exclude_sources,
            fail_on_orphans=fail_on_orphans,
            quality_weighted=quality_weighted,
            quality_tier=quality_tier,
            policy_targets=policy_targets,
            learn_from=learn_from,
            on_published=on_published,
            progress_callback=progress_callback,
            report=report,
            register_with_manifest=register_with_manifest,
            readers=readers,
        )


def _export_replay_dataset_multi(
    db_paths: list[str],
    board_type: BoardType,
    num_players: int,
    output_path: str,
    *,
    owned_dbs: _OwnedDBCloser,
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
    use_board_aware_encoding: bool = True,
    append: bool = False,
    encoder_version: str = "default",
    require_moves: bool = True,
    min_quality: float | None = None,
    min_elo: float | None = None,
    include_heuristics: bool = False,
    full_heuristics: bool = False,
    include_sources: set[str] | None = None,
    exclude_sources: set[str] | None = None,
    fail_on_orphans: bool = True,
    quality_weighted: bool = False,
    quality_tier: str | None = None,
    policy_targets: str = "all",
    learn_from: str = "all",
    on_published: Callable[[os.stat_result], None] | None = None,
    progress_callback: Callable[[ExportProgress], None] | None = None,
    report: ExportResult | None = None,
    register_with_manifest: bool = True,
    readers: dict[str, GameReplayDB] | None = None,
) -> bool:
    from app.training.export_source_policy import resolve_sample_limit
    from app.training.learnable_games import (
        LEARN_FROM_ALL,
        LEARN_FROM_MEASURED,
        learn_from_report,
        learn_from_spec,
        learnable_game_reason,
        resolve_learn_from_reason,
        validate_learn_from_options,
    )
    from app.training.move_targets import (
        POLICY_TARGETS_ALL,
        POLICY_TARGETS_CHOICES,
        POLICY_TARGETS_SEARCH,
        USE_PLAYED_MOVE,
        USE_SEARCH_PROBS,
        move_targets_report,
        resolve_bad_move_origins,
        select_move_target,
        validate_move_origins,
    )
    from app.training.training_exclusions import analysis_output, check_export_path, reserved_in_sources

    max_samples = resolve_sample_limit(max_games, max_samples)
    if policy_targets not in POLICY_TARGETS_CHOICES:
        raise ValueError(f"Invalid policy_targets={policy_targets!r}; expected one of {POLICY_TARGETS_CHOICES}")
    validate_learn_from_options(
        learn_from,
        policy_targets=policy_targets,
        quality_tier=quality_tier,
        quality_weighted=quality_weighted,
    )

    check_export_path(output_path, noncanonical=False)
    if not analysis_output(output_path):
        include_sources = {"selfplay"} if include_sources is None else include_sources & {"selfplay"}
    reserved = reserved_in_sources(db_paths) if include_sources == {"selfplay"} else set()
    encoder = build_encoder(
        board_type,
        encoder_version=encoder_version,
        feature_version=feature_version,
    )

    features_list: list[np.ndarray] = []
    globals_list: list[np.ndarray] = []
    values_list: list[float] = []
    values_mp_list: list[np.ndarray] = []
    num_players_list: list[int] = []
    policy_indices_list: list[np.ndarray] = []
    policy_values_list: list[np.ndarray] = []
    game_ids_list: list[str] = []
    move_numbers_list: list[int] = []
    total_game_moves_list: list[int] = []
    phases_list: list[str] = []
    victory_types_list: list[str] = []  # For victory-type-balanced sampling
    engine_modes_list: list[str] = []  # For source-based sample weighting (Gumbel 3x weight)
    move_types_list: list[str] = []  # For chain-aware sample weighting
    opponent_elo_list: list[float] = []  # For ELO-weighted training (December 2025)
    generator_elo_list: list[float] = []  # For quality-weighted sampling by generator strength (January 2026)
    opponent_types_list: list[str] = []  # For opponent diversity tracking (December 2025)
    quality_score_list: list[float] = []  # For quality-weighted training (December 2025)
    heuristics_list: list[np.ndarray] = []  # For v5 heavy training (December 2025)
    timestamps_list: list[float] = []  # For freshness-weighted sampling (December 2025)

    # Validate heuristic extraction availability
    if include_heuristics and not HAS_HEURISTIC_EXTRACTOR:
        print("Warning: --include-heuristics requested but heuristic extractor not available")
        include_heuristics = False
    if full_heuristics and not HAS_FULL_HEURISTIC_EXTRACTOR:
        print("Warning: --full-heuristics requested but full extractor not available")
        full_heuristics = False
    if full_heuristics and not include_heuristics:
        print("Note: --full-heuristics implies --include-heuristics")
        include_heuristics = True

    # Determine the heuristic feature count for this export
    effective_num_heuristics = NUM_HEURISTIC_FEATURES_FULL if full_heuristics else NUM_HEURISTIC_FEATURES

    # Each game is used once, however many copies and ids it has
    tally = Tally()
    databases: dict[str, GameReplayDB] = {}
    keys: dict[tuple[str, str], str] = {}  # Database and id to the key of the game
    copies_by_key: dict[str, list[Copy]] = {}
    refused: set[str] = set()
    keys_in_file: set[str] = set()
    if append and os.path.isfile(output_path):
        # A file that can't be read, or has no keys, is refused below when the rows are joined
        with contextlib.suppress(ValueError, OSError, KeyError, zipfile.BadZipFile), np.load(output_path) as previous:
            keys_in_file = set(json.loads(previous["game_keys"].item()))
    kept_out = evaluation_keys(db_paths, reserved, board_type, num_players, keys_in_file, readers=readers)
    if not kept_out.isdisjoint(keys_in_file):
        raise ValueError("Append would retain games now excluded from training")
    keys_used: dict[str, str] = {}  # The key of each game to its id
    games_processed = 0
    games_skipped = 0
    games_skipped_recovery = 0
    unusable_games: Counter[str] = Counter()  # 3p/4p games without a usable result, by reason
    soft_target_hits = 0  # Moves where MCTS soft targets were successfully matched
    policy_target_counts: Counter[str] = Counter()
    move_targets_kept = 0
    bad_move_origins_rejected: dict[str, list[tuple[str, str]]] = {}
    learn_from_rejected: dict[str, list[tuple[str, str]]] = {}
    newest_game_time: str | None = None  # Track newest game timestamp for freshness metadata

    # Build query filters
    query_filters: dict[str, Any] = {
        "board_type": board_type,
        "num_players": num_players,
        "require_moves": require_moves,
    }
    if min_moves is not None:
        query_filters["min_moves"] = min_moves
    if max_moves is not None:
        query_filters["max_moves"] = max_moves

    # Optional parity cutoffs
    parity_cutoffs: dict[str, int] = {}
    if parity_fixtures_dir:
        fixtures_path = os.path.abspath(parity_fixtures_dir)
        if not os.path.isdir(fixtures_path):
            raise FileNotFoundError(f"Missing parity fixture directory: {fixtures_path}")
        for name in os.listdir(fixtures_path):
            if not name.endswith(".json"):
                continue
            path = os.path.join(fixtures_path, name)
            try:
                with open(path, encoding="utf-8") as f:
                    fixture = json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Unreadable parity fixture: {path}") from exc
            game_id = fixture.get("game_id")
            diverged_at = fixture.get("diverged_at")
            if not isinstance(game_id, str) or not isinstance(diverged_at, int) or diverged_at <= 0:
                continue
            safe_max_move = diverged_at - 1
            prev = parity_cutoffs.get(game_id)
            if prev is None or safe_max_move < prev:
                parity_cutoffs[game_id] = safe_max_move

    # Log filter configuration
    filter_desc = []
    if require_moves:
        filter_desc.append("require move data")
    if require_completed:
        filter_desc.append("completed games only")
    if min_moves is not None:
        filter_desc.append(f"min {min_moves} moves")
    if max_moves is not None:
        filter_desc.append(f"max {max_moves} moves")
    if exclude_recovery:
        filter_desc.append("excluding recovery games")
    if min_quality is not None:
        filter_desc.append(f"min quality score {min_quality:.2f}")
    if min_elo is not None:
        filter_desc.append(f"min generator Elo {min_elo:.0f}")
    if quality_tier is not None and quality_tier != "bootstrap":
        filter_desc.append(f"quality tier: {quality_tier}")
    if policy_targets != POLICY_TARGETS_ALL:
        filter_desc.append(f"policy targets: {policy_targets}")
    if learn_from != LEARN_FROM_ALL:
        filter_desc.append(f"learn from: {learn_from}")
    if filter_desc:
        print(f"Quality filters: {', '.join(filter_desc)}")
    print(f"Value targets: {'rank-aware' if use_rank_aware_values else 'binary winner/loser'}")
    print(f"Processing {len(db_paths)} database(s), each game once")

    def selection(
        meta: dict,
        metadata_dict: dict,
        move_count: int,
        *,
        reject_reason: list[str] | None = None,
        learn_from_reason: list[str] | None = None,
    ) -> tuple[float, float] | None:
        """The quality score and generator Elo of a game, or None if the options leave it out."""
        # Quality tier filtering (January 2026 - Training Quality Fix)
        # Filter games by engine mode to exclude low-quality heuristic-only data
        if quality_tier is not None and quality_tier != "bootstrap":
            source_raw_qt = str(meta.get("source", "") or "").lower()
            # Determine engine mode from source
            if "gumbel" in source_raw_qt:
                qt_engine_mode = "gumbel_mcts"
            elif "mcts" in source_raw_qt:
                qt_engine_mode = "mcts"
            elif "mixed" in source_raw_qt:
                qt_engine_mode = "mixed"
            elif "policy" in source_raw_qt:
                qt_engine_mode = "policy_only"
            elif "descent" in source_raw_qt:
                qt_engine_mode = "descent"
            elif "gpu" in source_raw_qt or "heuristic" in source_raw_qt:
                qt_engine_mode = "heuristic"
            else:
                qt_engine_mode = "unknown"

            # Apply quality tier filter
            # standard: Exclude heuristic-only data (no tree search)
            # quality: Only tree search engines (mcts, gumbel-mcts, mixed)
            # ultimate: Only gumbel-mcts (highest quality)
            if quality_tier == "standard":
                # Exclude pure heuristic games (no tree search)
                if qt_engine_mode == "heuristic":
                    return None
            elif quality_tier == "quality":
                # Only include tree search engines
                if qt_engine_mode not in ("gumbel_mcts", "mcts", "mixed"):
                    return None
            elif quality_tier == "ultimate":
                # Only include gumbel-mcts (highest quality)
                if qt_engine_mode != "gumbel_mcts":
                    return None

        if require_completed:
            status = str(meta.get("game_status", ""))
            term = str(meta.get("termination_reason", ""))
            if status != "completed" or (
                term and not (term.startswith("status:completed") or term == "env_done_flag")
            ):
                return None

        # Quality scoring (December 2025) - always compute for weighted training
        game_quality_score = 1.0  # Default to max quality if scorer unavailable
        if HAS_QUALITY_SCORER:
            quality_source = (
                str(metadata_dict.get("move_selection") or "")
                if learn_from == LEARN_FROM_MEASURED
                else str(meta.get("source", ""))
            )
            quality = compute_game_quality_from_params(
                game_id=meta.get("game_id") or "unknown",
                game_status=str(meta.get("game_status", "")),
                winner=meta.get("winner"),
                termination_reason=str(meta.get("termination_reason", "")),
                total_moves=move_count,
                board_type=board_type.value if hasattr(board_type, "value") else str(board_type),
                source=quality_source,
            )
            game_quality_score = quality.quality_score
            # Quality filtering: skip games below threshold
            if min_quality is not None and game_quality_score < min_quality:
                return None

        # Extract generator model Elo (January 2026 - quality-weighted sampling)
        # This is used both for Elo gating (filtering) and sample weighting.
        # Games from stronger models provide higher quality training data.
        # Try metadata_json first (new games), then legacy model_elo field
        game_generator_elo: float = 1500.0  # Default to baseline Elo
        if metadata_dict:
            try:
                if metadata_dict.get("model_elo") is not None:
                    game_generator_elo = float(metadata_dict.get("model_elo"))
            except (TypeError, AttributeError, ValueError):
                pass
        if game_generator_elo == 1500.0 and meta.get("model_elo") is not None:
            try:
                game_generator_elo = float(meta.get("model_elo"))
            except (TypeError, ValueError):
                pass

        # Elo gating (January 2026 - iterative strength improvement)
        # Filter games by the generating model's Elo rating. Games from weaker
        # models produce lower quality training data. Only train on data from
        # sufficiently strong models to ensure iterative improvement.
        if min_elo is not None:
            # Skip games from weak models (below min_elo threshold)
            if game_generator_elo < min_elo:
                return None

        if learn_from == LEARN_FROM_MEASURED:
            lf_reason = learnable_game_reason(metadata_dict, board_type, num_players, move_count)
            if lf_reason is not None:
                if learn_from_reason is not None:
                    learn_from_reason.append(lf_reason)
                return None
        elif policy_targets == POLICY_TARGETS_SEARCH:
            _, origin_problem = validate_move_origins(metadata_dict, move_count)
            if origin_problem is not None:
                if reject_reason is not None:
                    reject_reason.append(origin_problem)
                return None
        return game_quality_score, game_generator_elo

    # Read every database once, to find all copies of each game
    for db_idx, db_path in enumerate(db_paths):
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"Missing replay source: {db_path}")

        print(f"  [{db_idx+1}/{len(db_paths)}] Processing: {os.path.basename(db_path)}...")
        # A retryable read error must never look like a complete, cacheable export.
        db = readers[db_path] if readers is not None else _open_db_with_retry(db_path)

        # January 2026: Move data validation gate (Phase 6 Data Integrity)
        # Validate database has no orphan games (games with total_moves > 0 but no move data)
        # This prevents corrupt training data from games that were only partially written
        from app.db.move_data_validator import (
            MIN_MOVES_REQUIRED,
            MoveDataValidationError,
            MoveDataValidator,
        )

        if readers is None:
            owned_dbs.track(db)

        try:
            validation_result = MoveDataValidator.validate_database(db_path, min_moves=MIN_MOVES_REQUIRED)
            if validation_result.invalid_count > 0:
                orphan_msg = (
                    f"    Found {validation_result.invalid_count} orphan games "
                    f"(games with insufficient move data) in {os.path.basename(db_path)}"
                )
                if fail_on_orphans:
                    # Get the list of orphan game IDs for the exception
                    try:
                        from app.utils.sqlite_utils import open_readonly_sqlite

                        with contextlib.closing(open_readonly_sqlite(db_path)) as conn:
                            conn.row_factory = sqlite3.Row
                            orphan_games = MoveDataValidator.get_games_without_moves(conn, MIN_MOVES_REQUIRED)
                        orphan_ids = [gid for gid, _ in orphan_games]
                    except (sqlite3.Error, OSError):
                        orphan_ids = []  # Can't get IDs, use empty list

                    example = f", such as {orphan_ids[0]}" if orphan_ids else ""
                    raise MoveDataValidationError(
                        orphan_ids,
                        f"Cannot export {db_path}: "
                        f"{validation_result.invalid_count} games missing move data{example}. "
                        f"Use --no-strict to skip validation and continue (NOT RECOMMENDED)."
                    )
                else:
                    # Warn and continue - orphan games will be filtered by require_moves
                    print(f"{orphan_msg} (continuing due to --no-strict)")
            elif not validation_result.has_any_move_data:
                if (
                    validation_result.errors
                    and "metadata-only" not in validation_result.errors[0].lower()
                ):
                    raise ValueError(
                        f"Cannot validate {db_path}: {validation_result.errors[0]}"
                    )
                raise ValueError(f"Replay source has no move data: {db_path}")
            elif validation_result.has_inline_moves and not validation_result.has_game_moves_table:
                # Database has inline moves only - will use fallback parsing
                print(f"    Using inline moves: {validation_result.inline_moves_count} games with games.moves data")

            databases[str(db_path)] = db
            for meta, initial_state, moves, game_move_probs in db.iterate_games_with_probs(**query_filters):
                game_id = str(meta["game_id"])
                # Source filtering (December 2025 - Phase 5 Unified NN/NNUE training)
                # Filter games by source type (selfplay, gauntlet, tournament, etc.)
                metadata_dict = _metadata_dict_from_game_meta(meta)
                if game_id in reserved or not source_is_eligible(meta, metadata_dict, include_sources, exclude_sources):
                    games_skipped += 1
                    refused.add(game_id)
                    continue
                reject_reason: list[str] = []
                lf_reject_reason: list[str] = []
                if selection(
                    meta,
                    metadata_dict,
                    len(moves or ()),
                    reject_reason=reject_reason,
                    learn_from_reason=lf_reject_reason,
                ) is None:
                    games_skipped += 1
                    if lf_reject_reason:
                        key = game_key(with_right_board_size(initial_state), moves or [], keys_in_file)
                        learn_from_rejected.setdefault(key, []).append((game_id, lf_reject_reason[0]))
                    elif reject_reason:
                        key = game_key(with_right_board_size(initial_state), moves or [], keys_in_file)
                        bad_move_origins_rejected.setdefault(key, []).append((game_id, reject_reason[0]))
                    continue
                key = game_key(with_right_board_size(initial_state), moves, keys_in_file)
                keys[str(db_path), game_id] = key
                copies_by_key.setdefault(key, []).append(make_copy(db_path, meta, game_move_probs))

            if db.unreadable_games:
                message = unreadable_report(db_path, db.unreadable_games, None if fail_on_orphans else tally)
                if fail_on_orphans:
                    raise MoveDataValidationError(list(db.unreadable_games), message)
                print(f"    WARNING: {message}")
                games_skipped += len(db.unreadable_games)
        except BaseException:
            owned_dbs.close()
            raise

    for key, copies in list(copies_by_key.items()):
        # An id refused in one database is refused everywhere, whatever their order
        copies = sorted((copy for copy in copies if copy.game_id not in refused), key=lambda copy: copy.rank)
        if copies and (key in kept_out or key in keys_in_file):
            tally.left_out(copies, EQUALS_EVALUATION if key in kept_out else IN_FILE)
            copies = []
        copies_by_key[key] = copies

    bad_move_origins_counts: Counter[str] = Counter()
    if policy_targets == POLICY_TARGETS_SEARCH and learn_from != LEARN_FROM_MEASURED:
        for key, entries in bad_move_origins_rejected.items():
            if copies_by_key.get(key) or key in kept_out or key in keys_in_file:
                continue
            active_reasons = {reason for gid, reason in entries if gid not in refused}
            if active_reasons:
                bad_move_origins_counts[resolve_bad_move_origins(active_reasons)] += 1

    learn_from_left_out: Counter[str] = Counter()
    if learn_from == LEARN_FROM_MEASURED:
        for key, entries in learn_from_rejected.items():
            if copies_by_key.get(key) or key in kept_out or key in keys_in_file:
                continue
            active_reasons = {reason for gid, reason in entries if gid not in refused}
            if active_reasons:
                learn_from_left_out[resolve_learn_from_reason(active_reasons)] += 1

    # Encode each game once, from its best copy that passes the replay filter
    for db_index, (db_path, db) in enumerate(databases.items(), 1):
        db_games = 0
        db_samples = 0

        # Get total game count for progress tracking (January 2026)
        try:
            db_total_games = db.get_game_count(
                board_type=board_type,
                num_players=num_players,
            )
        except Exception:
            db_total_games = 0  # Fallback if count fails
        progress_interval = max(100, db_total_games // 20) if db_total_games > 0 else 100  # Report ~20 times or every 100 games
        import time as _time_module
        _progress_start = _time_module.time()
        _last_progress_time = _progress_start

        for meta, initial_state, moves, game_move_probs in db.iterate_games_with_probs(**query_filters):
            game_id = str(meta["game_id"])
            key = keys.get((db_path, game_id))
            copies = copies_by_key.pop(key, None)
            if not copies:
                continue  # Left out above, or done with an earlier copy

            loaded = next((copy for copy in copies if (copy.db_path, copy.game_id) == (db_path, game_id)), None)
            problem, chosen, initial_state, moves = first_good_copy(
                copies, loaded, with_right_board_size(initial_state), moves, readers=readers
            )
            if problem is not None:
                logger.debug("Game %s left out: %s", game_id, problem)
                tally.failed((copy.game_id for copy in copies), problem)
                games_skipped += 1
                continue
            tally.used(copies, chosen)
            if chosen != loaded:
                game_id, source_db = chosen.game_id, databases[chosen.db_path]
                meta = source_db.get_game_metadata(game_id)
                game_move_probs = source_db.get_move_probs_batch([game_id]).get(game_id, {})
            else:
                source_db = db
            chosen_metadata = _metadata_dict_from_game_meta(meta)
            selected = selection(meta, chosen_metadata, len(moves))
            if selected is None:
                raise ValueError(f"{chosen.db_path}: game {game_id} changed during the export")
            game_quality_score, game_generator_elo = selected
            game_move_origins: tuple[str, ...] | None = None
            game_move_selection: str = ""
            if policy_targets == POLICY_TARGETS_SEARCH:
                game_move_origins, origin_problem = validate_move_origins(chosen_metadata, len(moves))
                if origin_problem is not None:
                    raise ValueError(f"{chosen.db_path}: game {game_id} changed during the export")
                raw_selection = chosen_metadata.get("move_selection")
                game_move_selection = raw_selection.strip() if isinstance(raw_selection, str) else ""

            # Extract victory type for balanced sampling (normalize to standard categories)
            victory_type_raw = str(meta.get("victory_type", meta.get("termination_reason", "unknown")))
            if "territory" in victory_type_raw.lower():
                victory_type = "territory"
            elif "elimination" in victory_type_raw.lower() or "ring" in victory_type_raw.lower():
                victory_type = "elimination"
            elif "lps" in victory_type_raw.lower() or "last_player" in victory_type_raw.lower():
                victory_type = "lps"
            elif "stalemate" in victory_type_raw.lower():
                victory_type = "stalemate"
            elif "timeout" in victory_type_raw.lower():
                victory_type = "timeout"
            else:
                victory_type = "other"

            # Extract engine mode from source for sample weighting.
            # Under --learn-from measured, record move_selection so every accepted
            # player gets equal source weight 1 in training without changing train code.
            source_raw = str(meta.get("source", "") or "")
            if learn_from == LEARN_FROM_MEASURED:
                engine_mode = game_move_selection
            elif "gumbel" in source_raw.lower():
                engine_mode = "gumbel_mcts"
            elif "mcts" in source_raw.lower():
                engine_mode = "mcts"
            elif "policy" in source_raw.lower():
                engine_mode = "policy_only"
            elif "descent" in source_raw.lower():
                engine_mode = "descent"
            elif "heuristic" in source_raw.lower():
                engine_mode = "heuristic"
            elif "gpu" in source_raw.lower():
                engine_mode = "heuristic"  # GPU selfplay uses heuristic
            elif "whole_turn" in source_raw.lower():
                engine_mode = "whole_turn"  # Not in the lists of source_weighting: the same weight as "unknown"
            else:
                engine_mode = "unknown"

            # Extract opponent ELO for ELO-weighted training (December 2025)
            # Use 1500.0 as default (baseline ELO) if not available
            opponent_elo = _parse_optional_elo(
                meta.get("opponent_elo"),
                meta.get("model_elo"),
                default=1500.0,
            )

            # Extract opponent type for diversity tracking (December 2025)
            # Check both new column and legacy metadata locations
            opponent_type = meta.get("opponent_type") or ""
            if not opponent_type:
                # Infer from source/engine_mode for backward compatibility
                if "random" in source_raw.lower():
                    opponent_type = "random"
                elif "heuristic" in source_raw.lower():
                    opponent_type = "heuristic"
                elif "mcts" in source_raw.lower():
                    opponent_type = "mcts"
                elif "gumbel" in source_raw.lower():
                    opponent_type = "gumbel_mcts"
                elif "neural" in source_raw.lower() or "nn" in source_raw.lower():
                    opponent_type = "neural"
                elif "whole_turn" in source_raw.lower():
                    opponent_type = "whole_turn"
                else:
                    opponent_type = "unknown"

            # Extract game timestamp for freshness weighting (December 2025)
            # Convert to Unix epoch for compute_freshness_weight()
            game_timestamp: float = 0.0  # Default to epoch (will get max_weight)
            game_time_raw = meta.get("completed_at") or meta.get("created_at")
            if game_time_raw:
                try:
                    from datetime import datetime
                    if isinstance(game_time_raw, (int, float)):
                        game_timestamp = float(game_time_raw)
                    elif isinstance(game_time_raw, str):
                        # Try ISO format (most common)
                        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
                            try:
                                dt = datetime.strptime(game_time_raw[:19], fmt[:19])
                                game_timestamp = dt.timestamp()
                                break
                            except ValueError:
                                continue
                except Exception:
                    pass  # Keep default of 0.0

            # The winner, if the replay stops early at a parity cutoff or max_move_index
            db_winner = meta.get("winner")

            total_moves = meta.get("total_moves")
            if total_moves is None:
                total_moves = len(moves) if moves else 0
            total_moves = int(total_moves)

            if exclude_recovery:
                has_recovery = any(
                    "recovery" in str(getattr(m, "type", "")).lower()
                    for m in moves
                )
                if has_recovery:
                    games_skipped_recovery += 1
                    continue

            max_safe_move_index: int | None = None
            if parity_cutoffs:
                # Found in one copy, a divergence is in all of them
                cutoff = min((parity_cutoffs[c.game_id] for c in copies if c.game_id in parity_cutoffs), default=None)
                if cutoff is not None:
                    max_safe_move_index = cutoff
                    if max_safe_move_index <= 0:
                        games_skipped += 1
                        continue

            # NOTE: We defer final_state computation until after incremental replay
            # to avoid slow db.get_state_at_move() call. The incremental replay will
            # give us the final state naturally.
            final_state_index = total_moves - 1
            if max_safe_move_index is not None:
                final_state_index = min(final_state_index, max_safe_move_index)

            num_players_in_game = len(initial_state.players)

            # Collect samples first, then compute values after we have final state
            game_samples: list[tuple[np.ndarray, np.ndarray, int, int, str]] = []
            history_frames: list[np.ndarray] = []
            samples_before = len(features_list)

            # Load pre-computed heuristics from database cache (Jan 2026)
            # This provides 10-20x speedup for --full-heuristics exports
            cached_heuristics: dict[int, np.ndarray] = {}
            if include_heuristics:
                try:
                    cached_heuristics = source_db.get_game_heuristics_batch(game_id)
                except Exception:
                    pass  # Fallback to computing on-the-fly

            # Use incremental state updates instead of replaying from scratch for each move.
            # This reduces complexity from O(n²) to O(n) per game.
            from app.game_engine import GameEngine

            current_state = initial_state
            stopped_by: str | None = None  # Why the replay ended before the last recorded move
            # Validate distributions even on moves excluded by sample_every.
            where = f"{chosen.db_path}: game {game_id}"
            if any(type(i) is not int or not 0 <= i < len(moves) for i in game_move_probs):
                raise ValueError(f"{where}: Orphan move_probs row")
            try:
                soft_weights = {i: positive_policy_weights(raw) for i, raw in game_move_probs.items()}
            except ValueError as exc:
                raise ValueError(f"{where}: Bad move_probs: {exc}") from exc
            soft_targets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for move_index, move in enumerate(moves):
                if max_safe_move_index is not None and move_index > max_safe_move_index:
                    stopped_by = "parity_cutoff"
                    break
                past_sample_limit = max_move_index is not None and move_index > max_move_index
                # For 3 and 4 players, keep replaying: the ranking needs the real finish
                if past_sample_limit and num_players_in_game == 2:
                    break

                # state_before is the state BEFORE this move is applied
                state_before = current_state

                if move_index in soft_weights:
                    # Do not silently renormalize a subset or hard-label a failed mapping.
                    norm_board = _normalize_hex_board_size(state_before.board)
                    size = 25 if board_type == BoardType.HEXAGONAL else initial_state.board.size
                    encode = encode_move_for_board if use_board_aware_encoding else encoder.encode_move
                    key_map = policy_slots(
                        (candidate, encode(_normalize_hex_move_coords(candidate, board_type, size), norm_board))
                        for candidate in policy_moves(state_before)
                    )
                    indices, weights = [], []
                    for key, weight in soft_weights[move_index]:
                        match = _RE_PLACEMENT_COUNT.search(key) if key.startswith("id=") else None
                        count = int(match[1]) if match else None
                        slot = key_map.get((_normalize_db_move_key(key), count), INVALID_MOVE_INDEX)
                        if slot == INVALID_MOVE_INDEX:
                            raise ValueError(f"{where}: Unmapped or ambiguous move_probs action at move {move_index}: {key}")
                        indices.append(slot)
                        weights.append(weight)
                    soft_targets[move_index] = merge_policy_targets(indices, weights)

                # Apply move to get next state (for next iteration). The replay filter has
                # already played the whole game this way.
                current_state = GameEngine.apply_move(current_state, move, trace_mode=True, recorded_replay=True)

                if past_sample_limit:
                    continue

                # Limit rows, not replay. The final ranking and policy validation
                # still depend on moves after the last retained sample.
                if max_samples is not None and samples_before + len(game_samples) >= max_samples:
                    continue

                # Skip if not sampling this move
                if sample_every > 1 and (move_index % sample_every) != 0:
                    continue

                stacked, globals_vec = encode_state_with_history(
                    encoder, state_before, history_frames, history_length=history_length
                )

                # Use the same encoder path as encode_state_with_history for consistent shapes
                hex_encoder = getattr(encoder, "_hex_encoder", None)
                if hex_encoder is not None:
                    base_features, _ = hex_encoder.encode_state(state_before)
                else:
                    base_features, _ = encoder._extract_features(state_before)
                history_frames.append(base_features)
                if len(history_frames) > history_length + 1:
                    history_frames.pop(0)

                # Normalize hex board size and move coords for legacy data
                normalized_board = _normalize_hex_board_size(state_before.board)
                normalized_move = _normalize_hex_move_coords(move, board_type, 25 if board_type == BoardType.HEXAGONAL else initial_state.board.size)

                if use_board_aware_encoding:
                    idx = encode_move_for_board(normalized_move, normalized_board)
                else:
                    idx = encoder.encode_move(normalized_move, normalized_board)
                if idx == INVALID_MOVE_INDEX:
                    continue

                # Store sample with perspective for later value computation
                phase_str = (
                    str(state_before.current_phase.value)
                    if hasattr(state_before.current_phase, "value")
                    else str(state_before.current_phase)
                )
                # Extract move type for chain-aware weighting
                move_type_raw = getattr(move, "type", None)
                if hasattr(move_type_raw, "value"):
                    move_type_str = str(move_type_raw.value)
                else:
                    move_type_str = str(move_type_raw) if move_type_raw else "unknown"

                # Extract heuristic features for v5 training (if enabled)
                # Fast mode: 21 component scores (O(1) extraction)
                # Full mode: 49 weight decomposition features (O(50) extraction)
                # Jan 2026: Check DB cache first for 10-20x speedup
                heuristic_vec = None
                if include_heuristics:
                    expected_size = 49 if full_heuristics else 21
                    # Try cached heuristics first (loaded at start of game loop)
                    cached = cached_heuristics.get(move_index)
                    if cached is not None and len(cached) == expected_size:
                        heuristic_vec = cached
                    else:
                        # Compute on-the-fly (legacy games without cache)
                        try:
                            if full_heuristics:
                                heuristic_vec = extract_full_heuristic_features(
                                    state_before,
                                    player_number=state_before.current_player,
                                    normalize=True,
                                )  # Returns np.ndarray of shape (49,)
                            else:
                                heuristic_vec = extract_heuristic_features(
                                    state_before,
                                    player_number=state_before.current_player,
                                    eval_mode="full",
                                    normalize=True,
                                )  # Returns np.ndarray of shape (21,)
                        except Exception as e:
                            # Fallback to zeros if extraction fails
                            heuristic_vec = np.zeros(effective_num_heuristics, dtype=np.float32)
                            logger.debug(f"Heuristic extraction failed at move {move_index}: {e}")

                game_samples.append((
                    stacked, globals_vec, idx, state_before.current_player,
                    move_index, phase_str, move_type_str, heuristic_vec
                ))

            if not game_samples:
                games_skipped += 1
                continue

            # Now we have final_state = current_state from incremental replay
            final_state = current_state

            if num_players_in_game > 2:
                final_state, skip_reason = resolve_multiplayer_outcome(
                    final_state, db_winner, num_players_in_game, stopped_by=stopped_by
                )
                if skip_reason is not None:
                    games_skipped += 1
                    unusable_games[skip_reason] += 1
                    continue
                db_winner = final_state.winner

            effective_winner = getattr(final_state, 'winner', None)
            if effective_winner is None or effective_winner == 0:
                effective_winner = db_winner

            # Skip games without a winner in 1..N - these corrupt the value targets
            if effective_winner not in range(1, num_players_in_game + 1):
                games_skipped += 1
                continue

            # Patch effective_winner into final_state if the replay stopped early
            if getattr(final_state, 'winner', None) != effective_winner:
                if hasattr(final_state, "model_copy"):
                    final_state = final_state.model_copy(update={'winner': effective_winner})
                else:
                    final_state = type(final_state)(
                        **{**final_state.__dict__, 'winner': effective_winner}
                    )

            # Compute values using the final replayed state
            if use_rank_aware_values:
                values_vec = np.asarray(
                    compute_multi_player_values(final_state, num_players=num_players_in_game),
                    dtype=np.float32,
                )
            else:
                values_vec = np.zeros(4, dtype=np.float32)
                # Iterate over all expected players (1 to num_players), not just
                # those remaining in final_state.players (which may exclude eliminated players)
                for player_num in range(1, num_players_in_game + 1):
                    base = value_from_final_winner(final_state, player_num)
                    values_vec[player_num - 1] = float(base)

            # Add all samples from this game with computed values
            # NOTE: For scalar value targets, we use the CURRENT PLAYER's perspective.
            # This matches the feature encoding (which uses current player's view)
            # and the inference code (which expects current player's value and
            # flips it if needed, see gumbel_mcts_ai.py lines 790-791).
            # For multi-player training, values_mp provides per-player values.
            for stacked, globals_vec, idx, perspective, move_index, phase_str, move_type_str, heuristic_vec in game_samples:
                # Use current player's perspective (stored in 'perspective' variable)
                if use_rank_aware_values:
                    value = value_from_final_ranking(
                        final_state, perspective=perspective, num_players=num_players_in_game
                    )
                else:
                    value = value_from_final_winner(final_state, perspective=perspective)

                features_list.append(stacked)
                globals_list.append(globals_vec)
                values_list.append(float(value))

                # Policy target selection
                if policy_targets == POLICY_TARGETS_SEARCH:
                    origin = game_move_origins[move_index] if game_move_origins is not None else None
                    target_action, target_reason = select_move_target(
                        origin,
                        has_search_probs=move_index in soft_targets,
                        move_selection=game_move_selection,
                    )
                    policy_target_counts[target_reason] += 1
                    if target_action == USE_SEARCH_PROBS:
                        slot_indices, slot_values = soft_targets[move_index]
                        policy_indices_list.append(slot_indices)
                        policy_values_list.append(slot_values)
                        soft_target_hits += 1
                        move_targets_kept += 1
                    elif target_action == USE_PLAYED_MOVE:
                        policy_indices_list.append(np.array([idx], dtype=np.int32))
                        policy_values_list.append(np.array([1.0], dtype=np.float32))
                        move_targets_kept += 1
                    else:
                        policy_indices_list.append(np.array([], dtype=np.int32))
                        policy_values_list.append(np.array([], dtype=np.float32))
                elif move_index in soft_targets:
                    slot_indices, slot_values = soft_targets[move_index]
                    policy_indices_list.append(slot_indices)
                    policy_values_list.append(slot_values)
                    soft_target_hits += 1
                else:
                    policy_indices_list.append(np.array([idx], dtype=np.int32))
                    policy_values_list.append(np.array([1.0], dtype=np.float32))

                values_mp_list.append(values_vec)
                num_players_list.append(num_players_in_game)
                game_ids_list.append(str(game_id))
                move_numbers_list.append(move_index)
                total_game_moves_list.append(total_moves)
                phases_list.append(phase_str)
                victory_types_list.append(victory_type)
                engine_modes_list.append(engine_mode)
                move_types_list.append(move_type_str)
                opponent_elo_list.append(opponent_elo)
                generator_elo_list.append(game_generator_elo)
                opponent_types_list.append(opponent_type)
                quality_score_list.append(game_quality_score)
                timestamps_list.append(game_timestamp)

                # Add heuristic features if extracted
                if include_heuristics:
                    if heuristic_vec is not None:
                        heuristics_list.append(heuristic_vec)
                    else:
                        heuristics_list.append(np.zeros(effective_num_heuristics, dtype=np.float32))

            samples_added = len(features_list) - samples_before
            if samples_added > 0:
                keys_used[key] = str(game_id)
                db_games += 1
                db_samples += samples_added

                # The sample loop leaves move_index at the last retained row,
                # even if the replay finished many moves after that row.
                if report is not None and move_index + sample_every < len(moves):
                    report.partial_games += 1
                if progress_callback is not None:
                    from app.training.export import ExportProgress

                    progress_callback(ExportProgress(
                        databases_processed=db_index,
                        databases_total=len(databases),
                        games_processed=games_processed + 1,
                        samples_collected=len(features_list),
                        current_database=db_path,
                    ))

                # Progress logging (January 2026)
                if db_total_games > 0 and db_games % progress_interval == 0:
                    _current_time = _time_module.time()
                    _elapsed = _current_time - _progress_start
                    _pct = (db_games / db_total_games) * 100
                    _rate = db_games / _elapsed if _elapsed > 0 else 0
                    _remaining = (db_total_games - db_games) / _rate if _rate > 0 else 0
                    print(f"    Progress: {db_games:,}/{db_total_games:,} games ({_pct:.1f}%), "
                          f"{db_samples:,} samples, {_rate:.1f} games/s, ~{_remaining:.0f}s remaining",
                          flush=True)
                    _last_progress_time = _current_time

                # Track newest game timestamp for freshness metadata
                # Prefer completed_at over created_at since we want when game ended
                game_time = meta.get("completed_at") or meta.get("created_at")
                if game_time:
                    game_time_str = str(game_time)
                    if newest_game_time is None or game_time_str > newest_game_time:
                        newest_game_time = game_time_str

            games_processed += 1
            if max_games is not None and games_processed >= max_games:
                break
            if max_samples is not None and len(features_list) >= max_samples:
                break

        _db_elapsed = _time_module.time() - _progress_start
        print(f"  {os.path.basename(db_path)}: {db_games} games, {db_samples} samples ({_db_elapsed:.1f}s)")

        if max_games is not None and games_processed >= max_games:
            print(f"  Reached max_games limit ({max_games})")
            break
        if max_samples is not None and len(features_list) >= max_samples:
            print(f"  Reached max_samples limit ({max_samples})")
            break

    owned_dbs.close()

    games_left_out, copies_left_out = tally.games, tally.copies
    if report is not None:
        from app.training.equal_games import OTHER_ID, SAME_ID

        report.filtered_games = games_skipped + games_skipped_recovery + copies_left_out[EQUALS_EVALUATION]
        report.deduplicated_games = copies_left_out[SAME_ID] + copies_left_out[OTHER_ID] + copies_left_out[IN_FILE]
    print(f"  {left_out_report(games_left_out, tally.games_used + games_left_out.total(), copies_left_out)}")
    if unusable_games:
        print(f"  No usable result: {sum(unusable_games.values())} multiplayer games skipped {dict(unusable_games)}")
    if policy_targets == POLICY_TARGETS_SEARCH:
        print(f"  {move_targets_report(policy_target_counts, bad_move_origins_counts)}")
    if learn_from == LEARN_FROM_MEASURED:
        print(f"  {learn_from_report(learn_from_left_out)}")

    if not features_list:
        if learn_from == LEARN_FROM_MEASURED:
            print(
                f"No games left under --learn-from measured ({dict(sorted(learn_from_left_out.items()))}). "
                "Existing output (if any) left unchanged."
            )
        else:
            print(f"No samples generated from {len(db_paths)} database(s) "
                  f"(board={board_type}, players={num_players}).")
        return False

    if policy_targets == POLICY_TARGETS_SEARCH and move_targets_kept == 0:
        print(
            f"No move targets left under --policy-targets search across {len(features_list)} positions "
            f"({dict(policy_target_counts)}). Existing output (if any) left unchanged."
        )
        return False

    # Stack into arrays
    features_arr = np.stack(features_list, axis=0).astype(np.float32)
    globals_arr = np.stack(globals_list, axis=0).astype(np.float32)
    values_arr = np.array(values_list, dtype=np.float32)
    policy_indices_arr = np.array(policy_indices_list, dtype=object)
    policy_values_arr = np.array(policy_values_list, dtype=object)
    values_mp_arr = np.stack(values_mp_list, axis=0).astype(np.float32)
    num_players_arr = np.array(num_players_list, dtype=np.int32)
    move_numbers_arr = np.array(move_numbers_list, dtype=np.int32)
    total_game_moves_arr = np.array(total_game_moves_list, dtype=np.int32)
    phases_arr = np.array(phases_list, dtype=object)
    victory_types_arr = np.array(victory_types_list, dtype=object)  # For balanced sampling
    engine_modes_arr = np.array(engine_modes_list, dtype=object)  # For source-based sample weighting
    move_types_arr = np.array(move_types_list, dtype=object)  # For chain-aware sample weighting
    opponent_elo_arr = np.array(opponent_elo_list, dtype=np.float32)  # For ELO-weighted training
    generator_elo_arr = np.array(generator_elo_list, dtype=np.float32)  # For quality-weighted sampling (Jan 2026)
    opponent_types_arr = np.array(opponent_types_list, dtype=object)  # For opponent diversity tracking
    quality_score_arr = np.array(quality_score_list, dtype=np.float32)  # For quality-weighted training

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    existing_output = os.path.exists(output_path)
    if append and existing_output:
        from app.training.training_exclusions import screen_existing

        screen_existing(output_path)
    expected_output = None

    # Phase 5: Compute additional metadata for validation
    # Compute max policy index across all samples
    max_policy_index = 0
    for indices in policy_indices_list:
        if len(indices) > 0:
            max_policy_index = max(max_policy_index, max(indices))

    # Determine encoder type for hex boards
    effective_encoder = encoder_version if encoder_version in ("v2", "v3") else "v3"
    if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
        encoder_type_str = f"hex_{effective_encoder}"
    else:
        encoder_type_str = f"square_v{feature_version}"

    # Get policy size from constants
    from app.ai.neural_net.constants import get_policy_size_for_board
    policy_size = get_policy_size_for_board(board_type)

    # VALIDATION: Ensure policy indices are within valid range for the encoding type
    encoding_label = "board_aware" if use_board_aware_encoding else "legacy_max_n"
    if use_board_aware_encoding and max_policy_index >= policy_size:
        raise ValueError(
            f"POLICY ENCODING VALIDATION FAILED!\n"
            f"  Claimed encoding: {encoding_label}\n"
            f"  Max policy index in data: {max_policy_index}\n"
            f"  Expected policy size for {board_type.value}: {policy_size}\n\n"
            f"This means the export produced indices outside the board-aware action space.\n"
            f"Check that encode_move_for_board() is being called correctly."
        )
    elif not use_board_aware_encoding and max_policy_index < policy_size:
        # Warning: using legacy encoding but indices happen to fit in board-aware space
        # This is unusual but not an error
        print(f"[INFO] Legacy encoding used but max_index ({max_policy_index}) < board policy_size ({policy_size})")
        print("       Consider using --board-aware-encoding for better model compatibility.")

    save_kwargs = {
        "features": features_arr,
        "globals": globals_arr,
        "values": values_arr,
        "policy_indices": policy_indices_arr,
        "policy_values": policy_values_arr,
        "board_type": np.asarray(board_type.value),
        "board_size": np.asarray(int(features_arr.shape[-1])),
        "history_length": np.asarray(int(history_length)),
        "feature_version": np.asarray(int(feature_version)),
        "policy_encoding": np.asarray("board_aware" if use_board_aware_encoding else "legacy_max_n"),
        "game_ids": np.asarray(game_ids_list, dtype=str),
        "move_numbers": move_numbers_arr,
        "total_game_moves": total_game_moves_arr,
        "phases": phases_arr,
        "victory_types": victory_types_arr,  # For victory-type-balanced sampling
        "engine_modes": engine_modes_arr,  # For source-based sample weighting (Gumbel 3x weight)
        "move_types": move_types_arr,  # For chain-aware sample weighting
        "opponent_elo": opponent_elo_arr,  # For ELO-weighted training (December 2025)
        "generator_elo": generator_elo_arr,  # For quality-weighted sampling by generator strength (January 2026)
        "quality_score": quality_score_arr,  # For quality-weighted training (December 2025)
        "opponent_types": opponent_types_arr,  # For opponent diversity tracking (December 2025)
    }

    # Add heuristic features if extracted (December 2025, v5 training)
    if include_heuristics and heuristics_list:
        heuristics_arr = np.stack(heuristics_list, axis=0).astype(np.float32)
        save_kwargs["heuristics"] = heuristics_arr
        save_kwargs["num_heuristic_features"] = np.asarray(int(effective_num_heuristics))
        save_kwargs["heuristic_mode"] = np.asarray("full" if full_heuristics else "fast")
        mode_str = "full (49)" if full_heuristics else "fast (21)"
        print(f"Including heuristic features: {heuristics_arr.shape} ({mode_str} features per sample)")

    # Add quality-weighted sample weights (December 2025)
    # Combines source quality (Gumbel 3x, MCTS 3x) with data freshness (half-life 3 days)
    if quality_weighted:
        if HAS_SOURCE_WEIGHTING:
            timestamps_arr = np.array(timestamps_list, dtype=np.float64)
            sample_weights = compute_combined_weights(
                engine_modes=engine_modes_arr,
                timestamps=timestamps_arr,
                source_config=None,  # Use defaults (Gumbel 3x, medium 1.5x, base 1x)
                freshness_config=None,  # Use defaults (half_life=3 days)
                normalize=True,
            )
            save_kwargs["sample_weights"] = sample_weights.astype(np.float32)
            save_kwargs["timestamps"] = timestamps_arr
            # Log weight distribution
            print("Quality-weighted sampling enabled:")
            print(f"  Sample weights: mean={sample_weights.mean():.3f}, "
                  f"std={sample_weights.std():.3f}, "
                  f"min={sample_weights.min():.3f}, max={sample_weights.max():.3f}")
        else:
            print("[WARNING] --quality-weighted requested but source_weighting module unavailable")

    # Phase 5 Metadata
    save_kwargs.update({
        # Phase 5 Metadata: Additional fields for training compatibility validation
        "encoder_type": np.asarray(encoder_type_str),
        "encoder_version": np.asarray(effective_encoder),  # v2 or v3 - for model selection
        "in_channels": np.asarray(int(features_arr.shape[1])),  # Actual channel count for validation
        "policy_size": np.asarray(int(policy_size)),
        "max_policy_index": np.asarray(int(max_policy_index)),
        "policies_normalized": np.asarray(True),  # All policy values sum to 1.0
        "export_version": np.asarray("2.1"),  # Mark as having V3 encoder metadata
    })
    save_kwargs.update({"values_mp": values_mp_arr, "num_players": num_players_arr})

    # Validate spatial dimensions match expected board type
    actual_spatial = features_arr.shape[-1]
    expected_spatial_sizes = {
        BoardType.SQUARE8: 8,
        BoardType.SQUARE19: 19,
        BoardType.HEX8: 9,
        BoardType.HEXAGONAL: 25,
    }
    expected_spatial = expected_spatial_sizes.get(board_type)
    if expected_spatial is not None and actual_spatial != expected_spatial:
        raise ValueError(
            f"========================================\n"
            f"SPATIAL DIMENSION MISMATCH IN EXPORT\n"
            f"========================================\n"
            f"Board type: {board_type.name}\n"
            f"Feature spatial size: {actual_spatial}×{actual_spatial}\n"
            f"Expected spatial size: {expected_spatial}×{expected_spatial}\n\n"
            f"This indicates encoder misconfiguration.\n"
            f"Check that the encoder is using correct board_size.\n"
            f"========================================"
        )

    # Add spatial_size to metadata for training validation
    save_kwargs["spatial_size"] = np.asarray(int(actual_spatial))

    # Add freshness metadata for training data sync (December 2025)
    # This allows TrainingDataSyncDaemon to pick fresh data over stale data
    from datetime import datetime, timezone
    export_time = datetime.now(tz=timezone.utc).isoformat()
    save_kwargs["metadata"] = np.asarray({
        "export_time": export_time,
        "newest_game_time": newest_game_time,  # ISO format string or None
        "game_count": games_processed,
        "sample_count": len(features_arr),
    })
    save_kwargs.update(filter_marks(games_left_out, copies_left_out))
    save_kwargs["game_keys"] = np.asarray(json.dumps(keys_used, sort_keys=True))
    if policy_targets != POLICY_TARGETS_ALL:
        # Not "policy_targets": other programs expect the moves themselves in a column of that name
        save_kwargs["policy_target_rule"] = np.asarray(policy_targets)
    if learn_from == LEARN_FROM_MEASURED:
        save_kwargs["learn_from"] = np.asarray(learn_from_spec())
        save_kwargs["learn_from_left_out"] = np.asarray(json.dumps(dict(sorted(learn_from_left_out.items()))))

    if analysis_output(output_path):
        save_kwargs["analysis_only"] = np.asarray(True)

    if append and existing_output:
        from app.utils.npz_publication import join_replay_rows

        save_kwargs, expected_output = join_replay_rows(output_path, save_kwargs)
        if not reserved.isdisjoint(map(str, save_kwargs["game_ids"])):
            raise ValueError("Append would retain games now excluded from training")
        features_arr = save_kwargs["features"]

    if report is not None:
        report.arrays = {name: value.shape for name, value in save_kwargs.items() if isinstance(value, np.ndarray)}
        report.metadata = dict(save_kwargs["metadata"].item())

    # Add data checksums for integrity verification (December 2025)
    save_kwargs = embed_checksums_in_save_kwargs(save_kwargs)

    # Dec 28, 2025: Check disk space before writing to prevent partial/corrupted files
    has_space, space_msg = _check_disk_space_for_export(output_path, save_kwargs)
    if not has_space:
        raise IOError(
            f"[DISK SPACE ERROR] {space_msg}\n"
            f"Export aborted to prevent partial/corrupted NPZ file.\n"
            f"Free up disk space and retry."
        )
    print(f"[Disk Space] {space_msg}")

    from app.utils.npz_publication import publish_npz

    def write(temp: Path) -> None:
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **save_kwargs)

    def validate(temp: Path) -> None:
        # December 2025: Validate exported NPZ structure before declaring success
        # This catches corruption issues like the 22 billion element array incident
        try:
            from app.coordination.npz_validation import validate_npz_structure

            validation_result = validate_npz_structure(temp)
        except ImportError as e:
            # An append replaces the prior file without archiving it.
            if append and existing_output:
                raise ValueError(
                    "NPZ validation could not run. Nothing was published. The existing file was left unchanged."
                ) from e
            print("[NPZ VALIDATION] Skipped (npz_validation module not available)")
        except Exception as e:
            if append and existing_output:
                raise ValueError(
                    "NPZ validation could not run. Nothing was published. The existing file was left unchanged."
                ) from e
            print(f"[NPZ VALIDATION] Warning: Validation check failed: {e}")
        else:
            if not validation_result.valid:
                print("[NPZ VALIDATION FAILED] Export produced corrupted file!")
                for error in validation_result.errors:
                    print(f"  ERROR: {error}")
                for warning in validation_result.warnings:
                    print(f"  WARNING: {warning}")
                raise ValueError("NPZ structure validation rejected the export")
            else:
                print(f"[NPZ VALIDATION] Passed: {validation_result.sample_count} samples, "
                      f"{len(validation_result.array_shapes)} arrays")

        # April 2026: Board encoding contract validation
        try:
            from app.training.board_encoding_contract import is_valid_channel_count
            # NPZ files here are trusted local training data generated by this project
            with np.load(temp, mmap_mode="r", allow_pickle=True) as exported:
                if "features" in exported:
                    channels = exported["features"].shape[1]
                    if not is_valid_channel_count(channels):
                        print(f"[CONTRACT WARNING] Exported NPZ has {channels} channels. "
                              "Expected 40/56/64. Training may fail.")
                    else:
                        print(f"[CONTRACT] Channel validation passed: {channels}ch")
        except Exception:
            pass  # Contract check is advisory

    archived = publish_npz(
        output_path,
        write,
        validate,
        archive_existing=not append,
        require_absent=append and not existing_output,
        expected_output=expected_output,
        on_published=on_published,
    )
    if archived is not None:
        print(f"[export] archived existing output -> {archived}", file=sys.stderr)

    # Log engine mode distribution for sample weighting visibility
    mode_counts = Counter(engine_modes_list)
    total_samples = len(engine_modes_list)
    gumbel_count = mode_counts.get("gumbel_mcts", 0) + mode_counts.get("mcts", 0)
    gumbel_pct = 100 * gumbel_count / total_samples if total_samples > 0 else 0

    print(f"Exported {features_arr.shape[0]} samples from {games_processed} games "
          f"({copies_left_out.total()} copies left out) into {output_path}")
    print(f"Engine modes: {dict(mode_counts)} | Gumbel/MCTS: {gumbel_pct:.1f}% (3x weight in training)")
    if soft_target_hits:
        print(f"  MCTS soft targets: {soft_target_hits} matched")

    if report is not None:
        report.total_samples = len(features_arr)
        report.total_games = report.metadata["game_count"]
    if not register_with_manifest:
        return True

    # Phase 4A.4: Register NPZ file with ClusterManifest for cluster-wide discovery
    try:
        import socket

        from app.distributed.cluster_manifest import get_cluster_manifest

        manifest = get_cluster_manifest()
        file_size = os.path.getsize(output_path)
        node_id = socket.gethostname()

        manifest.register_npz(
            npz_path=str(output_path),
            node_id=node_id,
            board_type=board_type.value,
            num_players=num_players,
            sample_count=int(features_arr.shape[0]),
            file_size=file_size,
        )
        print(f"[ClusterManifest] Registered NPZ: {output_path} ({file_size // 1024 // 1024}MB, {features_arr.shape[0]} samples)")
    except Exception as e:
        # Don't fail export if manifest registration fails
        print(f"[ClusterManifest] Warning: Failed to register NPZ: {e}")
    return True
