"""Offline replay export through the same selection, encoding and publication as the CLI.

The package and CLI share the serial exporter. The package uses read-only replay
connections and does not register its output with the cluster.

Regular training outputs require canonical evidence. For local analysis, name the
output experimental_*.npz or legacy_*.npz. Those files carry an analysis-only mark.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from app.training.export.config import ExportConfig, ExportResult, FilterConfig


@dataclass
class ExportProgress:
    """Progress tracking for export operation.

    Attributes:
        databases_processed: One-based index of the database being encoded
        databases_total: Total number of databases
        games_processed: Number of games processed
        samples_collected: Number of samples collected
        current_database: Current database being processed
    """

    databases_processed: int = 0
    databases_total: int = 0
    games_processed: int = 0
    samples_collected: int = 0
    current_database: str = ""


class ExportOrchestrator:
    """Run one offline export. All mutable state belongs to the individual call."""

    def export(
        self,
        db_paths: list[str | Path],
        export_config: ExportConfig,
        filter_config: FilterConfig | None = None,
        *,
        progress_callback: Callable[[ExportProgress], None] | None = None,
    ) -> ExportResult:
        """Return the published file totals or a failed result with zero published rows.

        Progress snapshots cover new games. Filter, duplicate and cutoff counts
        describe the current call, including when appending to a previous file.
        """
        start = time.monotonic()
        config = export_config
        filters = filter_config or FilterConfig()
        output = config.output_path
        report = ExportResult(0, 0, output_path=output)
        try:
            if not config.include_intermediate:
                raise ValueError("The replay exporter does not support include_intermediate=False")
            if config.augment_symmetries:
                raise ValueError("The replay exporter does not support augment_symmetries=True")
            if not db_paths:
                raise ValueError("No replay databases supplied")

            from app.db.game_replay import GameReplayDB
            from app.models import BoardType
            from app.training.canonical_sources import enforce_canonical_sources

            # Keep package imports lightweight for clients that only need configuration.
            from app.training.replay_export import (
                HAS_HEURISTIC_EXTRACTOR,
                HAS_QUALITY_SCORER,
                HAS_SOURCE_WEIGHTING,
                _enforce_canonical_db_policy,
                export_replay_dataset_multi,
            )
            from app.training.training_exclusions import analysis_output

            if (config.min_quality_score is not None or config.quality_weighted) and not HAS_QUALITY_SCORER:
                raise ValueError("The requested quality scorer is unavailable")
            if config.quality_weighted and not HAS_SOURCE_WEIGHTING:
                raise ValueError("The requested sample weights are unavailable")
            if config.include_heuristics and not HAS_HEURISTIC_EXTRACTOR:
                raise ValueError("The requested heuristic extractor is unavailable")

            sources = list(dict.fromkeys(Path(path) for path in db_paths))
            source_names = [str(path) for path in sources]
            if not analysis_output(output):
                try:
                    _enforce_canonical_db_policy(source_names, str(output), allow_noncanonical=False)
                    enforce_canonical_sources(sources)
                except SystemExit as exc:
                    raise ValueError(str(exc)) from exc

            if output.exists() and any(output.samefile(source) for source in sources):
                raise ValueError("The output cannot replace a replay database")

            # Reuse read transactions for both passes and close them on every exit.
            with ExitStack() as stack:
                readers = {
                    str(path): stack.enter_context(GameReplayDB(str(path), read_only=True))
                    for path in sources
                }
                published = export_replay_dataset_multi(
                    source_names,
                    BoardType(config.board_type),
                    config.num_players,
                    str(output),
                    history_length=config.history_length,
                    feature_version=config.feature_version,
                    sample_every=config.sample_every,
                    max_games=config.max_games,
                    max_samples=config.max_samples,
                    require_completed=filters.require_completed,
                    min_moves=filters.min_game_length or None,
                    max_moves=filters.max_game_length,
                    max_move_index=filters.max_move_index,
                    use_rank_aware_values=config.use_rank_aware_values,
                    parity_fixtures_dir=filters.parity_fixtures_dir,
                    exclude_recovery=filters.exclude_recovery,
                    use_board_aware_encoding=config.use_board_aware_encoding,
                    append=config.append,
                    encoder_version=config.encoder_version,
                    require_moves=filters.require_moves,
                    min_quality=config.min_quality_score,
                    include_heuristics=config.include_heuristics,
                    full_heuristics=config.full_heuristics,
                    include_sources=filters.include_sources,
                    exclude_sources=filters.exclude_sources,
                    fail_on_orphans=filters.fail_on_orphans,
                    quality_weighted=config.quality_weighted,
                    progress_callback=progress_callback,
                    report=report,
                    register_with_manifest=False,
                    readers=readers,
                )
            if not published:
                report.error = "No new samples to export"
        except Exception as exc:  # noqa: BLE001 - the public API reports callback and export failures.
            report = ExportResult(0, 0, output_path=output, error=str(exc) or type(exc).__name__)
        report.duration_seconds = time.monotonic() - start
        return report


def export_dataset(
    db_paths: list[str | Path],
    board_type: str,
    num_players: int,
    output_path: Path | str,
    *,
    history_length: int = 3,
    feature_version: int = 2,
    encoder_version: str = "default",
    sample_every: int = 1,
    max_games: int | None = None,
    require_completed: bool = False,
    min_moves: int | None = None,
    max_moves: int | None = None,
    min_quality: float | None = None,
    use_rank_aware_values: bool = True,
    use_board_aware_encoding: bool = True,
    include_heuristics: bool = False,
    full_heuristics: bool = False,
    exclude_recovery: bool = False,
    parity_fixtures_dir: str | None = None,
    append: bool = False,
    progress_callback: Callable[[ExportProgress], None] | None = None,
) -> ExportResult:
    """Export training dataset from game databases.

    This is a convenience function that wraps ExportOrchestrator with
    a simpler interface for common use cases. See the module for source requirements.

    Args:
        db_paths: List of database paths to process
        board_type: Board type (hex8, square8, etc.)
        num_players: Number of players (2, 3, 4)
        output_path: Path for output NPZ file
        history_length: Number of history frames (default: 3)
        feature_version: Feature encoding version (default: 2)
        encoder_version: Encoder version (default, v2, v3)
        sample_every: Sample every Nth move (default: 1)
        max_games: Maximum games to process
        require_completed: Only include completed games
        min_moves: Minimum moves per game
        max_moves: Maximum moves per game
        min_quality: Minimum quality score
        use_rank_aware_values: Use rank-aware values for multiplayer
        use_board_aware_encoding: Use board-specific policy encoding
        include_heuristics: Include heuristic features
        full_heuristics: Use full 49-feature extraction
        exclude_recovery: Exclude games with recovery moves
        parity_fixtures_dir: Directory with parity fixtures
        append: Append to existing output
        progress_callback: Optional progress callback

    Returns:
        ExportResult with outcome and statistics
    """
    export_config = ExportConfig(
        board_type=board_type,
        num_players=num_players,
        output_path=Path(output_path),
        history_length=history_length,
        feature_version=feature_version,
        encoder_version=encoder_version,
        sample_every=sample_every,
        max_games=max_games,
        use_rank_aware_values=use_rank_aware_values,
        use_board_aware_encoding=use_board_aware_encoding,
        include_heuristics=include_heuristics,
        full_heuristics=full_heuristics,
        min_quality_score=min_quality,
        append=append,
    )

    filter_config = FilterConfig(
        require_completed=require_completed,
        min_game_length=0 if min_moves is None else min_moves,
        max_game_length=max_moves,
        parity_fixtures_dir=parity_fixtures_dir,
        exclude_recovery=exclude_recovery,
    )

    orchestrator = ExportOrchestrator()
    return orchestrator.export(
        db_paths=db_paths,
        export_config=export_config,
        filter_config=filter_config,
        progress_callback=progress_callback,
    )
