"""Shadow Validation: GPU vs CPU Parity Verification.

This module provides runtime validation of GPU-generated moves against the
canonical CPU rules engine. It's the safety net for Phase 2 of the GPU pipeline.

Architecture (per GPU_PIPELINE_ROADMAP.md Section 7):
- GPU generates moves in parallel (fast, approximate)
- Shadow validator samples X% of moves
- Validates sampled moves against CPU rules engine
- Logs divergence statistics
- Halts if divergence exceeds threshold

Usage:
    validator = ShadowValidator(sample_rate=0.05, threshold=0.001)

    # During selfplay
    gpu_moves = generate_moves_batch(batch_state)
    validator.validate_batch(gpu_moves, cpu_game_states)

    # Check stats
    print(validator.get_report())

Configuration:
    SHADOW_SAMPLE_RATE: 0.05 (5% of moves validated)
    DIVERGENCE_THRESHOLD: 0.001 (0.1% max divergence before halt)

See Also:
    - ai-service/docs/roadmaps/GPU_PIPELINE_ROADMAP.md Section 7 (Phase 2 Architecture)
    - ai-service/docs/architecture/GPU_ARCHITECTURE_SIMPLIFICATION.md Section 2.4 (Evaluation Discrepancy)
"""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from queue import Empty, Full, Queue
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.models import GameState


import contextlib

from app.models import MoveType

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

# Default validation rates
DEFAULT_SAMPLE_RATE = 0.05  # 5% of moves validated
DEFAULT_DIVERGENCE_THRESHOLD = 0.001  # 0.1% max divergence

# Logging thresholds
WARN_DIVERGENCE_RATE = 0.0001  # Log warning at 0.01% divergence
LOG_EVERY_N_VALIDATIONS = 100  # Log stats every N validations


class DivergenceType(Enum):
    """Types of move divergence between GPU and CPU."""
    MISSING_IN_GPU = "missing_in_gpu"  # CPU has move, GPU doesn't
    EXTRA_IN_GPU = "extra_in_gpu"  # GPU has move, CPU doesn't
    MOVE_COUNT_MISMATCH = "move_count_mismatch"  # Different number of moves
    MOVE_DETAILS_MISMATCH = "move_details_mismatch"  # Same count, different moves


@dataclass
class DivergenceRecord:
    """Record of a single divergence event."""
    timestamp: float
    game_index: int
    move_number: int
    divergence_type: DivergenceType
    cpu_move_count: int
    gpu_move_count: int
    missing_moves: list[str]  # Moves in CPU but not GPU
    extra_moves: list[str]  # Moves in GPU but not CPU
    game_state_hash: str | None = None  # For debugging


@dataclass
class ValidationStats:
    """Aggregate validation statistics."""
    total_validations: int = 0
    total_divergences: int = 0
    divergence_by_type: dict[DivergenceType, int] = field(default_factory=dict)

    # Per-move-type stats
    placement_validations: int = 0
    placement_divergences: int = 0
    movement_validations: int = 0
    movement_divergences: int = 0
    capture_validations: int = 0
    capture_divergences: int = 0
    recovery_validations: int = 0
    recovery_divergences: int = 0

    # Timing
    total_validation_time_ms: float = 0.0

    @property
    def divergence_rate(self) -> float:
        """Current divergence rate."""
        if self.total_validations == 0:
            return 0.0
        return self.total_divergences / self.total_validations

    @property
    def avg_validation_time_ms(self) -> float:
        """Average time per validation."""
        if self.total_validations == 0:
            return 0.0
        return self.total_validation_time_ms / self.total_validations


# =============================================================================
# Shadow Validator
# =============================================================================


class ShadowValidator:
    """Validates GPU-generated moves against CPU rules engine.

    This is the primary safety mechanism for Phase 2 GPU acceleration.
    It ensures GPU move generation doesn't silently diverge from canonical rules.

    Thread-safety: Not thread-safe. Use one validator per thread/process.

    Attributes:
        sample_rate: Fraction of moves to validate (0.0-1.0)
        threshold: Maximum allowed divergence rate before raising error
        stats: Aggregate validation statistics
        divergence_log: Recent divergence records for debugging
    """

    def __init__(
        self,
        sample_rate: float = DEFAULT_SAMPLE_RATE,
        threshold: float = DEFAULT_DIVERGENCE_THRESHOLD,
        max_divergence_log: int = 100,
        halt_on_threshold: bool = True,
    ):
        """Initialize shadow validator.

        Args:
            sample_rate: Fraction of moves to validate (0.0-1.0)
            threshold: Maximum divergence rate before halting
            max_divergence_log: Maximum divergence records to keep
            halt_on_threshold: If True, raise error when threshold exceeded
        """
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.max_divergence_log = max_divergence_log
        self.halt_on_threshold = halt_on_threshold

        self.stats = ValidationStats()
        self.divergence_log: list[DivergenceRecord] = []

        self._rng = random.Random()  # Dedicated RNG for sampling

        logger.info(
            f"ShadowValidator initialized: sample_rate={sample_rate:.1%}, "
            f"threshold={threshold:.4%}, halt_on_threshold={halt_on_threshold}"
        )

    def set_seed(self, seed: int) -> None:
        """Set random seed for reproducible sampling."""
        self._rng.seed(seed)

    def should_validate(self) -> bool:
        """Determine if this move should be validated (probabilistic sampling)."""
        return self._rng.random() < self.sample_rate

    def validate_placement_moves(
        self,
        gpu_positions: list[tuple[int, int]],
        game_state: GameState,
        player: int,
    ) -> bool:
        """Validate GPU placement move generation against CPU.

        Args:
            gpu_positions: List of (row, col) positions from GPU
            game_state: CPU GameState for validation
            player: Player whose moves to validate

        Returns:
            True if validation passed, False if divergence detected
        """
        if not self.should_validate():
            return True

        start_time = time.perf_counter()

        # Import here to avoid circular imports
        from app.game_engine import GameEngine

        # Get CPU moves
        cpu_moves = GameEngine.get_valid_moves(game_state, player)
        cpu_placement_moves = [
            m for m in cpu_moves
            if m.type == MoveType.PLACE_RING
        ]

        # Convert to comparable format (Position uses x, y fields)
        cpu_positions = {(m.to.x, m.to.y) for m in cpu_placement_moves}
        gpu_positions_set = set(gpu_positions)

        # Compare
        missing = cpu_positions - gpu_positions_set
        extra = gpu_positions_set - cpu_positions

        self.stats.placement_validations += 1
        self.stats.total_validations += 1

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self.stats.total_validation_time_ms += elapsed_ms

        if missing or extra:
            self._record_divergence(
                game_index=0,
                move_number=len(game_state.move_history),
                divergence_type=DivergenceType.MOVE_DETAILS_MISMATCH,
                cpu_count=len(cpu_positions),
                gpu_count=len(gpu_positions_set),
                missing=[f"({r},{c})" for r, c in missing],
                extra=[f"({r},{c})" for r, c in extra],
            )
            self.stats.placement_divergences += 1
            return False

        return True

    def validate_movement_moves(
        self,
        gpu_moves: list[tuple[tuple[int, int], tuple[int, int]]],
        game_state: GameState,
        player: int,
    ) -> bool:
        """Validate GPU movement move generation against CPU.

        Args:
            gpu_moves: List of ((from_row, from_col), (to_row, to_col)) from GPU
            game_state: CPU GameState for validation
            player: Player whose moves to validate

        Returns:
            True if validation passed, False if divergence detected
        """
        if not self.should_validate():
            return True

        start_time = time.perf_counter()

        from app.game_engine import GameEngine

        cpu_moves = GameEngine.get_valid_moves(game_state, player)
        cpu_movement_moves = [
            m for m in cpu_moves
            if m.type == MoveType.MOVE_STACK
        ]

        cpu_move_set = {
            ((m.from_pos.x, m.from_pos.y), (m.to.x, m.to.y))
            for m in cpu_movement_moves
        }
        gpu_move_set = set(gpu_moves)

        self.stats.movement_validations += 1
        self.stats.total_validations += 1

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self.stats.total_validation_time_ms += elapsed_ms

        missing = cpu_move_set - gpu_move_set
        extra = gpu_move_set - cpu_move_set

        if missing or extra:
            self._record_divergence(
                game_index=0,
                move_number=len(game_state.move_history),
                divergence_type=DivergenceType.MOVE_DETAILS_MISMATCH,
                cpu_count=len(cpu_move_set),
                gpu_count=len(gpu_move_set),
                missing=[f"{f}->{t}" for f, t in missing],
                extra=[f"{f}->{t}" for f, t in extra],
            )
            self.stats.movement_divergences += 1
            return False

        return True

    def validate_capture_moves(
        self,
        gpu_moves: list[tuple[tuple[int, int], tuple[int, int]]],
        game_state: GameState,
        player: int,
    ) -> bool:
        """Validate GPU capture move generation against CPU.

        Args:
            gpu_moves: List of ((from_row, from_col), (to_row, to_col)) from GPU
            game_state: CPU GameState for validation
            player: Player whose moves to validate

        Returns:
            True if validation passed, False if divergence detected
        """
        if not self.should_validate():
            return True

        start_time = time.perf_counter()

        from app.game_engine import GameEngine

        cpu_moves = GameEngine.get_valid_moves(game_state, player)
        cpu_capture_moves = [
            m for m in cpu_moves
            if m.type in (MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT)
        ]

        cpu_move_set = {
            ((m.from_pos.x, m.from_pos.y), (m.to.x, m.to.y))
            for m in cpu_capture_moves
        }
        gpu_move_set = set(gpu_moves)

        self.stats.capture_validations += 1
        self.stats.total_validations += 1

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self.stats.total_validation_time_ms += elapsed_ms

        missing = cpu_move_set - gpu_move_set
        extra = gpu_move_set - cpu_move_set

        if missing or extra:
            self._record_divergence(
                game_index=0,
                move_number=len(game_state.move_history),
                divergence_type=DivergenceType.MOVE_DETAILS_MISMATCH,
                cpu_count=len(cpu_move_set),
                gpu_count=len(gpu_move_set),
                missing=[f"{f}->{t}" for f, t in missing],
                extra=[f"{f}->{t}" for f, t in extra],
            )
            self.stats.capture_divergences += 1
            return False

        return True

    def validate_recovery_moves(
        self,
        gpu_moves: list[tuple[tuple[int, int], tuple[int, int]]],
        game_state: GameState,
        player: int,
    ) -> bool:
        """Validate GPU recovery move generation against CPU.

        Args:
            gpu_moves: List of ((from_row, from_col), (to_row, to_col)) from GPU
            game_state: CPU GameState for validation
            player: Player whose moves to validate

        Returns:
            True if validation passed, False if divergence detected
        """
        if not self.should_validate():
            return True

        start_time = time.perf_counter()

        from app.game_engine import GameEngine

        cpu_moves = GameEngine.get_valid_moves(game_state, player)
        cpu_recovery_moves = [
            m for m in cpu_moves
            if m.type == MoveType.RECOVERY_SLIDE
        ]

        cpu_move_set = {
            ((m.from_pos.x, m.from_pos.y), (m.to.x, m.to.y))
            for m in cpu_recovery_moves
        }
        gpu_move_set = set(gpu_moves)

        self.stats.recovery_validations += 1
        self.stats.total_validations += 1

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self.stats.total_validation_time_ms += elapsed_ms

        missing = cpu_move_set - gpu_move_set
        extra = gpu_move_set - cpu_move_set

        if missing or extra:
            self._record_divergence(
                game_index=0,
                move_number=len(game_state.move_history),
                divergence_type=DivergenceType.MOVE_DETAILS_MISMATCH,
                cpu_count=len(cpu_move_set),
                gpu_count=len(gpu_move_set),
                missing=[f"{f}->{t}" for f, t in missing],
                extra=[f"{f}->{t}" for f, t in extra],
            )
            self.stats.recovery_divergences += 1
            return False

        return True

    def validate_all_moves(
        self,
        gpu_moves: list[dict[str, Any]],
        game_state: GameState,
        player: int,
    ) -> bool:
        """Validate all GPU-generated moves against CPU.

        Args:
            gpu_moves: List of move dicts with 'type' and position info
            game_state: CPU GameState for validation
            player: Player whose moves to validate

        Returns:
            True if validation passed, False if divergence detected
        """
        if not self.should_validate():
            return True

        start_time = time.perf_counter()

        from app.game_engine import GameEngine

        cpu_moves = GameEngine.get_valid_moves(game_state, player)
        cpu_moves_for_player = [m for m in cpu_moves if m.player == player]

        # Convert to comparable format (Position uses x, y fields; MoveType -> .value).
        # Hex boards (HEX8, HEXAGONAL) use signed cube coordinates (negative x/y are valid!),
        # whereas square boards use (-1, -1) as a legacy sentinel for absent from_pos/to.
        board_type_val = getattr(game_state, "board_type", None)
        board_type_str = (
            board_type_val.value
            if hasattr(board_type_val, "value")
            else str(board_type_val or "")
        ).lower()
        is_hex_board = board_type_str in ("hex8", "hexagonal")

        def move_key(m) -> str:
            if hasattr(m, "type"):
                # CPU Move object
                move_type = m.type.value if hasattr(m.type, "value") else str(m.type)
                from_str = (
                    f"({m.from_pos.x},{m.from_pos.y})"
                    if m.from_pos is not None
                    else "None"
                )
                to_str = f"({m.to.x},{m.to.y})" if m.to is not None else "None"
                return f"{move_type}:{from_str}->{to_str}"
            # GPU move dict
            raw_type = m.get("type", "unknown")
            move_type = raw_type.value if hasattr(raw_type, "value") else str(raw_type)
            fr, fc = m.get("from_row"), m.get("from_col")
            has_from = (
                fr is not None
                and fc is not None
                and (
                    (is_hex_board and move_type != "place_ring")
                    or (not is_hex_board and fr >= 0 and fc >= 0)
                )
            )
            from_str = f"({fr},{fc})" if has_from else "None"
            tr, tc = m.get("to_row"), m.get("to_col")
            has_to = (
                tr is not None
                and tc is not None
                and (is_hex_board or (tr >= 0 and tc >= 0))
            )
            to_str = f"({tr},{tc})" if has_to else "None"
            return f"{move_type}:{from_str}->{to_str}"

        cpu_move_set = {move_key(m) for m in cpu_moves_for_player}
        gpu_move_set = {move_key(m) for m in gpu_moves}

        self.stats.total_validations += 1

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self.stats.total_validation_time_ms += elapsed_ms

        missing = cpu_move_set - gpu_move_set
        extra = gpu_move_set - cpu_move_set

        if missing or extra:
            self._record_divergence(
                game_index=0,
                move_number=len(game_state.move_history),
                divergence_type=DivergenceType.MOVE_DETAILS_MISMATCH,
                cpu_count=len(cpu_move_set),
                gpu_count=len(gpu_move_set),
                missing=list(missing)[:10],  # Limit for logging
                extra=list(extra)[:10],
            )
            return False

        return True

    def _record_divergence(
        self,
        game_index: int,
        move_number: int,
        divergence_type: DivergenceType,
        cpu_count: int,
        gpu_count: int,
        missing: list[str],
        extra: list[str],
    ) -> None:
        """Record a divergence event."""
        self.stats.total_divergences += 1

        # Update type-specific count
        if divergence_type not in self.stats.divergence_by_type:
            self.stats.divergence_by_type[divergence_type] = 0
        self.stats.divergence_by_type[divergence_type] += 1

        # Log the divergence
        record = DivergenceRecord(
            timestamp=time.time(),
            game_index=game_index,
            move_number=move_number,
            divergence_type=divergence_type,
            cpu_move_count=cpu_count,
            gpu_move_count=gpu_count,
            missing_moves=missing,
            extra_moves=extra,
        )

        self.divergence_log.append(record)
        if len(self.divergence_log) > self.max_divergence_log:
            self.divergence_log.pop(0)

        # Log warning
        logger.warning(
            f"GPU/CPU divergence at game {game_index}, move {move_number}: "
            f"CPU={cpu_count}, GPU={gpu_count}, "
            f"missing={len(missing)}, extra={len(extra)}"
        )

        # Check threshold
        if self.halt_on_threshold and self.stats.divergence_rate > self.threshold:
            error_msg = (
                f"GPU divergence rate {self.stats.divergence_rate:.4%} exceeds "
                f"threshold {self.threshold:.4%}. Halting to prevent training corruption."
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        # Periodic stats logging
        if self.stats.total_validations % LOG_EVERY_N_VALIDATIONS == 0:
            self._log_stats()

    def _log_stats(self) -> None:
        """Log current validation statistics."""
        logger.info(
            f"Shadow validation stats: {self.stats.total_validations} validated, "
            f"{self.stats.total_divergences} divergences ({self.stats.divergence_rate:.4%}), "
            f"avg time: {self.stats.avg_validation_time_ms:.2f}ms"
        )

    def get_report(self) -> dict[str, Any]:
        """Get a detailed validation report."""
        return {
            "total_validations": self.stats.total_validations,
            "total_divergences": self.stats.total_divergences,
            "divergence_rate": self.stats.divergence_rate,
            "threshold": self.threshold,
            "status": "PASS" if self.stats.divergence_rate <= self.threshold else "FAIL",
            "by_move_type": {
                "placement": {
                    "validations": self.stats.placement_validations,
                    "divergences": self.stats.placement_divergences,
                },
                "movement": {
                    "validations": self.stats.movement_validations,
                    "divergences": self.stats.movement_divergences,
                },
                "capture": {
                    "validations": self.stats.capture_validations,
                    "divergences": self.stats.capture_divergences,
                },
                "recovery": {
                    "validations": self.stats.recovery_validations,
                    "divergences": self.stats.recovery_divergences,
                },
            },
            "timing": {
                "total_ms": self.stats.total_validation_time_ms,
                "avg_ms": self.stats.avg_validation_time_ms,
            },
            "recent_divergences": [
                {
                    "game": r.game_index,
                    "move": r.move_number,
                    "type": r.divergence_type.value,
                    "cpu_count": r.cpu_move_count,
                    "gpu_count": r.gpu_move_count,
                }
                for r in self.divergence_log[-5:]
            ],
        }

    def reset_stats(self) -> None:
        """Reset all validation statistics."""
        self.stats = ValidationStats()
        self.divergence_log.clear()
        logger.info("Shadow validator stats reset")


# =============================================================================
# Async Shadow Validator (Non-blocking background validation)
# =============================================================================


@dataclass
class ValidationJob:
    """A validation job to be processed by background worker."""
    job_type: str  # 'placement', 'movement', 'capture', 'recovery'
    gpu_data: Any  # GPU-generated data to validate
    game_state_snapshot: dict[str, Any]  # Serialized game state
    player: int
    game_index: int


class AsyncShadowValidator:
    """Non-blocking shadow validator that runs validations in a background thread.

    This wraps ShadowValidator to prevent GPU batch processing from being blocked
    by CPU validation overhead. Validation jobs are queued and processed
    asynchronously, with results aggregated for periodic reporting.

    Usage:
        async_validator = AsyncShadowValidator(sample_rate=0.05)
        async_validator.start()

        # During selfplay (non-blocking)
        async_validator.submit_placement_validation(gpu_positions, game_state, player, game_idx)

        # Get stats
        report = async_validator.get_report()

        # Cleanup
        async_validator.stop()

    Thread-safety: Safe for multiple producer threads, single consumer worker.
    """

    def __init__(
        self,
        sample_rate: float = DEFAULT_SAMPLE_RATE,
        threshold: float = DEFAULT_DIVERGENCE_THRESHOLD,
        max_queue_size: int = 1000,
        halt_on_threshold: bool = True,
    ):
        """Initialize async shadow validator.

        Args:
            sample_rate: Fraction of moves to validate (0.0-1.0)
            threshold: Maximum divergence rate before halting
            max_queue_size: Maximum pending validation jobs
            halt_on_threshold: If True, set error flag when threshold exceeded
        """
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.max_queue_size = max_queue_size
        self.halt_on_threshold = halt_on_threshold

        # Synchronous validator for actual validation work
        self._validator = ShadowValidator(
            sample_rate=1.0,  # We handle sampling in submit methods
            threshold=threshold,
            halt_on_threshold=False,  # We handle halt differently in async mode
        )

        # Queue and worker
        self._queue: Queue = Queue(maxsize=max_queue_size)
        self._worker: threading.Thread | None = None
        self._running = False
        self._lock = threading.RLock()

        # Error state (set if threshold exceeded in background)
        self._error_flag = threading.Event()
        self._error_message: str | None = None

        # Stats
        self._jobs_submitted = 0
        self._jobs_dropped = 0  # Dropped due to full queue

        self._rng = random.Random()

        logger.info(
            f"AsyncShadowValidator initialized: sample_rate={sample_rate:.1%}, "
            f"threshold={threshold:.4%}, max_queue={max_queue_size}"
        )

    def set_seed(self, seed: int) -> None:
        """Set random seed for reproducible sampling."""
        self._rng.seed(seed)
        self._validator.set_seed(seed)

    def start(self) -> None:
        """Start the background validation worker."""
        if self._running:
            return

        self._running = True
        self._worker = threading.Thread(target=self._validation_loop, daemon=True)
        self._worker.start()
        logger.info("AsyncShadowValidator worker started")

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the background worker and drain queue.

        Args:
            timeout: Maximum seconds to wait for worker to finish
        """
        if not self._running:
            return

        self._running = False

        # Signal worker to exit by putting sentinel
        with contextlib.suppress(Full):
            self._queue.put_nowait(None)

        if self._worker:
            self._worker.join(timeout=timeout)
            if self._worker.is_alive():
                logger.warning("AsyncShadowValidator worker did not exit cleanly")

        logger.info(
            f"AsyncShadowValidator stopped. Jobs: submitted={self._jobs_submitted}, "
            f"dropped={self._jobs_dropped}, queue_remaining={self._queue.qsize()}"
        )

    def _should_sample(self) -> bool:
        """Determine if this move should be sampled for validation."""
        return self._rng.random() < self.sample_rate

    def _serialize_game_state(self, game_state: GameState) -> dict[str, Any]:
        """Serialize game state for queue transfer (minimal data needed)."""
        # We need to pass enough info to reconstruct validation context
        return {
            "move_history_len": len(game_state.move_history) if game_state.move_history else 0,
            "current_player": game_state.current_player,
            # Store reference - validation happens quickly enough that state is still valid
            "_ref": game_state,
        }

    def submit_placement_validation(
        self,
        gpu_positions: list[tuple[int, int]],
        game_state: GameState,
        player: int,
        game_index: int = 0,
    ) -> bool:
        """Submit placement move validation (non-blocking).

        Args:
            gpu_positions: List of (row, col) positions from GPU
            game_state: CPU GameState for validation
            player: Player whose moves to validate
            game_index: Index in batch for logging

        Returns:
            True if job was queued, False if dropped (queue full or not sampled)
        """
        if not self._should_sample():
            return False

        job = ValidationJob(
            job_type='placement',
            gpu_data=list(gpu_positions),  # Copy to avoid mutation
            game_state_snapshot=self._serialize_game_state(game_state),
            player=player,
            game_index=game_index,
        )

        return self._submit_job(job)

    def submit_movement_validation(
        self,
        gpu_moves: list[tuple[tuple[int, int], tuple[int, int]]],
        game_state: GameState,
        player: int,
        game_index: int = 0,
    ) -> bool:
        """Submit movement move validation (non-blocking)."""
        if not self._should_sample():
            return False

        job = ValidationJob(
            job_type='movement',
            gpu_data=list(gpu_moves),
            game_state_snapshot=self._serialize_game_state(game_state),
            player=player,
            game_index=game_index,
        )

        return self._submit_job(job)

    def submit_capture_validation(
        self,
        gpu_moves: list[tuple[tuple[int, int], tuple[int, int]]],
        game_state: GameState,
        player: int,
        game_index: int = 0,
    ) -> bool:
        """Submit capture move validation (non-blocking)."""
        if not self._should_sample():
            return False

        job = ValidationJob(
            job_type='capture',
            gpu_data=list(gpu_moves),
            game_state_snapshot=self._serialize_game_state(game_state),
            player=player,
            game_index=game_index,
        )

        return self._submit_job(job)

    def submit_recovery_validation(
        self,
        gpu_moves: list[tuple[tuple[int, int], tuple[int, int]]],
        game_state: GameState,
        player: int,
        game_index: int = 0,
    ) -> bool:
        """Submit recovery move validation (non-blocking)."""
        if not self._should_sample():
            return False

        job = ValidationJob(
            job_type='recovery',
            gpu_data=list(gpu_moves),
            game_state_snapshot=self._serialize_game_state(game_state),
            player=player,
            game_index=game_index,
        )

        return self._submit_job(job)

    def _submit_job(self, job: ValidationJob) -> bool:
        """Submit job to queue (non-blocking)."""
        try:
            self._queue.put_nowait(job)
            with self._lock:
                self._jobs_submitted += 1
            return True
        except Full:
            with self._lock:
                self._jobs_dropped += 1
            return False

    def _validation_loop(self) -> None:
        """Background worker loop that processes validation jobs."""
        while self._running:
            try:
                job = self._queue.get(timeout=0.1)

                if job is None:
                    # Sentinel value - exit
                    break

                self._process_job(job)

            except Empty:
                continue
            except Exception as e:
                logger.error(f"Error in async validation worker: {e}")

        # Drain remaining jobs on shutdown
        while not self._queue.empty():
            try:
                job = self._queue.get_nowait()
                if job is not None:
                    self._process_job(job)
            except Empty:
                break

    def _process_job(self, job: ValidationJob) -> None:
        """Process a single validation job."""
        try:
            game_state = job.game_state_snapshot.get('_ref')
            if game_state is None:
                return

            if job.job_type == 'placement':
                self._validator.validate_placement_moves(
                    job.gpu_data, game_state, job.player
                )
            elif job.job_type == 'movement':
                self._validator.validate_movement_moves(
                    job.gpu_data, game_state, job.player
                )
            elif job.job_type == 'capture':
                self._validator.validate_capture_moves(
                    job.gpu_data, game_state, job.player
                )
            elif job.job_type == 'recovery':
                self._validator.validate_recovery_moves(
                    job.gpu_data, game_state, job.player
                )

            # Check threshold
            if self.halt_on_threshold and self._validator.stats.divergence_rate > self.threshold:
                self._error_flag.set()
                self._error_message = (
                    f"GPU divergence rate {self._validator.stats.divergence_rate:.4%} exceeds "
                    f"threshold {self.threshold:.4%}"
                )

        except Exception as e:
            logger.error(f"Error processing validation job: {e}")

    def check_error(self) -> bool:
        """Check if threshold error has been triggered.

        Returns:
            True if error occurred (threshold exceeded)
        """
        return self._error_flag.is_set()

    def get_error_message(self) -> str | None:
        """Get error message if threshold exceeded."""
        return self._error_message

    def raise_if_error(self) -> None:
        """Raise exception if threshold has been exceeded.

        Use this at safe checkpoints (e.g., between batches) to halt training.
        """
        if self._error_flag.is_set() and self._error_message:
            raise RuntimeError(self._error_message)

    @property
    def stats(self) -> ValidationStats:
        """Get underlying validation statistics."""
        return self._validator.stats

    def get_report(self) -> dict[str, Any]:
        """Get a detailed validation report including async stats."""
        report = self._validator.get_report()
        report.update({
            "async_stats": {
                "jobs_submitted": self._jobs_submitted,
                "jobs_dropped": self._jobs_dropped,
                "queue_size": self._queue.qsize(),
                "worker_running": self._running,
                "error_flag": self._error_flag.is_set(),
            }
        })
        return report

    def reset_stats(self) -> None:
        """Reset all validation statistics."""
        self._validator.reset_stats()
        self._error_flag.clear()
        self._error_message = None
        with self._lock:
            self._jobs_submitted = 0
            self._jobs_dropped = 0
        logger.info("AsyncShadowValidator stats reset")

    # ==========================================================================
    # Interface-compatible wrappers for drop-in replacement of ShadowValidator
    # ==========================================================================

    def should_validate(self) -> bool:
        """Check if validation should occur (interface compatibility).

        For AsyncShadowValidator, sampling is handled internally by submit_* methods,
        so this always returns True. The caller doesn't need to pre-filter.
        """
        return True

    def validate_placement_moves(
        self,
        gpu_positions: list[tuple[int, int]],
        game_state: GameState,
        player: int,
        game_index: int = 0,
    ) -> None:
        """Validate placement moves (interface-compatible wrapper).

        Submits validation job to background thread (non-blocking).
        """
        self.submit_placement_validation(gpu_positions, game_state, player, game_index)

    def validate_movement_moves(
        self,
        gpu_moves: list[tuple[tuple[int, int], tuple[int, int]]],
        game_state: GameState,
        player: int,
        game_index: int = 0,
    ) -> None:
        """Validate movement moves (interface-compatible wrapper).

        Submits validation job to background thread (non-blocking).
        """
        self.submit_movement_validation(gpu_moves, game_state, player, game_index)

    def validate_capture_moves(
        self,
        gpu_moves: list[tuple[tuple[int, int], tuple[int, int]]],
        game_state: GameState,
        player: int,
        game_index: int = 0,
    ) -> None:
        """Validate capture moves (interface-compatible wrapper).

        Submits validation job to background thread (non-blocking).
        """
        self.submit_capture_validation(gpu_moves, game_state, player, game_index)

    def validate_recovery_moves(
        self,
        gpu_moves: list[tuple[tuple[int, int], tuple[int, int]]],
        game_state: GameState,
        player: int,
        game_index: int = 0,
    ) -> None:
        """Validate recovery moves (interface-compatible wrapper).

        Submits validation job to background thread (non-blocking).
        """
        self.submit_recovery_validation(gpu_moves, game_state, player, game_index)


def create_async_shadow_validator(
    sample_rate: float | None = None,
    threshold: float | None = None,
    enabled: bool = True,
    max_queue_size: int = 1000,
) -> AsyncShadowValidator | None:
    """Create an async shadow validator for non-blocking validation.

    Args:
        sample_rate: Override default sample rate
        threshold: Override default threshold
        enabled: If False, returns None (disabled validation)
        max_queue_size: Maximum pending validation jobs

    Returns:
        AsyncShadowValidator if enabled, None otherwise
    """
    if not enabled:
        return None

    validator = AsyncShadowValidator(
        sample_rate=DEFAULT_SAMPLE_RATE if sample_rate is None else sample_rate,
        threshold=DEFAULT_DIVERGENCE_THRESHOLD if threshold is None else threshold,
        max_queue_size=max_queue_size,
    )
    validator.start()
    return validator


# =============================================================================
# Convenience Functions
# =============================================================================


def create_shadow_validator(
    sample_rate: float | None = None,
    threshold: float | None = None,
    enabled: bool = True,
) -> ShadowValidator | None:
    """Create a shadow validator with sensible defaults.

    Args:
        sample_rate: Override default sample rate
        threshold: Override default threshold
        enabled: If False, returns None (disabled validation)

    Returns:
        ShadowValidator if enabled, None otherwise
    """
    if not enabled:
        return None

    return ShadowValidator(
        sample_rate=DEFAULT_SAMPLE_RATE if sample_rate is None else sample_rate,
        threshold=DEFAULT_DIVERGENCE_THRESHOLD if threshold is None else threshold,
    )


def validate_batch_moves(
    validator: ShadowValidator | None,
    gpu_moves_by_game: list[list[dict[str, Any]]],
    cpu_game_states: list[GameState],
) -> bool:
    """Convenience function to validate a batch of moves.

    Args:
        validator: Shadow validator (if None, validation skipped)
        gpu_moves_by_game: GPU moves indexed by game index
        cpu_game_states: Corresponding CPU game states

    Returns:
        True if all validations passed (or validation disabled)
    """
    if validator is None:
        return True

    all_passed = True
    for _game_idx, (gpu_moves, cpu_state) in enumerate(zip(gpu_moves_by_game, cpu_game_states, strict=False)):
        player = cpu_state.current_player
        if not validator.validate_all_moves(gpu_moves, cpu_state, player):
            all_passed = False

    return all_passed


# =============================================================================
# State Validation (CPU Oracle Mode)
# =============================================================================


@dataclass
class StateValidationStats:
    """Statistics for state validation (CPU oracle mode)."""
    total_validations: int = 0
    total_divergences: int = 0
    stack_owner_divergences: int = 0
    stack_height_divergences: int = 0
    marker_owner_divergences: int = 0
    rings_in_hand_divergences: int = 0
    territory_divergences: int = 0
    buried_rings_divergences: int = 0
    phase_divergences: int = 0
    player_divergences: int = 0

    @property
    def divergence_rate(self) -> float:
        """Current divergence rate."""
        if self.total_validations == 0:
            return 0.0
        return self.total_divergences / self.total_validations


@dataclass
class StateDivergenceRecord:
    """Record of a single state divergence event."""
    timestamp: float
    game_index: int
    move_number: int
    divergence_fields: list[str]  # Which fields diverged
    details: dict[str, Any]  # Specific mismatch details


class StateValidator:
    """Validates GPU game state against CPU oracle.

    This provides state-level parity checking to ensure GPU move application
    produces correct game states. It's complementary to ShadowValidator which
    validates move generation.

    CPU Oracle Mode validates:
    - Board state (stack_owner, stack_height, marker_owner)
    - Player state (rings_in_hand, buried_rings, territory_counts)
    - Game phase and current player

    Usage:
        validator = StateValidator(sample_rate=0.01)  # 1% of states

        # After each GPU step
        for g in sampled_games:
            gpu_state = batch_state.to_game_state(g)
            cpu_state = run_cpu_replay(move_history[g])
            validator.validate_state(gpu_state, cpu_state, g)

        print(validator.get_report())
    """

    def __init__(
        self,
        sample_rate: float = 0.01,
        threshold: float = 0.001,
        max_divergence_log: int = 50,
        halt_on_threshold: bool = True,
    ):
        """Initialize state validator.

        Args:
            sample_rate: Fraction of states to validate (0.0-1.0)
            threshold: Maximum divergence rate before halting
            max_divergence_log: Maximum divergence records to keep
            halt_on_threshold: If True, raise error when threshold exceeded
        """
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.max_divergence_log = max_divergence_log
        self.halt_on_threshold = halt_on_threshold

        self.stats = StateValidationStats()
        self.divergence_log: list[StateDivergenceRecord] = []

        self._rng = random.Random()

        logger.info(
            f"StateValidator initialized: sample_rate={sample_rate:.1%}, "
            f"threshold={threshold:.4%}"
        )

    def set_seed(self, seed: int) -> None:
        """Set random seed for reproducible sampling."""
        self._rng.seed(seed)

    def should_validate(self) -> bool:
        """Determine if this state should be validated."""
        return self._rng.random() < self.sample_rate

    def validate_state(
        self,
        gpu_state: GameState,
        cpu_state: GameState,
        game_index: int,
    ) -> bool:
        """Validate GPU state against CPU oracle state.

        Args:
            gpu_state: State from GPU batch (via to_game_state())
            cpu_state: State from CPU replay
            game_index: Index in batch for logging

        Returns:
            True if validation passed, False if divergence detected
        """
        if not self.should_validate():
            return True

        self.stats.total_validations += 1

        divergence_fields = []
        details = {}

        # Compare board state
        if not self._compare_board(gpu_state.board, cpu_state.board, details):
            if 'stack_owner' in details:
                divergence_fields.append('stack_owner')
                self.stats.stack_owner_divergences += 1
            if 'stack_height' in details:
                divergence_fields.append('stack_height')
                self.stats.stack_height_divergences += 1
            if 'marker_owner' in details:
                divergence_fields.append('marker_owner')
                self.stats.marker_owner_divergences += 1

        # Compare player state (extract from canonical GameState.players/board.stacks
        # while remaining compatible with lightweight test stubs exposing top-level dicts).
        gpu_rings = self._extract_rings_in_hand(gpu_state)
        cpu_rings = self._extract_rings_in_hand(cpu_state)
        if gpu_rings != cpu_rings:
            divergence_fields.append('rings_in_hand')
            self.stats.rings_in_hand_divergences += 1
            details['rings_in_hand'] = {
                'gpu': gpu_rings,
                'cpu': cpu_rings,
            }

        gpu_buried = self._extract_buried_rings(gpu_state)
        cpu_buried = self._extract_buried_rings(cpu_state)
        if gpu_buried != cpu_buried:
            divergence_fields.append('buried_rings')
            self.stats.buried_rings_divergences += 1
            details['buried_rings'] = {
                'gpu': gpu_buried,
                'cpu': cpu_buried,
            }

        gpu_territory = self._extract_territory_counts(gpu_state)
        cpu_territory = self._extract_territory_counts(cpu_state)
        if gpu_territory != cpu_territory:
            divergence_fields.append('territory_count')
            self.stats.territory_divergences += 1
            details['territory_count'] = {
                'gpu': gpu_territory,
                'cpu': cpu_territory,
            }

        # Compare game state
        if gpu_state.current_phase != cpu_state.current_phase:
            divergence_fields.append('current_phase')
            self.stats.phase_divergences += 1
            details['current_phase'] = {
                'gpu': str(gpu_state.current_phase),
                'cpu': str(cpu_state.current_phase),
            }

        if gpu_state.current_player != cpu_state.current_player:
            divergence_fields.append('current_player')
            self.stats.player_divergences += 1
            details['current_player'] = {
                'gpu': gpu_state.current_player,
                'cpu': cpu_state.current_player,
            }

        if divergence_fields:
            self._record_divergence(game_index, len(gpu_state.move_history), divergence_fields, details)
            return False

        return True

    @staticmethod
    def _extract_rings_in_hand(state: Any) -> Any:
        if hasattr(state, "rings_in_hand"):
            return state.rings_in_hand
        return {
            p.player_number: p.rings_in_hand
            for p in getattr(state, "players", ())
        }

    @staticmethod
    def _extract_territory_counts(state: Any) -> Any:
        if hasattr(state, "territory_count"):
            return state.territory_count
        return {
            p.player_number: p.territory_spaces
            for p in getattr(state, "players", ())
        }

    @staticmethod
    def _extract_buried_rings(state: Any) -> Any:
        if hasattr(state, "buried_rings"):
            return state.buried_rings
        counts: dict[int, int] = {
            p.player_number: 0 for p in getattr(state, "players", ())
        }
        board = getattr(state, "board", None)
        if board is not None:
            for stack in getattr(board, "stacks", {}).values():
                rings = getattr(stack, "rings", ())
                owner = getattr(stack, "controlling_player", None)
                if len(rings) > 1:
                    # Any ring below the top controlling ring belonging to another player is buried
                    for r in rings[:-1]:
                        if r != owner:
                            counts[r] = counts.get(r, 0) + 1
        return counts

    def _compare_board(
        self,
        gpu_board: Any,
        cpu_board: Any,
        details: dict[str, Any],
    ) -> bool:
        """Compare board states, returning True if identical.

        BoardState uses dict-based representation:
        - stacks: dict[str, RingStack] where key is "x,y"
        - markers: dict[str, MarkerInfo] where key is "x,y"
        """
        is_valid = True

        # Compare stack owners
        gpu_owners = {
            pos: stack.controlling_player
            for pos, stack in gpu_board.stacks.items()
        }
        cpu_owners = {
            pos: stack.controlling_player
            for pos, stack in cpu_board.stacks.items()
        }

        if gpu_owners != cpu_owners:
            is_valid = False
            details['stack_owner'] = {
                'gpu_only': {k: v for k, v in gpu_owners.items() if k not in cpu_owners or cpu_owners[k] != v},
                'cpu_only': {k: v for k, v in cpu_owners.items() if k not in gpu_owners or gpu_owners[k] != v},
            }

        # Compare stack heights
        gpu_heights = {
            pos: stack.stack_height
            for pos, stack in gpu_board.stacks.items()
        }
        cpu_heights = {
            pos: stack.stack_height
            for pos, stack in cpu_board.stacks.items()
        }

        if gpu_heights != cpu_heights:
            is_valid = False
            details['stack_height'] = {
                'gpu': gpu_heights,
                'cpu': cpu_heights,
            }

        # Compare marker owners
        gpu_markers = {
            pos: marker.player
            for pos, marker in gpu_board.markers.items()
        }
        cpu_markers = {
            pos: marker.player
            for pos, marker in cpu_board.markers.items()
        }

        if gpu_markers != cpu_markers:
            is_valid = False
            details['marker_owner'] = {
                'gpu_only': {k: v for k, v in gpu_markers.items() if k not in cpu_markers or cpu_markers[k] != v},
                'cpu_only': {k: v for k, v in cpu_markers.items() if k not in gpu_markers or gpu_markers[k] != v},
            }

        return is_valid

    def _record_divergence(
        self,
        game_index: int,
        move_number: int,
        divergence_fields: list[str],
        details: dict[str, Any],
    ) -> None:
        """Record a state divergence event."""
        self.stats.total_divergences += 1

        record = StateDivergenceRecord(
            timestamp=time.time(),
            game_index=game_index,
            move_number=move_number,
            divergence_fields=divergence_fields,
            details=details,
        )

        self.divergence_log.append(record)
        if len(self.divergence_log) > self.max_divergence_log:
            self.divergence_log.pop(0)

        logger.warning(
            f"GPU/CPU state divergence at game {game_index}, move {move_number}: "
            f"fields={divergence_fields}"
        )

        # Check threshold
        if self.halt_on_threshold and self.stats.divergence_rate > self.threshold:
            error_msg = (
                f"GPU state divergence rate {self.stats.divergence_rate:.4%} exceeds "
                f"threshold {self.threshold:.4%}. Halting."
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)

    def get_report(self) -> dict[str, Any]:
        """Get a detailed state validation report."""
        return {
            "total_validations": self.stats.total_validations,
            "total_divergences": self.stats.total_divergences,
            "divergence_rate": self.stats.divergence_rate,
            "threshold": self.threshold,
            "status": "PASS" if self.stats.divergence_rate <= self.threshold else "FAIL",
            "by_field": {
                "stack_owner": self.stats.stack_owner_divergences,
                "stack_height": self.stats.stack_height_divergences,
                "marker_owner": self.stats.marker_owner_divergences,
                "rings_in_hand": self.stats.rings_in_hand_divergences,
                "territory_count": self.stats.territory_divergences,
                "buried_rings": self.stats.buried_rings_divergences,
                "current_phase": self.stats.phase_divergences,
                "current_player": self.stats.player_divergences,
            },
            "recent_divergences": [
                {
                    "game": r.game_index,
                    "move": r.move_number,
                    "fields": r.divergence_fields,
                }
                for r in self.divergence_log[-5:]
            ],
        }

    def reset_stats(self) -> None:
        """Reset all validation statistics."""
        self.stats = StateValidationStats()
        self.divergence_log.clear()
        logger.info("State validator stats reset")


def create_state_validator(
    sample_rate: float | None = None,
    threshold: float | None = None,
    enabled: bool = True,
) -> StateValidator | None:
    """Create a state validator for CPU oracle mode.

    Args:
        sample_rate: Override default sample rate (default: 1%)
        threshold: Override default threshold
        enabled: If False, returns None (disabled validation)

    Returns:
        StateValidator if enabled, None otherwise
    """
    if not enabled:
        return None

    return StateValidator(
        sample_rate=0.01 if sample_rate is None else sample_rate,
        threshold=DEFAULT_DIVERGENCE_THRESHOLD if threshold is None else threshold,
    )
