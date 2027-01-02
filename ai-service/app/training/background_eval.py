"""Continuous Background Evaluation for RingRift AI Training.

Evaluates model strength in real-time during training via mini-gauntlets.
Auto-checkpoints on Elo improvement and early-stops on significant drops.

See: app.config.thresholds for canonical threshold constants.
"""

from __future__ import annotations

import copy
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from app.core.thread_spawner import SpawnedThread

# Import canonical threshold constants
try:
    from app.config.thresholds import (
        ELO_DROP_ROLLBACK,
        INITIAL_ELO_RATING,
        MIN_WIN_RATE_VS_HEURISTIC,
        MIN_WIN_RATE_VS_RANDOM,
    )
except ImportError:
    # Fallback values - keep in sync with app/config/thresholds.py
    INITIAL_ELO_RATING = 1500.0
    ELO_DROP_ROLLBACK = 50.0
    MIN_WIN_RATE_VS_RANDOM = 0.70  # 70% (matches thresholds.py)
    MIN_WIN_RATE_VS_HEURISTIC = 0.50  # 50% (matches thresholds.py)

# December 30, 2025: Game count for graduated thresholds
try:
    from app.utils.game_discovery import get_game_counts_summary
    HAS_GAME_DISCOVERY = True
except ImportError:
    HAS_GAME_DISCOVERY = False
    get_game_counts_summary = None  # type: ignore

from app.utils.file_utils import atomic_write

logger = logging.getLogger(__name__)

CHECK_PLAYERS = 2  # The check plays 2-player games, also for networks trained for 3 or 4 players


@dataclass
class BackgroundEvalConfig:
    """Configuration for background evaluation with baseline gating.

    .. note::
        This is specialized for background eval (continuous Elo tracking).
        For shadow/tournament config: ``app.config.unified_config.EvaluationConfig``
        For training-loop eval: ``app.training.config.TrainingEvaluationConfig``

    Uses thresholds from app.config.thresholds.

    IMPORTANT: min_baseline_win_rates defines minimum win rates against each
    baseline that must be met for a checkpoint to be considered "qualified".
    This prevents selecting checkpoints that are strong in neural-vs-neural
    play but weak against basic baselines.
    """
    eval_interval_steps: int = 1000  # Steps between evaluations
    games_per_eval: int = 20  # Games per evaluation
    baselines: list[str] = field(default_factory=lambda: ["random", "heuristic"])
    elo_checkpoint_threshold: float = 10.0  # Min Elo gain to checkpoint
    elo_drop_threshold: float = ELO_DROP_ROLLBACK  # Elo drop for early stopping
    auto_checkpoint: bool = True
    checkpoint_dir: str = "data/eval_checkpoints"
    # Baseline gating: minimum win rates required against each baseline
    # Checkpoints that don't meet these are considered "unqualified"
    # Values imported from app.config.thresholds for single source of truth
    min_baseline_win_rates: dict[str, float] = field(default_factory=lambda: {
        "random": MIN_WIN_RATE_VS_RANDOM,
        "heuristic": MIN_WIN_RATE_VS_HEURISTIC,
    })
    # Failsafe configuration to prevent process explosion
    max_consecutive_failures: int = 5  # Circuit breaker trips after N consecutive failures
    failure_cooldown_seconds: float = 60.0  # Cooldown period after circuit breaker trips
    max_failures_per_hour: int = 20  # Rate limit: max failures allowed per hour
    eval_timeout_seconds: float = 300.0  # Timeout for single evaluation (5 min)


# Backwards-compatible alias
EvalConfig = BackgroundEvalConfig


@dataclass
class EvalResult:
    """Result of an evaluation run."""
    step: int
    timestamp: float
    elo_estimate: float
    elo_std: float
    games_played: int
    win_rate: float
    baseline_results: dict[str, float]  # baseline -> win rate
    passes_baseline_gating: bool = True  # Whether all baseline thresholds are met
    failed_baselines: list[str] = field(default_factory=list)  # Which baselines failed
    num_players: int = CHECK_PLAYERS  # Players per game. The rating says nothing about other player counts
    weights: dict[str, Any] | None = field(default=None, repr=False, compare=False)  # Only until it is processed


def _fixed_copy(model_info: Any) -> Any:
    """Weights that training no longer changes, with the feature version of their network. A path stays a path."""
    if hasattr(model_info, "state_dict"):
        from app.training.game_gauntlet import _recorded_feature_version

        model_info = {"state_dict": model_info.state_dict(), "feature_version": _recorded_feature_version(model_info)}
    return copy.deepcopy(model_info)


class BackgroundEvaluator:
    """Runs continuous evaluation in a background thread.

    Can operate in two modes:
    1. Placeholder mode (default): Uses random results for fast testing
    2. Real game mode: Actually plays games against baselines

    To enable real game mode, provide board_type and set use_real_games=True.
    """

    def __init__(
        self,
        model_getter: Callable[[], Any],  # Function to get current model
        config: EvalConfig | None = None,
        board_type: Any | None = None,  # BoardType for real games
        use_real_games: bool = False,  # Whether to play real games
    ):
        """Initialize background evaluator.

        Args:
            model_getter: Callable that returns current model state (must return
                         a dict with 'state_dict' and optionally 'path')
            config: Evaluation configuration
            board_type: Board type for real game evaluation
            use_real_games: If True, play actual games instead of simulation
        """
        self.model_getter = model_getter
        self.config = config or EvalConfig()
        self.board_type = board_type
        self.use_real_games = use_real_games

        # Validate real games configuration
        if use_real_games and board_type is None:
            logger.warning(
                "[BackgroundEval] use_real_games=True but board_type not provided. "
                "Falling back to placeholder mode."
            )
            self.use_real_games = False

        # State
        self.current_step = 0
        self.last_eval_step = 0
        self.best_elo = 0.0
        self.current_elo: float | None = INITIAL_ELO_RATING  # None after a check that gave no rating
        self.elo_history: list[tuple[int, float]] = []
        self.eval_results: list[EvalResult] = []
        self._to_rate: tuple[int, Any] | None = None  # Step and network of the check that is due or running
        self._rated_weights: dict[str, Any] | None = None  # The copy that played for current_elo, never changed

        # Threading - use ThreadSpawner for supervised execution
        self._running = False
        self._stop_requested = threading.Event()  # Ends a pause of the loop at once
        self._eval_thread: SpawnedThread | None = None
        self._lock = threading.Lock()
        self._use_thread_spawner = True  # Use supervised threading

        # Checkpointing - for saving temp models during evaluation
        self.checkpoint_dir = Path(config.checkpoint_dir) if config else Path("data/eval_checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._temp_model_path = self.checkpoint_dir / "temp_eval_model.pth"

        # Failsafe state tracking - prevents process explosion on continuous failures
        self._consecutive_failures = 0
        self._failure_timestamps: list[float] = []  # For rate limiting
        self._circuit_breaker_tripped = False
        self._circuit_breaker_reset_time = 0.0
        self._total_failures = 0
        self._total_successes = 0

    def _check_circuit_breaker(self) -> bool:
        """Check if evaluation should proceed based on failure tracking.

        Returns:
            True if evaluation should proceed, False if blocked by circuit breaker.
        """
        current_time = time.time()

        # Check if circuit breaker is tripped and still in cooldown
        if self._circuit_breaker_tripped:
            if current_time < self._circuit_breaker_reset_time:
                remaining = self._circuit_breaker_reset_time - current_time
                logger.warning(
                    f"[BackgroundEval] Circuit breaker active, {remaining:.1f}s until reset "
                    f"(consecutive failures: {self._consecutive_failures})"
                )
                return False
            else:
                # Reset circuit breaker after cooldown
                logger.info("[BackgroundEval] Circuit breaker reset after cooldown")
                self._circuit_breaker_tripped = False
                self._consecutive_failures = 0

        # Check hourly failure rate
        hour_ago = current_time - 3600
        self._failure_timestamps = [t for t in self._failure_timestamps if t > hour_ago]
        if len(self._failure_timestamps) >= self.config.max_failures_per_hour:
            logger.error(
                f"[BackgroundEval] Rate limit exceeded: {len(self._failure_timestamps)} "
                f"failures in last hour (max: {self.config.max_failures_per_hour}). "
                "Pausing evaluation for 5 minutes."
            )
            self._circuit_breaker_tripped = True
            self._circuit_breaker_reset_time = current_time + 300  # 5 min cooldown
            return False

        return True

    def _record_failure(self, error: Exception | str) -> None:
        """Record an evaluation failure for circuit breaker tracking."""
        self._consecutive_failures += 1
        self._total_failures += 1
        self._failure_timestamps.append(time.time())

        logger.warning(
            f"[BackgroundEval] Evaluation failed ({self._consecutive_failures} consecutive, "
            f"{self._total_failures} total): {error}"
        )

        # Trip circuit breaker if too many consecutive failures
        if self._consecutive_failures >= self.config.max_consecutive_failures:
            self._circuit_breaker_tripped = True
            self._circuit_breaker_reset_time = time.time() + self.config.failure_cooldown_seconds
            logger.error(
                f"[BackgroundEval] Circuit breaker TRIPPED after {self._consecutive_failures} "
                f"consecutive failures. Pausing for {self.config.failure_cooldown_seconds}s. "
                f"Last error: {error}"
            )

    def _record_success(self) -> None:
        """Record a successful evaluation - resets consecutive failure count."""
        self._consecutive_failures = 0
        self._total_successes += 1

    def get_health_status(self) -> dict[str, Any]:
        """Get current health status of the evaluator for monitoring."""
        hour_ago = time.time() - 3600
        recent_failures = sum(1 for t in self._failure_timestamps if t > hour_ago)
        return {
            "circuit_breaker_tripped": self._circuit_breaker_tripped,
            "consecutive_failures": self._consecutive_failures,
            "total_failures": self._total_failures,
            "total_successes": self._total_successes,
            "failures_last_hour": recent_failures,
            "success_rate": (
                self._total_successes / (self._total_successes + self._total_failures)
                if (self._total_successes + self._total_failures) > 0
                else 1.0
            ),
        }

    def start(self):
        """Start background evaluation thread.

        Uses ThreadSpawner for supervised execution with automatic restart on failure.
        Falls back to raw threading if ThreadSpawner is not available.
        """
        if self._running:
            return

        self._running = True
        self._stop_requested.clear()

        if self._use_thread_spawner:
            try:
                from app.training.thread_integration import RestartPolicy, spawn_eval_thread

                self._eval_thread = spawn_eval_thread(
                    target=self._eval_loop,
                    name="background_eval",
                    restart_policy=RestartPolicy.ON_FAILURE,
                    max_restarts=5,
                )
                logger.info("[BackgroundEval] Started supervised evaluation thread")
                return
            except ImportError:
                logger.debug("[BackgroundEval] ThreadSpawner not available, using raw threading")
            except Exception as e:
                logger.warning(f"[BackgroundEval] Failed to use ThreadSpawner: {e}")

        # Fallback to raw threading
        self._eval_thread = threading.Thread(target=self._eval_loop, daemon=True)  # type: ignore
        self._eval_thread.start()
        logger.info("[BackgroundEval] Started evaluation thread (raw threading)")

    def stop(self):
        """Stop background evaluation.

        For SpawnedThread, uses the stop() method which signals the thread to exit.
        For raw threading.Thread, sets _running=False and joins.
        """
        self._running = False
        self._stop_requested.set()

        if self._eval_thread is None:
            return

        # Check if it's a SpawnedThread (has stop and join methods separately)
        if hasattr(self._eval_thread, 'should_stop'):
            self._eval_thread.stop()  # Signal stop
            self._eval_thread.join(timeout=5.0)  # Wait for completion
            logger.info("[BackgroundEval] Stopped supervised evaluation thread")
        else:
            # Raw threading.Thread
            self._eval_thread.join(timeout=5.0)
            logger.info("[BackgroundEval] Stopped evaluation thread")

        self._eval_thread = None

    def update_step(self, step: int):
        """Update current training step. Call it between two updates of the weights, in the thread that makes them.

        When a check with real games is due, this copies the network, so that all its games play the same weights.
        """
        with self._lock:
            due = (step - self.last_eval_step) >= self.config.eval_interval_steps
            copy_now = self.use_real_games and due and self._to_rate is None
        network = self._copy_network() if copy_now else None
        with self._lock:
            self.current_step = step
            if copy_now:
                self._to_rate = (step, network)

    def _copy_network(self) -> Any:
        """The copy, or the error if there is none: it must not stop the training, and the check reports it."""
        try:
            return _fixed_copy(self.model_getter())
        except Exception as e:  # noqa: BLE001
            return e

    def subscribe_to_training_events(self) -> bool:
        """Subscribe to training events for event-driven evaluation.

        Instead of polling every 5 seconds, this method subscribes to
        the legacy StageEvent.TRAINING_COMPLETE / EPOCH_COMPLETE aliases to
        trigger evaluation. Normalized router/public guidance uses the
        canonical TRAINING_COMPLETED event name.

        Returns:
            True if successfully subscribed
        """
        try:
            # P0.5 (December 2025): Use get_router() instead of deprecated get_stage_event_bus()
            from app.coordination.event_router import (
                StageEvent,
                get_router,
            )

            router = get_router()

            async def on_training_progress(result):
                """Handle training progress events."""
                step = result.metadata.get("step", 0)
                if step > 0:
                    self.update_step(step)

                # Check if evaluation is due
                with self._lock:
                    should_eval = (step - self.last_eval_step) >= self.config.eval_interval_steps

                if should_eval:
                    # Check circuit breaker before attempting evaluation
                    if not self._check_circuit_breaker():
                        return

                    try:
                        eval_result = self._run_evaluation(step)
                        self._process_result(eval_result)
                        self._record_success()
                    except (RuntimeError, ValueError, OSError, AttributeError, TimeoutError) as e:
                        # Eval errors: CUDA/model, bad inputs, I/O, missing attrs, timeout
                        self._record_failure(e)

            async def on_training_complete(result):
                """Handle training completion - run final evaluation."""
                if result.success:
                    logger.info("[BackgroundEval] Training complete, running final evaluation")

                    # Check circuit breaker - but be more lenient for final evaluation
                    if self._circuit_breaker_tripped:
                        logger.warning(
                            "[BackgroundEval] Circuit breaker active, skipping final evaluation. "
                            f"Health: {self.get_health_status()}"
                        )
                        return

                    with self._lock:
                        step = self.current_step
                    try:
                        eval_result = self._run_evaluation(step)
                        self._process_result(eval_result)
                        self._record_success()
                    except (RuntimeError, ValueError, OSError, AttributeError, TimeoutError) as e:
                        # Eval errors: CUDA/model, bad inputs, I/O, missing attrs, timeout
                        self._record_failure(e)

            # Subscribe to relevant events
            router.subscribe(StageEvent.TRAINING_COMPLETE, on_training_complete)

            # Also try to subscribe to epoch/step events if they exist
            if hasattr(StageEvent, 'EPOCH_COMPLETE'):
                router.subscribe(StageEvent.EPOCH_COMPLETE, on_training_progress)

            logger.info("[BackgroundEval] Subscribed to training events")
            return True

        except ImportError:
            logger.debug("[BackgroundEval] Stage event bus not available")
            return False
        except Exception as e:
            logger.warning(f"[BackgroundEval] Failed to subscribe to events: {e}")
            return False

    def start_event_driven(self) -> bool:
        """Start event-driven evaluation mode.

        This is the preferred mode as it doesn't poll. Falls back to
        polling mode if event subscription fails.

        Returns:
            True if event-driven mode started, False if using polling fallback
        """
        if self.subscribe_to_training_events():
            logger.info("[BackgroundEval] Started in event-driven mode")
            self._running = True
            return True
        else:
            logger.info("[BackgroundEval] Falling back to polling mode")
            self.start()
            return False

    def _should_continue(self) -> bool:
        """Check if the evaluation loop should continue.

        Checks both the _running flag and SpawnedThread.should_stop() for
        graceful shutdown support.
        """
        if not self._running:
            return False

        # If using SpawnedThread, check its stop signal
        if self._eval_thread and hasattr(self._eval_thread, 'should_stop'):
            return not self._eval_thread.should_stop()

        return True

    def _pause(self, seconds: float) -> None:
        """Wait between two looks at the step; stop() ends the wait."""
        self._stop_requested.wait(seconds)

    def _eval_loop(self):
        """Background evaluation loop.

        Runs until stop() is called. When using ThreadSpawner, the thread
        will be automatically restarted on failure (up to max_restarts).

        Includes circuit breaker protection to prevent process explosion
        on continuous failures.
        """
        while self._should_continue():
            with self._lock:
                step = self.current_step
                should_eval = (step - self.last_eval_step) >= self.config.eval_interval_steps
                if self.use_real_games and self._to_rate is None:
                    should_eval = False  # The training makes the copy at its next step

            if should_eval:
                # Check circuit breaker before attempting evaluation
                if not self._check_circuit_breaker():
                    self._pause(10.0)  # Longer sleep when circuit breaker is active
                    continue

                try:
                    result = self._run_evaluation(step)
                    self._process_result(result)
                    self._record_success()
                except (RuntimeError, ValueError, OSError, AttributeError, TimeoutError) as e:
                    # Eval errors: CUDA/model, bad inputs, I/O, missing attrs, timeout
                    self._record_failure(e)

            self._pause(5.0)  # Check interval

    def _run_evaluation(self, step: int) -> EvalResult:
        """Run a mini-gauntlet evaluation.

        If use_real_games=True, plays actual games against baselines using
        the game_gauntlet module. Otherwise uses placeholder random results.
        """
        if not self.use_real_games:
            logger.info(f"[BackgroundEval] Running evaluation at step {step}")
            self.model_getter()
            return self._run_placeholder_evaluation(step)

        with self._lock:
            to_rate = self._to_rate
        try:
            # Without a copy from the training: a check after its end, or one asked for directly
            step, network = to_rate or (step, self._copy_network())
            logger.info(f"[BackgroundEval] Running evaluation at step {step}")
            return self._run_real_evaluation(step, network)
        finally:
            with self._lock:
                self._to_rate = None

    def _run_real_evaluation(self, step: int, model_info: Any) -> EvalResult:
        """Run actual games using game_gauntlet module.

        Includes timeout protection to prevent runaway evaluations.

        Raises:
            RuntimeError: The check failed, ran out of time or finished no game.
                There is no rating then, not even the previous one, until a later
                check succeeds. Chance results never stand in for a rating.
        """
        import concurrent.futures

        from app.training.game_gauntlet import BaselineOpponent, run_baseline_gauntlet

        # Map config baselines to BaselineOpponent enums
        opponents = []
        for baseline_name in self.config.baselines:
            try:
                opponents.append(BaselineOpponent(baseline_name))
            except ValueError:
                logger.warning(f"[BackgroundEval] Unknown baseline: {baseline_name}")

        if not opponents:
            opponents = [BaselineOpponent.RANDOM, BaselineOpponent.HEURISTIC]

        games_per = max(1, self.config.games_per_eval // len(opponents))

        # Prefer in-memory loading (zero disk I/O) when model_info supports it
        model_path = None
        model_getter = None

        if isinstance(model_info, (str, Path)):
            # File path - use file-based loading
            model_path = Path(model_info)
        elif isinstance(model_info, dict) and 'path' in model_info and model_info['path']:
            # Dict with path - use file-based loading
            model_path = Path(model_info['path'])
        else:
            # In-memory model (dict with state_dict or nn.Module)
            # Use model_getter to return the model_info for zero-disk-IO loading
            def _model_getter(captured_info=model_info):
                return captured_info
            model_getter = _model_getter
            logger.info("[BackgroundEval] Using in-memory model loading (zero disk I/O)")

        # Dec 30, 2025: Get game count for graduated thresholds
        game_count = None
        if HAS_GAME_DISCOVERY and self.board_type is not None:
            try:
                # Extract board type string (may be enum or string)
                bt_str = self.board_type.value if hasattr(self.board_type, 'value') else str(self.board_type)
                config_key = f"{bt_str}_{CHECK_PLAYERS}p"
                game_counts = get_game_counts_summary()
                game_count = game_counts.get(config_key, 0)
            except (OSError, RuntimeError, AttributeError):
                pass  # Will use fallback thresholds

        def _run_gauntlet():
            """Inner function for timeout wrapper."""
            return run_baseline_gauntlet(
                model_path=model_path,
                board_type=self.board_type,
                opponents=opponents,
                games_per_opponent=games_per,
                num_players=CHECK_PLAYERS,
                check_baseline_gating=True,
                verbose=False,
                model_getter=model_getter,
                game_count=game_count,  # Dec 30: Graduated thresholds
                network_must_answer=True,
                network_name=None if model_path else f"{self.checkpoint_dir.name}, training step {step}",
            )

        try:
            if isinstance(model_info, Exception):
                raise model_info  # The network couldn't be copied
            logger.info(
                f"[BackgroundEval] Playing {games_per} games with {CHECK_PLAYERS} players per opponent (real mode)"
            )

            # Run with non-blocking timeout shutdown so hung evaluations never stall exit
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            timed_out = False
            try:
                future = executor.submit(_run_gauntlet)
                try:
                    gauntlet_result = future.result(timeout=self.config.eval_timeout_seconds)
                except concurrent.futures.TimeoutError as exc:
                    timed_out = True
                    future.cancel()
                    raise TimeoutError(
                        f"Evaluation timed out after {self.config.eval_timeout_seconds}s"
                    ) from exc
            finally:
                executor.shutdown(wait=not timed_out, cancel_futures=timed_out)

            if gauntlet_result.total_games <= 0:
                raise RuntimeError(getattr(gauntlet_result, "failure_reason", "") or "No game was finished")

            # Convert to EvalResult format
            baseline_results = {
                name: stats["win_rate"]
                for name, stats in gauntlet_result.opponent_results.items()
            }

            result = EvalResult(
                step=step,
                timestamp=time.time(),
                elo_estimate=gauntlet_result.estimated_elo,
                elo_std=100.0 / np.sqrt(max(gauntlet_result.total_games, 0) + 1),
                games_played=gauntlet_result.total_games,
                win_rate=gauntlet_result.win_rate,
                baseline_results=baseline_results,
                passes_baseline_gating=gauntlet_result.passes_baseline_gating,
                failed_baselines=gauntlet_result.failed_baselines,
                weights=model_info.get("state_dict") if isinstance(model_info, dict) else None,
            )
            with self._lock:
                self.last_eval_step = step
            return result

        except Exception as e:
            with self._lock:
                self.last_eval_step = step  # Try again at the next evaluation, not in 5 seconds
                self.current_elo = self._rated_weights = None
            raise RuntimeError(
                f"No rating at step {step}. {e or type(e).__name__}. "
                "Until a check succeeds, the loss alone decides when training stops and which weights are best."
            ) from e

    def _save_temp_model(self, model_info: Any) -> Path | None:
        """Save model weights to temp file for evaluation.

        Args:
            model_info: Either a path string, a dict with 'state_dict', or nn.Module

        Returns:
            Path to saved model, or None if save failed
        """
        try:
            import torch

            # If model_info is already a path, use it directly
            if isinstance(model_info, (str, Path)):
                return Path(model_info)

            # If model_info is a dict with state_dict
            if isinstance(model_info, dict):
                if model_info.get('path'):
                    return Path(model_info['path'])
                if 'state_dict' in model_info:
                    with atomic_write(self._temp_model_path, mode="wb") as f:
                        torch.save(model_info['state_dict'], f)
                    return self._temp_model_path

            # If model_info is an nn.Module
            if hasattr(model_info, 'state_dict'):
                with atomic_write(self._temp_model_path, mode="wb") as f:
                    torch.save(model_info.state_dict(), f)
                return self._temp_model_path

            logger.warning(f"[BackgroundEval] Unknown model_info type: {type(model_info)}")
            return None

        except Exception as e:
            logger.error(f"[BackgroundEval] Failed to save temp model: {e}")
            return None

    def _run_placeholder_evaluation(self, step: int) -> EvalResult:
        """Run placeholder evaluation with random results.

        Used only when real game-playing is not configured, never when it fails.
        """
        # PLACEHOLDER: Simulates games with random outcomes
        baseline_results = {}
        total_wins = 0
        total_games = 0

        if self.config.baselines and self.config.games_per_eval > 0:
            games_per_baseline = max(1, self.config.games_per_eval // len(self.config.baselines))
            for baseline in self.config.baselines:
                # Random binomial (55% expected win rate)
                wins = int(np.random.binomial(games_per_baseline, 0.55))
                baseline_results[baseline] = wins / games_per_baseline
                total_wins += wins
                total_games += games_per_baseline
        elif self.config.baselines:
            for baseline in self.config.baselines:
                baseline_results[baseline] = 0.5

        win_rate = total_wins / total_games if total_games > 0 else 0.5

        # Estimate Elo from win rate (clamped away from 0/1 to avoid log10(0) == -inf)
        safe_wr = max(1e-4, min(1.0 - 1e-4, float(win_rate)))
        base_elo = INITIAL_ELO_RATING if self.current_elo is None else self.current_elo
        elo_estimate = float(base_elo + 400.0 * np.log10(safe_wr / (1.0 - safe_wr)))
        elo_std = float(100.0 / np.sqrt(max(total_games, 1)))  # Approximate

        # Check baseline gating
        passes_gating = True
        failed_baselines = []
        for baseline, win_rate_against in baseline_results.items():
            min_required = self.config.min_baseline_win_rates.get(baseline, 0.0)
            if win_rate_against < min_required:
                passes_gating = False
                failed_baselines.append(baseline)
                logger.warning(
                    f"[BackgroundEval] Failed baseline gating: {baseline} "
                    f"({win_rate_against:.1%} < {min_required:.0%} required)"
                )

        result = EvalResult(
            step=step,
            timestamp=time.time(),
            elo_estimate=elo_estimate,
            elo_std=elo_std,
            games_played=total_games,
            win_rate=win_rate,
            baseline_results=baseline_results,
            passes_baseline_gating=passes_gating,
            failed_baselines=failed_baselines,
        )

        with self._lock:
            self.last_eval_step = step

        return result

    def _process_result(self, result: EvalResult):
        """Process evaluation result."""
        with self._lock:
            weights, result.weights = result.weights, None  # The list of results must not keep every copy
            self.eval_results.append(result)
            if not isinstance(result.elo_estimate, (int, float)) or not math.isfinite(result.elo_estimate):
                logger.warning(
                    f"[BackgroundEval] Ignoring non-finite Elo estimate at step {result.step}: "
                    f"{result.elo_estimate}"
                )
                return

            self.elo_history.append((result.step, result.elo_estimate))
            self.current_elo = result.elo_estimate
            self._rated_weights = weights

            # Check for improvement
            elo_gain = result.elo_estimate - self.best_elo

            # Only checkpoint if baseline gating passes
            if elo_gain > self.config.elo_checkpoint_threshold:
                if result.passes_baseline_gating:
                    self.best_elo = result.elo_estimate
                    if self.config.auto_checkpoint:
                        self._save_checkpoint(result)
                    logger.info(
                        f"[BackgroundEval] New best Elo: {result.elo_estimate:.0f} (+{elo_gain:.0f}, "
                        f"{result.num_players}-player games)"
                    )
                else:
                    logger.warning(
                        f"[BackgroundEval] Elo improved to {result.elo_estimate:.0f} (+{elo_gain:.0f}) "
                        f"but FAILED baseline gating ({', '.join(result.failed_baselines)}). "
                        "Checkpoint NOT saved."
                    )

            # Check for drop (early stopping trigger)
            elif (self.best_elo - result.elo_estimate) > self.config.elo_drop_threshold:
                logger.warning(
                    f"[BackgroundEval] Elo dropped significantly: "
                    f"{result.elo_estimate:.0f} (best: {self.best_elo:.0f})"
                )

    def _save_checkpoint(self, result: EvalResult):
        """Save checkpoint on Elo improvement."""
        checkpoint_path = self.checkpoint_dir / f"best_elo_{result.elo_estimate:.0f}_step{result.step}.pt"
        logger.info(f"[BackgroundEval] Saving checkpoint to {checkpoint_path}")
        # Would save model state here

    def get_current_elo(self) -> float | None:
        """Get current Elo estimate, or None if the latest check gave no rating."""
        with self._lock:
            return self.current_elo

    def get_rating(self) -> tuple[float | None, dict[str, Any] | None]:
        """The latest rating and exactly the weights that played for it.

        No rating before the first check and after a failed one. Weights only if a copy played: chance results
        and networks from a file have none.
        """
        with self._lock:
            return (self.current_elo, self._rated_weights) if self.elo_history else (None, None)

    def get_elo_history(self) -> list[tuple[int, float]]:
        """Get Elo history [(step, elo), ...]."""
        with self._lock:
            return self.elo_history.copy()

    def get_thread_health(self) -> dict[str, Any]:
        """Get thread health status.

        Returns:
            Dict with thread health information:
            - running: Whether the evaluator is running
            - thread_alive: Whether the thread is alive
            - thread_type: "spawned" or "raw"
            - restart_count: Number of restarts (SpawnedThread only)
            - state: Thread state (SpawnedThread only)
        """
        health: dict[str, Any] = {
            "running": self._running,
            "thread_alive": False,
            "thread_type": "none",
        }

        if self._eval_thread is None:
            return health

        # Check if it's a SpawnedThread (has state property)
        if hasattr(self._eval_thread, 'state'):
            health["thread_type"] = "spawned"
            health["thread_alive"] = self._eval_thread.is_alive  # Property, not method
            health["state"] = str(self._eval_thread.state)
            health["restart_count"] = getattr(self._eval_thread, 'restarts', 0)
        else:
            # Raw threading.Thread
            health["thread_type"] = "raw"
            health["thread_alive"] = self._eval_thread.is_alive()  # Method

        return health

    def should_early_stop(self) -> bool:
        """Check if training should early stop due to Elo drop."""
        with self._lock:
            if self.current_elo is None:
                return False
            return (self.best_elo - self.current_elo) > self.config.elo_drop_threshold

    def get_baseline_gating_status(self) -> tuple[bool, list[str], int]:
        """Get current baseline gating status.

        Returns:
            Tuple of (passes_gating, failed_baselines, consecutive_failures)
            - passes_gating: True if latest eval passes all baseline thresholds
            - failed_baselines: List of baselines that failed (empty if passes)
            - consecutive_failures: Number of consecutive evals that failed gating
        """
        with self._lock:
            if not self.eval_results:
                return True, [], 0

            latest = self.eval_results[-1]

            # Count consecutive failures from most recent
            consecutive_failures = 0
            for result in reversed(self.eval_results):
                if not result.passes_baseline_gating:
                    consecutive_failures += 1
                else:
                    break

            return (
                latest.passes_baseline_gating,
                latest.failed_baselines.copy(),
                consecutive_failures,
            )

    def should_trigger_baseline_warning(self, failure_threshold: int = 3) -> bool:
        """Check if consecutive baseline failures exceed threshold.

        Args:
            failure_threshold: Number of consecutive failures to trigger warning

        Returns:
            True if should trigger warning/intervention
        """
        _, _, consecutive_failures = self.get_baseline_gating_status()
        return consecutive_failures >= failure_threshold


def create_background_evaluator(
    model_getter: Callable[[], Any],
    eval_interval: int = 1000,
    games_per_eval: int = 20,
    board_type: Any | None = None,
    use_real_games: bool = False,
) -> BackgroundEvaluator:
    """Create a background evaluator.

    Args:
        model_getter: Callable that returns model info (path, state_dict, or nn.Module)
        eval_interval: Steps between evaluations
        games_per_eval: Number of games per evaluation
        board_type: Board type for real game evaluation (required if use_real_games=True)
        use_real_games: If True, play actual games instead of placeholder simulation

    Returns:
        BackgroundEvaluator instance
    """
    config = EvalConfig(
        eval_interval_steps=eval_interval,
        games_per_eval=games_per_eval,
    )
    return BackgroundEvaluator(
        model_getter,
        config,
        board_type=board_type,
        use_real_games=use_real_games,
    )


# =============================================================================
# Auto-wiring and Singleton Management (December 2025)
# =============================================================================

_background_evaluator: BackgroundEvaluator | None = None


def wire_background_evaluator(
    model_getter: Callable[[], Any],
    board_type: Any | None = None,
    use_real_games: bool = False,
    eval_interval: int = 1000,
    games_per_eval: int = 20,
    use_event_driven: bool = True,
) -> BackgroundEvaluator:
    """Wire and start a background evaluator with event-driven mode.

    This is the recommended way to create a BackgroundEvaluator as it:
    1. Creates a singleton instance
    2. Automatically wires to training events (event-driven mode)
    3. Falls back to polling mode if events unavailable

    Args:
        model_getter: Callable that returns model info
        board_type: Board type for real game evaluation
        use_real_games: If True, play actual games
        eval_interval: Steps between evaluations
        games_per_eval: Number of games per evaluation
        use_event_driven: If True (default), use event-driven mode

    Returns:
        BackgroundEvaluator instance

    Example:
        from app.training.background_eval import wire_background_evaluator

        # Wire evaluator to training events
        evaluator = wire_background_evaluator(
            model_getter=lambda: {"path": trainer.checkpoint_path},
            board_type=board_type,
            use_real_games=True,
        )

        # Evaluator is now running and responding to training events
    """
    global _background_evaluator

    if _background_evaluator is not None:
        logger.warning(
            "[wire_background_evaluator] Evaluator already wired, returning existing instance"
        )
        return _background_evaluator

    config = BackgroundEvalConfig(
        eval_interval_steps=eval_interval,
        games_per_eval=games_per_eval,
    )

    _background_evaluator = BackgroundEvaluator(
        model_getter=model_getter,
        config=config,
        board_type=board_type,
        use_real_games=use_real_games,
    )

    if use_event_driven:
        event_driven = _background_evaluator.start_event_driven()
        mode = "event-driven" if event_driven else "polling"
    else:
        _background_evaluator.start()
        mode = "polling"

    logger.info(
        f"[wire_background_evaluator] BackgroundEvaluator wired in {mode} mode "
        f"(interval={eval_interval}, games={games_per_eval}, real_games={use_real_games})"
    )

    return _background_evaluator


def get_background_evaluator() -> BackgroundEvaluator | None:
    """Get the global background evaluator if configured.

    Returns:
        BackgroundEvaluator instance or None if not wired
    """
    return _background_evaluator


def reset_background_evaluator() -> None:
    """Reset the background evaluator singleton (for testing)."""
    global _background_evaluator
    if _background_evaluator is not None:
        _background_evaluator.stop()
    _background_evaluator = None


def auto_wire_from_training_coordinator() -> BackgroundEvaluator | None:
    """Auto-wire background evaluator from training coordinator context.

    This function attempts to automatically create and wire a BackgroundEvaluator
    by discovering the active training context from the TrainingCoordinator.

    Returns:
        BackgroundEvaluator instance or None if no active training

    Example:
        # In training_coordinator.py start_training:
        from app.training.background_eval import auto_wire_from_training_coordinator

        # Automatically wire evaluator when training starts
        evaluator = auto_wire_from_training_coordinator()
    """
    global _background_evaluator

    if _background_evaluator is not None:
        return _background_evaluator

    try:
        from app.coordination.training_coordinator import get_training_coordinator

        coordinator = get_training_coordinator()
        if coordinator is None:
            logger.debug("[auto_wire] No training coordinator available")
            return None

        # Get active training jobs
        active_jobs = coordinator.get_active_jobs()
        if not active_jobs:
            logger.debug("[auto_wire] No active training jobs")
            return None

        # Use the first active job's context
        job = active_jobs[0]
        job_id = job.get("job_id", "")
        config_key = job.get("config_key", "")

        # Create a model getter that retrieves from the job's checkpoint path
        def model_getter():
            return {
                "job_id": job_id,
                "config_key": config_key,
                "step": coordinator.get_job_progress(job_id) if hasattr(coordinator, "get_job_progress") else 0,
            }

        # Try to get board_type from config_key
        board_type = None
        try:
            from app.game.board_type import BoardType
            parts = config_key.split("_")
            if len(parts) >= 1:
                board_type = BoardType.from_string(parts[0])
        except (ImportError, ValueError):
            pass

        _background_evaluator = wire_background_evaluator(
            model_getter=model_getter,
            board_type=board_type,
            use_real_games=board_type is not None,
            use_event_driven=True,
        )

        logger.info(
            f"[auto_wire] BackgroundEvaluator auto-wired for job {job_id} ({config_key})"
        )
        return _background_evaluator

    except ImportError as e:
        logger.debug(f"[auto_wire] Training coordinator not available: {e}")
        return None
    except Exception as e:
        logger.warning(f"[auto_wire] Failed to auto-wire evaluator: {e}")
        return None


__all__ = [
    "BackgroundEvalConfig",
    # Core classes
    "BackgroundEvaluator",
    "EvalConfig",  # Backwards-compatible alias
    "EvalResult",
    "auto_wire_from_training_coordinator",
    # Factory functions
    "create_background_evaluator",
    "get_background_evaluator",
    "reset_background_evaluator",
    # Auto-wiring (December 2025)
    "wire_background_evaluator",
]
