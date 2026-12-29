"""
RingRift AI Service - FastAPI Application
Provides AI move selection and position evaluation endpoints
"""
from __future__ import annotations


import asyncio
import logging
import math
import json
import os
import random
import secrets
import zlib
import threading
import time
from functools import partial
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from collections.abc import Coroutine
from typing import Annotated, Any, TypedDict, TypeVar

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator

try:
    from typing import Self  # Python 3.11+
except ImportError:  # pragma: no cover
    from typing_extensions import Self  # Python 3.10 compatibility

try:  # Python 3.10 compatibility (NotRequired added in 3.11)
    from typing import NotRequired  # type: ignore[attr-defined]
except ImportError:
    from typing_extensions import NotRequired

from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .config.ladder_config import (
    LadderTierConfig,
    get_effective_ladder_config,
    list_ladder_tiers,
)
from .metrics import (
    AI_INSTANCE_CACHE_LOOKUPS,
    AI_INSTANCE_CACHE_SIZE,
    AI_MOVE_LATENCY,
    AI_MOVE_REQUESTS,
    AI_MOVES_BY_MODEL_VERSION,
    observe_ai_move_start,
)

# Resource cleanup imports
try:
    from .distributed.db_utils import close_all_connections as _close_db_connections
    HAS_DB_UTILS = True
except ImportError:  # pragma: no cover
    HAS_DB_UTILS = False
    _close_db_connections = None  # type: ignore[assignment]

try:
    from .ai.model_cache import clear_model_cache as _clear_model_cache
    HAS_MODEL_CACHE = True
except ImportError:  # pragma: no cover
    HAS_MODEL_CACHE = False
    _clear_model_cache = None  # type: ignore[assignment]

from .ai import fast_turn_search, turn_guard
from .ai.descent_ai import DescentAI
from .ai.factory import neural_demo_enabled
from .ai.finished_trees import release_player
from .ai.inference_evidence import SearchEvidence, observe_search
from .ai.move_capacity import MoveBusy, MoveCapacity, MoveSlot
from .ai.turn_budget import selection_deadline
from .ai.turn_clock import TurnClock, readable_steps
from .ai.heuristic_ai import HeuristicAI
from .ai.heuristic_weights import HEURISTIC_WEIGHT_PROFILES, load_trained_profiles_if_available
from .ai.random_ai import RandomAI
from .ai.search_gc import full_collections
from .ai.serving_checkpoint import QUARANTINED, checkpoint_digest, checksum_matches, serving_path
from .board_manager import BoardManager
from .errors import NetworkRequiredError
from .game_engine import GameEngine
from .ai.line_reward import line_reward_prefers_elimination
from .ai.points_judgement import (
    hand_judgement_is_better,
    missing_parts,
    new_ladder_enabled,
    new_ladder_level,
    new_ladder_missing,
    points_level,
)
from .models import (
    AIConfig,
    AIType,
    BoardType,
    CaptureDirectionChoiceOption,
    CaptureDirectionChoiceRequest,
    CaptureDirectionChoiceResponse,
    GameState,
    GameStatus,
    LineOrderChoiceLine,
    LineOrderChoiceRequest,
    LineOrderChoiceResponse,
    LineRewardChoiceOption,
    LineRewardChoiceRequest,
    LineRewardChoiceResponse,
    Move,
    Position,
    RegionOrderChoiceOption,
    RegionOrderChoiceRequest,
    RegionOrderChoiceResponse,
    RingEliminationChoiceRequest,
    RingEliminationChoiceResponse,
)
from .models.core import WireGameState
from .routes import include_all_routes
from .rules.default_engine import DefaultRulesEngine
from .utils.paths import MODELS_DIR
from .utils.torch_utils import LinkedModelCorruptionError, ModelCorruptionError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Backwards-compatible import surface for tests and callers that patch
# `app.main.get_ladder_tier_config`. We route through the effective ladder
# config so that env overrides remain honoured in production.
def get_ladder_tier_config(
    difficulty: int,
    board_type: Any,
    num_players: int,
) -> LadderTierConfig:
    return get_effective_ladder_config(difficulty, board_type, num_players)

# Best-effort: load trained heuristic profiles (CMA-ES / calibration) when
# RINGRIFT_TRAINED_HEURISTIC_PROFILES points at a JSON bundle. This keeps the
# stable heuristic_profile_id values used by ladder_config.py while allowing
# deployments to override weights without code changes.
_trained_profiles: dict[str, Any] = {}
try:
    _trained_profiles = load_trained_profiles_if_available()
    if _trained_profiles:
        logger.info(
            "Loaded trained heuristic profiles",
            extra={"profile_count": len(_trained_profiles)},
        )
except (ImportError, FileNotFoundError, ValueError, KeyError):  # pragma: no cover - defensive startup path
    logger.warning("Failed to load trained heuristic profiles", exc_info=True)

# Import CoordinatorRegistry for graceful shutdown
try:
    from app.coordination.coordinator_base import shutdown_all_coordinators
    HAS_COORDINATOR_REGISTRY = True
except ImportError:  # pragma: no cover
    HAS_COORDINATOR_REGISTRY = False
    shutdown_all_coordinators = None  # type: ignore[assignment]

# Import DaemonManager for unified background service management
try:
    from app.coordination.daemon_manager import (
        DaemonManager,
        DaemonType,
        get_daemon_manager,
    )
    HAS_DAEMON_MANAGER = True
except ImportError:  # pragma: no cover
    HAS_DAEMON_MANAGER = False
    DaemonManager = None  # type: ignore[assignment]
    get_daemon_manager = None  # type: ignore[assignment]
    DaemonType = None  # type: ignore[assignment]

# Import event helpers for unified router configuration (December 2025)
try:
    from app.distributed.event_helpers import (
        has_event_router,
        set_use_router_by_default,
    )
    HAS_EVENT_HELPERS = True
except ImportError:  # pragma: no cover
    HAS_EVENT_HELPERS = False
    set_use_router_by_default = None  # type: ignore[assignment]
    has_event_router = None  # type: ignore[assignment]


_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY_ENV_VALUES


def _should_run_coordination_daemons() -> bool:
    """Return whether the AI service should boot the coordination runtime."""
    return _env_flag("RINGRIFT_ORCHESTRATION") and not _env_flag("RINGRIFT_INFERENCE_ONLY")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager for startup/shutdown.

    - On startup: Validate configs, start daemon manager
    - On shutdown: Gracefully shutdown daemons, then coordinators

    Uvicorn handles SIGTERM and SIGINT and then runs the shutdown part below.
    A handler installed here would replace Uvicorn's, and the service would
    keep running until it was killed.
    """
    del app
    # Startup
    run_daemons = _should_run_coordination_daemons()
    if new_ladder_enabled():
        for part in new_ladder_missing():
            logger.error("[New ladder] Missing, its level plays as without the new ladder: %s", part)

    # Validate all configuration files before proceeding (December 2025)
    # Catches misconfigurations early before expensive operations begin
    try:
        from .config.config_validator import ConfigValidator
        validator = ConfigValidator()
        if not run_daemons:
            logger.info("[Config] Skipping unified_loop.yaml validation in inference-only mode")
        result = validator.validate_all(
            include_unified_loop=run_daemons,
            include_deprecated_hosts=run_daemons,
        )
        if not result.valid:
            for error in result.errors:
                logger.error(f"[Config] {error}")
            logger.warning(
                f"[Config] Validation found {len(result.errors)} errors, "
                f"{len(result.warnings)} warnings"
            )
        else:
            if result.warnings:
                for warning in result.warnings:
                    logger.warning(f"[Config] {warning}")
            logger.info(
                f"[Config] All configurations validated successfully "
                f"({len(result.warnings)} warnings)"
            )
    except ImportError:
        logger.debug("[Config] Config validator not available")
    except Exception as e:
        logger.warning(f"[Config] Validation failed: {e}")

    # Enable unified event router for all event emissions (December 2025)
    # This routes events through EventBus + StageEventBus + CrossProcessEventQueue
    if HAS_EVENT_HELPERS and has_event_router():
        set_use_router_by_default(True)
        logger.info("Enabled unified event router for all event emissions")

    # Phase 18: Auto-start critical daemons for full automation (December 2025)
    # EVENT_ROUTER is required for all event-driven daemons
    # FeedbackLoopController orchestrates the entire SELFPLAY→TRAINING→EVALUATION→PROMOTION chain
    #
    # Orchestration mode requires explicit opt-in (April 2026):
    #   RINGRIFT_ORCHESTRATION=true  — start event routing and feedback daemons
    # Plain `uvicorn app.main:app` now starts in inference-only mode by default.
    # The full training-cluster stack is started via master_loop.py, not here.
    # Legacy: RINGRIFT_INFERENCE_ONLY=true still forces inference-only even when
    # orchestration is enabled (for backward compatibility).
    if not run_daemons:
        logger.info("[Startup] Inference-only mode - skipping coordination daemons (set RINGRIFT_ORCHESTRATION=true to enable)")

    if HAS_DAEMON_MANAGER and run_daemons:
        try:
            daemon_manager = get_daemon_manager()

            # With a daemon profile (18.3), hand out waiting events only once all receivers are ready
            from app.coordination.daemon_manager import DAEMON_PROFILES
            if os.environ.get("RINGRIFT_NODE_ROLE", "") in DAEMON_PROFILES:
                from app.coordination.event_queue_reading import hold_waiting_events
                hold_waiting_events("Startup")

            # 18.1: Always start EVENT_ROUTER - required for all event-driven daemons
            try:
                await daemon_manager.start(DaemonType.EVENT_ROUTER)
                logger.info("[Startup] EVENT_ROUTER started")
            except Exception as e:
                logger.warning(f"[Startup] Failed to start EVENT_ROUTER: {e}")

            # 18.2: Initialize FeedbackLoopController - orchestrates the full training loop
            try:
                from app.coordination.feedback_loop_controller import get_feedback_loop_controller
                controller = get_feedback_loop_controller()
                await controller.start()
                logger.info("[Startup] FeedbackLoopController started")
            except ImportError:
                logger.debug("[Startup] FeedbackLoopController not available")
            except Exception as e:
                logger.warning(f"[Startup] Failed to start FeedbackLoopController: {e}")

            # 18.3: Auto-start daemon profile based on node role
            node_role = os.environ.get("RINGRIFT_NODE_ROLE", "")
            if node_role:
                try:
                    from app.config.training_autostart import without_training_programs
                    if node_role in DAEMON_PROFILES:
                        results = await daemon_manager.start_all(
                            without_training_programs(DAEMON_PROFILES[node_role], "The AI service")
                        )
                        started = sum(1 for v in results.values() if v)
                        logger.info(f"[Startup] Started {node_role} profile: {started}/{len(results)} daemons")
                    else:
                        logger.warning(f"[Startup] Unknown node role: {node_role}")
                except Exception as e:
                    logger.error(f"[Startup] The programs of the {node_role} profile were not all started: {e}")
                    # The programs that did start get their events; the other events stay in the queue
                    from app.coordination.event_queue_reading import stop_holding_waiting_events
                    stop_holding_waiting_events("Startup")

            # Legacy: Start core daemons if RINGRIFT_START_DAEMONS=1
            if os.environ.get("RINGRIFT_START_DAEMONS", "0") == "1":
                core_daemons = [
                    DaemonType.QUEUE_MONITOR,
                ]
                for daemon_type in core_daemons:
                    try:
                        await daemon_manager.start(daemon_type)
                    except Exception as e:
                        logger.warning(f"Failed to start {daemon_type.value}: {e}")
                logger.info("Daemon manager started core daemons")

        except Exception as e:
            logger.warning(f"Could not initialize daemon manager: {e}")

    search = fast_turn_search.status()
    if not search["in_use"]:
        logger.warning("[Startup] Compiled turn search not in use: %s. With two players on square8 and hex8, "
                       "levels 2 to 10 play weaker, without their check for wins and losses.", search["reason"])

    pruning = asyncio.create_task(_prune_idle_ais(AI_CACHE_PRUNE_SECONDS))
    logger.info("RingRift AI Service started")

    yield  # App runs here

    pruning.cancel()

    # Shutdown
    logger.info("RingRift AI Service shutting down")

    # Uvicorn does not wait for requests it has just cancelled for taking too
    # long. Leave them a moment to send their refusal.
    await asyncio.sleep(0.2)

    # 0. Shutdown daemon manager first (background tasks)
    if HAS_DAEMON_MANAGER:
        try:
            daemon_manager = get_daemon_manager()
            await daemon_manager.shutdown()
            logger.info("Daemon manager shutdown complete")
        except Exception as e:
            logger.warning(f"Error during daemon manager shutdown: {e}")

    # 1. Shutdown coordinators (most complex resources)
    if HAS_COORDINATOR_REGISTRY:
        try:
            results = await shutdown_all_coordinators(timeout=30.0)
            if results:
                succeeded = sum(1 for v in results.values() if v)
                logger.info(f"Coordinator shutdown: {succeeded}/{len(results)} succeeded")
        except Exception as e:
            logger.error(f"Error during coordinator shutdown: {e}")

    # 2. Clear model cache to release GPU/MPS memory
    if HAS_MODEL_CACHE:
        try:
            _clear_model_cache()
            logger.info("Model cache cleared")
        except Exception as e:
            logger.warning(f"Error clearing model cache: {e}")

    # 3. Close all database connections (after coordinators to avoid connection errors)
    if HAS_DB_UTILS:
        try:
            _close_db_connections()
            logger.info("Database connections closed")
        except Exception as e:
            logger.warning(f"Error closing database connections: {e}")

    logger.info("RingRift AI Service shutdown complete")


# Create FastAPI app
app = FastAPI(
    title="RingRift AI Service",
    description="AI move selection and evaluation service for RingRift",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware - allows sandbox UI to access replay API
# In production, restrict allow_origins to specific domains
_cors_raw = os.getenv("CORS_ORIGINS", "*")
cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()]
if not cors_origins:
    cors_origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Admin API key for protected endpoints (cache management, etc.)
# Generate a secure default if not set, but warn in production
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY")
if not ADMIN_API_KEY:
    ADMIN_API_KEY = secrets.token_urlsafe(32)
    logger.warning(
        "ADMIN_API_KEY not set - generated ephemeral key. "
        "Set ADMIN_API_KEY env var for persistent admin access."
    )


async def verify_admin_api_key(x_admin_key: str = Header(None, alias="X-Admin-Key")):
    """Dependency to verify admin API key for protected endpoints."""
    if not x_admin_key:
        raise HTTPException(status_code=401, detail="X-Admin-Key header required")
    if not secrets.compare_digest(x_admin_key, ADMIN_API_KEY):
        raise HTTPException(status_code=403, detail="Invalid admin key")
    return True


# Error sanitization for production - prevent stack trace leakage
IS_PRODUCTION = os.getenv("RINGRIFT_ENV", "development").lower() == "production"

# Import sanitize_error_detail from utils to avoid circular import
from app.utils.error_utils import sanitize_error_detail

# AI operation timeout (seconds) - prevents hanging requests
AI_OPERATION_TIMEOUT = float(os.getenv("RINGRIFT_AI_TIMEOUT", "30.0"))


# Mount all modular routers (replay, cluster, training, human-games, online-learning)
include_all_routes(app, verify_admin=verify_admin_api_key)

# AI instances cache
@dataclass
class CachedAIInstance:
    ai: Any
    created_at: float
    last_access: float
    seat: tuple[str, int] | None = None  # game id and player number


AI_INSTANCE_CACHE_ENABLED = os.getenv("RINGRIFT_AI_INSTANCE_CACHE", "1").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
AI_INSTANCE_CACHE_TTL_SEC = int(os.getenv("RINGRIFT_AI_INSTANCE_CACHE_TTL_SEC", "1800"))
AI_INSTANCE_CACHE_MAX = int(os.getenv("RINGRIFT_AI_INSTANCE_CACHE_MAX", "512"))
AI_CACHE_PRUNE_SECONDS = 60.0

_ai_cache_lock = threading.RLock()
ai_instances: dict[str, CachedAIInstance] = {}


def _should_cache_ai(ai_type: AIType, game_state: GameState) -> bool:
    """Return True if this request should reuse a persistent AI instance."""
    if not AI_INSTANCE_CACHE_ENABLED:
        return False
    if ai_type not in (AIType.MINIMAX, AIType.MCTS, AIType.DESCENT, AIType.GUMBEL_MCTS):
        return False
    if getattr(game_state, "game_status", None) != GameStatus.ACTIVE:
        return False
    # Requires stable game id so we do not accidentally share state across games.
    return bool(getattr(game_state, "id", None))


def _ai_cache_key(
    game_state: GameState,
    player_number: int,
    ai_type: AIType,
    config: AIConfig,
) -> str:
    # Key includes config so callers can safely A/B compare profiles
    # without cross-contaminating tree state.
    #
    # gumbel_simulation_budget is intentionally part of the key: C1
    # ensemble (7d692717d) builds a reduced-budget primary alongside the
    # full-budget cached primary and both must coexist. Without this
    # field the reduced-budget primary silently collapses onto the
    # full-budget one and the ensemble runs at full per-model work,
    # defeating the whole point of the budget-halving fix.
    return "|".join(
        [
            str(game_state.id),
            str(getattr(game_state.board_type, "value", game_state.board_type)),
            str(len(game_state.players) if getattr(game_state, "players", None) else 0),
            str(player_number),
            str(ai_type.value),
            str(config.difficulty),
            str(config.think_time or 0),
            str(config.randomness or 0.0),
            str(config.rng_seed if config.rng_seed is not None else ""),
            str(config.heuristic_profile_id or ""),
            str(config.nn_model_id or ""),
            str(bool(config.use_neural_net) if config.use_neural_net is not None else ""),
            str(bool(config.use_incremental_search)),
            str(config.gpu_tree_eval_mode),
            str(bool(config.gumbel_network_tree)),
            str(bool(config.race_scoring)),
            str(config.gumbel_simulation_budget or ""),
            str(config.network_history or ""),
        ]
    )


def _prune_ai_cache(now: float) -> None:
    """Best-effort pruning to bound memory from cached search trees."""
    if not ai_instances:
        return

    # A player that is choosing a move now is left alone.
    idle = {key: entry for key, entry in ai_instances.items() if not _move_capacity.is_active(entry.seat)}
    dropped = [key for key, entry in idle.items() if now - entry.last_access > AI_INSTANCE_CACHE_TTL_SEC]
    overflow = len(ai_instances) - len(dropped) - AI_INSTANCE_CACHE_MAX
    if overflow > 0:
        # Evict least-recently-used entries.
        rest = sorted(idle.keys() - set(dropped), key=lambda key: idle[key].last_access)
        dropped += rest[:overflow]
    for key in dropped:
        release_player(ai_instances.pop(key).ai)
    if dropped:
        AI_INSTANCE_CACHE_SIZE.set(len(ai_instances))


async def _prune_idle_ais(every_seconds: float) -> None:
    """Drop expired players without waiting for the next move request."""
    while True:
        await asyncio.sleep(every_seconds)
        try:
            with _ai_cache_lock:
                before = len(ai_instances)
                _prune_ai_cache(time.time())
                dropped = before - len(ai_instances)
            if dropped:
                logger.info("Dropped %d idle AI players", dropped)
                full_collections.collect_when_quiet()
        except Exception:
            logger.exception("Could not drop idle AI players")


def _get_cached_ai(key: str) -> Any | None:
    now = time.time()
    with _ai_cache_lock:
        _prune_ai_cache(now)
        entry = ai_instances.get(key)
        if entry is None:
            return None
        entry.last_access = now
        AI_INSTANCE_CACHE_SIZE.set(len(ai_instances))
        return entry.ai


def _put_cached_ai(key: str, ai: Any, seat: tuple[str, int] | None = None) -> None:
    now = time.time()
    with _ai_cache_lock:
        _prune_ai_cache(now)
        ai_instances[key] = CachedAIInstance(ai=ai, created_at=now, last_access=now, seat=seat)
        AI_INSTANCE_CACHE_SIZE.set(len(ai_instances))


class MoveRequest(BaseModel):
    """Request model for AI move selection"""
    game_state: WireGameState
    player_number: int = Field(ge=1, description="Player number (1-indexed)")
    difficulty: int = Field(ge=1, le=10, default=5)
    ai_type: AIType | None = None
    seed: int | None = Field(
        None,
        ge=0,
        le=0x7FFFFFFF,
        description="Optional RNG seed for deterministic AI behavior"
    )
    # C2 / issue #80: optional persona selector.  Accepts one of the four
    # named personas registered in app.ai.heuristic_weights:
    #   "balanced" | "aggressive" | "territorial" | "defensive"
    # When present and RINGRIFT_PERSONAS_ENABLED=true on the server, this
    # overrides the ladder's default heuristic_profile_id for tiers that
    # use a heuristic profile (every tier that eventually calls into the
    # heuristic weights — D2 heuristic, D3-D6 minimax/descent, D7-D10
    # MCTS/Gumbel all blend against heuristic). Otherwise the default
    # ladder profile is used unchanged.
    persona_id: str | None = Field(
        None,
        description=(
            "Optional named persona: balanced|aggressive|territorial|defensive. "
            "Maps to heuristic_v1_<persona> profile when personas feature flag is on."
        ),
    )

    turn_steps_ms: Annotated[dict[int, int] | None, BeforeValidator(readable_steps)] = Field(
        None,
        description="turn_steps_ms of the last answer for this game and player, unchanged (app/ai/turn_clock.py)",
    )

    @model_validator(mode="after")
    def validate_player_number(self) -> Self:
        """Ensure player_number is valid for the given game_state."""
        players = getattr(self.game_state, "players", None)
        if not players:
            raise ValueError("game_state.players cannot be empty")
        if self.player_number > len(players):
            raise ValueError(
                f"player_number {self.player_number} exceeds number of players ({len(players)})"
            )
        return self

    @model_validator(mode="after")
    def validate_persona_id(self) -> Self:
        """Reject unknown personas up front so we don't silently pick the
        default. Accepts None (no persona) or one of the 4 registered names."""
        if self.persona_id is None:
            return self
        if self.persona_id not in _ALLOWED_PERSONA_IDS:
            raise ValueError(
                f"persona_id {self.persona_id!r} not in "
                f"{sorted(_ALLOWED_PERSONA_IDS)}"
            )
        return self


# Kept in sync with app.ai.heuristic_weights.HEURISTIC_PROFILES keys. Only the
# four high-level persona names are valid request values; the board-specific
# ids (heuristic_v1_sq8_2p etc.) are server-side implementation detail.
_ALLOWED_PERSONA_IDS = frozenset({
    "balanced",
    "aggressive",
    "territorial",
    "defensive",
})


def _personas_feature_enabled() -> bool:
    """Server-side feature flag for the persona selector.

    Default off so current traffic is untouched. Flip via
    ``RINGRIFT_PERSONAS_ENABLED=true`` once the UI ships.
    """
    return os.environ.get("RINGRIFT_PERSONAS_ENABLED", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _ensemble_feature_enabled() -> bool:
    """Server-side feature flag for move-level ensemble serving (C1).

    Default off — even when on, the ensemble path only triggers at
    difficulty 9/10 AND when extra checkpoints are configured for the
    current (board_type, num_players). Flipping this flag without
    configuring checkpoints is a safe no-op.
    """
    return os.environ.get("RINGRIFT_ENSEMBLE_ENABLED", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _ensemble_extra_checkpoints(
    board_type: Any,
    num_players: int | None,
) -> list[str]:
    """Return additional checkpoint paths to include in the ensemble for
    the given config, or an empty list when none are configured.

    Configured via the ``RINGRIFT_ENSEMBLE_EXTRA_CHECKPOINTS`` env var
    which holds a JSON object of the form::

        {"hex8_2p": ["models/candidate_033.pth", "models/candidate_030.pth"],
         "square8_2p": ["models/backup_canonical.pth"]}

    The key format is ``<board>_<N>p`` mirroring the training config
    keys. Missing key → empty list → ensemble is a no-op and the move
    endpoint falls back to the existing single-model path.

    JSON parse errors are swallowed and logged; ensemble must never
    crash move serving.
    """
    raw = os.environ.get("RINGRIFT_ENSEMBLE_EXTRA_CHECKPOINTS", "").strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning(
            "RINGRIFT_ENSEMBLE_EXTRA_CHECKPOINTS did not parse as JSON: %s",
            exc,
        )
        return []
    if not isinstance(parsed, dict):
        logger.warning(
            "RINGRIFT_ENSEMBLE_EXTRA_CHECKPOINTS must be a JSON object, got %s",
            type(parsed).__name__,
        )
        return []
    board_name = (
        board_type.value if hasattr(board_type, "value") else str(board_type)
    ).lower()
    key = f"{board_name}_{num_players or 2}p"
    entries = parsed.get(key, [])
    if isinstance(entries, str):
        entries = [entries]
    if not isinstance(entries, list):
        logger.warning(
            "RINGRIFT_ENSEMBLE_EXTRA_CHECKPOINTS[%s] must be a list, got %s",
            key, type(entries).__name__,
        )
        return []
    return [str(p) for p in entries if isinstance(p, str) and p]


def _resolve_persona_profile_id(persona_id: str | None) -> str | None:
    """Return the heuristic_v1_<persona> profile id for a requested persona,
    or None when no persona was requested or the flag is off."""
    if not persona_id:
        return None
    if not _personas_feature_enabled():
        return None
    if persona_id not in _ALLOWED_PERSONA_IDS:
        # Should have been caught by the request validator; be defensive.
        return None
    return f"heuristic_v1_{persona_id}"


class MoveResponse(BaseModel):
    """Response model for AI move selection"""
    move: Move | None
    evaluation: float | None  # A missing diagnostic score is not a draw.
    thinking_time_ms: int
    ai_type: str
    difficulty: int
    # Optional model observability fields (backward compatible for TS clients).
    heuristic_profile_id: str | None = None
    use_neural_net: bool | None = None
    nn_model_id: str | None = None
    nn_checkpoint: str | None = None
    nnue_checkpoint: str | None = None
    nnue_forward_passes: int | None = None
    cnn_forward_passes: int | None = None
    cnn_positions: int | None = None
    model_id: str | None = None
    model_sha256: str | None = None
    eval_mode: str | None = None
    simulation_budget: int | None = None
    device: str | None = None
    search_stats_summary: dict[str, Any] | None = None
    # Architecture version of the neural network that actually served the
    # move (e.g. "v2.0.0", "v4.0.0", "v5-heavy"). "none" when no NN was
    # active (random/heuristic/minimax-without-NNUE or silent fallback).
    # Mirrored as X-RingRift-Model-Version response header.
    nn_model_version: str | None = None
    # Why the requested neural engine did not serve this move (for example
    # "requested_neural_net_unavailable"); null when it did. Previously only
    # logged, so clients could not tell players they got a weaker engine.
    fallback_reason: str | None = None
    # File name of the optional move-ordering network this player looked for and
    # could not use. The move is still this level's own; null when it was loaded
    # or not wanted.
    optional_network_missing: str | None = None
    # At a level with a limit for the whole turn: what its steps have used. Send it with the next request.
    turn_steps_ms: dict[int, int] | None = None
    # C2: echoes the persona that actually served this move, or null when
    # no persona was requested / the personas feature flag is off.
    persona_id: str | None = None
    # C1: set when a move-level ensemble vote produced this move. Carries
    # the number of constituents and how many agreed on the chosen move
    # so dashboards can track "high agreement" vs "low agreement" periods
    # as a quality signal.
    ensemble_size: int | None = None
    ensemble_agreement: int | None = None
    # Primary first. Simulation budget, stats and evaluation refer to that voter.
    ensemble_model_sha256: list[str] | None = None


def _is_count(value: Any) -> bool:
    # Counts travel as JSON numbers to the JavaScript client.
    return type(value) in (int, float) and 0 <= value <= 2**53 - 1 and int(value) == value


def _summarize_search_stats(stats: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return compact scalar search stats suitable for API telemetry."""
    if not isinstance(stats, dict):
        return None

    summary: dict[str, Any] = {}
    for key in (
        "total_simulations",
        "effective_budget",
        "nodes_explored",
        "inference_calls",
        "inference_positions",
        "legal_policy_mass",
        "ordinary_policy_mass",
        "search_depth",
        "uncertainty",
        "root_value",
    ):
        value = stats.get(key)
        if key in {"total_simulations", "effective_budget", "nodes_explored", "inference_calls", "inference_positions"}:
            if _is_count(value):
                summary[key] = int(value)
        elif type(value) in (int, float) and abs(value) <= 2**53 - 1 and math.isfinite(value):
            summary[key] = value

    if stats.get("prior_source") in (
        "network", "low_mass", "unencoded", "heuristic", "uniform",
        "policy_shape_mismatch", "neural_inference_failed",
    ):
        summary["prior_source"] = stats["prior_source"]
    if stats.get("search_mode") in ("reply", "tree", "forced", "legacy", "incremental"):
        summary["search_mode"] = stats["search_mode"]
    visit_counts = stats.get("visit_counts")
    if isinstance(visit_counts, dict) and visit_counts:
        # Dropping individual corrupt rows would overstate action coverage.
        values = list(visit_counts.values())
        if all(map(_is_count, values)) and _is_count(sum(values)):
            summary["visit_count_total"] = int(sum(values))
            summary["max_visit_count"] = int(max(values))
            summary["legal_actions"] = len(values)
            summary["visited_actions"] = sum(v > 0 for v in values)

    return summary or None


def _extract_model_version(ai: Any) -> str | None:
    """Best-effort extraction of the served model's architecture version.

    Walks ``ai.neural_net.model`` looking for the ``ARCHITECTURE_VERSION``
    class attribute (set on every registered RingRiftCNN_vN). Falls back to
    ``app.training.model_versioning.get_model_version`` which handles the
    full registry. Returns ``None`` when no neural net is active for this
    AI (random/heuristic/minimax-without-NNUE).

    Designed to be robust: never raises, never slows down move selection.
    """
    try:
        neural_net = getattr(ai, "neural_net", None)
        if neural_net is None:
            return None
        model = getattr(neural_net, "model", None)
        if model is None:
            return None
        try:
            version = getattr(model, "ARCHITECTURE_VERSION", None)
        except Exception:  # noqa: BLE001 — never raise from telemetry
            version = None
        if isinstance(version, str) and version:
            return version
        # Fall back to the versioning registry for classes that did not
        # declare ARCHITECTURE_VERSION directly.  The registry call itself
        # can raise for exotic model shapes; swallow everything so telemetry
        # never breaks move selection.
        try:
            from app.training.model_versioning import get_model_version
            registry_version = get_model_version(model)
            if isinstance(registry_version, str) and registry_version:
                return registry_version
            return None
        except Exception:  # noqa: BLE001 — never raise from telemetry
            return None
    except Exception:  # noqa: BLE001 — outermost guard, same contract
        return None


def _infer_ai_device(ai: Any) -> str | None:
    """Best-effort compute device label for AI move telemetry."""
    gpu_tree = getattr(ai, "_gpu_gumbel_mcts", None)
    gpu_tree_config = getattr(gpu_tree, "config", None) if gpu_tree is not None else None
    for candidate in (
        getattr(gpu_tree_config, "device", None) if gpu_tree_config is not None else None,
        getattr(gpu_tree, "device", None) if gpu_tree is not None else None,
        getattr(ai, "_gpu_device", None),
        getattr(ai, "device", None),
    ):
        if candidate is not None:
            return str(candidate)

    neural_net = getattr(ai, "neural_net", None)
    neural_device = getattr(neural_net, "device", None) if neural_net is not None else None
    if neural_device is not None:
        return str(neural_device)

    return None


class BatchMoveRequest(BaseModel):
    """Request model for batch AI move selection (multiple games at once)"""
    game_states: list[GameState] = Field(
        ...,
        description="List of game states to get moves for (1-64 games)"
    )
    player_numbers: list[int] = Field(
        ...,
        description="Player number for each game state (1-indexed)"
    )
    difficulty: int = Field(
        ge=1, le=10, default=8, description="Compatibility field. This route does not use the ladder."
    )
    mode: str = Field(
        default="batch",
        description="Heuristic batch search via the move-only or tensor interface"
    )
    device: str = Field(
        default="auto",
        description="Device: auto, cpu, or cuda"
    )
    simulation_budget: int = Field(
        ge=10,
        le=1000,
        default=64,
        description="Simulation budget per move"
    )

    @field_validator("game_states")
    @classmethod
    def validate_game_states_length(cls, v: list[GameState]) -> list[GameState]:
        if len(v) < 1:
            raise ValueError("game_states must have at least 1 item")
        if len(v) > 64:
            raise ValueError("game_states cannot exceed 64 items")
        return v

    @model_validator(mode="after")
    def validate_lengths(self) -> Self:
        """Ensure game_states and player_numbers have matching lengths."""
        if len(self.game_states) != len(self.player_numbers):
            raise ValueError(
                f"game_states ({len(self.game_states)}) and player_numbers "
                f"({len(self.player_numbers)}) must have the same length"
            )
        for i, (state, seat) in enumerate(zip(self.game_states, self.player_numbers, strict=True)):
            if not 1 <= seat <= len(state.players) or seat != state.current_player:
                raise ValueError(f"player_numbers[{i}] must identify the current seat")
        return self


class BatchMoveItem(BaseModel):
    """Single move result in batch response"""
    move: Move | None
    evaluation: float
    game_index: int


class BatchMoveResponse(BaseModel):
    """Response model for batch AI move selection"""
    moves: list[BatchMoveItem]
    total_thinking_time_ms: int
    games_processed: int
    mode: str
    throughput_games_per_sec: float
    device: str
    eval_mode: str
    difficulty_applied: bool
    evaluation_available: bool


class EvaluationRequest(BaseModel):
    """Request model for position evaluation"""
    game_state: WireGameState
    player_number: int = Field(ge=1, description="Player number (1-indexed)")

    @model_validator(mode="after")
    def validate_player_number(self) -> Self:
        """Ensure player_number is valid for the given game_state."""
        players = getattr(self.game_state, "players", None)
        if not players:
            raise ValueError("game_state.players cannot be empty")
        if self.player_number > len(players):
            raise ValueError(
                f"player_number {self.player_number} exceeds number of players ({len(players)})"
            )
        return self


class EvaluationResponse(BaseModel):
    """Response model for position evaluation"""
    score: float
    breakdown: dict[str, float]


class PositionEvaluationByPlayer(BaseModel):
    """Per-player evaluation summary for analysis mode."""

    totalEval: float
    territoryEval: float = 0.0
    ringEval: float = 0.0
    winProbability: float | None = None


class PositionEvaluationRequest(BaseModel):
    """Request model for multi-player position evaluation."""

    game_state: WireGameState
    # Kept for old clients. The response always identifies the evaluator that ran.
    engine_profile: str | None = None
    # Optional explicit RNG seed for deterministic evaluations.
    random_seed: int | None = None


class PositionEvaluationResponse(BaseModel):
    """Response model for multi-player position evaluation.

    Suitable for streaming over analysis and spectator channels.
    """

    engine_profile: str
    board_type: str
    game_id: str
    move_number: int
    per_player: dict[int, PositionEvaluationByPlayer]
    evaluation_scale: str
    generated_at: str


class RulesEvalRequest(BaseModel):
    """Request model for rules-engine evaluation (parity/shadow mode)."""
    game_state: WireGameState
    move: Move


class RulesEvalResponse(BaseModel):
    """Response model for rules-engine evaluation."""
    valid: bool
    validation_error: str | None = None
    next_state: GameState | None = None
    state_hash: str | None = None
    s_invariant: int | None = None
    game_status: GameStatus | None = None


def _derive_non_ssot_seed(request: MoveRequest) -> int:
    """
    Derive a deterministic but non-SSOT RNG seed for /ai/move when neither
    the explicit ``seed`` nor ``game_state.rng_seed`` is provided.

    This is used only for ad-hoc or training/diagnostic callers that invoke
    the AI service without threading through the canonical game seed from
    the TypeScript hosts. Production gameplay traffic should always supply
    either ``seed`` or ``game_state.rng_seed``.
    """
    base = (request.difficulty * 1_000_003) ^ (request.player_number * 97_911)
    return int(base & 0x7FFFFFFF)


def _per_move_seed(seed: int, game_state: GameState, player_number: int) -> int:
    """Deterministic seed for one move: the game seed mixed with ply and player."""
    ply = len(getattr(game_state, "move_history", None) or [])
    mixed = zlib.crc32(f"{int(seed)}:{ply}:{int(player_number)}".encode())
    return mixed & 0x7FFFFFFF


def _select_effective_seed(request: MoveRequest) -> tuple[int, str]:
    """
    Compute the effective RNG seed and its provenance for an /ai/move call.

    Priority:
      1. request.seed (explicit override from caller)
      2. request.game_state.rng_seed (engine-provided game seed)
      3. Derived non-SSOT fallback (_derive_non_ssot_seed).

    Returns:
        A tuple of (seed, source), where source is one of:
        "explicit", "game_state", or "derived".
    """
    if request.seed is not None:
        return int(request.seed), "explicit"

    rng_seed = getattr(request.game_state, "rng_seed", None)
    if rng_seed is not None:
        return int(rng_seed), "game_state"

    return _derive_non_ssot_seed(request), "derived"


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "RingRift AI Service",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/health")
async def health_check():
    """Health check with component status for container orchestration.

    Returns 200 if healthy, 503 if degraded/unhealthy. Without the compiled turn
    search the service still plays, so that is reported but doesn't change the status.
    """
    from fastapi.responses import JSONResponse
    from app.distributed.health_registry import health_endpoint_handler

    result = {**health_endpoint_handler(), "compiled_turn_search": fast_turn_search.status()}
    status_code = 200 if result["status"] == "healthy" else 503
    return JSONResponse(content=result, status_code=status_code)


@app.get("/ready")
async def readiness_check():
    """Kubernetes readiness probe - is service ready to handle requests?

    Returns 200 if ready, 503 if not ready.
    """
    from fastapi.responses import JSONResponse
    from app.distributed.health_registry import readiness_check as check_ready

    is_ready = check_ready()
    return JSONResponse(
        content={"ready": is_ready},
        status_code=200 if is_ready else 503,
    )


@app.get("/live")
async def liveness_check():
    """Kubernetes liveness probe - is process alive?

    Always returns 200 if the process is running.
    """
    from app.distributed.health_registry import liveness_check as check_live

    return {"live": check_live()}


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint for local/dev observability.

    This exposes the default Prometheus text exposition format so that
    `ai-service` can be scraped by a Prometheus-compatible collector. In
    production this can be wired into a full metrics stack; in local/dev it
    is primarily useful for ad-hoc debugging.
    """
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)


@app.get("/admin/health/coordinators")
async def admin_health_coordinators(
    _: bool = Depends(verify_admin_api_key),
) -> dict[str, Any]:
    """Get health status of all coordinator managers.

    Requires X-Admin-Key header for authentication.

    Returns detailed status of:
    - RecoveryManager: Node/job recovery tracking
    - BandwidthManager: Transfer bandwidth allocation
    - SyncCoordinator: Data synchronization across cluster
    """
    try:
        from app.metrics.coordinator import collect_all_coordinator_metrics_sync

        metrics = collect_all_coordinator_metrics_sync()
        coordinators = metrics.get("coordinators", {})

        # Build detailed response
        status_summary = {}
        all_healthy = True

        for name, stats in coordinators.items():
            coord_status = stats.get("status", "unknown")
            is_healthy = coord_status in ("ready", "running")
            if not is_healthy:
                all_healthy = False

            status_summary[name] = {
                "status": coord_status,
                "healthy": is_healthy,
                "uptime_seconds": stats.get("uptime_seconds", 0),
                "details": {k: v for k, v in stats.items() if k not in ("status", "uptime_seconds")},
            }

        return {
            "healthy": all_healthy,
            "coordinator_count": len(coordinators),
            "coordinators": status_summary,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    except ImportError:
        return {
            "healthy": True,
            "coordinator_count": 0,
            "coordinators": {},
            "message": "Coordinator metrics module not available",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.error(f"Failed to collect coordinator health: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to collect coordinator health: {e}" if not IS_PRODUCTION else "Internal error",
        )


@app.get("/admin/health/full")
async def admin_health_full(
    _: bool = Depends(verify_admin_api_key),
) -> dict[str, Any]:
    """Get comprehensive health check of all pipeline components.

    Requires X-Admin-Key header for authentication.

    Includes:
    - Data sync status
    - Training status
    - Evaluation status
    - Coordinator status
    - Coordinator managers status
    - System resources
    """
    try:
        from app.distributed.health_checks import get_health_summary

        summary = get_health_summary()

        return {
            "healthy": summary.healthy,
            "timestamp": summary.timestamp,
            "components": {
                c.name: {
                    "status": c.status,
                    "healthy": c.healthy,
                    "message": c.message,
                    "details": c.details,
                }
                for c in summary.components
            },
            "issues": summary.issues,
            "warnings": summary.warnings,
        }
    except Exception as e:
        logger.error(f"Failed to get health summary: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get health summary: {e}" if not IS_PRODUCTION else "Internal error",
        )


@app.get("/admin/sync/status")
async def admin_sync_status(
    _: bool = Depends(verify_admin_api_key),
) -> dict[str, Any]:
    """Get comprehensive data synchronization status.

    Requires X-Admin-Key header for authentication.

    Returns:
    - Storage provider info (NFS, ephemeral, local)
    - Available transports (aria2, SSH, P2P, gossip)
    - Recent sync statistics
    - Gossip daemon status (if enabled)
    - Circuit breaker states
    """
    try:
        from app.distributed.sync_coordinator import SyncCoordinator

        coordinator = SyncCoordinator.get_instance()
        status = coordinator.get_status()

        return {
            "status": "ok",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sync": status,
        }
    except ImportError as e:
        return {
            "status": "unavailable",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error": f"SyncCoordinator not available: {e}",
        }
    except Exception as e:
        logger.error(f"Failed to get sync status: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get sync status: {e}" if not IS_PRODUCTION else "Internal error",
        )


@app.post("/admin/sync/trigger")
async def admin_sync_trigger(
    _: bool = Depends(verify_admin_api_key),
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Manually trigger a data sync operation.

    Requires X-Admin-Key header for authentication.

    Args:
        categories: List of categories to sync ("games", "training", "models")
                   If None, syncs all categories.

    Returns:
        Sync operation results with files synced per category
    """
    try:
        from app.distributed.sync_coordinator import SyncCategory, SyncCoordinator

        coordinator = SyncCoordinator.get_instance()

        # Map string categories to enum
        if categories is None:
            cats = [SyncCategory.GAMES, SyncCategory.TRAINING, SyncCategory.MODELS]
        else:
            cat_map = {
                "games": SyncCategory.GAMES,
                "training": SyncCategory.TRAINING,
                "training_data": SyncCategory.TRAINING,
                "models": SyncCategory.MODELS,
            }
            cats = [cat_map[c] for c in categories if c in cat_map]

        # Run full sync
        stats = await coordinator.full_cluster_sync(categories=cats)

        return {
            "status": "ok",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "results": {
                cat: {
                    "files_synced": s.files_synced,
                    "bytes_transferred": s.bytes_transferred,
                    "transport_used": s.transport_used,
                    "duration_seconds": s.duration_seconds,
                }
                for cat, s in stats.categories.items()
            },
            "total_files": stats.total_files_synced,
            "total_bytes": stats.total_bytes_transferred,
        }
    except ImportError as e:
        return {
            "status": "unavailable",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error": f"SyncCoordinator not available: {e}",
        }
    except Exception as e:
        logger.error(f"Failed to trigger sync: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to trigger sync: {e}" if not IS_PRODUCTION else "Internal error",
        )


@app.post("/admin/sync/data-server/start")
async def admin_start_data_server(
    _: bool = Depends(verify_admin_api_key),
    port: int = 8766,
) -> dict[str, Any]:
    """Start the aria2 data server for serving files to other nodes.

    Requires X-Admin-Key header for authentication.

    Args:
        port: Port to serve on (default: 8766)

    Returns:
        Server status
    """
    try:
        from app.distributed.sync_coordinator import SyncCoordinator

        coordinator = SyncCoordinator.get_instance()
        success = await coordinator.start_data_server(port=port)

        return {
            "status": "started" if success else "failed",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "port": port if success else None,
        }
    except ImportError as e:
        return {
            "status": "unavailable",
            "error": f"SyncCoordinator not available: {e}",
        }
    except Exception as e:
        logger.error(f"Failed to start data server: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to start data server: {e}" if not IS_PRODUCTION else "Internal error",
        )


@app.post("/admin/sync/data-server/stop")
async def admin_stop_data_server(
    _: bool = Depends(verify_admin_api_key),
) -> dict[str, Any]:
    """Stop the aria2 data server.

    Requires X-Admin-Key header for authentication.
    """
    try:
        from app.distributed.sync_coordinator import SyncCoordinator

        coordinator = SyncCoordinator.get_instance()
        await coordinator.stop_data_server()

        return {
            "status": "stopped",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except ImportError as e:
        return {
            "status": "unavailable",
            "error": f"SyncCoordinator not available: {e}",
        }
    except Exception as e:
        logger.error(f"Failed to stop data server: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to stop data server: {e}" if not IS_PRODUCTION else "Internal error",
        )


@app.get("/admin/velocity")
async def admin_velocity_dashboard(
    _: bool = Depends(verify_admin_api_key),
) -> dict[str, Any]:
    """Get Elo velocity dashboard for all configurations.

    Requires X-Admin-Key header for authentication.

    Returns velocity (Elo points/day) and ETA to 2000 Elo for each config.
    """
    import sqlite3
    from pathlib import Path

    TARGET_ELO = 2000.0

    # Find Elo database
    candidates = [
        Path(__file__).parent.parent / "data" / "unified_elo.db",
        Path("/lambda/nfs/RingRift/elo/unified_elo.db"),
    ]
    db_path = next((c for c in candidates if c.exists()), None)

    if not db_path:
        return {"error": "Elo database not found", "configs": []}

    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        # Get best Elo per config with history for velocity calculation
        cursor.execute("""
            SELECT board_type, num_players, MAX(rating) as best_elo,
                   participant_id, games_played
            FROM elo_ratings
            WHERE archived_at IS NULL
            GROUP BY board_type, num_players
        """)
        rows = cursor.fetchall()
        conn.close()

        configs = []
        for board_type, num_players, best_elo, model_id, games in rows:
            gap = max(0, TARGET_ELO - best_elo)
            # Velocity would need historical data - for now show current state
            configs.append({
                "config": f"{board_type}_{num_players}p",
                "current_elo": round(best_elo, 1),
                "target_elo": TARGET_ELO,
                "gap": round(gap, 1),
                "games_played": games or 0,
                "best_model": model_id,
                "target_met": best_elo >= TARGET_ELO,
            })

        # Sort by gap (smallest first - closest to target)
        configs.sort(key=lambda x: x["gap"])

        met_count = sum(1 for c in configs if c["target_met"])

        return {
            "target_elo": TARGET_ELO,
            "total_configs": len(configs),
            "configs_met": met_count,
            "configs_unmet": len(configs) - met_count,
            "configs": configs,
        }
    except Exception as e:
        logger.error(f"Failed to get velocity dashboard: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get velocity data: {e}" if not IS_PRODUCTION else "Internal error",
        )


_move_capacity = MoveCapacity(int(os.getenv("AI_MAX_CONCURRENT_REQUESTS", "16")))
_turn_clock = TurnClock()
WHOLE_TURN = "whole_turn"  # the name in replies and metrics; not an AIType, so no request can ask for it


def _selection_timeout(think_time_ms: int) -> float:
    return max(AI_OPERATION_TIMEOUT, think_time_ms / 1000 + 5)


_MoveResult = TypeVar("_MoveResult")


async def _while_connected(connection: Request, operation: Coroutine[Any, Any, _MoveResult]) -> _MoveResult:
    """The request body has already been consumed by FastAPI.

    An ASGI disconnect does not itself cancel a running route. Cancel the
    move coroutine so MoveSlot signals the worker. Only the worker's actual
    exit can free its seat. Drain both tasks even on server shutdown.
    """
    async def disconnected() -> None:
        while True:
            event = await connection.receive()
            if event["type"] == "http.disconnect":
                return

    search = asyncio.create_task(operation)
    watcher = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait((search, watcher), return_when=asyncio.FIRST_COMPLETED)
        if search in done:
            return search.result()
        watcher.result()
        raise HTTPException(status_code=499, detail="client_disconnected")
    except asyncio.CancelledError:
        # Only a stopping server cancels a route: see --timeout-graceful-shutdown
        # in the Dockerfile.
        raise HTTPException(
            status_code=503, detail="ai_service_stopping", headers={"Connection": "close"}
        ) from None
    finally:
        for task in (watcher, search):
            if not task.done():
                task.cancel()
        await asyncio.gather(watcher, search, return_exceptions=True)


@app.post("/ai/move", response_model=MoveResponse, name="get_ai_move")
async def _serve_move(request: MoveRequest, response: Response, connection: Request):
    """Admit one move search per game and seat until the worker exits."""
    return await _while_connected(connection, get_ai_move(request, response))


async def get_ai_move(request: MoveRequest, response: Response):
    """Admit a single search for this game and seat, including late workers."""
    try:
        slot = _move_capacity.reserve(request.game_state.id, request.player_number)
    except MoveBusy as exc:
        raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "1"}) from exc
    reusable = False
    try:
        with observe_search() as evidence:
            result = await _get_ai_move(request, response, evidence, slot)
            scored = result.evaluation is not None or evidence.no_search is not None
            reusable = result.fallback_reason is None and scored
            return result
    finally:
        try:
            if not reusable:
                # A cancelled or degraded instance can carry an incomplete tree
                # or a detached network. Let the next retry load a clean instance.
                with _ai_cache_lock:
                    for key in slot.cache_keys:
                        ai_instances.pop(key, None)
                    AI_INSTANCE_CACHE_SIZE.set(len(ai_instances))
        finally:
            slot.close()


async def _move_ai(
    request: MoveRequest, slot: MoveSlot, ai_type: AIType, config: AIConfig, digest: str | None,
) -> Any:
    """Bind every reusable tree, including optional voters, to the exact bytes."""
    key = None
    ai = None
    if _should_cache_ai(ai_type, request.game_state):
        key = _ai_cache_key(request.game_state, request.player_number, ai_type, config) + f"|{digest}"
        slot.cache_keys.add(key)
        ai = _get_cached_ai(key)
        AI_INSTANCE_CACHE_LOOKUPS.labels(ai_type.value, "miss" if ai is None else "hit").inc()
    if ai is None:
        ai = await slot.run(
            _create_ai_for_request, ai_type, request.player_number, config,
            board_type=request.game_state.board_type,
        )
        if key is not None:
            _put_cached_ai(key, ai, (request.game_state.id, request.player_number))
    # A failed or degraded request evicts its tree. Give the next decision
    # the same per-ply stream whether it hits that cache or starts cold.
    # Reseed in place so search helpers keep the same generator reference.
    rng = getattr(ai, "rng", None)
    if key is not None and config.rng_seed is not None and isinstance(rng, random.Random):
        rng.seed(_per_move_seed(config.rng_seed, request.game_state, request.player_number))
    return ai


def _vote_artifacts(primary: Path, digest: str, extras: list[str]) -> list[tuple[Path, str]]:
    """The optional vote requires distinct, available and permitted weights."""
    artifacts = [(primary, digest)]
    seen = {digest}
    for name in extras:
        alias = Path(name)
        sha = checkpoint_digest(alias)
        if not sha or sha in seen or sha in QUARANTINED or not checksum_matches(alias, sha):
            logger.warning("Skipping duplicate or unverified ensemble checkpoint %s", alias.name)
            continue
        seen.add(sha)
        artifacts.append((alias, sha))
    return artifacts


def _voters_verified(voters: list[Any], artifacts: list[tuple[Path, str]]) -> bool:
    for ai, (alias, digest) in zip(voters, artifacts, strict=True):
        backend = getattr(ai, "neural_net", None)
        path = getattr(backend, "loaded_checkpoint_path", None)
        if (
            not path
            or getattr(backend, "loaded_checkpoint_sha256", None) != digest
            or checkpoint_digest(alias) != digest
            or not checksum_matches(alias, digest)
            or Path(path).resolve() != alias.resolve()
        ):
            return False
    return True


async def _prepare_vote(
    request: MoveRequest, slot: MoveSlot, ai_type: AIType, config: AIConfig,
    artifacts: list[tuple[Path, str]], budget: int | None,
) -> list[Any]:
    """Only split the normal move budget if the complete group can vote."""
    voters = []
    try:
        for alias, sha in artifacts:
            updates: dict[str, Any] = {"nn_model_id": str(alias.resolve(strict=True))}
            if budget is not None:
                updates["gumbel_simulation_budget"] = max(1, budget // len(artifacts))
            voters.append(await _move_ai(request, slot, ai_type, config.model_copy(update=updates), sha))
        if await slot.run(_voters_verified, voters, artifacts):
            return voters
    except Exception:
        logger.warning("Optional ensemble construction failed", exc_info=True)
    # No vote started. Discard incomplete trees and use the original advertised
    # tier, with the full budget, exactly as when no extras are configured.
    with _ai_cache_lock:
        for key in slot.cache_keys:
            ai_instances.pop(key, None)
        AI_INSTANCE_CACHE_SIZE.set(len(ai_instances))
    return []


async def _whole_turn_move(
    request: MoveRequest, response: Response, slot: MoveSlot, tier: LadderTierConfig, seed: int,
) -> MoveResponse | None:
    """The whole-turn player's next step, or None: then the level plays as it does without that player.

    It thinks once a turn and keeps its plan for the later steps in the AI cache.
    """
    from .ai.bot_program import (
        BOARDS as WHOLE_TURN_BOARDS,
        bot_player,
    )
    from .ai.turn_race import TurnRaceAI

    state, player, level = request.game_state, request.player_number, request.difficulty
    think_ms, net = tier.whole_turn_ms, tier.whole_turn_net
    if state.game_status != GameStatus.ACTIVE or state.current_player != player:
        return None
    started = time.time()
    # Without the seed: a step finds its turn's plan by the position, whatever seed it comes with.
    key = f"{state.id}|{state.board_type.value}|{player}|{level}|whole_turn|{think_ms}"
    ai = _get_cached_ai(key) if AI_INSTANCE_CACHE_ENABLED and state.id else None
    if ai is None:
        config = AIConfig(difficulty=level, think_time=think_ms, randomness=0.0, num_players=2)
        if not tier.whole_turn_bot:
            ai = TurnRaceAI(player, config, style=tier.whole_turn_style,
                            net={state.board.type: MODELS_DIR / net} if net else None)
        elif state.board.type in WHOLE_TURN_BOARDS:
            ai = bot_player(tier.whole_turn_bot, player, config, state)
        else:
            return None
        if AI_INSTANCE_CACHE_ENABLED and state.id:
            _put_cached_ai(key, ai, (state.id, player))
    slot.cache_keys.add(key)
    ai.rng.seed(_per_move_seed(seed, state, player))
    try:
        with selection_deadline(think_ms):
            move = await asyncio.wait_for(slot.run(ai.covered_move, state), timeout=_selection_timeout(think_ms))
        if move is None or not await slot.run(_valid_ai_move, state, player, move):
            logger.warning("Level %d plays without the whole-turn player in game %s", level, state.id)
            return None
        evaluation = await slot.run(ai.evaluate_position, state)
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="whole-turn move selection timed out") from exc
    except Exception:
        logger.exception("The whole-turn player failed; level %d plays without it", level)
        return None

    seconds = time.time() - started
    AI_MOVE_REQUESTS.labels(WHOLE_TURN, str(level), "success").inc()
    AI_MOVE_LATENCY.labels(WHOLE_TURN, str(level)).observe(seconds)
    judged = bool(ai.thoughts and ai.thoughts[-1].get("rated"))  # by the network, in this turn's search
    response.headers["X-RingRift-Model-Version"] = net if judged else "none"
    logger.info("AI move: type=%s, search=%s, net=%s, difficulty=%d, time=%dms, eval=%s", WHOLE_TURN,
                tier.whole_turn_bot or tier.whole_turn_style, net if judged else None, level, seconds * 1000, evaluation)
    return MoveResponse(
        move=move, evaluation=evaluation, thinking_time_ms=int(seconds * 1000), ai_type=WHOLE_TURN,
        difficulty=level, use_neural_net=judged, model_id=net if judged else None,
    )


def _valid_ai_move(state: GameState, player: int, move: Move | None) -> bool:
    """Use the same complete decision identity for serving and opening probes."""
    from .ai.mcts_tree import _move_key
    from .rules.default_engine import DefaultRulesEngine

    if state.game_status != GameStatus.ACTIVE:
        return move is None
    if move is None:
        # The API also supports querying an inactive seat for analysis.
        return player != state.current_player
    if move.player != player:
        return False
    key = _move_key(move)
    return any(key == _move_key(legal) for legal in DefaultRulesEngine().get_valid_moves(state, player))


async def _get_ai_move(
    request: MoveRequest, response: Response, evidence: SearchEvidence, slot: MoveSlot,
):
    """
    Get AI-selected move for current game state.

    Args:
        request: MoveRequest containing game state and AI configuration.

    Returns:
        MoveResponse with selected move and evaluation.
    """
    start_time = time.time()

    # Select AI type and canonical difficulty profile based on difficulty
    # if not explicitly specified on the request. This keeps the Python
    # service, TypeScript backend, and client-facing difficulty ladder
    # aligned. Where a board-aware LadderTierConfig exists for the current
    # (difficulty, board_type, num_players) triple, its settings take
    # precedence so that live play and tier evaluation share the same
    # canonical ladder.
    profile = _get_difficulty_profile(request.difficulty)

    ladder_config: LadderTierConfig | None = None
    try:
        board_type = getattr(request.game_state, "board_type", None)
        players = getattr(request.game_state, "players", None)
        num_players = len(players) if players is not None else None
        if board_type is not None and num_players:
            ladder_config = get_ladder_tier_config(request.difficulty, board_type, num_players)
    except (ValueError, KeyError, AttributeError, TypeError):
        ladder_config = None
    # A named search or persona keeps the judgement it asks for.
    if ladder_config is not None and request.ai_type is None and _resolve_persona_profile_id(request.persona_id) is None:
        ladder_config = points_level(ladder_config, request.game_state)

    base_ai_type = (
        ladder_config.ai_type
        if ladder_config is not None
        else profile["ai_type"]
    )
    ai_type = request.ai_type or base_ai_type
    if not _plays_as_named(ai_type):
        # 422, not 503: the service is healthy and asking again cannot help.
        raise HTTPException(status_code=422, detail="ai_type_unavailable")
    labels_ai_type, labels_difficulty = observe_ai_move_start(
        ai_type.value,
        request.difficulty,
    )

    # Compute effective_seed according to the TS-aligned contract:
    #   1. request.seed (explicit override)
    #   2. game_state.rng_seed (engine-provided)
    #   3. derived non-SSOT fallback for ad-hoc callers.
    effective_seed, seed_source = _select_effective_seed(request)
    # Heuristic and random AIs are rebuilt on every move. With the game seed
    # alone, their first random draw was the same on every move, so a game
    # played either all random moves or none (35% of level-2 seeds were
    # all-random). Mix the move number and player in for those AIs; cached
    # search AIs keep the game seed in their cache key and mix the ply
    # and seat into the decision stream in _move_ai on hits and misses.
    game_seed = effective_seed
    if not _should_cache_ai(ai_type, request.game_state):
        effective_seed = _per_move_seed(effective_seed, request.game_state, request.player_number)

    try:
        if ladder_config is not None and ladder_config.whole_turn_ms and request.ai_type is None:
            reply = await _whole_turn_move(request, response, slot, ladder_config, game_seed)
            if reply is not None:
                return reply

        wants_network = ladder_config.use_neural_net if ladder_config is not None else (
            _generic_profile_use_neural_net(profile, ai_type, num_players)
        )
        use_neural_net = wants_network and not hand_judgement_is_better(request.game_state, ai_type)

        heuristic_profile_id: str | None = None
        nn_model_id: str | None = None

        if ladder_config is not None and ladder_config.heuristic_profile_id:
            heuristic_profile_id = ladder_config.heuristic_profile_id
        elif ai_type == AIType.HEURISTIC:
            heuristic_profile_id = profile.get("profile_id")

        # C2 persona override: when the request carries persona_id and the
        # server has personas enabled, swap the ladder's default heuristic
        # profile for heuristic_v1_<persona>. The 4 personas each change
        # weight deltas on 51 heuristic features (see app.ai.heuristic_weights)
        # — same AI type, same think time, distinguishably different play.
        persona_profile_id = _resolve_persona_profile_id(request.persona_id)
        persona_applied = False
        if persona_profile_id is not None:
            heuristic_profile_id = persona_profile_id
            persona_applied = True

        if use_neural_net and ladder_config is not None and ladder_config.model_id:
            nn_model_id = ladder_config.model_id

        if ai_type not in (
            AIType.MINIMAX,
            AIType.MCTS,
            AIType.DESCENT,
            AIType.GUMBEL_MCTS,
            AIType.NEURAL_DEMO,
        ):
            # Defensive: ignore model ids for non-neural engines.
            nn_model_id = None
            use_neural_net = False

        if seed_source == "derived":
            # Mark non-SSOT / non-parity-critical paths explicitly so they
            # are not confused with fully seed-threaded production traffic.
            logger.debug(
                "Using derived non-SSOT RNG seed for /ai/move",
                extra={
                    "player_number": request.player_number,
                    "difficulty": request.difficulty,
                },
            )

        randomness = (
            ladder_config.randomness
            if ladder_config is not None
            else profile["randomness"]
        )
        think_time_ms = (
            ladder_config.think_time_ms
            if ladder_config is not None
            else profile["think_time_ms"]
        )

        # Resolve readiness and live search against the same artifact.
        artifact = None
        digest = None
        if use_neural_net and ladder_config and ai_type == base_ai_type:
            artifact = serving_path(Path(__file__).resolve().parent.parent / "models", ladder_config)
            digest = await asyncio.to_thread(checkpoint_digest, artifact) if artifact else None
            if digest in QUARANTINED:
                raise HTTPException(status_code=503, detail="quarantined_checkpoint")
            if digest and not await asyncio.to_thread(checksum_matches, artifact, digest):
                raise HTTPException(status_code=503, detail="checkpoint_checksum_mismatch")
            if digest and ai_type != AIType.MINIMAX:
                nn_model_id = str(artifact.resolve())

        # Enable GPU tree acceleration for Gumbel MCTS
        use_gpu_tree = ai_type == AIType.GUMBEL_MCTS

        # Map think_time_ms to Gumbel simulation budget and eval mode.
        # D10 uses full neural leaf evaluation by default; lower tiers keep
        # hybrid rollouts for latency. The env var is a production rollback knob.
        gumbel_budget: int | None = None
        gumbel_network_tree = bool(
            ai_type == AIType.GUMBEL_MCTS
            and ladder_config is not None
            and ladder_config.gumbel_network_tree
        )
        eval_mode_override = os.getenv("RINGRIFT_GUMBEL_TREE_EVAL_MODE", "").strip().lower()
        eval_mode = eval_mode_override or "hybrid"
        if ai_type == AIType.GUMBEL_MCTS:
            if think_time_ms <= 5000:
                gumbel_budget = 64
            elif think_time_ms <= 10000:
                gumbel_budget = 128
            elif think_time_ms <= 20000:
                gumbel_budget = 200
            else:
                gumbel_budget = 400
            if not eval_mode_override and (
                request.difficulty >= 10 or gumbel_network_tree
            ):
                eval_mode = "nn"

        config = AIConfig(
            difficulty=request.difficulty,
            randomness=randomness,
            think_time=think_time_ms,
            rngSeed=effective_seed,
            heuristic_profile_id=heuristic_profile_id,
            nn_model_id=nn_model_id,
            use_neural_net=use_neural_net,
            use_gpu_tree=use_gpu_tree,
            gpu_tree_eval_mode=eval_mode,
            gumbel_network_tree=gumbel_network_tree,
            num_players=len(request.game_state.players),
            race_scoring=ladder_config is not None and ladder_config.race_scoring,
            turn_tactics=(
                True
                if ladder_config is not None and ladder_config.turn_tactics
                else None
            ),
            turn_guard=(
                ladder_config.turn_guard
                if ladder_config is not None and turn_guard.enabled()
                else None
            ),
            **({"gumbel_simulation_budget": gumbel_budget} if gumbel_budget is not None else {}),
        )
        ensemble_applied = False
        ensemble_agreement = 0
        ensemble_size = 0
        artifacts: list[tuple[Path, str]] = []
        voters: list[Any] = []
        if (
            _ensemble_feature_enabled()
            and request.difficulty in (9, 10)
            and ai_type in (AIType.GUMBEL_MCTS, AIType.MCTS, AIType.DESCENT)
            and artifact and digest
        ):
            extras = _ensemble_extra_checkpoints(board_type, num_players)
            if extras:
                artifacts = await slot.run(_vote_artifacts, artifact, digest, extras)
                if len(artifacts) >= 2:
                    voters = await _prepare_vote(request, slot, ai_type, config, artifacts, gumbel_budget)

        selection_timeout = _selection_timeout(think_time_ms)
        if voters:
            from app.ai.ensemble_move import EnsembleFailure, select_move_ensemble

            try:
                with selection_deadline(think_time_ms):
                    vote = await select_move_ensemble(
                        voters, request.game_state, timeout=selection_timeout, run=slot.run,
                    )
            except EnsembleFailure as exc:
                if isinstance(exc.__cause__, asyncio.TimeoutError):
                    raise HTTPException(status_code=504, detail="AI ensemble timed out") from exc
                raise HTTPException(status_code=503, detail="unverified_ensemble") from exc
            # Do not certify a changed module, a partial vote or a spare AI
            # which never took part in selection. Avoid a second search budget.
            if vote.failures or not await slot.run(_voters_verified, voters, artifacts):
                raise HTTPException(status_code=503, detail="unverified_ensemble")
            ai = voters[0]
            move = vote.move
            ensemble_applied = True
            ensemble_agreement = vote.agreement_count
            ensemble_size = vote.ensemble_size
        else:
            ai = await _move_ai(request, slot, ai_type, config, digest)
            choose = partial(turn_guard.select_move, ai) if config.turn_guard else ai.select_move
            step, most_ms = nullcontext(), think_time_ms
            if ladder_config is not None and ladder_config.turn_limit:
                seat = (request.game_state, request.player_number)
                sent = request.turn_steps_ms
                step_ms = _turn_clock.allowance(*seat, think_time_ms, ladder_config.turn_limit, sent)
                choose = partial(turn_guard.select_move, ai, step_ms=step_ms)
                step, most_ms = _turn_clock.step(*seat, sent), turn_guard.most_ms(step_ms, think_time_ms)
            try:
                # Give the search a chance to finish its best complete round
                # before the hard HTTP timeout cancels the native worker.
                with step, selection_deadline(most_ms):
                    move = await asyncio.wait_for(
                        slot.run(choose, request.game_state),
                        timeout=selection_timeout,
                    )
            except asyncio.TimeoutError:
                raise HTTPException(
                    status_code=504,
                    detail=f"AI move selection timed out after {selection_timeout}s"
                )

        if not await slot.run(_valid_ai_move, request.game_state, request.player_number, move):
            raise HTTPException(status_code=503, detail="invalid_ai_move")

        nn_checkpoint: str | None = None
        try:
            neural_net = getattr(ai, "neural_net", None)
            path = getattr(neural_net, "loaded_checkpoint_path", None) if neural_net is not None else None
            if path:
                nn_checkpoint = os.path.basename(str(path))
        except (AttributeError, TypeError, OSError):
            nn_checkpoint = None

        nnue_checkpoint: str | None = None
        try:
            nnue_eval = getattr(ai, "nnue_evaluator", None)
            nnue_model = getattr(nnue_eval, "model", None) if nnue_eval is not None else None
            path = getattr(nnue_model, "loaded_checkpoint_path", None) if nnue_model is not None else None
            if path:
                nnue_checkpoint = os.path.basename(str(path))
        except (AttributeError, TypeError, OSError):
            nnue_checkpoint = None

        # Reflect the effective (not merely requested) neural backend usage in
        # the API response. Search-based agents may gracefully fall back to
        # heuristic evaluation when checkpoints are unavailable, and callers
        # (including the sandbox host) should be able to distinguish that case
        # without inferring it indirectly from checkpoint names.
        effective_use_neural_net = False
        try:
            if ai_type == AIType.MINIMAX:
                effective_use_neural_net = bool(getattr(ai, "use_nnue", False))
            elif ai_type in (AIType.MCTS, AIType.DESCENT, AIType.GUMBEL_MCTS, AIType.NEURAL_DEMO):
                effective_use_neural_net = getattr(ai, "neural_net", None) is not None
            else:
                effective_use_neural_net = False
        except (AttributeError, TypeError):
            # Preserve backward compatible behaviour on unexpected AI types.
            effective_use_neural_net = False

        search_stats: dict[str, Any] | None = None
        try:
            stats_getter = getattr(ai, "get_search_stats", None)
            if callable(stats_getter):
                raw_stats = stats_getter()
                if isinstance(raw_stats, dict):
                    search_stats = raw_stats
            search_stats_summary = _summarize_search_stats(search_stats)
        except Exception:
            logger.warning("AI statistics unavailable, omitting telemetry", exc_info=True)
            search_stats_summary = None

        actual_simulations: int | None = None
        if search_stats_summary is not None:
            for key in ("total_simulations", "visit_count_total"):
                value = search_stats_summary.get(key)
                if isinstance(value, (int, float)):
                    actual_simulations = int(value)
                    break

        simulation_budget = getattr(ai, "simulation_budget", None)
        if not isinstance(simulation_budget, int):
            simulation_budget = gumbel_budget

        device = _infer_ai_device(ai)
        actual = None
        if effective_use_neural_net and (nn_checkpoint or nnue_checkpoint):
            backend = nnue_model if ai_type == AIType.MINIMAX else neural_net
            loaded_path = Path(backend.loaded_checkpoint_path)
            actual = await asyncio.to_thread(checkpoint_digest, loaded_path)
            if actual in QUARANTINED:
                raise HTTPException(status_code=503, detail="quarantined_checkpoint")
            if actual and not await asyncio.to_thread(checksum_matches, loaded_path, actual):
                raise HTTPException(status_code=503, detail="checkpoint_checksum_mismatch")
            if digest and artifact != loaded_path and not await asyncio.to_thread(checksum_matches, artifact, digest):
                raise HTTPException(status_code=503, detail="checkpoint_checksum_mismatch")
            # Checking the current file alone would assign its identity to
            # stale or unverified weights returned from a lower-level cache.
            if (
                not actual
                or getattr(backend, "loaded_checkpoint_sha256", None) != actual
                or (digest and actual != digest)
            ):
                raise HTTPException(status_code=503, detail="unexpected_checkpoint")

        # A tree may have replaced a failed evaluation with a heuristic
        # without detaching its model. Never attribute that move to the model.
        fallback_reason = evidence.failure
        if fallback_reason or not actual or (use_neural_net and not digest and ai_type == base_ai_type):
            effective_use_neural_net = False
        model_id = (nn_checkpoint or nnue_checkpoint) if effective_use_neural_net else None
        if use_neural_net and not model_id:
            # A win, a random or an only move needs no network. That is this
            # level's own move unless its network is known to be missing.
            missing = (ai_type == base_ai_type and not digest) or (ai_type != AIType.MINIMAX and neural_net is None)
            if missing or not evidence.no_search:
                fallback_reason = fallback_reason or "requested_neural_net_unavailable"
        elif ladder_config is None and request.difficulty > 1 and not request.ai_type:
            fallback_reason = "unconfigured_tier"

        # Extract the served model's architecture version for telemetry.
        # "none" is used when no NN is active so the Prometheus label cardinality
        # stays bounded even for random/heuristic/minimax traffic.
        nn_model_version = _extract_model_version(ai) if effective_use_neural_net else None
        version_label = nn_model_version or "none"

        # Read all search evidence before the optional diagnostic. A late
        # evaluator may still own this tree after the HTTP response is sent.
        # A move that needed no search gets no score. Scoring could be the
        # first use of its network, and loading that holds the seat for seconds
        # after the reply, so the next decision of the same turn is refused.
        with observe_search() as diagnostic:
            try:
                evaluation = None if evidence.no_search else await asyncio.wait_for(
                    slot.run(ai.evaluate_position, request.game_state),
                    timeout=min(2.0, AI_OPERATION_TIMEOUT),
                )
                if (
                    diagnostic.failure
                    or isinstance(evaluation, bool)
                    or not isinstance(evaluation, Real)
                    or not math.isfinite(evaluation)
                ):
                    evaluation = None
            except asyncio.TimeoutError:
                evaluation = None
                logger.warning("AI position evaluation timed out, omitting score")
            except Exception:
                # Selection and identity already passed. A broken optional
                # diagnostic cannot undo the move or be mistaken for a draw.
                evaluation = None
                logger.warning("AI position evaluation failed, omitting score", exc_info=True)

        thinking_time = int((time.time() - start_time) * 1000)

        # Record success metrics
        duration_seconds = time.time() - start_time
        AI_MOVE_REQUESTS.labels(
            labels_ai_type,
            labels_difficulty,
            "success",
        ).inc()
        AI_MOVE_LATENCY.labels(
            labels_ai_type,
            labels_difficulty,
        ).observe(duration_seconds)

        # Record per-version counter.  Already-observed latency/request metrics
        # stay unchanged so existing dashboards are not disturbed.
        try:
            AI_MOVES_BY_MODEL_VERSION.labels(
                version_label,
                labels_ai_type,
                labels_difficulty,
            ).inc()
        except (ValueError, TypeError):
            # Never let a metrics emit failure break move selection.
            pass

        # Surface the served version as a response header so gateways,
        # reverse proxies, and TS-side logs can correlate moves to models
        # without parsing the JSON body.
        response.headers["X-RingRift-Model-Version"] = version_label
        if model_id:
            response.headers["X-RingRift-Model-Checkpoint"] = model_id
        if persona_applied:
            # Clients and proxies can confirm their persona request was
            # actually honored — useful because it silently no-ops when the
            # RINGRIFT_PERSONAS_ENABLED server flag is off.
            response.headers["X-RingRift-Persona"] = request.persona_id or ""
        if ensemble_applied:
            response.headers["X-RingRift-Ensemble-Size"] = str(ensemble_size)
            response.headers["X-RingRift-Ensemble-Agreement"] = str(ensemble_agreement)

        logger.info(
            (
                "AI move: type=%s, difficulty=%d, time=%dms, eval=%s, "
                "model_id=%s, model_version=%s, eval_mode=%s, "
                "simulation_budget=%s, actual_simulations=%s, device=%s, "
                "fallback_reason=%s, no_search=%s, persona=%s"
            ),
            ai_type.value,
            request.difficulty,
            thinking_time,
            evaluation,
            model_id,
            version_label,
            eval_mode if ai_type == AIType.GUMBEL_MCTS else None,
            simulation_budget,
            actual_simulations,
            device,
            fallback_reason,
            evidence.no_search,
            request.persona_id if persona_applied else None,
        )

        return MoveResponse(
            move=move,
            evaluation=evaluation,
            thinking_time_ms=thinking_time,
            ai_type=ai_type.value,
            difficulty=request.difficulty,
            heuristic_profile_id=heuristic_profile_id,
            use_neural_net=effective_use_neural_net,
            fallback_reason=fallback_reason,
            optional_network_missing=getattr(ai, "optional_network_missing", None),
            turn_steps_ms=(
                _turn_clock.used(request.game_state, request.player_number)
                if ladder_config is not None and ladder_config.turn_limit
                else None
            ),
            nn_model_id=model_id,
            nn_checkpoint=nn_checkpoint if effective_use_neural_net else None,
            nnue_checkpoint=nnue_checkpoint if effective_use_neural_net else None,
            nnue_forward_passes=evidence.nnue_forward_passes if ai_type == AIType.MINIMAX else None,
            # Zero can be legitimate for a forced move. Only the fresh, highly
            # branching opening is required to exercise the advertised model.
            cnn_forward_passes=evidence.cnn_forward_passes if nn_checkpoint else None,
            cnn_positions=evidence.cnn_positions if nn_checkpoint else None,
            model_id=model_id,
            model_sha256=actual if effective_use_neural_net else None,
            eval_mode=eval_mode if ai_type == AIType.GUMBEL_MCTS else None,
            simulation_budget=simulation_budget,
            device=device,
            search_stats_summary=search_stats_summary,
            nn_model_version=nn_model_version,
            persona_id=request.persona_id if persona_applied else None,
            ensemble_size=ensemble_size if ensemble_applied else None,
            ensemble_agreement=ensemble_agreement if ensemble_applied else None,
            ensemble_model_sha256=(
                [sha for _, sha in artifacts] if ensemble_applied and effective_use_neural_net else None
            ),
        )

    except Exception as e:
        # Record error metrics
        duration_seconds = time.time() - start_time
        AI_MOVE_REQUESTS.labels(
            labels_ai_type,
            labels_difficulty,
            "error",
        ).inc()
        AI_MOVE_LATENCY.labels(
            labels_ai_type,
            labels_difficulty,
        ).observe(duration_seconds)
        if isinstance(e, HTTPException):
            raise
        logger.error("Error generating AI move: %s", str(e), exc_info=True)
        if isinstance(e, LinkedModelCorruptionError):
            raise HTTPException(status_code=503, detail="checkpoint_checksum_mismatch") from e
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


def _select_batch(request: BatchMoveRequest) -> BatchMoveResponse:
    """Construct, search and validate in the admitted worker."""
    start_time = time.monotonic()
    from app.ai.factory import create_mcts
    from app.ai.mcts_tree import _move_key
    from app.rules.default_engine import DefaultRulesEngine
    from app.utils.torch_utils import cuda_tree_enabled

    device = request.device.lower()
    if device not in {"cpu", "auto", "cuda"}:
        raise HTTPException(status_code=422, detail="Expected cpu, auto or cuda")
    if device == "cuda" and not cuda_tree_enabled():
        raise HTTPException(status_code=503, detail="CUDA unavailable for batch search")

    # Validate mode
    mode = request.mode.lower()
    if mode not in ("batch", "tensor"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode '{mode}'. Must be 'batch' or 'tensor'."
        )

    # Create the appropriate MCTS instance
    mcts = create_mcts(
        board_type=request.game_states[0].board.type,
        num_players=len(request.game_states[0].players),
        mode=mode,
        device=device,
        simulation_budget=request.simulation_budget,
        batch_size=len(request.game_states),
        eval_mode="heuristic",  # Fast mode for batch processing
    )

    if mode == "tensor":
        moves, _ = mcts.search_batch(request.game_states, None)
    else:
        moves = mcts.select_moves_batch(request.game_states)

    thinking_time_ms = int((time.monotonic() - start_time) * 1000)
    games_processed = len(request.game_states)
    throughput = games_processed / max(0.001, time.monotonic() - start_time)

    # Build response items
    move_items = []
    rules = DefaultRulesEngine()
    for idx, (state, move) in enumerate(zip(request.game_states, moves, strict=True)):
        if state.game_status == GameStatus.ACTIVE:
            if move is None or not any(
                _move_key(move) == _move_key(legal)
                for legal in rules.get_valid_moves(state, state.current_player)
            ):
                raise ValueError(f"Missing or invalid batch move at index {idx}")
        elif move is not None:
            raise ValueError(f"Unexpected batch move for finished game {idx}")
        move_items.append(BatchMoveItem(
            move=move,
            evaluation=0.0,  # Batch mode doesn't compute per-game evaluation
            game_index=idx,
        ))

    logger.info(
        "Batch AI moves: mode=%s, games=%d, time=%dms, throughput=%.1f games/sec",
        mode,
        games_processed,
        thinking_time_ms,
        throughput,
    )

    return BatchMoveResponse(
        moves=move_items,
        total_thinking_time_ms=thinking_time_ms,
        games_processed=games_processed,
        mode=mode,
        throughput_games_per_sec=throughput,
        device=str(mcts.device),
        eval_mode="heuristic",
        difficulty_applied=False,
        evaluation_available=False,
    )

@app.post("/ai/moves_batch", response_model=BatchMoveResponse, name="get_ai_moves_batch")
async def _serve_batch(request: BatchMoveRequest, connection: Request):
    """Select heuristic moves in input order. Use /ai/move for the ladder."""
    return await _while_connected(connection, get_ai_moves_batch(request))


async def get_ai_moves_batch(request: BatchMoveRequest):
    """Select heuristic search moves in input order. No ladder model is used.

    Both interfaces share the same real-rules search. Evaluation is a numeric
    placeholder for backwards compatibility. Use /ai/move for ladder play.
    """
    try:
        slot = _move_capacity.reserve_many(
            (state.id, state.current_player) for state in request.game_states
        )
    except MoveBusy as exc:
        raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "1"}) from exc
    try:
        return await asyncio.wait_for(
            slot.run(_select_batch, request), timeout=AI_OPERATION_TIMEOUT * 2
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"Batch AI move selection timed out after {AI_OPERATION_TIMEOUT * 2}s"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error generating batch AI moves: %s", str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))
    finally:
        slot.close()


@app.post("/ai/evaluate", response_model=EvaluationResponse)
async def evaluate_position(request: EvaluationRequest):
    """
    Evaluate current position from a player's perspective

    Args:
        request: EvaluationRequest with game state and player number

    Returns:
        EvaluationResponse with position score and breakdown
    """
    try:
        # Use heuristic AI for evaluation. We tie this to the same canonical
        # heuristic profile as difficulty 5 so that offline evaluations and
        # online play remain aligned.
        config = AIConfig(
            difficulty=5,
            randomness=0,
            rngSeed=None,
            heuristic_profile_id="v1-heuristic-5",
        )
        ai = HeuristicAI(request.player_number, config)

        score = ai.evaluate_position(request.game_state)
        breakdown = ai.get_evaluation_breakdown(request.game_state)

        return EvaluationResponse(
            score=score,
            breakdown=breakdown
        )

    except Exception as e:
        logger.error(f"Error evaluating position: {e!s}", exc_info=True)
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


def _select_effective_eval_seed(
    game_state: GameState,
    explicit_seed: int | None,
) -> int:
    """
    Compute an effective RNG seed for /ai/evaluate_position.

    Priority mirrors /ai/move semantics:
      1. explicit random_seed on the request
      2. game_state.rng_seed
      3. fixed fallback for ad-hoc callers
    """
    if explicit_seed is not None:
        try:
            return int(explicit_seed) & 0x7FFFFFFF
        except (TypeError, ValueError):
            pass

    rng_seed = getattr(game_state, "rng_seed", None)
    if rng_seed is not None:
        try:
            return int(rng_seed) & 0x7FFFFFFF
        except (TypeError, ValueError):
            pass

    # Stable but arbitrary fallback when no better seed is available.
    return 42


@app.post("/ai/evaluate_position", response_model=PositionEvaluationResponse)
async def evaluate_position_multi(request: PositionEvaluationRequest):
    """
    Evaluate the current position from all players' perspectives.

    This endpoint is intended for analysis and spectator tooling. It returns
    a compact, per-player summary suitable for streaming over WebSockets and
    rendering in an evaluation panel.
    """
    try:
        state = request.game_state

        # For the initial implementation we reuse the heuristic evaluator at a
        # fixed profile roughly aligned with difficulty 5. This keeps the
        # analysis surface consistent with existing /ai/evaluate while
        # remaining fast enough for live usage. Stronger engines
        # (Minimax/Descent+NN) can be plugged in behind the same contract
        # later.
        engine_profile = "heuristic_v1_d5"
        base_seed = _select_effective_eval_seed(state, request.random_seed)

        raw_total: dict[int, float] = {}
        raw_territory: dict[int, float] = {}
        raw_rings: dict[int, float] = {}

        for idx, player in enumerate(state.players):
            player_number = getattr(player, "player_number", None)
            if player_number is None:
                continue

            # Derive a per-player seed so that evaluations are deterministic
            # for a given (game_state, base_seed) pair but do not share RNG
            # streams.
            player_seed = (base_seed + (idx + 1) * 100_003) & 0x7FFFFFFF

            config = AIConfig(
                difficulty=5,
                randomness=0.0,
                rngSeed=player_seed,
                heuristic_profile_id="v1-heuristic-5",
            )
            ai = HeuristicAI(player_number, config)

            breakdown = ai.get_evaluation_breakdown(state)
            total = float(breakdown["total"] if "total" in breakdown else ai.evaluate_position(state))
            territory = float(breakdown.get("territory", 0.0))
            eliminated_rings = float(breakdown.get("eliminated_rings", 0.0))

            raw_total[player_number] = total
            raw_territory[player_number] = territory
            raw_rings[player_number] = eliminated_rings

        if not raw_total:
            raise HTTPException(
                status_code=400,
                detail="No players found in game_state",
            )

        def _to_zero_sum(source: dict[int, float]) -> dict[int, float]:
            if not source:
                return {}
            count = float(len(source))
            mean = float(sum(source.values())) / count
            return {p: float(v - mean) for p, v in source.items()}

        total_zero_sum = _to_zero_sum(raw_total)
        territory_zero_sum = _to_zero_sum(raw_territory)
        rings_zero_sum = _to_zero_sum(raw_rings)

        per_player: dict[int, PositionEvaluationByPlayer] = {}
        for player_number, total in total_zero_sum.items():
            per_player[player_number] = PositionEvaluationByPlayer(
                totalEval=total,
                territoryEval=territory_zero_sum.get(player_number, 0.0),
                ringEval=rings_zero_sum.get(player_number, 0.0),
                winProbability=None,
            )

        move_number = len(getattr(state, "move_history", []) or [])

        board_type = getattr(state, "board_type", "")
        if hasattr(board_type, "value"):
            board_type_str = str(board_type.value)
        else:
            board_type_str = str(board_type)

        response = PositionEvaluationResponse(
            engine_profile=engine_profile,
            board_type=board_type_str,
            game_id=getattr(state, "id", ""),
            move_number=move_number,
            per_player=per_player,
            evaluation_scale="zero_sum_margin",
            generated_at=datetime.now(timezone.utc).isoformat(),
        )
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Error evaluating position (multi-player): %s",
            str(e),
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


@app.post("/rules/evaluate_move", response_model=RulesEvalResponse)
async def evaluate_move(request: RulesEvalRequest):
    """Rules-engine evaluation endpoint for TS↔Python parity/shadow mode.

    Given a ``GameState`` and a candidate ``Move``, this endpoint:

    - Validates the move using the canonical ``DefaultRulesEngine``
      (which mirrors the shared TS rules engine).
    - If invalid, returns ``valid=False`` with a ``validation_error``.
    - If valid, applies the move via ``GameEngine.apply_move`` and
      returns the resulting state, hash, S-invariant, and game_status.

    This keeps the HTTP surface aligned with the same validation logic
    used by the offline parity harness in
    ``tests/parity/test_rules_parity_fixtures.py`` while avoiding
    over-constraining equality to the exact synthetic moves emitted by
    ``GameEngine.get_valid_moves`` (which may differ in non-semantic
    fields such as ``id``, ``timestamp``, or sentinel ``to`` values).
    """
    try:
        state = request.game_state
        move = request.move

        engine = DefaultRulesEngine()
        is_valid = engine.validate_move(state, move)

        if not is_valid:
            return RulesEvalResponse(
                valid=False,
                validation_error=(
                    "Move rejected by DefaultRulesEngine.validate_move"
                ),
            )

        # Apply the move using the Python GameEngine (TS-aligned semantics).
        next_state = GameEngine.apply_move(state, move)

        # Compute hash and S-invariant using BoardManager helpers.
        state_hash = BoardManager.hash_game_state(next_state)
        progress = BoardManager.compute_progress_snapshot(next_state)

        return RulesEvalResponse(
            valid=True,
            next_state=next_state,
            state_hash=state_hash,
            s_invariant=progress.S,
            game_status=next_state.game_status,
        )
    except Exception as e:
        logger.error(
            "Error in /rules/evaluate_move: %s",
            str(e),
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


_HEX_BOARD_TYPES = (BoardType.HEX8, BoardType.HEXAGONAL)


def _choice_board_is_hex(
    game_state: GameState | None,
    positions: list[Position],
) -> bool:
    """Hex board when the state says so, else when any position has a z."""
    if game_state is not None:
        return game_state.board.type in _HEX_BOARD_TYPES
    return any(getattr(p, "z", None) is not None for p in positions)


def _choice_board_centre(
    game_state: GameState | None,
    positions: list[Position],
) -> tuple[float, float, float]:
    """Geometric centre of the board, in the board's own coordinates.

    Hex boards use cube coordinates centred on (0, 0, 0). Square boards run
    0..size-1, so the centre is ((size-1)/2, (size-1)/2). Without a game
    state the square size is inferred from the coordinates (any coordinate
    above 7 means square19, else square8).
    """
    if _choice_board_is_hex(game_state, positions):
        return (0.0, 0.0, 0.0)
    if game_state is not None and game_state.board.size:
        size = int(game_state.board.size)
    else:
        biggest = max((max(p.x, p.y) for p in positions), default=0)
        size = 19 if biggest > 7 else 8
    half = (size - 1) / 2.0
    return (half, half, 0.0)


def _choice_distance(
    a: Position,
    b: Position | tuple[float, float, float],
    is_hex: bool,
) -> float:
    """Board distance: hex cube distance on hex boards, Manhattan on square.

    The hex distance is max(|dx|, |dy|, |dz|), i.e. half of
    |dx| + |dy| + |dz|; using the plain sum doubled every hex distance.
    """
    if isinstance(b, tuple):
        bx, by, bz = b
    else:
        bx, by = float(b.x), float(b.y)
        bz = float(b.z) if b.z is not None else (-bx - by if is_hex else 0.0)
    ax, ay = float(a.x), float(a.y)
    az = float(a.z) if a.z is not None else (-ax - ay if is_hex else 0.0)
    if is_hex:
        return max(abs(ax - bx), abs(ay - by), abs(az - bz))
    return abs(ax - bx) + abs(ay - by)


@app.post(
    "/ai/choice/line_reward_option",
    response_model=LineRewardChoiceResponse,
)
async def choose_line_reward_option(request: LineRewardChoiceRequest):
    """Select a line reward option for an AI-controlled player.

    Option 1 (collapse all, eliminate one of the player's rings) is chosen
    when the game state shows that elimination wins the game or the player
    leads in eliminated rings (see ``line_reward_prefers_elimination``).
    Otherwise this keeps the TypeScript AIInteractionHandler heuristic:
    Option 2 (minimum collapse, no elimination) when available, else the
    first option. The TS server currently sends no game state, so without
    one the old behaviour applies.
    """
    try:
        ai_type = request.ai_type or _select_ai_type(request.difficulty)

        if not request.options:
            # Default conservatively to Option 2 semantics when no
            # options are provided, mirroring the TypeScript fallback.
            selected = LineRewardChoiceOption.OPTION_2
        elif (
            LineRewardChoiceOption.OPTION_1 in request.options
            and line_reward_prefers_elimination(
                request.game_state, request.player_number
            )
        ):
            selected = LineRewardChoiceOption.OPTION_1
        elif LineRewardChoiceOption.OPTION_2 in request.options:
            selected = LineRewardChoiceOption.OPTION_2
        else:
            selected = request.options[0]

        return LineRewardChoiceResponse(
            selectedOption=selected,
            aiType=ai_type.value,
            difficulty=request.difficulty,
        )
    except Exception as e:
        logger.error(
            f"Error selecting line reward option: {e!s}",
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


@app.post(
    "/ai/choice/ring_elimination",
    response_model=RingEliminationChoiceResponse,
)
async def choose_ring_elimination_option(
    request: RingEliminationChoiceRequest,
):
    """Select a ring elimination option for an AI-controlled player.

    This endpoint mirrors the TypeScript AIInteractionHandler heuristic
    by preferring the option with the smallest ``capHeight``,
    tie-breaking on ``totalHeight``. The full ``game_state`` is
    available on the request for more advanced heuristics in the
    future, but is not yet used directly.
    """
    try:
        ai_type = request.ai_type or _select_ai_type(request.difficulty)

        if not request.options:
            # No options is a protocol error: the engine should never
            # ask the AI to choose from an empty set of elimination
            # targets. Surface this clearly so the caller can fix the
            # upstream logic.
            raise HTTPException(
                status_code=400,
                detail="ring_elimination choice has no options",
            )

        # Prefer the option with the smallest cap_height; if tied,
        # choose the one with the smallest total_height.
        selected = request.options[0]
        for opt in request.options[1:]:
            if opt.cap_height < selected.cap_height or (
                opt.cap_height == selected.cap_height
                and opt.total_height < selected.total_height
            ):
                selected = opt

        return RingEliminationChoiceResponse(
            selectedOption=selected,
            aiType=ai_type.value,
            difficulty=request.difficulty,
        )
    except HTTPException:
        # Re-raise HTTPExceptions unchanged so FastAPI can handle them
        # as intended.
        raise
    except Exception as e:
        logger.error(
            f"Error selecting ring elimination option: {e!s}",
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


@app.post(
    "/ai/choice/region_order",
    response_model=RegionOrderChoiceResponse,
)
async def choose_region_order_option(request: RegionOrderChoiceRequest):
    """Select a region order option for an AI-controlled player.

    This endpoint prefers regions that are both *large* and
    *strategically relevant* based on the current GameState. The
    scoring heuristic is:

    - Start from region size (larger regions are generally more
      impactful).
    - Add a bonus for nearby enemy-controlled stacks: for each stack
      whose controlling player is not ``request.player_number`` and is
      within a small radius of the region's representativePosition,
      add a decaying score contribution.

    This keeps the logic simple while still leveraging full GameState
    context. If no game_state is provided, the heuristic falls back to
    a size-only comparison.
    """
    try:
        ai_type = request.ai_type or _select_ai_type(request.difficulty)

        if not request.options:
            # No options: synthesize a zero-sized region.
            selected = RegionOrderChoiceOption(
                regionId="0",  # type: ignore[call-arg]
                size=0,
                representativePosition=Position(x=0, y=0),
            )
        else:
            # Precompute enemy player numbers when game_state is
            # available.
            enemy_players = set()
            if request.game_state is not None:
                for p in request.game_state.players:
                    if getattr(
                        p,
                        "player_number",
                        None,
                    ) != request.player_number:
                        enemy_players.add(p.player_number)

            is_hex = _choice_board_is_hex(
                request.game_state,
                [o.representative_position for o in request.options],
            )

            def score_region(option: RegionOrderChoiceOption) -> float:
                # Base: region size.
                score = float(option.size)

                if request.game_state is None or not enemy_players:
                    return score

                # Bonus: nearby enemy stacks. We treat stacks within a
                # small radius of the representative position as
                # belonging to or strongly influencing this region.
                board = request.game_state.board
                centre = option.representative_position
                radius = 3
                for stack in board.stacks.values():
                    if stack.controlling_player not in enemy_players:
                        continue
                    # Hex boards: true cube distance (|dx|+|dy|+|dz| was
                    # twice it, so the radius covered half the intended area).
                    dist = _choice_distance(stack.position, centre, is_hex)
                    if dist <= radius:
                        # Closer stacks contribute more; ensure we
                        # never divide by zero.
                        score += 2.0 / float(1 + dist)

                return score

            # Select the option with the highest score; break ties by
            # preferring the larger region, then the first encountered.
            selected = request.options[0]
            best_score = score_region(selected)
            for opt in request.options[1:]:
                s = score_region(opt)
                if s > best_score or (
                    s == best_score and opt.size > selected.size
                ):
                    selected = opt
                    best_score = s

        return RegionOrderChoiceResponse(
            selectedOption=selected,
            aiType=ai_type.value,
            difficulty=request.difficulty,
        )
    except Exception as e:
        logger.error(
            f"Error selecting region order option: {e!s}",
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


@app.post(
    "/ai/choice/line_order",
    response_model=LineOrderChoiceResponse,
)
async def choose_line_order_option(request: LineOrderChoiceRequest):
    """Select a line order option for an AI-controlled player.

    This endpoint mirrors the TypeScript AIInteractionHandler heuristic
    by preferring the line with the greatest number of markerPositions.
    When marker counts tie, it falls back to the first option. The full
    GameState is accepted for future, more context-aware heuristics but
    is not yet consulted directly.
    """
    try:
        ai_type = request.ai_type or _select_ai_type(request.difficulty)

        if not request.options:
            # No options is a protocol error: the engine should never ask
            # for a line_order choice with an empty option list.
            raise HTTPException(
                status_code=400,
                detail="line_order choice has no options",
            )

        selected: LineOrderChoiceLine = request.options[0]
        best_len = len(selected.marker_positions)

        for opt in request.options[1:]:
            length = len(opt.marker_positions)
            if length > best_len:
                selected = opt
                best_len = length

        return LineOrderChoiceResponse(
            selectedOption=selected,
            aiType=ai_type.value,
            difficulty=request.difficulty,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Error selecting line order option: %s",
            str(e),
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


@app.post(
    "/ai/choice/capture_direction",
    response_model=CaptureDirectionChoiceResponse,
)
async def choose_capture_direction_option(
    request: CaptureDirectionChoiceRequest,
):
    """Select a capture_direction option for an AI-controlled player.

    This mirrors the TypeScript AIInteractionHandler heuristic:

    - Prefer options with the highest capturedCapHeight.
    - Break ties by choosing the landingPosition closest to the board
      centre (Manhattan distance on square boards, cube distance on hex).
      The centre used to be the first option's own landing square, so
      every tie went to option 0.
    """
    try:
        ai_type = request.ai_type or _select_ai_type(request.difficulty)

        if not request.options:
            raise HTTPException(
                status_code=400,
                detail="capture_direction choice has no options",
            )

        positions = [o.landing_position for o in request.options]
        is_hex = _choice_board_is_hex(request.game_state, positions)
        centre = _choice_board_centre(request.game_state, positions)

        def _dist_to_centre(a: Position, b: tuple[float, float, float]) -> float:
            return _choice_distance(a, b, is_hex)

        selected: CaptureDirectionChoiceOption = request.options[0]
        best_cap = selected.captured_cap_height
        best_dist = _dist_to_centre(selected.landing_position, centre)

        for opt in request.options[1:]:
            cap = opt.captured_cap_height
            if cap > best_cap:
                selected = opt
                best_cap = cap
                best_dist = _dist_to_centre(opt.landing_position, centre)
                continue

            if cap == best_cap:
                dist = _dist_to_centre(opt.landing_position, centre)
                if dist < best_dist:
                    selected = opt
                    best_dist = dist

        return CaptureDirectionChoiceResponse(
            selectedOption=selected,
            aiType=ai_type.value,
            difficulty=request.difficulty,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Error selecting capture direction option: %s",
            str(e),
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=sanitize_error_detail(e))


@app.delete("/ai/cache", dependencies=[Depends(verify_admin_api_key)])
async def clear_ai_cache():
    """Clear cached AI instances. Requires X-Admin-Key header."""
    with _ai_cache_lock:
        removed = len(ai_instances)
        ai_instances.clear()
        AI_INSTANCE_CACHE_SIZE.set(0)
    logger.info("AI cache cleared via admin API", extra={"instances_removed": removed})
    return {"status": "cache cleared", "instances_removed": removed}


@app.get("/ai/cache/stats")
async def ai_cache_stats():
    """Return basic stats about the in-process AI instance cache."""
    now = time.time()
    with _ai_cache_lock:
        _prune_ai_cache(now)
        count = len(ai_instances)
        AI_INSTANCE_CACHE_SIZE.set(count)
    return {
        "enabled": AI_INSTANCE_CACHE_ENABLED,
        "count": count,
        "max": AI_INSTANCE_CACHE_MAX,
        "ttl_sec": AI_INSTANCE_CACHE_TTL_SEC,
    }


@app.get("/ai/models")
async def get_model_versions():
    """Return currently loaded model versions for cache-busting and monitoring.

    This endpoint enables:
    - TypeScript sandbox to detect when models are updated
    - Monitoring dashboards to track deployed model versions
    - Automatic cache invalidation when new models are promoted
    """
    import hashlib
    from pathlib import Path

    models_dir = Path(__file__).parent.parent / "models"
    versions = {}

    # Check NNUE models
    nnue_dir = models_dir / "nnue"
    if nnue_dir.exists():
        for model_file in nnue_dir.glob("*.pt"):
            try:
                stat = model_file.stat()
                with open(model_file, "rb") as f:
                    # Read first 8KB for quick hash
                    content = f.read(8192)
                    hash_prefix = hashlib.sha256(content).hexdigest()[:12]
                versions[model_file.stem] = {
                    "path": str(model_file),
                    "hash": hash_prefix,
                    "size_mb": round(stat.st_size / 1024 / 1024, 2),
                    "modified": stat.st_mtime,
                }
            except (FileNotFoundError, OSError, PermissionError):
                pass

    # Check neural net models
    nn_dir = models_dir / "neural_net"
    if nn_dir.exists():
        for model_file in nn_dir.glob("*.pt"):
            try:
                stat = model_file.stat()
                with open(model_file, "rb") as f:
                    content = f.read(8192)
                    hash_prefix = hashlib.sha256(content).hexdigest()[:12]
                versions[model_file.stem] = {
                    "path": str(model_file),
                    "hash": hash_prefix,
                    "size_mb": round(stat.st_size / 1024 / 1024, 2),
                    "modified": stat.st_mtime,
                }
            except (FileNotFoundError, OSError, PermissionError):
                pass

    return {
        "models": versions,
        "timestamp": time.time(),
    }


@app.get("/ai/model_freshness")
async def ai_model_freshness(stale_threshold_hours: float = 72.0):
    """Return per-config canonical model age for freshness monitoring.

    Enables operators to quickly see which production models need updating.
    Used by sync_models_to_production.py to determine which models to rsync.
    """
    from datetime import datetime, timezone
    from pathlib import Path

    models_dir = Path(__file__).parent.parent / "models"
    configs = [
        "hex8_2p", "hex8_3p", "hex8_4p",
        "square8_2p", "square8_3p", "square8_4p",
        "square19_2p", "square19_3p", "square19_4p",
        "hexagonal_2p", "hexagonal_3p", "hexagonal_4p",
    ]

    models = {}
    stale_count = 0

    for config_key in configs:
        model_path = models_dir / f"canonical_{config_key}.pth"
        if model_path.exists():
            try:
                stat = model_path.stat()
                age_hours = (time.time() - stat.st_mtime) / 3600.0
                modified_dt = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
                is_stale = age_hours > stale_threshold_hours
                if is_stale:
                    stale_count += 1
                models[config_key] = {
                    "path": str(model_path),
                    "modified": modified_dt.isoformat(),
                    "age_hours": round(age_hours, 1),
                    "size_mb": round(stat.st_size / (1024 * 1024), 1),
                    "stale": is_stale,
                }
            except (OSError, PermissionError) as e:
                models[config_key] = {"error": str(e)}
        else:
            models[config_key] = {"error": "not_found"}
            stale_count += 1

    return {
        "models": models,
        "stale_count": stale_count,
        "total_configs": len(configs),
        "stale_threshold_hours": stale_threshold_hours,
        "timestamp": time.time(),
    }


@app.post("/ai/reload_models")
async def ai_reload_models(x_admin_key: str | None = Header(None)):
    """Clear the model cache to force reload from disk on next inference.

    Call after syncing fresh models to pick up new weights without restart.
    Requires ADMIN_API_KEY if set.
    """
    if ADMIN_API_KEY and x_admin_key != ADMIN_API_KEY:
        raise HTTPException(status_code=403, detail="Invalid admin key")

    cleared_count = 0

    # Clear the singleton model cache
    if HAS_MODEL_CACHE:
        try:
            _clear_model_cache()
            cleared_count += 1
            logger.info("[ModelReload] Cleared model cache")
        except Exception as e:
            logger.warning(f"[ModelReload] Error clearing model cache: {e}")

    # Clear the AI instance cache
    with _ai_cache_lock:
        instance_count = len(ai_instances)
        ai_instances.clear()
        logger.info(f"[ModelReload] Cleared {instance_count} AI instances from cache")

    return {
        "status": "ok",
        "model_cache_cleared": HAS_MODEL_CACHE,
        "ai_instances_cleared": instance_count,
        "message": "Models will be reloaded from disk on next inference request",
    }


def _safe_file_stat(path: "Path") -> dict[str, Any]:
    try:
        stat = path.stat()
        return {
            "basename": path.name,
            "exists": True,
            "size_bytes": int(stat.st_size),
            "modified": float(stat.st_mtime),
        }
    except FileNotFoundError:
        return {"basename": path.name, "exists": False}
    except Exception as exc:  # pragma: no cover - defensive
        return {"basename": path.name, "exists": False, "error": str(exc)}


def _resolve_latest_checkpoint(models_dir: "Path", model_id: str) -> dict[str, Any]:
    """Resolve the latest matching .pth checkpoint for a model id prefix."""
    patterns = [
        f"{model_id}.pth",
        f"{model_id}_mps.pth",
        f"{model_id}_*.pth",
        f"{model_id}_*_mps.pth",
    ]

    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(models_dir.glob(pattern))

    seen: set[str] = set()
    unique: list[Path] = []
    for candidate in matches:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)

    def _mtime(path: "Path") -> float:
        try:
            return float(path.stat().st_mtime)
        except (FileNotFoundError, OSError, PermissionError):
            return 0.0

    unique.sort(key=_mtime)

    chosen = unique[-1] if unique else None
    return {
        "model_id": model_id,
        "match_count": len(unique),
        "chosen": _safe_file_stat(chosen) if chosen is not None else None,
    }


# Only the specific tier selected for play runs a short search. Serialize
# initializations and key the result by artifact identity and search mode.
_probe_lock = threading.Lock()
_probe_cache: dict[tuple, tuple[float, bool]] = {}


# Long enough for a small server to finish the first full search depth, and well
# inside the browser's 20-second limit on the start check.
PROBE_THINK_MS = 2000


def verify_checkpoint(path: Path, digest: str, tier: LadderTierConfig) -> bool:
    from .ai.mcts_tree import _move_key
    from .training.initial_state import create_initial_state

    mode = os.getenv("RINGRIFT_GUMBEL_TREE_EVAL_MODE", "").strip().lower() or (
        "nn" if tier.difficulty >= 10 or tier.gumbel_network_tree else "hybrid"
    )
    key = (tier.board_type, tier.num_players, tier.difficulty, tier.ai_type, tier.model_id,
           path, digest, tier.heuristic_profile_id, mode, tier.gumbel_network_tree)
    with _probe_lock:
        previous = _probe_cache.get(key)
        if previous and time.monotonic() - previous[0] < (600 if previous[1] else 30):
            return previous[1]
        passed = False
        try:
            nnue = tier.ai_type == AIType.MINIMAX
            config = AIConfig(
                difficulty=tier.difficulty, randomness=0, think_time=PROBE_THINK_MS, rngSeed=1,
                heuristic_profile_id=tier.heuristic_profile_id,
                nn_model_id=tier.model_id if nnue else str(path.resolve()),
                use_neural_net=True, allow_fresh_weights=False, num_players=tier.num_players,
                use_gpu_tree=tier.ai_type == AIType.GUMBEL_MCTS,
                gpu_tree_eval_mode=mode, gumbel_simulation_budget=16,
                gumbel_network_tree=tier.gumbel_network_tree,
            )
            ai = _create_ai_instance(tier.ai_type, 1, config, board_type=tier.board_type)
            state = create_initial_state(board_type=tier.board_type, num_players=tier.num_players)
            with observe_search() as evidence, selection_deadline(config.think_time):
                move = ai.select_move(state)
            backend = ai.nnue_evaluator.model if nnue and ai.use_nnue else getattr(ai, "neural_net", None)
            actual = getattr(backend, "loaded_checkpoint_path", None)
            passed = bool(
                not evidence.failure
                and (evidence.nnue_forward_passes > 0 if nnue else evidence.cnn_forward_passes > 0)
                and actual
                and Path(actual).resolve() == path.resolve()
                and getattr(backend, "loaded_checkpoint_sha256", None) == digest
                and checkpoint_digest(path) == digest
                and checksum_matches(path, digest)
                and move is not None
                and any(_move_key(m) == _move_key(move) for m in GameEngine.get_valid_moves(state, 1))
            )
        except Exception:
            logger.warning("AI tier probe failed for %s/%sp/D%s", tier.board_type.value,
                           tier.num_players, tier.difficulty, exc_info=True)
        if len(_probe_cache) >= 256:
            _probe_cache.pop(next(iter(_probe_cache)))
        _probe_cache[key] = time.monotonic(), passed
        return passed


@app.get("/internal/ladder/health")
async def ladder_health(
    board_type: str | None = None,
    num_players: int | None = None,
    difficulty: int | None = None,
) -> dict[str, Any]:
    """Report effective ladder tiers and artifact availability.

    This endpoint is designed for validating training→promotion→deployment
    wiring. Only a request for a specific board, seat count and level
    runs a short search. Inventory and container probes stay lightweight.

    With the new ladder on (RINGRIFT_NEW_LADDER) its levels are reported as they play
    the rules it covers. A level that lacks a part is reported as without the new
    ladder, and names the part under ``artifacts``.
    """
    from pathlib import Path

    base_tiers = list_ladder_tiers()

    requested_board = board_type.strip().lower() if board_type else None
    if requested_board:
        allowed = {board.value for board in BoardType}
        if requested_board not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported board_type={board_type!r}; expected one of {sorted(allowed)}",
            )

    if num_players is not None and num_players not in (2, 3, 4):
        raise HTTPException(
            status_code=400,
            detail="num_players must be 2, 3, or 4",
        )

    if difficulty is not None and (difficulty < 1 or difficulty > 10):
        raise HTTPException(
            status_code=400,
            detail="difficulty must be between 1 and 10",
        )

    models_dir = Path(__file__).resolve().parent.parent / "models"
    nnue_dir = models_dir / "nnue"

    tiers: list[dict[str, Any]] = []
    overrides_count = 0
    missing_profiles = 0
    missing_nnue = 0
    missing_nn = 0
    missing_new_ladder = 0

    combos = [(board, count) for board in BoardType for count in (2, 3, 4)]

    def _board_matches(tier_board_value: str) -> bool:
        return requested_board is None or tier_board_value.lower() == requested_board

    def _players_matches(players: int) -> bool:
        return num_players is None or players == num_players

    def _difficulty_matches(level: int) -> bool:
        return difficulty is None or level == difficulty

    configured = {(t.board_type, t.num_players, t.difficulty) for t in base_tiers}
    for bt, np in combos:
        if not (_board_matches(bt.value) and _players_matches(np)):
            continue
        for level in range(1, 11):
            if (bt, np, level) in configured or not _difficulty_matches(level):
                continue
            profile = _get_difficulty_profile(level)
            tiers.append({
                "difficulty": level, "board_type": bt.value, "num_players": np,
                "ai_type": profile["ai_type"].value,
                "availability": "available" if level == 1 else "unconfigured",
                "use_neural_net": bool(profile.get("use_neural_net", False)),
                "randomness": float(profile["randomness"]),
                "think_time_ms": int(profile["think_time_ms"]),
                "model_id": None, "heuristic_profile_id": None,
                "overridden": False, "artifacts": {},
            })

    for base in base_tiers:
        if not 1 <= base.difficulty <= 10 or not _difficulty_matches(base.difficulty):
            continue
        if not (_board_matches(base.board_type.value) and _players_matches(base.num_players)):
            continue

        effective = get_effective_ladder_config(base.difficulty, base.board_type, base.num_players)
        new_level = new_ladder_level(base.board_type, base.num_players, base.difficulty)
        missing = await asyncio.to_thread(missing_parts, new_level) if new_level else []
        missing_new_ladder += len(missing)
        if new_level and not missing:
            net = new_level.get("whole_turn_net")
            effective = replace(effective, use_neural_net=False, model_id=net, heuristic_profile_id=None, **new_level)
            tiers.append({
                "difficulty": effective.difficulty, "board_type": effective.board_type.value,
                "num_players": effective.num_players,
                "ai_type": WHOLE_TURN if effective.whole_turn_ms else effective.ai_type.value,
                "use_neural_net": net is not None, "randomness": 0.0,
                # The time of a bot program is a limit it seldom comes near: not reported as thinking time.
                "think_time_ms": None if effective.whole_turn_bot else effective.whole_turn_ms or effective.think_time_ms,
                "model_id": net, "heuristic_profile_id": None, "availability": "available", "overridden": False,
                "artifacts": {"new_ladder": {"player": effective.whole_turn_bot or (
                    effective.whole_turn_style if effective.whole_turn_ms else effective.ai_type.value), "missing": []}},
            })
            continue
        overridden = (
            effective.model_id != base.model_id
            or effective.heuristic_profile_id != base.heuristic_profile_id
        )
        if overridden:
            overrides_count += 1

        artifacts: dict[str, Any] = {"new_ladder": {"player": None, "missing": missing}} if missing else {}

        heuristic_profile_id = effective.heuristic_profile_id
        if heuristic_profile_id:
            available = heuristic_profile_id in HEURISTIC_WEIGHT_PROFILES
            if not available:
                missing_profiles += 1
            artifacts["heuristic_profile"] = {
                "id": heuristic_profile_id,
                "available": available,
                "source": "trained" if heuristic_profile_id in _trained_profiles else "built_in",
            }

        availability = "available"
        if heuristic_profile_id and not available:
            availability = "missing_profile"
        if effective.use_neural_net:
            path = serving_path(models_dir, effective)
            digest = await asyncio.to_thread(checkpoint_digest, path) if path else None
            artifact_stat = _safe_file_stat(path) if path else None
            if effective.ai_type == AIType.MINIMAX:
                missing_nnue += int(not digest)
                artifacts["nnue"] = {"model_id": effective.model_id,
                                     "file": artifact_stat, "root_present": nnue_dir.exists()}
            else:
                missing_nn += int(not digest)
                artifacts["neural_net"] = {"model_id": effective.model_id,
                                           "chosen": artifact_stat, "match_count": int(bool(digest))}
            # A file alone does not prove successful loading or strength.
            availability = "unverified" if digest else "missing_checkpoint"
            if digest in QUARANTINED:
                availability = "quarantined"
            elif digest and not await asyncio.to_thread(checksum_matches, path, digest):
                availability = "checksum_mismatch"
            elif digest and requested_board and num_players and difficulty:
                loaded = await asyncio.to_thread(verify_checkpoint, path, digest, effective)
                availability = "available" if loaded else "load_failed"
            if heuristic_profile_id and not available:
                availability = "missing_profile"
            artifacts["sha256"] = digest

        tiers.append(
            {
                "difficulty": effective.difficulty,
                "board_type": effective.board_type.value,
                "num_players": effective.num_players,
                "ai_type": effective.ai_type.value,
                "use_neural_net": bool(effective.use_neural_net),
                "randomness": float(effective.randomness),
                "think_time_ms": int(effective.think_time_ms),
                "model_id": effective.model_id,
                "heuristic_profile_id": effective.heuristic_profile_id,
                "availability": availability,
                "overridden": overridden,
                "artifacts": artifacts,
            }
        )

    tiers.sort(key=lambda t: (t["board_type"], t["num_players"], t["difficulty"]))

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "filters": {
            "board_type": requested_board,
            "num_players": num_players,
            "difficulty": difficulty,
        },
        "summary": {
            "tiers": len(tiers),
            "overridden_tiers": overrides_count,
            "missing_heuristic_profiles": missing_profiles,
            "missing_nnue_checkpoints": missing_nnue,
            "missing_neural_checkpoints": missing_nn,
            "missing_new_ladder_parts": missing_new_ladder,
        },
        "tiers": tiers,
    }


class DifficultyProfile(TypedDict):
    """
    Canonical difficulty profile for a single ladder level.

    This mapping is the Python source of truth for how difficulty 1–10 map
    onto concrete AI configurations. TypeScript mirrors the same ladder in
    its own shared module so that lobby UIs, matchmaking, and the server
    all agree on which underlying AI engine and parameters correspond to a
    given difficulty.
    """

    ai_type: AIType
    randomness: float
    think_time_ms: int
    profile_id: str
    use_neural_net: NotRequired[bool]


# v1 canonical ladder. The randomness values intentionally mirror the legacy
# mapping used by _get_randomness_for_difficulty while the think_time_ms
# budget is expressed as a per-move search-time limit rather than a UX delay.
# Search-based engines (Minimax/MCTS/Descent) interpret think_time_ms as a
# hard upper bound on wall-clock search time; simpler engines may ignore it or
# treat it as a soft search-budget hint but must not use it to delay after a
# move has been selected.
_CANONICAL_DIFFICULTY_PROFILES: dict[int, DifficultyProfile] = {
    1: {
        # Beginner: pure random baseline
        "ai_type": AIType.RANDOM,
        "randomness": 0.5,
        "think_time_ms": 150,
        "profile_id": "v1-random-1",
        "use_neural_net": False,
    },
    2: {
        "ai_type": AIType.HEURISTIC,
        "randomness": 0.3,
        "think_time_ms": 200,
        "profile_id": "v1-heuristic-2",
        "use_neural_net": False,
    },
    3: {
        "ai_type": AIType.MINIMAX,
        "randomness": 0.15,
        "think_time_ms": 1800,
        "profile_id": "v1-minimax-3",
        "use_neural_net": False,
    },
    4: {
        "ai_type": AIType.MINIMAX,
        "randomness": 0.08,
        "think_time_ms": 2800,
        "profile_id": "v1-minimax-4-nnue",
        "use_neural_net": True,
    },
    5: {
        "ai_type": AIType.DESCENT,
        "randomness": 0.05,
        "think_time_ms": 4000,
        "profile_id": "ringrift_best_sq8_2p",
        "use_neural_net": True,
    },
    6: {
        "ai_type": AIType.DESCENT,
        "randomness": 0.02,
        "think_time_ms": 5500,
        "profile_id": "ringrift_best_sq8_2p",
        "use_neural_net": True,
    },
    7: {
        "ai_type": AIType.MCTS,
        "randomness": 0.0,
        "think_time_ms": 7500,
        "profile_id": "v1-mcts-7",
        "use_neural_net": False,
    },
    8: {
        "ai_type": AIType.MCTS,
        "randomness": 0.0,
        "think_time_ms": 9600,
        "profile_id": "ringrift_best_sq8_2p",
        "use_neural_net": True,
    },
    9: {
        "ai_type": AIType.GUMBEL_MCTS,
        "randomness": 0.0,
        "think_time_ms": 12600,
        "profile_id": "ringrift_best_sq8_2p",
        "use_neural_net": True,
    },
    10: {
        "ai_type": AIType.GUMBEL_MCTS,
        "randomness": 0.0,
        "think_time_ms": 16000,
        "profile_id": "ringrift_best_sq8_2p",
        "use_neural_net": True,
    },
}


def _get_difficulty_profile(difficulty: int) -> DifficultyProfile:
    """
    Return the canonical difficulty profile for the given ladder level.

    Difficulty is clamped into [1, 10] so that out-of-range values still map
    to a well-defined profile instead of silently diverging between callers.
    """
    if difficulty < 1:
        effective = 1
    elif difficulty > 10:
        effective = 10
    else:
        effective = difficulty

    return _CANONICAL_DIFFICULTY_PROFILES[effective]


def _generic_profile_use_neural_net(
    profile: DifficultyProfile,
    ai_type: AIType,
    num_players: int | None,
) -> bool:
    """Neural flag for a request with no board-specific ladder tier.

    The generic profiles are the square8 2-player ladder. Their level 4
    runs minimax with NNUE; with 3-4 players that would load the 3-4p
    NNUE, which lost to the hand-written evaluation on square8 (15 Dec
    2026: 30% of 3p games vs fair 33%, 14% of 4p vs fair 25%). So minimax
    for 3-4 players uses the hand-written evaluation here.
    """
    use_nn = bool(profile.get("use_neural_net", False))
    if use_nn and ai_type == AIType.MINIMAX and (num_players or 0) >= 3:
        logger.info(
            "No ladder tier for this %s-player request; minimax uses the "
            "hand-written evaluation instead of the 3-4p NNUE",
            num_players,
        )
        return False
    return use_nn


def _select_ai_type(difficulty: int) -> AIType:
    """Auto-select AI type based on canonical difficulty mapping."""
    return _get_difficulty_profile(difficulty)["ai_type"]


def _get_randomness_for_difficulty(difficulty: int) -> float:
    """Get randomness factor for difficulty level from canonical profile."""
    return _get_difficulty_profile(difficulty)["randomness"]


# The players this service can build. A request for any other name is refused, also
# for one added to AIType later, because another player's move under that name would
# mislead the caller. The website's test for creating games reads this list.
_PLAYABLE_AI_TYPES = frozenset({
    AIType.RANDOM,
    AIType.HEURISTIC,
    AIType.MINIMAX,
    AIType.GPU_MINIMAX,
    AIType.MAXN,
    AIType.BRS,
    AIType.MCTS,
    AIType.GUMBEL_MCTS,
    AIType.DESCENT,
})


def _plays_as_named(ai_type: AIType) -> bool:
    return ai_type in _PLAYABLE_AI_TYPES or (ai_type == AIType.NEURAL_DEMO and neural_demo_enabled())


def _create_ai_for_request(ai_type: AIType, player_number: int, config: AIConfig, board_type: BoardType):
    """Build the player for a live move.

    The level's own network is checked before this point. Only a request that
    names MCTS itself can still meet a wrong file: it plays without the network
    and the response reports requested_neural_net_unavailable. Scripts call
    _create_ai_instance, which stops. MaxN and BRS stop on their first move
    unless told otherwise, which only this function does.
    """
    try:
        ai = _create_ai_instance(ai_type, player_number, config, board_type=board_type)
        if ai_type in (AIType.MAXN, AIType.BRS):
            ai.require_trained_network = False
    except LinkedModelCorruptionError:
        raise
    except ModelCorruptionError:
        required = os.getenv("RINGRIFT_REQUIRE_NEURAL_NET", "").lower() in {"1", "true", "yes", "on"}
        if ai_type != AIType.MCTS or required:
            raise
        logger.warning("MCTS network failed its checksum; playing without it", exc_info=True)
        config = config.model_copy(update={"use_neural_net": False})
        ai = _create_ai_instance(ai_type, player_number, config, board_type=board_type)
    if ai_type == AIType.MCTS:
        ai.keep_finished_tree = False  # only training code reads it
    return ai


def _create_ai_instance(
    ai_type: AIType,
    player_number: int,
    config: AIConfig,
    board_type: "BoardType | None" = None,
):
    """Factory function to create AI instances.

    Args:
        board_type: Required for neural-net-backed AI types (Gumbel MCTS,
            MCTS, Descent) to select the correct model class (HexNeuralNet_v2
            for hex boards, RingRiftCNN_v2 for square boards). If None,
            defaults to SQUARE8 for backward compatibility.
    """
    if ai_type == AIType.RANDOM:
        return RandomAI(player_number, config)
    elif ai_type == AIType.HEURISTIC:
        return HeuristicAI(player_number, config)
    elif ai_type == AIType.MINIMAX:
        from .ai.minimax_ai import MinimaxAI

        return MinimaxAI(player_number, config)
    elif ai_type == AIType.GPU_MINIMAX:
        from .ai.gpu_minimax_ai import GPUMinimaxAI

        return GPUMinimaxAI(player_number, config)
    elif ai_type == AIType.MAXN:
        from .ai.maxn_ai import MaxNAI

        return MaxNAI(player_number, config)
    elif ai_type == AIType.BRS:
        from .ai.maxn_ai import BRSAI

        return BRSAI(player_number, config)
    elif ai_type == AIType.MCTS:
        from .ai.mcts_ai import MCTSAI

        effective_config = config
        if board_type is not None:
            board_type_value = (
                board_type.value if hasattr(board_type, "value") else str(board_type)
            )
            if config.board_type != board_type_value:
                effective_config = config.model_copy(update={"board_type": board_type_value})

        return MCTSAI(player_number, effective_config)
    elif ai_type == AIType.GUMBEL_MCTS:
        from .ai.gumbel_mcts_ai import GumbelMCTSAI

        return GumbelMCTSAI(player_number, config, board_type=board_type)
    elif ai_type == AIType.DESCENT:
        effective_config = config
        if board_type is not None:
            board_type_value = (
                board_type.value if hasattr(board_type, "value") else str(board_type)
            )
            if config.board_type != board_type_value:
                effective_config = config.model_copy(update={"board_type": board_type_value})

        return DescentAI(player_number, effective_config)
    elif ai_type == AIType.NEURAL_DEMO and neural_demo_enabled():
        # Experimental / demo-only neural engine, never selected by the
        # canonical difficulty ladder.
        from .ai.neural_net import NeuralNetAI

        return NeuralNetAI(player_number, config)
    else:
        raise NetworkRequiredError(
            f"{ai_type.value} cannot play here: this service has no player of that name, or it is switched off"
        )


if __name__ == "__main__":
    import uvicorn

    # When run directly (e.g. via `python -m app.main`), bind to 0.0.0.0 and
    # respect AI_SERVICE_PORT if provided so that local runs and containers
    # share the same configuration surface as docker-compose.
    port_str = os.getenv("AI_SERVICE_PORT", "8001")
    try:
        port = int(port_str)
    except ValueError:
        port = 8001

    uvicorn.run(app, host="0.0.0.0", port=port)
