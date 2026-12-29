"""API Routes for RingRift AI Service.

This package contains modular route definitions organized by domain:
- replay: Game replay and recording endpoints
- ai: AI move selection and evaluation endpoints (to be extracted)
- admin: Administrative endpoints (to be extracted)

Usage:
    from app.routes import replay_router, include_all_routes

    # Include individual routers
    app.include_router(replay_router, prefix="/replay")

    # Or include all routes at once
    include_all_routes(app, verify_admin=verify_admin_api_key)

Route Organization (December 2025):
    Routes are organized to keep main.py lean while maintaining
    backwards compatibility. Large endpoint groups should be
    extracted to their own modules.

Migration Guide:
    To extract routes from main.py:

    1. Create a new module (e.g., routes/ai.py)
    2. Create a router: router = APIRouter(prefix="/ai", tags=["ai"])
    3. Move endpoint functions with their decorators
    4. Update imports in the new module
    5. Add router to this __init__.py
    6. Call include_all_routes(app) in main.py or include individually
"""

from collections.abc import Callable

from fastapi import Depends, FastAPI, HTTPException

# Import existing routers
from app.routes.replay import router as replay_router
from app.routes.cluster import admin_router as cluster_admin_router
from app.routes.cluster import router as cluster_router
from app.routes.training import router as training_router
from app.routes.game_review import router as game_review_router
from app.routes.human_games import router as human_games_router
from app.routes.online_learning import router as online_learning_router

__all__ = [
    "include_all_routes",
    "replay_router",
    "cluster_router",
    "training_router",
    "human_games_router",
    "online_learning_router",
]


def __dir__() -> list[str]:
    """Expose the intended routes surface for discoverability."""

    return sorted(set(globals()) | set(__all__))


def _review_unavailable() -> None:
    raise HTTPException(
        status_code=403, detail="Administrator review is not configured"
    )


def include_all_routes(
    app: FastAPI, *, verify_admin: Callable = _review_unavailable
) -> None:
    """Include all route modules in the FastAPI app.

    This function provides a single entry point for including all
    modular routes. New route modules should be added here.

    Args:
        app: FastAPI application instance
    """
    app.include_router(game_review_router, dependencies=[Depends(verify_admin)])

    # Replay routes
    app.include_router(replay_router, tags=["replay"])

    # Cluster monitoring routes (added Dec 2025)
    app.include_router(cluster_router, prefix="/api", tags=["cluster"])
    app.include_router(
        cluster_admin_router,
        prefix="/api",
        tags=["cluster"],
        dependencies=[Depends(verify_admin)],
    )

    # Training status routes (added Dec 2025 - Phase 15)
    app.include_router(training_router, prefix="/api", tags=["training"])

    # Human holdout inspection and historical models are administrative data.
    app.include_router(
        human_games_router,
        prefix="/api",
        tags=["human-games"],
        dependencies=[Depends(verify_admin)],
    )

    # Online learning routes (added Jan 2026)
    app.include_router(
        online_learning_router,
        prefix="/api",
        tags=["online-learning"],
        dependencies=[Depends(verify_admin)],
    )

    # Note: AI and admin routes are still in main.py
    # They should be extracted as separate routers following
    # the same pattern as replay_router.
    #
    # Extraction priority (by endpoint count):
    # 1. Admin routes (/admin/*) - 10 endpoints
    # 2. AI routes (/ai/*) - 6 endpoints
    # 3. Rules routes (/rules/*) - 1 endpoint
    # 4. Internal routes (/internal/*) - 1 endpoint
