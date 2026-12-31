"""Find the parts of the coordination system that already run in this service.

The usual get_...() functions create the part when it is missing. That can start a
thread, register for events or open a database. A status request must not do that, so
the routes that only read use these functions. Each returns the existing object, or
None when the part is not running here.

They look only at modules that are already loaded: a part whose module was never
imported cannot be running, and importing it has effects of its own.
"""

from __future__ import annotations

import sys
from typing import Any


def _existing(module_name: str, variable: str) -> Any | None:
    return getattr(sys.modules.get(module_name), variable, None)


def running_event_router() -> Any | None:
    return _existing("app.coordination.event_router", "_router")


def running_cluster_manifest() -> Any | None:
    return _existing("app.distributed.cluster_manifest", "_cluster_manifest")


def running_sync_daemon() -> Any | None:
    """Return the shared sync daemon. The daemon manager runs one of its own."""
    return _existing("app.coordination.auto_sync_daemon", "_auto_sync_daemon")


def running_daemon_manager() -> Any | None:
    manager_class = _existing("app.coordination.daemon_manager", "DaemonManager")
    return None if manager_class is None else manager_class._instances.get(manager_class)


def running_backpressure_monitor() -> Any | None:
    return _existing("app.coordination.backpressure", "_backpressure_monitor")


def running_component_registry() -> Any | None:
    return _existing("app.core.component_registry", "_registry")


def running_feedback_accelerator() -> Any | None:
    return _existing("app.training.feedback_accelerator", "_accelerator")


def running_sync_coordinator() -> Any | None:
    cls = _existing("app.distributed.sync_coordinator", "SyncCoordinator")
    return None if cls is None else getattr(cls, "_instance", None)


def running_health_manager() -> Any | None:
    cls = _existing("app.coordination.unified_health_manager", "UnifiedHealthManager")
    return None if cls is None else cls._instances.get(cls)


def running_bandwidth_manager() -> Any | None:
    cls = _existing("app.coordination.sync_bandwidth", "BandwidthManager")
    return None if cls is None else getattr(cls, "_instance", None)


def running_sync_facade() -> Any | None:
    cls = _existing("app.coordination.sync_facade", "SyncFacade")
    return None if cls is None else getattr(cls, "_instance", None)
