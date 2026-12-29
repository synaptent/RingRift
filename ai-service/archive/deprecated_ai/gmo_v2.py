"""Legacy gmo_v2 imports and pickle references use the installed implementation."""

import warnings as _warnings

from app.ai import _deprecated_gmo_v2 as _impl

_warnings.warn(
    "archive.deprecated_ai.gmo_v2 is deprecated. Use app.ai.gmo_v2 for compatibility.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [name for name in vars(_impl) if not name.startswith("_")]


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
