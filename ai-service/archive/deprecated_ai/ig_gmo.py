"""Legacy ig_gmo imports and pickle references use the installed implementation."""

import warnings as _warnings

from app.ai import _deprecated_ig_gmo as _impl

_warnings.warn(
    "archive.deprecated_ai.ig_gmo is deprecated. Use app.ai.ig_gmo for compatibility.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [name for name in vars(_impl) if not name.startswith("_")]


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
