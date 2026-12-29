"""Legacy ebmo_ai imports and pickle references use the installed implementation."""

import warnings as _warnings

from app.ai import _deprecated_ebmo_ai as _impl

_warnings.warn(
    "archive.deprecated_ai.ebmo_ai is deprecated. Use app.ai.ebmo_ai for compatibility.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = _impl.__all__


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
