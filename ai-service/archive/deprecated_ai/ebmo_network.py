"""Legacy ebmo_network imports and pickle references use the installed implementation."""

import warnings as _warnings

from app.ai import _deprecated_ebmo_network as _impl

_warnings.warn(
    "archive.deprecated_ai.ebmo_network is deprecated. Use app.ai.ebmo_network for compatibility.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = _impl.__all__


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
