"""The singleton helpers live in ``app.utils.singleton_mixin``.

This path keeps working and gives the same objects, so there is one table of instances.
"""

from app.utils.singleton_mixin import (
    LazySingletonMixin,
    ResilientSingletonMixin,
    SingletonMeta,
    SingletonMixin,
    ThreadSafeSingletonMixin,
    create_singleton_accessors,
    singleton,
    with_singleton_health_check,
)

__all__ = [
    "LazySingletonMixin",
    "ResilientSingletonMixin",
    "SingletonMeta",
    "SingletonMixin",
    "ThreadSafeSingletonMixin",
    "create_singleton_accessors",
    "singleton",
    "with_singleton_health_check",
]
