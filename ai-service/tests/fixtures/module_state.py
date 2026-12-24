"""Let a test re-import or reload modules without affecting later tests."""

from __future__ import annotations

import contextlib
import importlib
import sys
from collections.abc import Iterator


@contextlib.contextmanager
def preserve_modules(*names: str) -> Iterator[None]:
    """Put the named modules back as they were when the block ends.

    Dropping a module from ``sys.modules`` and importing it again makes a second
    module object. A second package object lacks the submodules that were already
    imported, so patching ``package.submodule`` by name fails. Reloading keeps
    the module object but replaces its classes, so code that imported them
    earlier holds different ones.

    Each module is imported first, so there is always an original to return to.
    Enter this before patching the environment, or that import may read the
    patched values. Modules that cannot be imported here are left to the test.
    """
    saved = []
    for name in names:
        with contextlib.suppress(ImportError):
            module = importlib.import_module(name)
            saved.append((name, module, dict(vars(module))))
    try:
        yield
    finally:
        for name, module, namespace in saved:
            vars(module).clear()
            vars(module).update(namespace)
            sys.modules[name] = module
            parent, _, child = name.rpartition(".")
            if parent in sys.modules:
                setattr(sys.modules[parent], child, module)
            # Submodules first imported inside the block belong to the original too.
            for full_name, submodule in list(sys.modules.items()):
                package, _, child = full_name.rpartition(".")
                if package == name and child not in namespace:
                    setattr(module, child, submodule)
