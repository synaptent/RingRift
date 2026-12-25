"""Python application package for RingRift AI service.

This package contains the active Python implementation for inference,
parity-sensitive replay handling, training workflows, and the operational
coordination code that supports the current RingRift results.

Start with ``app/README.md`` for a human-oriented map of the package layout and
the distinction between active surfaces, compatibility facades, and archived
code that should not be imported from new modules.
"""
import sys

if sys.version_info < (3, 11):  # noqa: UP036 - for people who start it with an older Python
    raise RuntimeError(
        "RingRift's AI service needs Python 3.11 or newer. "
        f"This is Python {sys.version.split()[0]} ({sys.executable}). "
        "Create the virtual environment again with a newer Python; ai-service/setup.sh does this."
    )
