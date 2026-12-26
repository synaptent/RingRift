"""No code in app/ or scripts/ may use a global name its file never defines.

Such a name raises NameError only when the line runs. Here that was mostly in
error handling or behind a broad ``except``, so nobody noticed.
"""

from __future__ import annotations

import builtins
import dis
from collections.abc import Iterator
from pathlib import Path
from types import CodeType

ROOT = Path(__file__).resolve().parents[2]

# Found but not repaired yet. Remove a line when its file is repaired; add none.
KNOWN = {
    "app/coordination/training_executor_actions.py: extract_config_from_path",
    "app/distributed/unified_data_sync.py: OrchestratorRole",
    "app/distributed/unified_data_sync.py: TransferPriority",
    "scripts/p2p/voter_health_monitor.py: safe_create_task",
    "scripts/unified_loop/training.py: logger",
}
ALWAYS_THERE = set(dir(builtins)) | {"__file__", "__path__", "__class__", "__module__", "__qualname__"}


def _nested(code: CodeType) -> Iterator[CodeType]:
    yield code
    for const in code.co_consts:
        if isinstance(const, CodeType):
            yield from _nested(const)


def undefined_names(source: str, filename: str = "<test>") -> set[str]:
    """Names the compiled code looks up globally but nothing in the file sets."""
    module = compile(source, filename, "exec", dont_inherit=True)
    used: set[str] = set()
    defined = set(ALWAYS_THERE)
    for code in _nested(module):
        for step in dis.get_instructions(code):
            if step.opname == "LOAD_GLOBAL":
                used.add(step.argval)
            elif step.opname == "STORE_GLOBAL" or (step.opname == "STORE_NAME" and code is module):
                defined.add(step.argval)
            elif step.opname == "IMPORT_STAR" or step.argrepr == "INTRINSIC_IMPORT_STAR":
                return set()
    return used - defined


def test_the_check_sees_a_missing_import_in_an_except_clause() -> None:
    source = "def f():\n    try:\n        g()\n    except aiohttp.ClientError:\n        pass\ndef g(): ...\n"
    assert undefined_names(source) == {"aiohttp"}
    assert not undefined_names("import aiohttp\n" + source)


def test_no_undefined_names() -> None:
    found = {
        f"{path.relative_to(ROOT).as_posix()}: {name}"
        for package in ("app", "scripts")
        for path in (ROOT / package).rglob("*.py")
        if "archive" not in path.parts
        for name in undefined_names(path.read_text(encoding="utf-8"), str(path))
    }
    assert found - KNOWN == set(), "used but never defined"
    assert KNOWN - found == set(), "repaired: remove from KNOWN"
