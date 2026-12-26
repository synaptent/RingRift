"""Examples in the guides call only functions that the daemon manager has.

This test only reads files. Nothing from the guides is run.
"""

import inspect
import re
from pathlib import Path

import pytest

from app.coordination.daemon_manager import DaemonManager

AI_SERVICE = Path(__file__).resolve().parents[3]
MANAGER = re.compile(r"(\w+)\s*=\s*(?:get_daemon_manager\(|DaemonManager(?:\(|\.get_instance\())")
GUIDES = sorted(
    path
    for path in [AI_SERVICE / "CLAUDE.md", *(AI_SERVICE / "docs").rglob("*.md"), *(AI_SERVICE / "scripts").rglob("*.md")]
    if "archive" not in str(path.relative_to(AI_SERVICE)) and MANAGER.search(path.read_text())
)


def test_there_are_guides():
    assert len(GUIDES) > 10


@pytest.mark.parametrize("guide", GUIDES, ids=lambda path: path.stem)
def test_the_daemon_manager_has_what_the_guide_calls(guide: Path):
    text = guide.read_text()
    managers = "|".join({*MANAGER.findall(text), "dm"})
    wrong = []
    for name, options in re.findall(rf"(?<![\w.])(?:{managers})\.(\w+)(?:\(([^()\n]*))?", text):
        call = getattr(DaemonManager, name, None)
        if call is None:
            wrong.append(name)
            continue
        wrong += [f"{name}({o}=)" for o in re.findall(r"(\w+)=", options) if o not in inspect.signature(call).parameters]
    assert not wrong, f"{guide.name} calls what the daemon manager doesn't have: {wrong}"
