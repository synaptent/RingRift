"""Every ``--help`` text can be printed.

argparse fills in help texts with the % operator, so a single "%" in one of
them makes ``--help`` crash. "%%" prints a percent sign.
"""

import ast
from collections import defaultdict
from pathlib import Path

import pytest

AI_SERVICE = Path(__file__).resolve().parents[3]


def _text(node: ast.AST) -> str | None:
    """Return the text of a string in the code, with a stand-in for each inserted value."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        return "".join(_text(part) or "" for part in node.values)
    if isinstance(node, ast.FormattedValue):
        # {value:.0%} writes a percent sign too
        return "1%" if node.format_spec and (_text(node.format_spec) or "").endswith("%") else "1"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left), _text(node.right)
        return None if left is None or right is None else left + right
    return None


def faulty_help_texts(source: str) -> list[str]:
    """List the help texts that argparse can't print, each with its line."""
    faults = []
    for call in ast.walk(ast.parse(source)):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
            continue
        if call.func.attr not in ("add_argument", "add_parser"):
            continue
        for keyword in call.keywords:
            text = _text(keyword.value) if keyword.arg == "help" else None
            if text is None:
                continue
            try:
                text % defaultdict(lambda: "1")
            except (TypeError, ValueError):
                faults.append(f"{keyword.value.lineno}: {text}")
    return faults


@pytest.mark.parametrize(
    ("help_text", "faulty"),
    [
        ('"at least 20% used"', True),
        ('"at least 20%% used"', False),
        ('"rate (default: %(default)s)"', False),
        ('f"rate (default: {RATE:.0%})"', True),
        ('f"rate (default: {RATE:.0%}%)"', False),
    ],
)
def test_the_check_itself(help_text, faulty):
    assert bool(faulty_help_texts(f"parser.add_argument('--x', help={help_text})")) is faulty


def test_every_help_text_can_be_printed():
    faults = []
    for folder in ("app", "scripts"):
        for path in sorted((AI_SERVICE / folder).rglob("*.py")):
            source = path.read_text(encoding="utf-8", errors="ignore")
            if "%" in source and "add_argument" in source:
                faults += [f"{path.relative_to(AI_SERVICE)}:{fault}" for fault in faulty_help_texts(source)]
    assert not faults, "Write %% for a percent sign:\n" + "\n".join(faults)
