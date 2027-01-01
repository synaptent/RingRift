#!/usr/bin/env python3
"""Compile the bot programs (app/ai/bot_program.py) next to their sources.

    python app/ai/native/build_bots.py [output folder]

Needs a C++17 compiler (as build.py). Nothing runs this at import time: without
the programs a level that names one plays as it does without it.

The sources in bots/ come from the rule studies of December 2026, as they were
in the matches that ranked them: rules.h (their own turn engine), tree.cpp (a
tree search with a fitted judgement, weights/) and styles.cpp (six styles of
play, set by hand). style_turn.cpp gives the styles the same way of being called.
New since: clock.h, a limit on the clock, after which both answer with the best turn they have;
and stacks that leave a ring behind (rulesOptions.leaveRing), 1 January 2027.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

if __package__:
    from .build import find_compiler
else:
    from build import find_compiler

SOURCES = Path(__file__).resolve().parent / "bots"
PROGRAMS = ("tree", "style_turn")


def build_bots(output: Path = SOURCES) -> list[Path]:
    compiler = find_compiler()
    if compiler is None:
        raise RuntimeError("no C++ compiler found")
    built = []
    for name in PROGRAMS:
        program = Path(output) / f"_{name}"
        partial = program.with_name(f"{program.name}.{os.getpid()}.tmp")
        subprocess.run([compiler, "-std=c++17", "-O3", "-w", str(SOURCES / f"{name}.cpp"), "-o", str(partial)], check=True)
        os.replace(partial, program)
        built.append(program)
    return built


if __name__ == "__main__":
    print(*build_bots(Path(sys.argv[1]) if len(sys.argv) > 1 else SOURCES), sep="\n")
