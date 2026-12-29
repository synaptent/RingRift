#!/usr/bin/env python3
"""Compile the turn-search library next to its source.

    python app/ai/native/build.py [output]

Needs a C++11 compiler (CXX, else c++, g++ or clang++). Works on macOS and
Linux. Nothing runs this at import time: without the library the AI service
uses the Python search (app/ai/fast_turn_search.py).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "turn_search.cpp"
LIBRARY = HERE / "_turn_search.so"


def source_hash() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def find_compiler() -> str | None:
    names = [os.environ.get("CXX"), "c++", "g++", "clang++"]
    return next((path for name in names if name and (path := shutil.which(name))), None)


def build(output: Path = LIBRARY) -> Path:
    compiler = find_compiler()
    if compiler is None:
        raise RuntimeError("no C++ compiler found")
    output = Path(output)
    # Compile beside the target, then rename: a running service never sees half a file.
    partial = output.with_name(f"{output.name}.{os.getpid()}.tmp")
    subprocess.run(
        [compiler, "-std=c++11", "-O3", "-fPIC", "-shared", "-fvisibility=default",
         f'-DTURN_SEARCH_SOURCE="{source_hash()}"', str(SOURCE), "-o", str(partial),
         *(["-framework", "Accelerate"] if sys.platform == "darwin" else [])],
        check=True,
    )
    os.replace(partial, output)
    return output


if __name__ == "__main__":
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else LIBRARY))
