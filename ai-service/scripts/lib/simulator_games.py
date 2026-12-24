"""Recognise games written by the GPU simulator, which only its importer can translate."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

from scripts.lib.file_formats import open_jsonl_file

# "source" of games written by the GPU simulator.
SIMULATOR_SOURCES = frozenset({"run_gpu_selfplay.py", "gpu_canonical_export.py"})
SIMULATOR_ROUTE = (
    "This is a GPU simulator game. Its records need the importer's translation: run "
    "scripts/import_gpu_selfplay_to_db.py, then scripts/export_replay_dataset.py"
)


class SimulatorFileError(ValueError):
    """The file holds games from the GPU simulator. Nothing was written from it."""


def is_simulator_game(record: Any) -> bool:
    """True for a labelled simulator game, or one that still has the simulator's own move names.

    The simulator's first files (December 2025) have no label.
    """
    if not isinstance(record, dict):
        return False
    source = record.get("source")
    if isinstance(source, str) and source in SIMULATOR_SOURCES:
        return True
    moves = record.get("moves")
    first = moves[0] if isinstance(moves, list) and moves else None
    return isinstance(first, dict) and "move_type" in first and "type" not in first


def refuse_simulator_file(filepath: Path) -> None:
    """Raise SimulatorFileError if any line of the file is a GPU simulator game."""
    marks = [*SIMULATOR_SOURCES, '"move_type"']
    # A read error is left to the conversion, which counts it and reads the file again next time.
    with contextlib.suppress(OSError), open_jsonl_file(filepath) as f:
        for line_num, line in enumerate(f, 1):
            if not any(mark in line for mark in marks):
                continue
            # A damaged line is left to the conversion too.
            with contextlib.suppress(json.JSONDecodeError, RecursionError):
                if is_simulator_game(json.loads(line)):
                    raise SimulatorFileError(f"line {line_num} is a GPU simulator game")


class RefusedFiles:
    """Record of refused files, so that a job that runs again and again reports each only once.

    One JSON line per refusal, only ever appended, so that two processes can share the record.
    """

    def __init__(self, record: Path):
        self.record = record
        self._entries = self._read()

    def _read(self) -> set[tuple[int, int, str]]:
        entries = set()
        lines = self.record.read_text(errors="replace").split("\n") if self.record.exists() else []
        for line in lines:
            # Skip a damaged line: at worst, a file is reported once more.
            with contextlib.suppress(ValueError, TypeError):
                size, mtime, path = json.loads(line)
                entries.add((size, mtime, path))
        return entries

    @staticmethod
    def _entry(path: Path) -> tuple[int, int, str]:
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns, str(path.resolve())

    def unchanged(self, path: Path) -> bool:
        """True if the file is still as it was when it was refused."""
        return self._entry(path) in self._entries

    def add(self, path: Path) -> bool:
        """Record a refusal. Returns True the first time this file is refused."""
        first = str(path.resolve()) not in self.paths()
        with self.record.open("a") as record:
            record.write(json.dumps(self._entry(path)) + "\n")
        return first

    def paths(self) -> set[str]:
        """Every file refused so far, by this process or another."""
        return {path for _size, _mtime, path in self._read()}
