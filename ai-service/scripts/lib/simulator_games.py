"""Recognise games written by the GPU simulator, which only its importer can translate."""

from __future__ import annotations

from typing import Any

# "source" of games written by the GPU simulator.
SIMULATOR_SOURCES = frozenset({"run_gpu_selfplay.py", "gpu_canonical_export.py"})
SIMULATOR_ROUTE = (
    "This is a GPU simulator game. Its records need the importer's translation: run "
    "scripts/import_gpu_selfplay_to_db.py, then scripts/export_replay_dataset.py"
)


def is_simulator_game(record: Any) -> bool:
    """True for a labelled simulator game, or one that still has the simulator's own move names.

    The simulator's first files (December 2025) have no label.
    """
    if not isinstance(record, dict):
        return False
    if record.get("source") in SIMULATOR_SOURCES:
        return True
    moves = record.get("moves")
    first = moves[0] if isinstance(moves, list) and moves else None
    return isinstance(first, dict) and "move_type" in first and "type" not in first
