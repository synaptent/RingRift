"""Which files the disk clean-ups must leave in place."""

from __future__ import annotations

from pathlib import Path

_GAME_FILE_PARTS = (".jsonl", ".db", ".sqlite", ".bak")


def may_hold_games(path: Path) -> bool:
    """Whether a file can hold recorded games, judged by its name and folder.

    True for databases, rotated .bak backups, and move records, for logs and
    half-finished copies of them (soak.log.jsonl, x.db.tmp,
    gauntlet_x.2026-03-06.bak), and for everything in a quarantine folder. Such a
    file can be the only copy of a game, so a clean-up may report it but not delete it.
    """
    name = path.name.lower()
    return any(part in name for part in _GAME_FILE_PARTS) or any(
        "quarantine" in folder.lower() for folder in path.parts[:-1]
    )
