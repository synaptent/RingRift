"""For tests of the merges whose made-up games are only the first few moves of a game."""

from __future__ import annotations

import pytest


def every_game_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the replay check of the canonical databases pass every game. Everything else of it still runs."""
    monkeypatch.setattr("app.coordination.canonical_replay_check.find_problem", lambda _conn, _game_id: None)
