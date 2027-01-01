"""Two-process finished-tree parity tests split from ``test_finished_trees.py``.

Keeping the two-process matrix in its own module keeps both files well below the
per-file CI timeout without removing any search case.
"""

from __future__ import annotations

import pytest

from tests.unit.ai.test_finished_trees import _assert_moves_and_visits_are_the_same


@pytest.mark.parametrize("players", [2, 3, 4])
@pytest.mark.parametrize("incremental", [False, True])
def test_moves_and_visits_are_the_same_two_processes(
    monkeypatch,
    players: int,
    incremental: bool,
) -> None:
    """Two-process searches stay identical when the live service frees finished trees."""
    _assert_moves_and_visits_are_the_same(
        monkeypatch,
        players=players,
        incremental=incremental,
        processes=2,
    )
