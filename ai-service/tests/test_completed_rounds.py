"""R172 vector and seat-order checks shared with the TypeScript engine."""
import json
from pathlib import Path

import pytest

from app.rules.completed_turns import completed_round_winner

VECTORS = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "r172-completed-rounds.json"


@pytest.mark.parametrize("case", json.loads(VECTORS.read_text()), ids=lambda case: case["name"])
def test_vectors(case):
    assert completed_round_winner([tuple(row) for row in case["turns"]], 3) == case["winner"]


@pytest.mark.parametrize("n,start,winner", [
    (n, start, winner) for n in (2, 3, 4) for start in range(1, n+1) for winner in range(1, n+1)
])
def test_rotation(n, start, winner):
    rotation, able = (1 << n) - 1, 1 << (winner - 1)
    seats = [1+(start+i-1) % n for i in range(3*n)]
    rows = [(p, rotation, able, int(p == winner), rotation, able) for p in seats]
    assert completed_round_winner(rows[:2*n], 2) == winner
    assert completed_round_winner(rows[:-1], 3) is None
    assert completed_round_winner(rows, 3) == winner
