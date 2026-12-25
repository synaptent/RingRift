"""The script fills in what was never recorded, and leaves alone what was."""

import sqlite3

import numpy as np

from app.coordination.generation_tracker import GenerationTracker
from scripts import backfill_generation_tracking


def test_only_missing_numbers_are_filled_in(tmp_path, monkeypatch):
    database = tmp_path / "generations.db"
    tracker = GenerationTracker(database)
    recorded = [(None, 400), (3, 400), (0, 400), (0, 0), (None, None)]
    for games, samples in recorded:
        tracker.record_generation("model.pth", "square8", 2, training_games=games, training_samples=samples)
    np.savez(tmp_path / "square8_2p.npz", values=np.zeros(8000))

    monkeypatch.setattr(
        "sys.argv", ["backfill", "--db-path", str(database), "--training-dir", str(tmp_path)],
    )
    backfill_generation_tracking.main()

    rows = sqlite3.connect(database).execute(
        "SELECT training_games, training_samples FROM model_generations ORDER BY generation_id"
    ).fetchall()
    # The first number of games is unknown, not missing. The third is estimated from its own samples.
    assert rows == [(None, 400), (3, 400), (10, 400), (200, 8000), (200, 8000)]
