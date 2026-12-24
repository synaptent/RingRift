"""De-duplication when combining training files that name the game of every row."""

from pathlib import Path

import numpy as np
import pytest

from app.training.npz_combiner import NPZCombinerConfig, combine_npz_files


@pytest.mark.parametrize("key", ["game_id", "game_ids"])
def test_combine_npz_dedup_keeps_every_move_of_a_game(tmp_path: Path, key: str) -> None:
    """Dedup drops games an earlier file supplied, never later moves of the same game."""
    paths = []
    for name, fill, ids in (("a", 1.0, ["g1", "g1", "g1", "g2"]), ("b", 9.0, ["g1", "g1", "g3", "g3"])):
        path = tmp_path / f"hex8_2p_{name}.npz"
        np.savez_compressed(
            path,
            features=np.full((4, 4, 8, 8), fill, dtype=np.float32),
            values=np.full((4,), fill, dtype=np.float32),
            **{key: np.asarray(ids)},
        )
        paths.append(path)
    out = tmp_path / "out.npz"

    res = combine_npz_files(paths, out, config=NPZCombinerConfig(deduplicate=True, freshness_weight=1.0))

    assert res.success is True
    with np.load(out, allow_pickle=True) as data:
        rows = sorted(zip(map(str, data[key]), data["values"].tolist()))
    # g1 comes whole from one file only; g2 and g3 are untouched.
    g1 = {value for gid, value in rows if gid == "g1"}
    assert len(g1) == 1
    assert [gid for gid, _ in rows] == ["g1"] * (3 if g1 == {1.0} else 2) + ["g2", "g3", "g3"]
