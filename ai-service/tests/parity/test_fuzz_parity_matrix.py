"""Smoke test for scripts/fuzz_parity_matrix.py: tiny square8 2p games, 0 divergences."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import scripts.fuzz_parity_matrix as fz  # noqa: E402
from scripts.fuzz_parity_matrix import run_matrix  # noqa: E402

needs_node = pytest.mark.skipif(
    shutil.which("npx") is None or shutil.which("node") is None,
    reason="node/npx not available for TS replay",
)


def test_missing_checker_summary_exits_1(tmp_path, monkeypatch):
    """A cell whose checker produced no summary must fail the run, not pass it."""
    info = {
        "board": "square8",
        "players": 2,
        "games_attempted": 1,
        "games_skipped": 0,
        "games": 1,
        "moves": 5,
        "divergent_games": 0,
        "seconds": 0.0,
        "slow_games": [],
        "errors": ["parity check produced no summary"],
    }
    monkeypatch.setattr(fz, "run_cell", lambda *a, **k: (dict(info), []))
    assert fz.main(["--boards", "square8", "--players", "2", "--games", "1", "--out-dir", str(tmp_path)]) == 1
    monkeypatch.setattr(fz, "run_cell", lambda *a, **k: (dict(info, errors=[], games_skipped=1), []))
    assert fz.main(["--boards", "square8", "--players", "2", "--games", "1", "--out-dir", str(tmp_path)]) == 1
    monkeypatch.setattr(fz, "run_cell", lambda *a, **k: (dict(info, errors=[]), []))
    assert fz.main(["--boards", "square8", "--players", "2", "--games", "1", "--out-dir", str(tmp_path)]) == 0


@needs_node
def test_fuzz_matrix_square8_2p_smoke(tmp_path):
    summary = run_matrix(["square8"], [2], games=2, seed_base=1222, max_moves=400, out_dir=tmp_path, timeout=300)
    on_disk = json.loads((tmp_path / "summary.json").read_text())
    assert on_disk == summary
    assert (tmp_path / "mismatches.jsonl").exists()
    assert len(summary["cells"]) == 1
    cell = summary["cells"][0]
    assert {"board", "players", "games", "moves", "divergent_games", "seconds"} <= set(cell)
    assert cell["errors"] == [], cell["errors"]
    assert cell["games_attempted"] == 2
    assert cell["games"] + cell["games_skipped"] == 2
    assert cell["games"] >= 1
    assert cell["moves"] > 0
    assert summary["total_divergent_games"] == 0
    assert (tmp_path / "mismatches.jsonl").read_text() == ""
    assert cell["engine_mode"] == "random-only"
    cov = cell["coverage"]
    assert cov["move_types"], cov
    assert sum(cov["move_types"].values()) == cell["moves"]
    assert summary["coverage"]["move_types"] == cov["move_types"]
    assert cov["territory"]["regions_available_gt1"] is None


@needs_node
def test_fuzz_matrix_square8_2p_heuristic_only(tmp_path):
    summary = run_matrix(
        ["square8"],
        [2],
        games=1,
        seed_base=1222,
        max_moves=400,
        out_dir=tmp_path,
        timeout=300,
        engine_mode="heuristic-only",
    )
    cell = summary["cells"][0]
    assert summary["engine_mode"] == cell["engine_mode"] == "heuristic-only"
    assert cell["errors"] == [], cell["errors"]
    assert summary["total_divergent_games"] == 0
    assert sum(cell["coverage"]["move_types"].values()) == cell["moves"]
