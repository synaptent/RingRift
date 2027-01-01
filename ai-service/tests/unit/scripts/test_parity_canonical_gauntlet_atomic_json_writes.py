"""Regression tests ensuring parity, canonical, and gauntlet CLI scripts write JSON atomically."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _failing_dump(_obj, fp, **_kwargs):
    fp.write('{"partial":')
    raise OSError("ENOSPC")


def test_parity_dump_state_bundle_preserves_existing_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dump_state_bundle must not truncate an existing bundle JSON if json.dump fails."""
    import scripts.check_ts_python_replay_parity as mod

    db_path = tmp_path / "sample.db"
    bundle_dir = tmp_path / "bundles"
    bundle_dir.mkdir()
    bundle_path = bundle_dir / "sample__g1__k2.state_bundle.json"
    original = {"game_id": "g1", "diverged_at": 2}
    bundle_path.write_text(json.dumps(original), encoding="utf-8")

    result = mod.GameParityResult(
        db_path=str(db_path),
        game_id="g1",
        total_moves_python=3,
        total_moves_ts=3,
        diverged_at=2,
        mismatch_kinds=["state_hash"],
        structure="good",
        structure_reason=None,
        python_summary=None,
        ts_summary=None,
    )

    monkeypatch.setattr(mod, "_get_python_state_for_ts_k", lambda *_a, **_kw: None)
    monkeypatch.setattr(mod, "_dump_ts_states_for_ks", lambda *_a, **_kw: None)
    monkeypatch.setattr(mod.json, "dump", _failing_dump)

    mod.dump_state_bundle(
        db=MagicMock(),
        db_path=db_path,
        game_id="g1",
        result=result,
        state_bundles_dir=bundle_dir,
        view_mode="post_move",
    )

    assert json.loads(bundle_path.read_text(encoding="utf-8")) == original
    assert [p.name for p in bundle_dir.iterdir()] == [bundle_path.name]


def test_two_stage_gauntlet_save_results_preserves_existing_files_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_stage1_results and save_stage2_results must not corrupt existing JSON on error."""
    import scripts.two_stage_gauntlet as mod
    from app.models import BoardType

    s1_dir = tmp_path / "stage1"
    s2_dir = tmp_path / "stage2"
    s1_dir.mkdir()
    s2_dir.mkdir()
    s1_file = s1_dir / "square8_2p_shard0.json"
    s2_file = s2_dir / "square8_2p_shard0.json"
    orig1 = {"stage": 1, "results": []}
    orig2 = {"stage": 2, "results": []}
    s1_file.write_text(json.dumps(orig1), encoding="utf-8")
    s2_file.write_text(json.dumps(orig2), encoding="utf-8")

    monkeypatch.setattr(mod, "STAGE1_DIR", s1_dir)
    monkeypatch.setattr(mod, "STAGE2_DIR", s2_dir)
    monkeypatch.setattr(mod.json, "dump", _failing_dump)

    with pytest.raises(OSError, match="ENOSPC"):
        mod.save_stage1_results([], BoardType.SQUARE8, 2, 0)
    with pytest.raises(OSError, match="ENOSPC"):
        mod.save_stage2_results([], BoardType.SQUARE8, 2, 0)

    assert json.loads(s1_file.read_text(encoding="utf-8")) == orig1
    assert json.loads(s2_file.read_text(encoding="utf-8")) == orig2
    assert [p.name for p in s1_dir.iterdir()] == [s1_file.name]
    assert [p.name for p in s2_dir.iterdir()] == [s2_file.name]


def test_parity_summary_json_preserves_existing_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """check_ts_python_replay_parity._main --summary-json must not truncate existing summary."""
    import sys

    import scripts.check_ts_python_replay_parity as mod

    summary_path = tmp_path / "summary.json"
    original = {"total_games_checked": 5, "passed_canonical_parity_gate": True}
    summary_path.write_text(json.dumps(original), encoding="utf-8")

    empty_db = tmp_path / "empty.db"
    mod.GameReplayDB(str(empty_db)).close()

    monkeypatch.setattr(mod.json, "dump", _failing_dump)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_ts_python_replay_parity.py",
            "--db",
            str(empty_db),
            "--mode",
            "legacy",
            "--compact",
            "--summary-json",
            str(summary_path),
        ],
    )

    with pytest.raises(OSError, match="ENOSPC"):
        mod.main()

    assert json.loads(summary_path.read_text(encoding="utf-8")) == original
    assert sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith("empty.db")) == [
        "summary.json"
    ]
