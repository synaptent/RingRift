"""Regression tests for atomic JSON/text writes in gauntlet, promotion, and tournament scripts."""

from __future__ import annotations

import asyncio
import builtins
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import (
    apply_tier_promotion_plan,
    gauntlet_runner,
    run_diverse_tournaments,
    run_eval_tournaments,
)


class _PartialFailStream:
    """Wrap a text file handle so writing truncates/writes partial output then raises OSError."""

    def __init__(self, inner):
        self._inner = inner
        self._failed = False

    def write(self, data: str) -> int:
        if not self._failed and data:
            self._failed = True
            self._inner.write(data[:10])
            self._inner.flush()
            raise OSError("simulated disk full during write")
        return self._inner.write(data)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._inner.__exit__(exc_type, exc, tb)


def _patch_write_failure(monkeypatch: pytest.MonkeyPatch, target_dir: Path, fail_on_write: int = 1):
    """Fail the Nth text write open inside target_dir (direct or atomic staging)."""
    real_open = builtins.open
    real_path_open = Path.open
    resolved_dir = target_dir.resolve()
    write_calls = {"count": 0}

    def _should_fail(path: Path, mode: str) -> bool:
        if "w" not in mode or "b" in mode:
            return False
        resolved = path.resolve()
        in_direct_dir = resolved.parent == resolved_dir
        in_staging_dir = (
            resolved.parent.parent == resolved_dir
            and resolved.parent.name.startswith(".atomic-")
        )
        if not (in_direct_dir or in_staging_dir):
            return False
        write_calls["count"] += 1
        return write_calls["count"] == fail_on_write

    def failing_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if isinstance(file, (str, Path)) and _should_fail(Path(file), mode):
            return _PartialFailStream(handle)
        return handle

    def failing_path_open(self: Path, mode="r", *args, **kwargs):
        handle = real_path_open(self, mode, *args, **kwargs)
        if _should_fail(self, mode):
            return _PartialFailStream(handle)
        return handle

    monkeypatch.setattr(builtins, "open", failing_open)
    monkeypatch.setattr(Path, "open", failing_path_open)
    return write_calls


def _assert_no_atomic_leftovers(directory: Path) -> None:
    assert list(directory.glob(".atomic-*")) == []


def test_gauntlet_runner_status_and_result_writes_preserve_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status_dir = tmp_path / "status"
    status_dir.mkdir()
    status_file = status_dir / "gauntlet_status.json"
    prior_status = {"config": "square8_2p", "status": "idle"}
    status_file.write_text(json.dumps(prior_status), encoding="utf-8")

    monkeypatch.setattr(gauntlet_runner, "STATUS_FILE", status_file)
    _patch_write_failure(monkeypatch, status_dir, fail_on_write=1)
    # _write_status swallows exceptions; existing status must remain valid JSON.
    gauntlet_runner._write_status("square8_2p", "running", games=10)
    assert json.loads(status_file.read_text(encoding="utf-8")) == prior_status
    _assert_no_atomic_leftovers(status_dir)

    monkeypatch.undo()
    monkeypatch.setattr(gauntlet_runner, "STATUS_FILE", status_file)
    gauntlet_runner._write_status("square8_2p", "complete", games=10)
    assert json.loads(status_file.read_text(encoding="utf-8"))["status"] == "complete"
    _assert_no_atomic_leftovers(status_dir)

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    result_file = results_dir / "gauntlet_square8_2p.json"
    prior_result = {"config_key": "square8_2p", "estimated_elo": 1500}
    result_file.write_text(json.dumps(prior_result), encoding="utf-8")

    monkeypatch.undo()
    monkeypatch.setattr(gauntlet_runner, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(
        gauntlet_runner.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    _patch_write_failure(monkeypatch, results_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        gauntlet_runner.push_result(
            "square8_2p",
            {"config_key": "square8_2p", "estimated_elo": 1620},
        )
    assert json.loads(result_file.read_text(encoding="utf-8")) == prior_result
    _assert_no_atomic_leftovers(results_dir)

    monkeypatch.undo()
    monkeypatch.setattr(gauntlet_runner, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(
        gauntlet_runner.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    gauntlet_runner.push_result(
        "square8_2p",
        {"config_key": "square8_2p", "estimated_elo": 1620},
    )
    assert json.loads(result_file.read_text(encoding="utf-8"))["estimated_elo"] == 1620
    _assert_no_atomic_leftovers(results_dir)


def test_apply_tier_promotion_plan_writes_preserve_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary_file = tmp_path / apply_tier_promotion_plan.PROMOTION_SUMMARY_FILENAME
    prior_summary = {"tier": "D2", "decision": "reject"}
    summary_file.write_text(json.dumps(prior_summary), encoding="utf-8")

    ladder_info = {
        "difficulty": 4,
        "ladder_model_id": "model_old",
        "candidate_model_id": "model_new",
    }

    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        apply_tier_promotion_plan._write_promotion_summary(
            out_dir=str(tmp_path),
            tier="D4",
            board_label="square8",
            num_players=2,
            ladder_info=ladder_info,
            decision="promote",
            registry_path=str(tmp_path / "registry.json"),
            status_after_update="promoted",
        )
    assert json.loads(summary_file.read_text(encoding="utf-8")) == prior_summary
    _assert_no_atomic_leftovers(tmp_path)

    guide_file = tmp_path / apply_tier_promotion_plan.PROMOTION_PATCH_GUIDE_FILENAME
    prior_guide = "PRIOR PATCH GUIDE CONTENT\n"
    guide_file.write_text(prior_guide, encoding="utf-8")

    monkeypatch.undo()
    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        apply_tier_promotion_plan._write_patch_guide(
            out_dir=str(tmp_path),
            tier="D4",
            board_label="square8",
            num_players=2,
            ladder_info=ladder_info,
            decision="promote",
            registry_path=str(tmp_path / "registry.json"),
            dry_run=False,
        )
    assert guide_file.read_text(encoding="utf-8") == prior_guide
    _assert_no_atomic_leftovers(tmp_path)

    monkeypatch.undo()
    apply_tier_promotion_plan._write_promotion_summary(
        out_dir=str(tmp_path),
        tier="D4",
        board_label="square8",
        num_players=2,
        ladder_info=ladder_info,
        decision="promote",
        registry_path=str(tmp_path / "registry.json"),
        status_after_update="promoted",
    )
    apply_tier_promotion_plan._write_patch_guide(
        out_dir=str(tmp_path),
        tier="D4",
        board_label="square8",
        num_players=2,
        ladder_info=ladder_info,
        decision="promote",
        registry_path=str(tmp_path / "registry.json"),
        dry_run=False,
    )
    assert json.loads(summary_file.read_text(encoding="utf-8"))["decision"] == "promote"
    assert "model_new" in guide_file.read_text(encoding="utf-8")
    _assert_no_atomic_leftovers(tmp_path)


def test_run_eval_tournaments_report_write_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "eval_run"
    run_dir.mkdir()
    report_file = run_dir / "eval_report.json"
    prior_report = {"total_games": 2, "mode": "demo"}
    report_file.write_text(json.dumps(prior_report), encoding="utf-8")

    def _patch_eval() -> None:
        monkeypatch.setattr(
            run_eval_tournaments,
            "get_eval_pool_config",
            lambda _name: SimpleNamespace(board_type="square8", num_players=2),
        )
        monkeypatch.setattr(
            run_eval_tournaments,
            "load_eval_pool",
            lambda **_kwargs: [SimpleNamespace(id="s1")],
        )
        monkeypatch.setattr(
            run_eval_tournaments,
            "_run_tournament_on_pool",
            lambda **_kwargs: {"total_games": 10, "mode": "demo"},
        )
        monkeypatch.setattr(
            run_eval_tournaments,
            "_build_report_filename",
            lambda **_kwargs: "eval_report.json",
        )

    argv = ["--pool", "sq8_v1", "--tier", "D2", "--run-dir", str(run_dir), "--demo"]

    _patch_eval()
    _patch_write_failure(monkeypatch, run_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        run_eval_tournaments.main(argv)
    assert json.loads(report_file.read_text(encoding="utf-8")) == prior_report
    _assert_no_atomic_leftovers(run_dir)

    monkeypatch.undo()
    _patch_eval()
    rc = run_eval_tournaments.main(argv)
    assert rc == 0
    assert json.loads(report_file.read_text(encoding="utf-8"))["total_games"] == 10
    _assert_no_atomic_leftovers(run_dir)


def test_run_diverse_tournaments_results_write_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "diverse_out"
    out_dir.mkdir()
    results_file = out_dir / "round_1_results.json"
    prior_results = [{"host": "local", "games_completed": 1, "success": True}]
    results_file.write_text(json.dumps(prior_results), encoding="utf-8")

    cfg = run_diverse_tournaments.TournamentConfig(
        board_type="square8",
        num_players=2,
        num_games=4,
        output_path=str(out_dir / "sq8_2p.jsonl"),
    )
    fake_result = run_diverse_tournaments.TournamentResult(
        config=cfg,
        host="local",
        success=True,
        games_completed=4,
        samples_generated=40,
        duration_sec=1.2,
    )
    args = Namespace(
        board_types=["square8"],
        player_counts=[2],
        games_per_config=4,
        output_dir=str(out_dir),
        seed=42,
        rules="classic",
        dry_run=False,
        distributed=False,
        min_memory_gb=0,
        interval_hours=None,
    )

    monkeypatch.setattr(
        run_diverse_tournaments,
        "run_tournament_round_local",
        lambda _configs: [fake_result],
    )
    _patch_write_failure(monkeypatch, out_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        asyncio.run(run_diverse_tournaments.main_async(args))
    assert json.loads(results_file.read_text(encoding="utf-8")) == prior_results
    _assert_no_atomic_leftovers(out_dir)

    monkeypatch.undo()
    monkeypatch.setattr(
        run_diverse_tournaments,
        "run_tournament_round_local",
        lambda _configs: [fake_result],
    )
    rc = asyncio.run(run_diverse_tournaments.main_async(args))
    assert rc == 0
    saved = json.loads(results_file.read_text(encoding="utf-8"))
    assert len(saved) == 1
    assert saved[0]["games_completed"] == 4
    _assert_no_atomic_leftovers(out_dir)
