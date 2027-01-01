"""Regression tests for atomic JSON writes in ladder, lineage, feedback, and NNUE modules."""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
from typing import Any

import pytest

from app import model_lineage
from app.ai.nnue_policy import NNUEPolicyTrainer
from app.config import ladder_config
from app.integration.pipeline_feedback import PipelineFeedbackController
from app.models import BoardType
from app.training.curriculum_feedback import QualityFeedbackWatcher

_REAL_OPEN = builtins.open
_REAL_PATH_OPEN = Path.open


class _PartialFailStream:
    """Wrap a writable stream so the first write truncates/writes partial data then fails."""

    def __init__(self, inner: Any, message: str = "simulated disk full") -> None:
        self._inner = inner
        self._message = message

    def write(self, data: str) -> int:
        if data:
            self._inner.write(data[: min(len(data), 8)])
            self._inner.flush()
        raise OSError(self._message)

    def __enter__(self) -> _PartialFailStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return self._inner.__exit__(exc_type, exc, tb)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _patch_mid_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    target_dir: Path,
) -> None:
    """Fail the first write open inside target_dir (direct or .atomic-* staged)."""
    resolved_dir = target_dir.resolve()
    armed = {"active": True}

    def _is_target_write(path_obj: Path, mode: str) -> bool:
        if "w" not in mode:
            return False
        resolved = path_obj.resolve()
        if resolved.parent == resolved_dir:
            return True
        return (
            resolved.parent.parent == resolved_dir
            and resolved.parent.name.startswith(".atomic-")
        )

    def _maybe_wrap(handle: Any, path_obj: Path, mode: str) -> Any:
        if isinstance(handle, _PartialFailStream) or not armed["active"]:
            return handle
        if _is_target_write(path_obj, mode):
            armed["active"] = False
            return _PartialFailStream(handle)
        return handle

    def _patched_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = _REAL_OPEN(file, mode, *args, **kwargs)
        if isinstance(file, (str, os.PathLike)):
            return _maybe_wrap(handle, Path(file), mode)
        return handle

    def _patched_path_open(
        self: Path, mode: str = "r", *args: Any, **kwargs: Any
    ) -> Any:
        handle = _REAL_PATH_OPEN(self, mode, *args, **kwargs)
        return _maybe_wrap(handle, self, mode)

    monkeypatch.setattr(builtins, "open", _patched_open)
    monkeypatch.setattr(Path, "open", _patched_path_open)


def _leftover_staging_entries(directory: Path) -> list[str]:
    return [p.name for p in directory.iterdir() if p.name.startswith(".atomic-")]


def test_ladder_config_save_runtime_overrides_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "ladder"
    out_dir.mkdir()
    overrides_path = out_dir / "ladder_runtime_overrides.json"
    original = {"6_square8_2": {"model_id": "prev_model"}}
    overrides_path.write_text(json.dumps(original), encoding="utf-8")

    monkeypatch.setattr(ladder_config, "_RUNTIME_OVERRIDES_PATH", overrides_path)
    monkeypatch.setattr(
        ladder_config,
        "_RUNTIME_OVERRIDES",
        {(6, BoardType.SQUARE8, 2): {"model_id": "new_model"}},
    )

    _patch_mid_write_failure(monkeypatch, out_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        ladder_config.save_runtime_overrides()

    assert json.loads(overrides_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(ladder_config, "_RUNTIME_OVERRIDES_PATH", overrides_path)
    monkeypatch.setattr(
        ladder_config,
        "_RUNTIME_OVERRIDES",
        {(6, BoardType.SQUARE8, 2): {"model_id": "new_model"}},
    )
    ladder_config.save_runtime_overrides()
    assert json.loads(overrides_path.read_text(encoding="utf-8")) == {
        "6_square8_2": {"model_id": "new_model"}
    }
    assert _leftover_staging_entries(out_dir) == []


def test_pipeline_feedback_save_state_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "feedback"
    out_dir.mkdir()
    state_path = out_dir / "feedback_state.json"
    original = {
        "curriculum_weights": {"hex8_2p": 1.0},
        "temperature_multiplier": 1.0,
        "epochs_multiplier": 1.0,
        "games_per_worker_multiplier": 1.0,
        "elo_history": [],
        "plateau_count": 0,
        "parity_failure_rate": 0.0,
        "last_cmaes_trigger": 0.0,
        "last_nas_trigger": 0.0,
    }
    state_path.write_text(json.dumps(original), encoding="utf-8")

    controller = PipelineFeedbackController(state_path=state_path)
    controller.state.plateau_count = 3

    _patch_mid_write_failure(monkeypatch, out_dir)
    # _save_state logs and catches write errors; existing state file must stay valid.
    controller._save_state()

    assert json.loads(state_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    controller._save_state()
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["plateau_count"] == 3
    assert _leftover_staging_entries(out_dir) == []


def test_model_lineage_export_report_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "lineage.db"
    monkeypatch.setattr(model_lineage, "LINEAGE_DB_PATH", db_path)
    model_lineage.init_lineage_db()

    out_dir = tmp_path / "reports"
    out_dir.mkdir()
    report_path = out_dir / "lineage_report.json"
    original = {"models": [{"model_id": "prev"}], "stats": {"total_models": 1}}
    report_path.write_text(json.dumps(original), encoding="utf-8")

    _patch_mid_write_failure(monkeypatch, out_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        model_lineage.export_lineage_report(str(report_path))

    assert json.loads(report_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(model_lineage, "LINEAGE_DB_PATH", db_path)
    report = model_lineage.export_lineage_report(str(report_path))
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert report["stats"]["total_models"] == 0
    assert _leftover_staging_entries(out_dir) == []


def test_curriculum_quality_watcher_export_multipliers_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "multipliers"
    out_dir.mkdir()
    export_path = out_dir / "quality_budget_multipliers.json"
    original = {"multipliers": {"hex8_2p": 1.0}, "summaries": {}}
    export_path.write_text(json.dumps(original), encoding="utf-8")

    watcher = QualityFeedbackWatcher(
        feedback=object(),  # type: ignore[arg-type]
        auto_export=False,
        export_path=str(export_path),
    )
    watcher._budget_multipliers["hex8_2p"] = 1.35

    _patch_mid_write_failure(monkeypatch, out_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        watcher.export_multipliers_json()

    assert json.loads(export_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    watcher.export_multipliers_json()
    written = json.loads(export_path.read_text(encoding="utf-8"))
    assert written["multipliers"] == {"hex8_2p": 1.35}
    assert _leftover_staging_entries(out_dir) == []


def test_nnue_policy_save_learning_curves_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "curves"
    out_dir.mkdir()
    curves_path = out_dir / "learning_curves.json"
    original = {"train_loss": [0.9], "val_loss": [1.0]}
    curves_path.write_text(json.dumps(original), encoding="utf-8")

    trainer = NNUEPolicyTrainer.__new__(NNUEPolicyTrainer)
    trainer.history = {"train_loss": [0.4], "val_loss": [0.45]}

    _patch_mid_write_failure(monkeypatch, out_dir)
    with pytest.raises(OSError, match="simulated disk full"):
        trainer.save_learning_curves(str(curves_path))

    assert json.loads(curves_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    trainer.save_learning_curves(str(curves_path))
    assert json.loads(curves_path.read_text(encoding="utf-8")) == {
        "train_loss": [0.4],
        "val_loss": [0.45],
    }
    assert _leftover_staging_entries(out_dir) == []
