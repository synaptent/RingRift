"""Tests for the baseline Square-8 2-player NN training script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scripts.run_nn_training_baseline as nn_baseline

# Keep demo runs fast to avoid heavy work in CI.
TEST_TIMEOUT_SECONDS = 60


@pytest.mark.timeout(TEST_TIMEOUT_SECONDS)
def test_run_nn_training_baseline_demo_writes_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Smoke test that the baseline NN script writes a demo report without real training."""
    run_dir = tmp_path / "nn_demo"
    recorded: list[tuple[str, str]] = []

    def _fake_train_model(config, data_path, save_path, **_kwargs) -> None:
        recorded.append((str(data_path), str(save_path)))
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")

    monkeypatch.setattr(nn_baseline, "train_model", _fake_train_model, raising=True)

    argv = [
        "--board",
        "square8",
        "--num-players",
        "2",
        "--run-dir",
        str(run_dir),
        "--demo",
        "--seed",
        "123",
    ]

    rc = nn_baseline.main(argv)
    assert rc == 0
    assert len(recorded) == 1

    report_path = run_dir / "nn_training_report.json"
    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["board"] == "square8"
    assert report["num_players"] == 2
    assert report["mode"] == "demo"
    assert isinstance(report.get("model_id"), str)

    # Check training_params structure (new format)
    training_params = report["training_params"]
    assert training_params["board_type"] == "SQUARE8"
    assert training_params["epochs_per_iter"] == 1
    assert training_params["seed"] == 123

    # Demo run should specify a data_path (dummy file that triggers synthetic data)
    assert "data_path" in report
    assert isinstance(report["data_path"], str)
    assert recorded[0][0] == report["data_path"]

    # Metrics should record epochs run
    metrics = report["metrics"]
    assert metrics["train_epochs_run"] == 1


