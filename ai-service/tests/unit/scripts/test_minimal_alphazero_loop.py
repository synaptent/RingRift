"""Focused tests for minimal_alphazero_loop experiment harness flags."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import minimal_alphazero_loop as loop


REPO_ROOT = Path(__file__).resolve().parents[4]
CRITICAL_LOOP_FILES = (
    "ai-service/scripts/minimal_alphazero_loop.py",
    "ai-service/scripts/jsonl_to_npz.py",
    "ai-service/scripts/lib/loop_self_healing.py",
    "ai-service/scripts/lib/minimal_loop_strategy.py",
    "ai-service/scripts/lib/model_quality_gate.py",
    "ai-service/scripts/lib/training_probes.py",
    "ai-service/app/training/train.py",
    "ai-service/app/training/env.py",
    "ai-service/app/ai/gumbel_mcts_ai.py",
)


def _write_iteration_npz(path: Path, marker: float) -> None:
    features = np.array([[[[marker]]]], dtype=np.float32)
    policy_targets = np.array([[1.0]], dtype=np.float32)
    value_targets = np.array([0.0], dtype=np.float32)
    np.savez_compressed(
        path,
        features=features,
        feature_version=np.asarray(2),
        policy_targets=policy_targets,
        value_targets=value_targets,
    )


def _run_loop_once(
    monkeypatch,
    tmp_path: Path,
    *,
    extra_args: list[str],
    iterations: int = 1,
    num_players: int = 2,
    skip_quality_gate: bool = True,
    existing_npz_markers: list[float] | None = None,
    existing_metrics: list[dict] | None = None,
    with_input_receipts: bool = False,
    supplemental_markers: list[float] | None = None,
    staged_eval_result: dict | None = None,
    train_error: str | None = None,
    check_quality: bool = False,
    candidate_bytes: bytes = b"candidate-model",
    best_bytes: bytes = b"seed-model",
    skip_write: bool = False,
    prior_combined: int | None = None,
    stalled_candidate: bool = False,
):
    work_dir = tmp_path / "work"
    work_dir.mkdir(exist_ok=True)
    start_model = tmp_path / "start.pth"
    start_model.write_bytes(best_bytes)

    if existing_npz_markers:
        for index, marker in enumerate(existing_npz_markers, start=1):
            _write_iteration_npz(work_dir / f"iter_{index:03d}.npz", marker)

    if prior_combined is not None:
        _write_iteration_npz(work_dir / f"combined_{prior_combined:03d}.npz", 999)

    if existing_metrics:
        if with_input_receipts:
            def with_receipt(row):
                path = work_dir / f"iter_{row['iteration']:03d}.npz"
                receipt = {"iteration_sha256": loop._digest_file(path)}
                return {**row, "training": {"training_data": receipt}}

            existing_metrics = [with_receipt(row) for row in existing_metrics]
        metrics_path = work_dir / "metrics.jsonl"
        metrics_path.write_text(
            "".join(json.dumps(row) + "\n" for row in existing_metrics),
            encoding="utf-8",
        )

    supplemental_dir = tmp_path / "supplemental"
    if supplemental_markers:
        supplemental_dir.mkdir()
        for index, marker in enumerate(supplemental_markers, start=1):
            _write_iteration_npz(supplemental_dir / f"supplemental_{index:03d}.npz", marker)

    heartbeats: list[dict] = []
    train_calls: list[dict] = []
    eval_calls: list[dict] = []
    export_markers: list[float] = []

    selfplay_files = []

    def fake_run_selfplay(model_path, n_games, out_path, budget, randomness=0.25):
        selfplay_files.append((out_path.name, out_path.read_bytes() if out_path.exists() else b""))
        if not out_path.exists():
            out_path.write_bytes(b'{"synthetic":true}\n')
        result = {
            "completed": n_games,
            "elapsed_s": 0.1,
            "budget_used": budget,
            "randomness": randomness,
        }
        for player in range(1, num_players + 1):
            result[f"p{player}_wins"] = player
        return result

    def fake_export_npz(jsonl_path, npz_path):
        marker = float(npz_path.stem.split("_")[-1])
        export_markers.append(marker)
        if not skip_write:
            _write_iteration_npz(npz_path, marker)
        return True

    def fake_train_model(
        npz_path,
        out_path,
        init_path,
        epochs,
        batch_size,
        lr,
        train_lr_scheduler,
        **train_kwargs,
    ):
        with np.load(npz_path, allow_pickle=True) as data:
            markers = data["features"][:, 0, 0, 0].tolist()
        train_calls.append(
            {
                "npz_name": Path(npz_path).name,
                "markers": markers,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "train_lr_scheduler": train_lr_scheduler,
                **train_kwargs,
            }
        )
        if train_error is not None:
            return {"error": train_error}
        if stalled_candidate:
            Path(out_path).touch()
        else:
            Path(out_path).write_bytes(candidate_bytes)
        return {"last_epoch_line": "Epoch [1/1], Train Loss: 0.1, Val Loss: 0.2"}

    def fake_evaluate(candidate_path, best_path, eval_games, budget, tracker=None):
        return {
            "win_rate": 0.50,
            "eval_games": eval_games,
            "budget": budget,
            "candidate_wins": 1,
            "best_wins": 1,
            "draws": 0,
        }

    def fake_staged_evaluate(
        candidate_path,
        best_path,
        budget,
        tracker=None,
        promote_threshold_cap=None,
        checkpoint_path=None,
        **extra_kwargs,
    ):
        # checkpoint_path was added by commit 69fc25aa0 (game-granular resume
        # for selfplay + eval). Accept it here so these tests keep working
        # after production adds new keyword-only params to staged_evaluate.
        # Any additional future kwargs fall into **extra_kwargs — we record
        # them so a surprise param is visible in the test output rather than
        # silently crashing the whole loop.
        eval_calls.append(
            {
                "candidate_path": candidate_path,
                "best_path": best_path,
                "budget": budget,
                "promote_threshold_cap": promote_threshold_cap,
                "checkpoint_path": checkpoint_path,
                "extra_kwargs": dict(extra_kwargs) if extra_kwargs else {},
            }
        )
        result = {
            "win_rate": 0.50,
            "budget": budget,
            "candidate_wins": 1,
            "best_wins": 1,
            "draws": 0,
            "games_played": 50,
            "decision": "reject",
            "decision_stage": 1,
        }
        if promote_threshold_cap is not None:
            result["promote_threshold_cap"] = promote_threshold_cap
        if staged_eval_result:
            result.update(staged_eval_result)
        return {
            **result,
        }

    def fake_push_heartbeat(node_id, config_key, iteration, elo, promos, data_quality_score=None, *, stage="iteration_done", experiment_params=None):
        heartbeats.append(
            {
                "node_id": node_id,
                "config_key": config_key,
                "iteration": iteration,
                "elo": elo,
                "promos": promos,
                "data_quality_score": data_quality_score,
                "stage": stage,
                "experiment_params": experiment_params,
            }
        )

    monkeypatch.setattr(loop, "run_selfplay", fake_run_selfplay)
    monkeypatch.setattr(loop, "export_npz", fake_export_npz)
    monkeypatch.setattr(loop, "train_model", fake_train_model)
    monkeypatch.setattr(loop, "evaluate", fake_evaluate)
    monkeypatch.setattr(loop, "staged_evaluate", fake_staged_evaluate)
    monkeypatch.setattr(loop, "_push_heartbeat_s3", fake_push_heartbeat)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "minimal_alphazero_loop.py",
            "--model",
            str(start_model),
            "--board-type",
            "hex8",
            "--num-players",
            str(num_players),
            "--iterations",
            str(iterations),
            "--games-per-iter",
            "1",
            "--eval-games",
            "1",
            "--work-dir",
            str(work_dir),
            *([] if check_quality else ["--skip-quality-check"]),
            "--skip-probes",
            "--allow-unchecked-games",
            *(["--skip-quality-gate"] if skip_quality_gate else []),
            *(
                ["--supplemental-data-dir", str(supplemental_dir)]
                if supplemental_markers
                else []
            ),
            *extra_args,
        ],
    )

    loop.main()

    metrics_path = work_dir / "metrics.jsonl"
    metrics_rows = (
        [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
        if metrics_path.exists()
        else []
    )

    return {
        "work_dir": work_dir,
        "heartbeats": heartbeats,
        "train_calls": train_calls,
        "eval_calls": eval_calls,
        "metrics": metrics_rows,
        "export_markers": export_markers,
        "selfplay_files": selfplay_files,
    }


@pytest.mark.parametrize("win_rate", [0.2, 0.37, 0.5, 0.62, 0.8])
def test_promotion_elo_delta_matches_legacy_formula_exactly_for_2p(win_rate: float) -> None:
    legacy = 400.0 * math.log10(win_rate / (1.0 - win_rate))

    assert loop._promotion_elo_delta(win_rate, 2) == legacy


@pytest.mark.parametrize(
    ("num_players", "fair_win_rate", "above_fair", "below_fair"),
    [
        (2, 0.5, 0.6, 0.4),
        (3, 1.0 / 3.0, 0.5, 0.25),
        (4, 0.25, 0.4, 0.2),
    ],
)
def test_promotion_elo_delta_uses_fair_multiplayer_baseline(
    num_players: int,
    fair_win_rate: float,
    above_fair: float,
    below_fair: float,
) -> None:
    assert loop._promotion_elo_delta(fair_win_rate, num_players) == 0.0
    assert loop._promotion_elo_delta(above_fair, num_players) > 0.0
    assert loop._promotion_elo_delta(below_fair, num_players) < 0.0


def test_export_npz_requests_heuristics_for_v5_heavy(monkeypatch, tmp_path):
    """V5-heavy minimal-loop exports must include heuristic features."""
    jsonl_path = tmp_path / "games.jsonl"
    jsonl_path.write_text("{}\n", encoding="utf-8")
    npz_path = tmp_path / "games.npz"
    captured: dict[str, list[str]] = {}

    def fake_run(cmd, capture_output, text):
        captured["cmd"] = cmd
        np.savez_compressed(
            npz_path,
            features=np.zeros((1, 64, 9, 9), dtype=np.float32),
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(loop.subprocess, "run", fake_run)
    monkeypatch.setattr(loop, "MODEL_VERSION", "v5-heavy")
    monkeypatch.setattr(loop, "BOARD_TYPE", "hex8")
    monkeypatch.setattr(loop, "NUM_PLAYERS", 2)

    assert loop.export_npz(jsonl_path, npz_path) is True
    assert "--encoder-version" in captured["cmd"]
    assert captured["cmd"][captured["cmd"].index("--encoder-version") + 1] == "v3"
    assert "--include-heuristics" in captured["cmd"]


def test_export_npz_threads_feature_version_flag(monkeypatch, tmp_path):
    """FEATURE_VERSION global must reach the jsonl_to_npz subprocess call."""
    jsonl_path = tmp_path / "games.jsonl"
    jsonl_path.write_text("{}\n", encoding="utf-8")
    npz_path = tmp_path / "games.npz"
    captured: dict[str, list[str]] = {}

    def fake_run(cmd, capture_output, text):
        captured["cmd"] = cmd
        np.savez_compressed(
            npz_path,
            features=np.zeros((1, 64, 9, 9), dtype=np.float32),
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(loop.subprocess, "run", fake_run)
    monkeypatch.setattr(loop, "MODEL_VERSION", "v5-heavy")
    monkeypatch.setattr(loop, "BOARD_TYPE", "hex8")
    monkeypatch.setattr(loop, "NUM_PLAYERS", 2)
    monkeypatch.setattr(loop, "FEATURE_VERSION", 3)

    assert loop.export_npz(jsonl_path, npz_path) is True
    assert "--feature-version" in captured["cmd"]
    assert captured["cmd"][captured["cmd"].index("--feature-version") + 1] == "3"


def test_train_model_threads_feature_version_flag(monkeypatch, tmp_path):
    """FEATURE_VERSION global must reach the app.training.train subprocess call."""
    captured: dict[str, list[str]] = {}

    def fake_run(cmd, capture_output, text, timeout):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="val_loss=0.1\n", stderr="")

    monkeypatch.setattr(loop.subprocess, "run", fake_run)
    monkeypatch.setattr(loop, "BOARD_TYPE", "hex8")
    monkeypatch.setattr(loop, "NUM_PLAYERS", 2)
    monkeypatch.setattr(loop, "MODEL_VERSION", "v5-heavy")
    monkeypatch.setattr(loop, "FEATURE_VERSION", 3)

    result = loop.train_model(
        tmp_path / "train.npz",
        tmp_path / "candidate.pth",
        tmp_path / "init.pth",
        epochs=2,
        bs=64,
        lr=5e-5,
        train_lr_scheduler="none",
    )

    assert "error" not in result
    assert "--feature-version" in captured["cmd"]
    assert captured["cmd"][captured["cmd"].index("--feature-version") + 1] == "3"


def test_make_ai_threads_feature_version_to_runtime_config(monkeypatch):
    """FEATURE_VERSION must also reach live MCTS inference, not just export/train."""
    captured: dict = {}

    class FakeGumbelMCTSAI:
        def __init__(self, player, cfg, board_type):
            captured["player"] = player
            captured["cfg"] = cfg
            captured["board_type"] = board_type

    monkeypatch.setattr(loop, "GumbelMCTSAI", FakeGumbelMCTSAI)
    monkeypatch.setattr(loop, "MODEL_VERSION", "v5-heavy")
    monkeypatch.setattr(loop, "FEATURE_VERSION", 3)

    loop._make_ai(1, "models/candidate.pth", 32)

    assert captured["player"] == 1
    assert captured["cfg"].nn_model_version == "v5-heavy"
    assert captured["cfg"].feature_version == 3


def test_loop_records_split_budgets_fixed_lr_and_heartbeat_context(monkeypatch, tmp_path):
    result = _run_loop_once(
        monkeypatch,
        tmp_path,
        extra_args=[
            "--selfplay-budget",
            "200",
            "--eval-budget",
            "128",
            "--lr",
            "5e-5",
            "--lr-schedule",
            "fixed",
            "--train-window",
            "3",
        ],
    )

    assert len(result["metrics"]) == 1
    metrics = result["metrics"][0]
    assert metrics["selfplay_budget"] == 200
    assert metrics["eval_budget"] == 128
    assert metrics["base_lr"] == 5e-5
    assert metrics["effective_lr"] == 5e-5
    assert metrics["lr_schedule"] == "fixed"
    assert metrics["train_lr_scheduler"] == "none"
    assert metrics["train_window"] == 3
    assert isinstance(metrics["git_sha"], str) and metrics["git_sha"]

    assert len(result["train_calls"]) == 1
    assert result["train_calls"][0]["lr"] == 5e-5
    assert result["train_calls"][0]["train_lr_scheduler"] == "none"

    stages = {heartbeat["stage"]: heartbeat for heartbeat in result["heartbeats"]}
    assert set(stages) == {"selfplay_done", "training_done", "iteration_done"}

    selfplay_params = stages["selfplay_done"]["experiment_params"]
    assert selfplay_params["selfplay_budget"] == 200
    assert selfplay_params["eval_budget"] == 128
    assert selfplay_params["base_lr"] == 5e-5
    assert selfplay_params["train_lr_scheduler"] == "none"
    assert "effective_lr" not in selfplay_params

    training_params = stages["training_done"]["experiment_params"]
    assert training_params["effective_lr"] == 5e-5
    assert training_params["git_sha"] == metrics["git_sha"]

    final_params = stages["iteration_done"]["experiment_params"]
    assert final_params["effective_lr"] == 5e-5


def test_resume_training_window_does_not_read_ahead(monkeypatch, tmp_path):
    # Metrics through 23, but an interrupted branch already wrote iterations 24–26.
    result = _run_loop_once(
        monkeypatch, tmp_path, extra_args=["--train-window", "5"], iterations=3,
        num_players=3, with_input_receipts=True, existing_metrics=[{"iteration": i} for i in range(1, 24)],
        existing_npz_markers=[*range(1, 24), 924, 925, 926],
    )
    assert [call["markers"] for call in result["train_calls"]] == [
        [20, 21, 22, 23, 24],
        [21, 22, 23, 24, 25],
        [22, 23, 24, 25, 26],
    ]


def test_resume_window_one_uses_only_fresh_current(monkeypatch, tmp_path):
    result = _run_loop_once(
        monkeypatch, tmp_path, extra_args=["--train-window", "1"],
        existing_metrics=[{"iteration": 1}], existing_npz_markers=[1, 902, 903],
    )
    assert result["train_calls"][0]["markers"] == [2]


def test_resume_omits_incomplete_history_and_preserves_supplements(monkeypatch, tmp_path):
    result = _run_loop_once(
        monkeypatch, tmp_path, extra_args=["--train-window", "3"],
        with_input_receipts=True, existing_metrics=[{"iteration": 1}, {"iteration": 3}],
        existing_npz_markers=[1, 902, 3, 904, 905],
        supplemental_markers=[101, 102, 103, 104],
    )
    assert result["train_calls"][0]["markers"] == [3, 4, 102, 103, 104]


@pytest.mark.parametrize("window", ["0", "-1"])
def test_resume_requires_positive_window(monkeypatch, tmp_path, window):
    with pytest.raises(SystemExit) as exc:
        _run_loop_once(monkeypatch, tmp_path, extra_args=["--train-window", window])
    assert exc.value.code == 2
    assert not (tmp_path / "work" / "models").exists()


def test_resume_refuses_stale_current_file(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="fresh"):
        _run_loop_once(
            monkeypatch, tmp_path, extra_args=[], with_input_receipts=True, existing_metrics=[{"iteration": 1}],
            existing_npz_markers=[1, 902], skip_write=True,
        )
    with np.load(tmp_path / "work" / "iter_002.npz") as data:
        assert data["features"].item() == 902


def test_resume_refuses_stale_combination(monkeypatch, tmp_path):
    def no_write(paths, out):
        return out, 2

    monkeypatch.setattr(loop, "_combine_npz_files", no_write)
    with pytest.raises(ValueError, match="fresh"):
        _run_loop_once(
            monkeypatch, tmp_path, extra_args=[], existing_npz_markers=[1],
            prior_combined=2,
        )
    with np.load(tmp_path / "work" / "combined_002.npz") as data:
        assert data["features"].item() == 999


def test_resume_merge_error_preserves_previous_output(monkeypatch, tmp_path):
    def interrupted(paths, out):
        out.write_bytes(b"partial")
        raise OSError("interrupted merge")

    monkeypatch.setattr(loop, "_combine_npz_files", interrupted)
    with pytest.raises(OSError, match="interrupted merge"):
        _run_loop_once(
            monkeypatch, tmp_path, extra_args=[], existing_npz_markers=[1],
            prior_combined=2,
        )
    with np.load(tmp_path / "work" / "combined_002.npz") as data:
        assert data["features"].item() == 999


def test_resume_rejected_quality_cannot_enter_next_window(monkeypatch, tmp_path):
    from scripts.lib import data_quality_sentinel

    def check(path, **kwargs):
        return SimpleNamespace(critical=Path(path).name == "iter_002.npz",
                               fingerprint=data_quality_sentinel.compute_fingerprint(path),
                               summary="synthetic", warnings=[])

    monkeypatch.setattr(data_quality_sentinel, "check_data_quality", check)
    work = tmp_path / "work"
    work.mkdir()
    committed = work / "iter_001.npz"
    _write_iteration_npz(committed, 1)
    _legacy_observation(work, committed, 1)
    result = _run_loop_once(
        monkeypatch, tmp_path, extra_args=["--train-window", "3"], iterations=2,
        existing_metrics=[_quality_metric(1)],
        existing_npz_markers=[1, 902, 903],
        check_quality=True,
    )
    assert [call["markers"] for call in result["train_calls"]] == [[1, 3]]
    assert result["export_markers"] == [2, 3]
    with np.load(tmp_path / "work" / "iter_002.npz") as previous:
        assert previous["features"].item() == 902


def test_resume_numeric_boundary_and_aliases(tmp_path):
    for number in (997, 998, 999, 1000, 1001):
        _write_iteration_npz(tmp_path / f"iter_{number}.npz", number)
    current = tmp_path / "iter_1000.npz"
    selected = loop._training_inputs(current, 1000, 3, {997, 998, 999}, None)
    assert [p.name for p in selected] == ["iter_998.npz", "iter_999.npz", "iter_1000.npz"]
    with pytest.raises(ValueError, match="Supplemental"):
        loop._training_inputs(current, 1000, 1, set(), tmp_path)
    supplemental = tmp_path / "extras"
    supplemental.mkdir()
    (supplemental / "copy.npz").hardlink_to(current)
    with pytest.raises(ValueError, match="Repeated"):
        loop._training_inputs(current, 1000, 1, set(), supplemental)


def test_resume_legacy_prefix_ignores_lookalikes_and_refuses_gaps(tmp_path):
    for name in ["iter_001.npz", "iter_000.npz", "iter_1.npz", "iter_p2p_999.npz",
                 "iter_0001.npz", "combined_002.npz", "iter_999.npz.partial"]:
        (tmp_path / name).touch()
    assert loop._legacy_iterations(tmp_path) == {1}
    (tmp_path / "iter_003.npz").touch()
    with pytest.raises(ValueError, match="gap"):
        loop._legacy_iterations(tmp_path)


def test_resume_binds_evaluation_to_models_and_settings(monkeypatch, tmp_path):
    def path(name, **kwargs):
        directory = tmp_path / name
        directory.mkdir()
        result = _run_loop_once(
            monkeypatch, directory, extra_args=kwargs.pop("extra_args", []), **kwargs,
        )
        return result["eval_calls"][0]["checkpoint_path"].name

    original = path("original")
    assert original != "iter_001_eval.json"
    assert path("same") == original
    assert path("candidate", candidate_bytes=b"new candidate") != original
    assert path("opponent", best_bytes=b"new best") != original
    assert path("budget", extra_args=["--eval-budget", "543"]) != original
    assert path("players", num_players=3) != original


def test_resume_records_ordered_input_digests(monkeypatch, tmp_path):
    import hashlib

    result = _run_loop_once(
        monkeypatch, tmp_path, extra_args=[], existing_npz_markers=[1],
        supplemental_markers=[4], prior_combined=2,
    )
    receipt = result["metrics"][-1]["training"]["training_data"]
    assert [Path(x["path"]).name for x in receipt["inputs"]] == [
        "iter_001.npz", "iter_002.npz", "supplemental_001.npz",
    ]
    for entry in [*receipt["inputs"], receipt]:
        assert hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    assert result["train_calls"][0]["markers"] == [1, 2, 4]


def test_resume_rejects_changed_historical_input(monkeypatch, tmp_path):
    row = {"iteration": 1, "training": {"training_data": {"iteration_sha256": "0" * 64}}}
    with pytest.raises(ValueError, match="changed since completion"):
        _run_loop_once(
            monkeypatch, tmp_path, extra_args=[], existing_metrics=[row], existing_npz_markers=[911],
        )


def test_resume_critical_metric_advances_but_is_excluded(monkeypatch, tmp_path):
    result = _run_loop_once(
        monkeypatch, tmp_path, extra_args=[], existing_npz_markers=[1, 902],
        with_input_receipts=True, existing_metrics=[{"iteration": 1}, {"iteration": 2, "quality_gate": {"critical": True}}],
    )
    assert result["train_calls"][0]["markers"] == [1, 3]


def test_resume_preserves_legacy_boundary_on_crash_and_repeat(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="fresh"):
        _run_loop_once(monkeypatch, tmp_path, existing_npz_markers=list(range(1, 24)),
                       extra_args=[], skip_write=True)
    for i in (24, 25, 26):
        result = _run_loop_once(monkeypatch, tmp_path, extra_args=["--train-window", "5"])
        assert result["train_calls"][0]["markers"] == list(range(i - 4, i + 1))
    assert [m["iteration"] for m in result["metrics"]] == [24, 25, 26]


def test_resume_preserves_legacy_hashes(monkeypatch, tmp_path):
    _run_loop_once(monkeypatch, tmp_path, existing_npz_markers=[1], extra_args=[])
    _write_iteration_npz(tmp_path / "work" / "iter_001.npz", 901)
    with pytest.raises(ValueError, match="changed since completion"):
        _run_loop_once(monkeypatch, tmp_path, extra_args=["--train-window", "3"])


def test_resume_missing_recorded_input_fails_on_both_retries(monkeypatch, tmp_path):
    _run_loop_once(monkeypatch, tmp_path, extra_args=[])
    (tmp_path / "work" / "iter_001.npz").unlink()
    for _ in range(2):
        with pytest.raises(ValueError, match="iter_001"):
            _run_loop_once(monkeypatch, tmp_path, extra_args=["--train-window", "2"])


def test_resume_valid_unterminated_metric_survives_second_restart(monkeypatch, tmp_path):
    result = _run_loop_once(monkeypatch, tmp_path, extra_args=[])
    log = result["work_dir"] / "metrics.jsonl"
    original = log.read_bytes()
    log.write_bytes(original.rstrip(b"\n"))
    for _ in range(2):
        result = _run_loop_once(monkeypatch, tmp_path, extra_args=[])
    assert log.read_bytes().startswith(original)
    assert [m["iteration"] for m in result["metrics"]] == [1, 2, 3]


def test_resume_torn_metric_is_preserved(monkeypatch, tmp_path):
    result = _run_loop_once(monkeypatch, tmp_path, extra_args=[])
    log = result["work_dir"] / "metrics.jsonl"
    broken = log.read_bytes() + b'{"iteration":2'
    log.write_bytes(broken)
    for _ in range(2):
        with pytest.raises(ValueError, match="Invalid metrics"):
            _run_loop_once(monkeypatch, tmp_path, extra_args=[])
        assert log.read_bytes() == broken
        assert not (log.parent / "iter_002.npz").exists()


def test_resume_selfplay_continues_only_matching_parent_and_settings(monkeypatch, tmp_path):
    result = _run_loop_once(monkeypatch, tmp_path, extra_args=[], train_error="interrupted")
    work = result["work_dir"]
    name, _ = result["selfplay_files"][0]
    assert name != "iter_001.jsonl"
    source = work / name
    old = source.read_bytes()
    legacy = work / "iter_001.jsonl"
    legacy.write_bytes(b"legacy")
    same = _run_loop_once(monkeypatch, tmp_path, extra_args=[], train_error="interrupted")
    assert same["selfplay_files"] == [(name, old)]
    for flag, value in [("--selfplay-budget", "777"), ("--selfplay-randomness", "0.9"),
                        ("--games-per-iter", "4"), ("--board-type", "square8")]:
        changed = _run_loop_once(monkeypatch, tmp_path, extra_args=[flag, value],
                                 train_error="interrupted")
        assert changed["selfplay_files"][0][1] == b""
    (work / "models" / "best.pth").write_bytes(b"new parent")
    changed = _run_loop_once(monkeypatch, tmp_path, extra_args=[])
    assert changed["selfplay_files"][0][1] == b""
    assert source.read_bytes() == old and legacy.read_bytes() == b"legacy"


def test_resume_restores_only_active_plateau_cap(monkeypatch, tmp_path):
    rows = [{"iteration": 10, "plateau": {"relax_until_iteration": 13}}]
    result = _run_loop_once(monkeypatch, tmp_path, existing_metrics=rows, iterations=4,
                            extra_args=["--auto-plateau-relax", "--train-window", "1"])
    assert [v["promote_threshold_cap"] for v in result["eval_calls"]] == [0.52] * 3 + [None]


def test_resume_empty_candidate_cannot_replace_prior_or_reach_eval(monkeypatch, tmp_path):
    models = tmp_path / "work" / "models"
    models.mkdir(parents=True)
    prior = models / "candidate_001.pth"
    prior.write_bytes(b"stale")
    result = _run_loop_once(monkeypatch, tmp_path, extra_args=[], stalled_candidate=True)
    assert result["eval_calls"] == [] and result["metrics"] == []
    assert prior.read_bytes() == b"stale"


def test_resume_promotion_interrupted_after_receipt_fails_closed(monkeypatch, tmp_path):
    def fail_copy(src, dst):
        dst.write(b"partial")
        raise OSError("interrupted promotion")

    with monkeypatch.context() as patch:
        patch.setattr(loop.shutil, "copyfileobj", fail_copy)
        with pytest.raises(OSError, match="interrupted promotion"):
            _run_loop_once(patch, tmp_path, extra_args=[], staged_eval_result={"decision": "promote"})
    work = tmp_path / "work"
    assert (work / "models" / "best.pth").read_bytes() == b"seed-model"
    assert json.loads((work / "metrics.jsonl").read_text())["promoted"]
    with pytest.raises(ValueError, match="Best model disagrees"):
        _run_loop_once(monkeypatch, tmp_path, extra_args=[])
    assert not (work / "iter_002.npz").exists()


def test_resume_promoted_parent_and_checkpoint_cleanup(monkeypatch, tmp_path):
    result = _run_loop_once(monkeypatch, tmp_path, extra_args=[], staged_eval_result={"decision": "promote"})
    assert result["eval_calls"][0]["extra_kwargs"]["keep_checkpoint"] is True
    assert (result["work_dir"] / "models" / "best.pth").read_bytes() == b"candidate-model"
    result = _run_loop_once(monkeypatch, tmp_path, extra_args=[])
    parent = result["metrics"][-1]["training"]["training_data"]["selfplay"]["best"]
    assert parent == result["metrics"][0]["training"]["evaluation_identity"]["candidate"]


def _quality_metric(index):
    return {"iteration": index, "timestamp": f"2026-03-20T00:{index:02d}:30+00:00"}


def _legacy_observation(work, path, index):
    from scripts.lib import data_quality_sentinel as sentinel

    sentinel._save_fingerprint(str(work), sentinel.compute_fingerprint(str(path)))
    history = work / sentinel.HISTORY_FILENAME
    rows = [json.loads(line) for line in history.read_text().splitlines()]
    rows[-1]["timestamp"] = f"2026-03-20T00:{index:02d}:00+00:00"
    history.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _quality_npz(path, marker):
    # The sentinel uses the dense "policy" field. Entropy is between its
    # unconditional rejection and its duplicate-only rejection thresholds.
    np.savez_compressed(
        path,
        features=np.array([marker, marker + 1], dtype=np.float32).reshape(2, 1, 1, 1),
        feature_version=np.asarray(2),
        policy=np.array([[0.8, 0.2]] * 2, dtype=np.float32),
        values=np.array([-1, 1], dtype=np.float32),
    )


@pytest.mark.parametrize("check_quality", [True, False])
@pytest.mark.parametrize("replace_index", [None, 14, 15, 18, 19, 23])
def test_resume_checks_legacy_inputs_beyond_sentinel_window(
    monkeypatch, tmp_path, replace_index, check_quality,
):
    work = tmp_path / "work"
    work.mkdir()
    # 18 has identical features to the new export. It must be verified as
    # training data but must not become a sixth duplicate comparison.
    for index in range(1, 24):
        path = work / f"iter_{index:03d}.npz"
        _quality_npz(path, 0 if index == 18 else index)
        _legacy_observation(work, path, index)
    future = work / "iter_025.npz"
    _quality_npz(future, 25)
    _legacy_observation(work, future, 25)
    if replace_index is not None:
        (work / f"iter_{replace_index:03d}.npz").write_bytes(future.read_bytes())

    monkeypatch.setattr(sys.modules[__name__], "_write_iteration_npz",
                        lambda path, marker: _quality_npz(path, 0))
    options = dict(extra_args=[], existing_metrics=[_quality_metric(i) for i in range(1, 24)],
                   check_quality=check_quality)
    if replace_index is not None and replace_index >= 15:
        with pytest.raises(ValueError, match=f"Unmatched legacy quality history for iteration {replace_index}"):
            _run_loop_once(monkeypatch, tmp_path, **options)
        assert not list(work.glob("*selfplay*"))
        return
    result = _run_loop_once(monkeypatch, tmp_path, **options)
    assert len(result["train_calls"]) == 1
    inputs = result["metrics"][-1]["training"]["training_data"]["inputs"]
    assert [Path(entry["path"]).name for entry in inputs] == [f"iter_{i:03d}.npz" for i in range(15, 25)]
    assert 25 not in result["train_calls"][0]["markers"]


@pytest.mark.parametrize("check_quality", [True, False])
@pytest.mark.parametrize("critical", [True, False])
def test_resume_preserves_first_digest_of_legacy_input(monkeypatch, tmp_path, check_quality, critical):
    work = tmp_path / "work"
    work.mkdir()
    path = work / "iter_018.npz"
    _quality_npz(path, 18)
    _legacy_observation(work, path, 18)
    monkeypatch.setattr(sys.modules[__name__], "_write_iteration_npz", _quality_npz)
    monkeypatch.setattr(loop, "check_model_quality", lambda tracker: SimpleNamespace(
        passed=not critical, critical=critical, warnings=[], summary="fixture", details={},
    ))
    first = _run_loop_once(
        monkeypatch, tmp_path, extra_args=[], existing_metrics=[_quality_metric(18)],
        check_quality=check_quality, skip_quality_gate=False,
    )
    assert len(first["train_calls"]) == 1
    assert first["metrics"][-1]["quality_gate"]["critical"] is critical
    # Same statistical fingerprint, different bytes. The input receipt
    # recorded at 19 must prevent a second adoption at 20.
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="changed since completion|Changed quality history"):
        _run_loop_once(monkeypatch, tmp_path, extra_args=[], check_quality=check_quality)


def test_resume_rejects_conflicting_input_receipts():
    receipt = {
        "iteration_sha256": "a" * 64,
        "inputs": [{"path": "old/iter_018.npz", "sha256": "b" * 64}],
    }
    with pytest.raises(ValueError, match="Conflicting iteration digests"):
        loop._restore_input_receipts(receipt, "iter_019.npz", {"iter_018.npz": "c" * 64}, {18, 19})


@pytest.mark.parametrize("duplicate", [23, 19, 18, None])
def test_resume_legacy_sentinel_uses_five_committed_exports(monkeypatch, tmp_path, duplicate):
    from scripts.lib import data_quality_sentinel as sentinel

    work = tmp_path / "work"
    work.mkdir()
    metrics = []
    for index in range(18, 24):
        path = work / f"iter_{index:03d}.npz"
        _quality_npz(path, 0 if index == duplicate else index)
        _legacy_observation(work, path, index)
        metrics.append(_quality_metric(index))
    # A failed attempt or future export can append its own observation to
    # the old log. It must never supply a comparison or evict iteration 19.
    future = work / "iter_025.npz"
    _quality_npz(future, 0)
    current = sentinel.compute_fingerprint(str(future))
    assert 0.5 < current.policy_entropy_median < 1
    _legacy_observation(work, future, 25)
    saved = (work / sentinel.HISTORY_FILENAME).read_bytes()

    monkeypatch.setattr(sys.modules[__name__], "_write_iteration_npz",
                        lambda path, marker: _quality_npz(path, 0))
    result = _run_loop_once(monkeypatch, tmp_path, extra_args=["--train-window", "1"],
                            existing_metrics=metrics, check_quality=True)
    if duplicate in (19, 23):
        assert not result["train_calls"]
        assert not (work / "iter_024.npz").exists()
        assert (work / sentinel.HISTORY_FILENAME).read_bytes() == saved
        skip = json.loads((work / "metrics.jsonl.skipped.json").read_text())
        assert skip["stage"] == "data_quality" and "near-identical" in skip["error"]
    else:
        assert len(result["train_calls"]) == 1
        assert result["metrics"][-1]["iteration"] == 24


@pytest.mark.parametrize("fault", [
    "missing", "changed", "alias", "unmatched", "digest", "partial", "swapped",
    "multiple", "no_clock", "wrong_channels", "nonfinite", "zero_samples",
])
def test_resume_ambiguous_sentinel_history_stops_before_selfplay(monkeypatch, tmp_path, fault):
    from scripts.lib import data_quality_sentinel as sentinel

    work = tmp_path / "work"
    work.mkdir()
    path = work / "iter_023.npz"
    _quality_npz(path, 23)
    row = _quality_metric(23)
    if fault == "multiple":
        _legacy_observation(work, path, 22)
    if fault != "unmatched":
        _legacy_observation(work, path, 23)
    if fault == "missing":
        path.unlink()
    elif fault == "alias":
        path.rename(work / "iter_025.npz")
        path.symlink_to("iter_025.npz")
    elif fault == "changed":
        _quality_npz(path, 25)
    elif fault == "swapped":
        _quality_npz(path, 25)
        _legacy_observation(work, path, 25)
    elif fault == "no_clock":
        row.pop("timestamp")
    elif fault == "partial":
        row["data_quality_fingerprint"] = {"checksum": 1.0}
    elif fault in {"wrong_channels", "nonfinite", "zero_samples"}:
        fp = vars(sentinel.compute_fingerprint(str(path)))
        if fault == "wrong_channels":
            fp["feature_means"] = []
        elif fault == "nonfinite":
            fp["checksum"] = float("nan")
        else:
            fp["n_samples"] = 0
        row["data_quality_fingerprint"] = fp
    elif fault == "digest":
        row["training"] = {"training_data": {"iteration_sha256": "0" * 64}}

    with pytest.raises(ValueError, match="quality history"):
        _run_loop_once(monkeypatch, tmp_path, extra_args=["--train-window", "1"],
                       existing_metrics=[row], check_quality=True)
    assert not list(work.glob("*selfplay*"))


@pytest.mark.parametrize("order", [(1, 1), (2, 1)])
def test_resume_ambiguous_iteration_order_is_rejected(monkeypatch, tmp_path, order):
    with pytest.raises(ValueError, match="Invalid metrics order"):
        _run_loop_once(monkeypatch, tmp_path, extra_args=[],
                       existing_metrics=[{"iteration": i} for i in order])


def test_resume_legacy_quality_matches_only_in_order_and_once(tmp_path):
    from scripts.lib import data_quality_sentinel as sentinel

    for index in (1, 2):
        _quality_npz(tmp_path / f"iter_{index:03d}.npz", index)
    for time_index, index in enumerate((2, 1), 1):
        _legacy_observation(tmp_path, tmp_path / f"iter_{index:03d}.npz", time_index)
    metrics = [_quality_metric(1), _quality_metric(2)]
    with pytest.raises(ValueError, match="Unmatched legacy quality history"):
        loop._resume_quality_history(
            tmp_path, metrics, {1, 2}, {}, first_iteration=3, train_window=2, check_quality=True,
        )
    (tmp_path / sentinel.HISTORY_FILENAME).unlink()
    _legacy_observation(tmp_path, tmp_path / "iter_001.npz", 1)
    _quality_npz(tmp_path / "iter_002.npz", 1)
    with pytest.raises(ValueError, match="Unmatched legacy quality history"):
        loop._resume_quality_history(
            tmp_path, metrics, {1, 2}, {}, first_iteration=3, train_window=2, check_quality=True,
        )


def test_resume_critical_skip_and_quality_history_are_durable(monkeypatch, tmp_path):
    from scripts.lib import data_quality_sentinel as sentinel

    comparisons = []

    def check(path, work_dir, save_history=True):
        assert not save_history
        prior = sentinel._load_history(work_dir)
        comparisons.append([fp.checksum for fp in prior])
        return SimpleNamespace(critical=Path(path).name == "iter_002.npz", summary="fixture",
                               warnings=[], fingerprint=sentinel.compute_fingerprint(path))

    monkeypatch.setattr(sentinel, "check_data_quality", check)
    kwargs = {"extra_args": ["--train-window", "3"], "check_quality": True}
    first = _run_loop_once(monkeypatch, tmp_path, train_error="interrupted", **kwargs)
    assert not (first["work_dir"] / sentinel.HISTORY_FILENAME).exists()
    _run_loop_once(monkeypatch, tmp_path, **kwargs)
    skipped = _run_loop_once(monkeypatch, tmp_path, **kwargs)
    assert skipped["train_calls"] == []
    result = _run_loop_once(monkeypatch, tmp_path, **kwargs)
    assert comparisons == [[], [], [1.0], [1.0]]
    assert [m["iteration"] for m in result["metrics"]] == [1, 3]
    assert result["train_calls"][0]["markers"] == [1, 3]
    assert [f.checksum for f in sentinel._load_history(result["work_dir"])] == [1, 3]


def test_resume_keeps_finished_evaluation_until_commit(monkeypatch, tmp_path):
    monkeypatch.setattr(loop, "_make_env", lambda: None)
    monkeypatch.setattr(loop, "_get_eval_stages", lambda: [(1, .51, .2)])
    checkpoint = tmp_path / "finished.json"
    checkpoint.write_text(json.dumps(dict(candidate_wins=1, best_wins=0, draws=0, games_played=1)))
    for _ in range(2):
        result = loop.staged_evaluate("candidate", "parent", 1, checkpoint_path=checkpoint,
                                      keep_checkpoint=True)
        assert result["decision"] == "promote" and checkpoint.exists()


def test_loop_respects_train_window_and_sqrt_decay(monkeypatch, tmp_path):
    result = _run_loop_once(
        monkeypatch,
        tmp_path,
        extra_args=[
            "--lr",
            "1e-4",
            "--lr-schedule",
            "sqrt_decay",
            "--lr-floor",
            "1e-6",
            "--train-window",
            "2",
        ],
        existing_npz_markers=[1.0, 2.0, 3.0],
    )

    assert len(result["train_calls"]) == 1
    train_call = result["train_calls"][0]
    assert train_call["npz_name"] == "combined_004.npz"
    assert train_call["markers"] == [3.0, 4.0]
    assert train_call["lr"] == 5e-5
    assert train_call["train_lr_scheduler"] == "cosine"

    metrics = result["metrics"][0]
    assert metrics["train_window"] == 2
    assert metrics["effective_lr"] == 5e-5
    assert metrics["base_lr"] == 1e-4
    assert metrics["train_lr_scheduler"] == "cosine"

    training_params = next(
        heartbeat["experiment_params"]
        for heartbeat in result["heartbeats"]
        if heartbeat["stage"] == "training_done"
    )
    assert training_params["effective_lr"] == 5e-5
    assert training_params["train_lr_scheduler"] == "cosine"


def test_loop_allows_explicit_training_scheduler_override(monkeypatch, tmp_path):
    result = _run_loop_once(
        monkeypatch,
        tmp_path,
        extra_args=[
            "--lr",
            "5e-5",
            "--lr-schedule",
            "fixed",
            "--train-lr-scheduler",
            "step",
        ],
    )

    assert result["train_calls"][0]["train_lr_scheduler"] == "step"
    assert result["metrics"][0]["train_lr_scheduler"] == "step"


def test_loop_threads_training_loss_knobs_to_train_model(monkeypatch, tmp_path):
    result = _run_loop_once(
        monkeypatch,
        tmp_path,
        extra_args=[
            "--policy-weight",
            "0.8",
            "--value-weight",
            "1.8",
            "--rank-dist-weight",
            "0.05",
            "--gradient-clip-max-norm",
            "0.5",
        ],
    )

    train_call = result["train_calls"][0]
    assert train_call["policy_weight"] == 0.8
    assert train_call["value_weight"] == 1.8
    assert train_call["rank_dist_weight"] == 0.05
    assert train_call["gradient_clip_max_norm"] == 0.5

    metrics = result["metrics"][0]
    assert metrics["policy_weight"] == 0.8
    assert metrics["value_weight"] == 1.8
    assert metrics["rank_dist_weight"] == 0.05
    assert metrics["gradient_clip_max_norm"] == 0.5


def test_loop_halts_after_training_failure_before_next_selfplay(monkeypatch, tmp_path):
    result = _run_loop_once(
        monkeypatch,
        tmp_path,
        extra_args=[],
        iterations=3,
        train_error="Model value head mismatch: model.num_players=4 but training expects 3 players",
    )

    assert len(result["train_calls"]) == 1
    assert result["export_markers"] == [1.0]
    assert result["metrics"] == []

    progress = json.loads((result["work_dir"] / "progress.json").read_text())
    assert progress["stage"] == "training_failed"
    assert "Model value head mismatch" in progress["error"]
    assert not (result["work_dir"] / "iter_002.npz").exists()


def test_train_model_enables_multi_player_training_for_3p(monkeypatch, tmp_path):
    captured: dict[str, list[str]] = {}

    def fake_run(cmd, capture_output, text, timeout):
        captured["cmd"] = list(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(loop, "BOARD_TYPE", "hex8")
    monkeypatch.setattr(loop, "NUM_PLAYERS", 3)
    monkeypatch.setattr(loop, "MODEL_VERSION", "v4")
    monkeypatch.setattr(loop, "FEATURE_VERSION", 2)
    monkeypatch.setattr(loop.subprocess, "run", fake_run)

    result = loop.train_model(
        tmp_path / "iter_001.npz",
        tmp_path / "candidate.pth",
        tmp_path / "best.pth",
        epochs=1,
        bs=8,
        lr=3e-5,
        train_lr_scheduler="none",
        rank_dist_weight=0.05,
    )

    assert "error" not in result
    assert "--multi-player" in captured["cmd"]
    assert captured["cmd"][captured["cmd"].index("--num-players") + 1] == "3"
    assert captured["cmd"][captured["cmd"].index("--model-version") + 1] == "v4"
    assert captured["cmd"][captured["cmd"].index("--rank-dist-weight") + 1] == "0.05"


def test_loop_merges_supplemental_npz_without_touching_iteration_namespace(monkeypatch, tmp_path):
    result = _run_loop_once(
        monkeypatch,
        tmp_path,
        extra_args=[
            "--train-window",
            "2",
        ],
        existing_npz_markers=[1.0, 2.0],
        supplemental_markers=[9.0],
    )

    assert len(result["train_calls"]) == 1
    train_call = result["train_calls"][0]
    assert train_call["npz_name"] == "combined_003.npz"
    assert train_call["markers"] == [2.0, 3.0, 9.0]


def test_cap_promote_thresholds_only_lowers_stricter_stages() -> None:
    stages = [(50, 0.60, 0.42), (100, 0.56, 0.46), (400, 0.501, 0.0)]

    capped = loop._cap_promote_thresholds(stages, 0.52)

    assert capped == [(50, 0.52, 0.42), (100, 0.52, 0.46), (400, 0.501, 0.0)]
    assert loop._cap_promote_thresholds(stages, None) is stages


def test_auto_plateau_relax_arms_next_three_iterations(monkeypatch, tmp_path):
    existing_metrics = [
        {"iteration": i, "promoted": False}
        for i in range(1, 20)
    ]

    result = _run_loop_once(
        monkeypatch,
        tmp_path,
        iterations=2,
        existing_npz_markers=[float(i) for i in range(1, 20)],
        with_input_receipts=True, existing_metrics=existing_metrics,
        extra_args=["--auto-plateau-relax"],
    )

    assert result["eval_calls"][0]["promote_threshold_cap"] is None
    assert result["eval_calls"][1]["promote_threshold_cap"] == 0.52

    new_metrics = result["metrics"][-2:]
    assert new_metrics[0]["iteration"] == 20
    assert new_metrics[0]["plateau"]["detected"] is True
    assert new_metrics[0]["plateau"]["relax_until_iteration"] == 23
    assert new_metrics[1]["iteration"] == 21
    assert new_metrics[1]["evaluation"]["promote_threshold_cap"] == 0.52


def test_loop_recomputes_resumed_multiplayer_elo_from_promotion_history(monkeypatch, tmp_path):
    existing_metrics = [
        {
            "iteration": 1,
            "promoted": True,
            "estimated_elo": 1500.0,
            "total_promotions": 1,
            "evaluation": {"win_rate": 0.5},
        }
    ]

    result = _run_loop_once(
        monkeypatch,
        tmp_path,
        iterations=1,
        num_players=3,
        existing_npz_markers=[1.0],
        with_input_receipts=True, existing_metrics=existing_metrics,
        staged_eval_result={"decision": "reject", "win_rate": 1.0 / 3.0},
        extra_args=[],
    )

    resumed_metrics = result["metrics"][-1]
    expected_elo = round(1500.0 + loop._promotion_elo_delta(0.5, 3), 1)

    assert resumed_metrics["iteration"] == 2
    assert resumed_metrics["promoted"] is False
    assert resumed_metrics["total_promotions"] == 1
    assert resumed_metrics["estimated_elo"] == expected_elo


def test_loop_passes_selfplay_seat_baseline_into_quality_gate(monkeypatch, tmp_path):
    captured: dict[str, dict[int, int]] = {}

    def fake_check_model_quality(tracker):
        captured["baseline"] = dict(tracker._selfplay_seat_wins)
        return SimpleNamespace(
            passed=True,
            critical=False,
            warnings=[],
            summary="quality gate passed",
            details={},
        )

    monkeypatch.setattr(loop, "check_model_quality", fake_check_model_quality)

    _run_loop_once(
        monkeypatch,
        tmp_path,
        extra_args=[],
        num_players=4,
        skip_quality_gate=False,
    )

    assert captured["baseline"] == {1: 1, 2: 2, 3: 3, 4: 4}


def test_train_model_passes_requested_lr_scheduler(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    def fake_run(cmd, capture_output, text, timeout):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="val_loss=0.1\n", stderr="")

    monkeypatch.setattr(loop.subprocess, "run", fake_run)
    monkeypatch.setattr(loop, "BOARD_TYPE", "square8")
    monkeypatch.setattr(loop, "NUM_PLAYERS", 2)

    result = loop.train_model(
        tmp_path / "train.npz",
        tmp_path / "candidate.pth",
        tmp_path / "init.pth",
        epochs=2,
        bs=64,
        lr=5e-5,
        train_lr_scheduler="none",
    )

    assert "error" not in result
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[1:3] == ["-m", "app.training.train"]
    assert cmd[cmd.index("--lr-scheduler") + 1] == "none"


def test_train_model_passes_loss_weight_knobs(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    def fake_run(cmd, capture_output, text, timeout):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="val_loss=0.1\n", stderr="")

    monkeypatch.setattr(loop.subprocess, "run", fake_run)
    monkeypatch.setattr(loop, "BOARD_TYPE", "hex8")
    monkeypatch.setattr(loop, "NUM_PLAYERS", 3)

    result = loop.train_model(
        tmp_path / "train.npz",
        tmp_path / "candidate.pth",
        tmp_path / "init.pth",
        epochs=2,
        bs=64,
        lr=3e-5,
        train_lr_scheduler="none",
        policy_weight=0.8,
        value_weight=1.8,
        rank_dist_weight=0.05,
        gradient_clip_max_norm=0.5,
    )

    assert "error" not in result
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[cmd.index("--policy-weight") + 1] == "0.8"
    assert cmd[cmd.index("--value-weight") + 1] == "1.8"
    assert cmd[cmd.index("--rank-dist-weight") + 1] == "0.05"
    assert cmd[cmd.index("--gradient-clip-max-norm") + 1] == "0.5"


def test_minimal_loop_help_renders() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/minimal_alphazero_loop.py", "--help"],
        cwd=REPO_ROOT / "ai-service",
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0
    assert "--value-weight" in result.stdout
    assert "52%" in result.stdout


def test_critical_minimal_loop_modules_avoid_top_level_facade_imports() -> None:
    for relative_path in CRITICAL_LOOP_FILES:
        tree = ast.parse((REPO_ROOT / relative_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in {
                "app.training",
                "app.coordination",
                "app.distributed",
            }:
                raise AssertionError(relative_path)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in {
                        "app.training",
                        "app.coordination",
                        "app.distributed",
                    }:
                        raise AssertionError(relative_path)


def test_staged_evaluate_rotates_candidate_seat_evenly(monkeypatch):
    candidate_by_game: dict[int, int] = {}
    assignment_log: list[tuple[int, int]] = []
    current_game = {"index": -1}
    fake_move = object()

    class FakeAI:
        def __init__(self, player, model_path):
            self.player_number = player
            self.model_path = model_path

        def reset_for_new_game(self, rng_seed=None):
            return None

        def select_move(self, state):
            return fake_move

    class FakeEnv:
        num_players = 4

        def reset(self, seed=None):
            current_game["index"] += 1
            return SimpleNamespace(
                game_status=loop.GameStatus.ACTIVE,
                current_player=1,
                winner=None,
            )

        def legal_moves(self):
            return [fake_move]

        def step(self, move):
            winner = candidate_by_game[current_game["index"]]
            return (
                SimpleNamespace(
                    game_status=loop.GameStatus.COMPLETED,
                    current_player=1,
                    winner=winner,
                ),
                0.0,
                True,
                {},
            )

    def fake_make_env():
        return FakeEnv()

    def fake_make_ai(player, model_path, budget, randomness=0.0):
        game_idx = len(assignment_log) // 4
        assignment_log.append((game_idx, player))
        if model_path == "cand-model":
            candidate_by_game[game_idx] = player
        return FakeAI(player, model_path)

    monkeypatch.setattr(loop, "_make_env", fake_make_env)
    monkeypatch.setattr(loop, "_make_ai", fake_make_ai)
    monkeypatch.setattr(loop, "_get_eval_stages", lambda: [(8, 0.99, 0.0)])

    result = loop.staged_evaluate("cand-model", "best-model", budget=64)

    assert result["candidate_wins"] == 8
    assert result["best_wins"] == 0
    assert result["win_rate"] == 1.0
    assert [candidate_by_game[i] for i in range(8)] == [1, 2, 3, 4, 1, 2, 3, 4]


@pytest.mark.parametrize("stop", [0, 49, 50, 55, 99, 100])
def test_resume_stage_matches_uninterrupted_with_tracker(monkeypatch, tmp_path, stop):
    # Inert terminal outcomes only. At 25/55 the first gate would promote.
    # The 50th and 100th observations are the two actual decision points.
    won = [True] * 20 + [False] * 30 + [True] * 5 + [False] * 45

    def terminal(seed):
        i = (seed - 42_000) // 7919
        seat = i % 3 + 1
        return SimpleNamespace(game_status=loop.GameStatus.COMPLETED,
                               winner=seat if won[i] else seat % 3 + 1)

    monkeypatch.setattr(loop, "NUM_PLAYERS", 3)
    monkeypatch.setattr(loop, "_make_env", lambda: SimpleNamespace(num_players=3, reset=terminal))
    monkeypatch.setattr(loop, "_make_ai", lambda *args: None)
    tracker = loop.QualityGateTracker()
    outcomes = []
    for i, win in enumerate(won[:stop]):
        tracker.finish_game(i)
        tracker.record_game_outcome(i, i % 3 + 1, win)
        outcomes.append({"i": i, "candidate_player": i % 3 + 1, "won": win})
    checkpoint = tmp_path / "resume.json"
    checkpoint.write_text(json.dumps({
        "candidate_wins": sum(won[:stop]), "best_wins": stop - sum(won[:stop]),
        "draws": 0, "games_played": stop, "seat_outcomes": outcomes,
        "tracker_state": tracker.to_checkpoint(),
    }))
    tracker = loop.QualityGateTracker()
    control = loop.QualityGateTracker()
    direct = loop.staged_evaluate("candidate", "best", 1, tracker=control)
    resumed = loop.staged_evaluate("candidate", "best", 1, tracker=tracker, checkpoint_path=checkpoint)
    fields = ("decision", "decision_stage", "games_played", "candidate_wins", "best_wins", "draws")
    assert tuple(direct[k] for k in fields) == ("reject", 2, 100, 25, 75, 0)
    assert tuple(resumed[k] for k in fields) == tuple(direct[k] for k in fields)
    assert tracker.to_checkpoint() == control.to_checkpoint()


@pytest.mark.parametrize("wins,losses,draws,n", [
    (-1, 51, 0, 50), (25, 24, 0, 50), (401, 0, 0, 401), (True, 49, 0, 50), (25.5, 25, 0, 50),
])
def test_resume_stage_refuses_invalid_counts(monkeypatch, tmp_path, wins, losses, draws, n):
    checkpoint = tmp_path / "resume.json"
    contents = json.dumps(dict(candidate_wins=wins, best_wins=losses, draws=draws, games_played=n))
    checkpoint.write_text(contents)
    monkeypatch.setattr(loop, "_make_env", lambda: None)
    with pytest.raises(ValueError, match="checkpoint counts"):
        loop.staged_evaluate("candidate", "best", 1, checkpoint_path=checkpoint)
    assert checkpoint.read_text() == contents


def test_staged_evaluate_resume_restores_quality_tracker_state(
    monkeypatch,
    tmp_path: Path,
):
    prior_move = SimpleNamespace(
        type=SimpleNamespace(value="place"),
        from_pos=None,
        to=SimpleNamespace(x=0, y=0),
    )
    next_move = SimpleNamespace(
        type=SimpleNamespace(value="place"),
        from_pos=None,
        to=SimpleNamespace(x=1, y=0),
    )
    prior_tracker = loop.QualityGateTracker()
    prior_tracker.set_selfplay_baseline({1: 1, 2: 1})
    prior_tracker.record_move(0, 0, prior_move, [prior_move], root_value=0.1)
    prior_tracker.finish_game(0)
    prior_tracker.record_game_outcome(0, 1, True)

    checkpoint_path = tmp_path / "iter_001_eval.json"
    checkpoint_path.write_text(
        json.dumps(
            {
                "candidate_wins": 1,
                "best_wins": 0,
                "draws": 0,
                "games_played": 1,
                "seat_outcomes": [
                    {"i": 0, "candidate_player": 1, "won": True},
                ],
                "tracker_state": prior_tracker.to_checkpoint(),
            }
        ),
        encoding="utf-8",
    )

    class FakeAI:
        def __init__(self, player, model_path):
            self.player_number = player
            self.model_path = model_path
            self._last_search_stats = {"root_value": 0.2}

        def reset_for_new_game(self, rng_seed=None):
            return None

        def select_move(self, state):
            return next_move

    class FakeEnv:
        num_players = 2

        def reset(self, seed=None):
            return SimpleNamespace(
                game_status=loop.GameStatus.ACTIVE,
                current_player=2,
                winner=None,
            )

        def legal_moves(self):
            return [next_move]

        def step(self, move):
            return (
                SimpleNamespace(
                    game_status=loop.GameStatus.COMPLETED,
                    current_player=2,
                    winner=2,
                ),
                0.0,
                True,
                {},
            )

    monkeypatch.setattr(loop, "_make_env", lambda: FakeEnv())
    monkeypatch.setattr(loop, "_make_ai", lambda player, model_path, budget, randomness=0.0: FakeAI(player, model_path))
    monkeypatch.setattr(loop, "_get_eval_stages", lambda: [(2, 0.99, 0.0)])

    tracker = loop.QualityGateTracker()
    result = loop.staged_evaluate(
        "cand-model",
        "best-model",
        budget=64,
        tracker=tracker,
        checkpoint_path=checkpoint_path,
    )

    assert result["candidate_wins"] == 2
    assert result["decision"] == "promote"
    assert not checkpoint_path.exists()
    assert tracker._move_tracking_complete
    assert tracker._openings[0] == prior_tracker._openings[0]
    assert tracker._openings[1] == ["place_1,0"]
    assert tracker._seat_games == {1: 1, 2: 1}


def test_staged_evaluate_legacy_resume_marks_tracker_partial(
    monkeypatch,
    tmp_path: Path,
):
    next_move = SimpleNamespace(
        type=SimpleNamespace(value="place"),
        from_pos=None,
        to=SimpleNamespace(x=1, y=0),
    )
    checkpoint_path = tmp_path / "iter_001_eval.json"
    checkpoint_path.write_text(
        json.dumps(
            {
                "candidate_wins": 1,
                "best_wins": 0,
                "draws": 0,
                "games_played": 1,
                "seat_outcomes": [
                    {"i": 0, "candidate_player": 1, "won": True},
                ],
            }
        ),
        encoding="utf-8",
    )

    class FakeAI:
        def __init__(self, player, model_path):
            self.player_number = player
            self.model_path = model_path
            self._last_search_stats = {"root_value": 0.2}

        def reset_for_new_game(self, rng_seed=None):
            return None

        def select_move(self, state):
            return next_move

    class FakeEnv:
        num_players = 2

        def reset(self, seed=None):
            return SimpleNamespace(
                game_status=loop.GameStatus.ACTIVE,
                current_player=2,
                winner=None,
            )

        def legal_moves(self):
            return [next_move]

        def step(self, move):
            return (
                SimpleNamespace(
                    game_status=loop.GameStatus.COMPLETED,
                    current_player=2,
                    winner=2,
                ),
                0.0,
                True,
                {},
            )

    monkeypatch.setattr(loop, "_make_env", lambda: FakeEnv())
    monkeypatch.setattr(loop, "_make_ai", lambda player, model_path, budget, randomness=0.0: FakeAI(player, model_path))
    monkeypatch.setattr(loop, "_get_eval_stages", lambda: [(2, 0.99, 0.0)])

    tracker = loop.QualityGateTracker()
    result = loop.staged_evaluate(
        "cand-model",
        "best-model",
        budget=64,
        tracker=tracker,
        checkpoint_path=checkpoint_path,
    )

    assert result["decision"] == "promote"
    assert not tracker._move_tracking_complete
    assert tracker._seat_games == {1: 1, 2: 1}


def test_truncate_jsonl_keeps_first_n_valid_lines_and_leaves_no_tmp(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": 3}\n{"a": 4}\n')

    loop._truncate_jsonl_to(path, 2)

    assert path.read_text() == '{"a": 1}\n{"a": 2}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["metrics.jsonl"]


def test_truncate_jsonl_replace_failure_leaves_original_untouched(monkeypatch, tmp_path):
    path = tmp_path / "metrics.jsonl"
    original = b'{"a": 1}\n{"a": 2}\n{"a": 3}\n'
    path.write_bytes(original)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(loop.os, "replace", boom)

    loop._truncate_jsonl_to(path, 2)

    assert path.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == ["metrics.jsonl"]


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_replay_gives_no_elo_credit_for_promotion_without_decisive_games(num_players):
    history = [
        {
            "promoted": True,
            "evaluation": {"candidate_wins": 0, "best_wins": 0, "draws": 10, "win_rate": 0.5},
        }
    ]

    promos, elo = loop._recompute_progress_from_metrics(
        history, num_players, initial_elo=1500.0
    )

    assert promos == 1
    assert elo == 1500.0


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_replay_credits_promotion_with_decisive_games(num_players):
    history = [
        {
            "promoted": True,
            "evaluation": {"candidate_wins": 6, "best_wins": 4, "draws": 0, "win_rate": 0.6},
        }
    ]

    promos, elo = loop._recompute_progress_from_metrics(
        history, num_players, initial_elo=1500.0
    )

    assert promos == 1
    assert elo == pytest.approx(1500.0 + loop._promotion_elo_delta(0.6, num_players))


@pytest.mark.parametrize(
    ("history", "num_players", "promotions", "elo"),
    [
        ("2026-05-12/gh200-14_fv3_iter47_frontier/metrics.jsonl", 2, 19, 2583.9),
        ("2026-05-11/gh200-10_seed_d_iter36_replication/metrics.jsonl", 2, 20, 2193.4),
        ("2026-04-28/sq8_3p_gh200-12.metrics.jsonl", 3, 6, 1717.6),
    ],
)
def test_published_ratings_follow_from_recorded_win_rates(history, num_players, promotions, elo):
    runs = Path(__file__).resolve().parents[4] / "docs" / "data" / "training_runs"
    records = [json.loads(line) for line in (runs / history).read_text().splitlines() if line.strip()]

    promos, recomputed = loop._recompute_progress_from_metrics(records, num_players)

    assert promos == promotions
    assert recomputed == pytest.approx(elo, abs=0.05)


def test_truncate_jsonl_preserves_file_mode(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n')
    path.chmod(0o644)

    loop._truncate_jsonl_to(path, 1)

    assert path.read_text() == '{"a": 1}\n'
    assert path.stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize("returncode,output", [(128, ""), (0, "  "), (1, "abc123\n")])
def test_git_revision_unavailable_is_explicit(monkeypatch, returncode, output):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=returncode, stdout=output))
    assert loop._git_revision() == "unknown"


def test_truncated_promotion_is_never_published(monkeypatch, tmp_path):
    monkeypatch.setattr(loop.shutil, "copyfileobj", lambda src, dst: dst.write(b"truncated"))
    with pytest.raises(ValueError, match="changed during promotion"):
        _run_loop_once(monkeypatch, tmp_path, extra_args=[], staged_eval_result={"decision": "promote"})
    assert (tmp_path / "work" / "models" / "best.pth").read_bytes() == b"seed-model"
