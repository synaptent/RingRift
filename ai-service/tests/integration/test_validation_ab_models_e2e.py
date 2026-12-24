"""End-to-end tests for the policy A/B test, the pipeline's promotion rule and
model validation.

- scripts/ab_test_policy_models.py
- scripts/data_pipeline_coordinator.py
- scripts/validate_models.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from app.models import BoardType, GameStatus
from scripts import ab_test_policy_models, validate_models


def test_ab_test_policy_models_fail_closed_and_error_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ab_test_policy_models fails closed on missing/corrupt checkpoints and never counts errors as draws."""
    # 1. Explicit missing model raises FileNotFoundError instead of falling back to baseline
    with pytest.raises(FileNotFoundError):
        ab_test_policy_models.create_mcts_ai(1, str(tmp_path / "does_not_exist.pt"))

    # 2. Explicit corrupt checkpoint raises RuntimeError instead of silently continuing
    corrupt_ckpt = tmp_path / "corrupt.pt"
    corrupt_ckpt.write_bytes(b"not a valid torch zip checkpoint")
    with pytest.raises(RuntimeError, match="Failed to load policy model"):
        ab_test_policy_models.create_mcts_ai(1, str(corrupt_ckpt))

    # 3. 'none' (case-insensitive) normalizes to None cleanly
    assert ab_test_policy_models._normalize_optional_model_path("None") is None
    assert ab_test_policy_models._normalize_optional_model_path("  ") is None

    # 4. Invalid run_ab_test & run_multi_time_test parameters rejected
    with pytest.raises(ValueError, match="num_games"):
        ab_test_policy_models.run_ab_test("a.pt", None, num_games=0)
    with pytest.raises(ValueError, match="num_players"):
        ab_test_policy_models.run_ab_test("a.pt", None, num_games=2, num_players=3)
    with pytest.raises(ValueError, match="think_times"):
        ab_test_policy_models.run_multi_time_test("a.pt", None, 2, BoardType.SQUARE8, think_times=[])

    # 5. Errored/incomplete matches must increment results.errors, NOT results.draws!
    fake_model_a = tmp_path / "model_a.pt"
    fake_model_a.write_bytes(b"placeholder")

    class _DummyAI:
        def __init__(self, player: int):
            self.player_number = player

    monkeypatch.setattr(
        ab_test_policy_models,
        "create_mcts_ai",
        lambda player, *_a, **_kw: _DummyAI(player),
    )

    outcomes = iter(
        [
            # Game 0: model A is player 1, genuinely wins
            ab_test_policy_models.MatchResult("g0", 1, 1, 2, 10, 0.1, 0.05, 0.05, None, True),
            # Game 1: model A is player 2, genuine draw
            ab_test_policy_models.MatchResult("g1", None, 2, 1, 20, 0.2, 0.1, 0.1, None, True),
            # Game 2: model A is player 1, move exception -> MUST NOT count as draw!
            ab_test_policy_models.MatchResult(
                "g2", None, 1, 2, 3, 0.05, 0.02, 0.02, "boom", False
            ),
            # Game 3: model A is player 2, unexpected winner seat 3 -> error, NOT model B win!
            ab_test_policy_models.MatchResult("g3", 3, 2, 1, 12, 0.1, 0.05, 0.05, None, True),
        ]
    )
    real_play_match = ab_test_policy_models.play_match
    monkeypatch.setattr(ab_test_policy_models, "play_match", lambda *_a, **_kw: next(outcomes))

    res = ab_test_policy_models.run_ab_test(str(fake_model_a), "none", num_games=4)
    assert res.model_b_path == "none"
    assert res.model_a_wins == 1
    assert res.model_b_wins == 0
    assert res.draws == 1
    assert res.errors == 2
    assert res.model_a_win_rate == pytest.approx(0.5)  # 1 / (1 + 0 + 1), excluding errors!

    # 6. play_match marks incomplete / raised-move games as completed=False with error populated
    class _CrashAI:
        player_number = 1

        def select_move(self, _state):
            raise RuntimeError("search crashed")

    crashed = real_play_match(
        ab_test_policy_models.GameEngine(),
        _CrashAI(),
        _CrashAI(),
        model_a_player=1,
        max_moves=5,
        board_type=BoardType.SQUARE8,
        num_players=2,
    )
    assert crashed.completed is False
    assert crashed.winner is None
    assert crashed.error and "search crashed" in crashed.error

    # 7. CLI main() rejects missing --model-b and writes atomic report when valid
    out_json = tmp_path / "reports" / "ab.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ab_test_policy_models.py",
            "--model-a",
            str(fake_model_a),
            "--model-b",
            str(tmp_path / "missing_b.pt"),
        ],
    )
    assert ab_test_policy_models.main() == 1

    monkeypatch.setattr(
        ab_test_policy_models,
        "play_match",
        lambda _eng, _a, _b, ma_p, *_r, **_kw: ab_test_policy_models.MatchResult(
            "g-cli", ma_p, ma_p, 3 - ma_p, 8, 0.1, 0.05, 0.05, None, True
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ab_test_policy_models.py",
            "--model-a",
            str(fake_model_a),
            "--model-b",
            "none",
            "--board-type",
            "hex8",
            "--num-games",
            "2",
            "--output",
            str(out_json),
        ],
    )
    assert ab_test_policy_models.main() == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["board_type"] == "hex8"
    assert saved["model_a_wins"] == 2
    assert saved["errors"] == 0


def test_validate_models_save_cleanup_elo_remote_and_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """validate_models enforces expected_keys on non-dicts, safe saves, backups and remote checks."""
    # 1. safe_model_save creates missing parent dirs, validates, and avoids os.sync()
    called_sync = False

    def _forbid_os_sync():
        nonlocal called_sync
        called_sync = True
        raise AssertionError("os.sync() should not be called")

    monkeypatch.setattr(validate_models.os, "sync", _forbid_os_sync, raising=False)

    valid_path = tmp_path / "nested" / "models" / "good_model.pth"
    payload = {"model_state_dict": {"w": torch.zeros(32, 32)}, "epoch": 1}
    assert validate_models.safe_model_save(payload, valid_path, validate=True) is True
    assert not called_sync
    assert valid_path.exists()
    assert validate_models.validate_model_after_save(valid_path, expected_keys=["model_state_dict"]) is True
    assert validate_models.validate_model_after_save(valid_path, expected_keys=["missing_key"]) is False

    # 2. Negative control: non-dict checkpoint MUST FAIL when expected_keys are required!
    tensor_path = tmp_path / "nested" / "models" / "bare_tensor.pth"
    torch.save(torch.zeros(64, 64), tensor_path)
    assert validate_models.validate_model_after_save(tensor_path, expected_keys=["model_state_dict"]) is False

    # 3. cleanup_corrupted_models moves collisions safely without overwriting earlier backup
    sub_a = tmp_path / "a"
    sub_b = tmp_path / "b"
    sub_a.mkdir()
    sub_b.mkdir()
    bad1 = sub_a / "dup.pth"
    bad2 = sub_b / "dup.pth"
    bad1.write_bytes(b"bad1")
    bad2.write_bytes(b"bad2")
    rep = validate_models.ValidationReport()
    rep.add_result(validate_models.ModelValidationResult(bad1, False, 4, "tiny"))
    rep.add_result(validate_models.ModelValidationResult(bad2, False, 4, "tiny"))
    backup_dir = tmp_path / "backup"
    removed = validate_models.cleanup_corrupted_models(rep, dry_run=False, backup_dir=backup_dir)
    assert len(removed) == 2
    assert (backup_dir / "dup.pth").exists()
    assert (backup_dir / "dup_1.pth").exists()

    # 4. run_remote_validation handles nested hosts: YAML, shlex-quotes models_dir, fails closed on empty stdout
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "distributed_hosts.yaml").write_text(
        "hosts:\n  node1:\n    ssh_host: 10.0.0.1\n    ssh_user: ubuntu\n    ssh_port: 2222\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(validate_models, "AI_SERVICE_ROOT", tmp_path)

    captured_cmd: list[str] = []
    real_run = subprocess.run

    def _fake_ssh_ok(cmd, **_kw):
        captured_cmd[:] = cmd
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps([{"path": "/m/a.pth", "size": 2048, "valid": True}]) + "\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake_ssh_ok)
    remote_rep = validate_models.run_remote_validation("node1", models_dir="/tmp/dir with 'quote'")
    assert remote_rep is not None and remote_rep.valid_models == 1
    assert "ubuntu@10.0.0.1" in captured_cmd

    # The remote command must survive a real shell: run it here on a folder with a quote
    # in its name. An empty file is reported without loading torch.
    quoted_dir = tmp_path / "dir with 'quote'"
    quoted_dir.mkdir()
    (quoted_dir / "empty.pth").touch()
    validate_models.run_remote_validation("node1", models_dir=str(quoted_dir))
    done = real_run(["sh", "-c", captured_cmd[-1]], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)[0]["error"] == "Zero-byte file"

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="   \n", stderr=""),
    )
    assert validate_models.run_remote_validation("node1") is None

    # 5. ModelHygieneChecker accurately counts multiple checks_performed
    scan_dir = tmp_path / "hygiene_dir"
    scan_dir.mkdir()
    checker = validate_models.ModelHygieneChecker(models_dir=scan_dir, interval_minutes=30, log_only=True)
    checker.check_and_cleanup(force=True)
    checker.check_and_cleanup(force=True)
    assert checker.get_stats()["checks_performed"] == 2


def test_pipeline_does_not_promote_on_the_few_games_that_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One win and 19 crashed games is a 5% win rate for the promotion rule, not 100%."""
    from scripts import data_pipeline_coordinator as dpc

    stdout = (
        "Model A wins: 1 (100.0%)\nModel B wins: 0 (0.0%)\nDraws: 0 (0.0%)\n"
        "Errors (crashed or unfinished, not in the rates): 19\n"
    )
    monkeypatch.setattr(
        dpc.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=stdout, stderr=""),
    )
    a_wins, b_wins, draws, win_rate = dpc.run_ab_test(Path("a.pt"), Path("b.pt"), num_games=20)
    assert (a_wins, b_wins, draws) == (1, 0, 0)
    assert win_rate == pytest.approx(0.05)
    assert win_rate < dpc.MIN_WIN_RATE_FOR_PROMOTION
