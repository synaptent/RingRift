"""Unit tests for scripts/run_quick_eval.sh CLI options and defaults."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
QUICK_EVAL_SCRIPT = REPO_ROOT / "scripts" / "run_quick_eval.sh"


def _run_quick_eval(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(QUICK_EVAL_SCRIPT), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_quick_eval_default_player1_remains_policy_only() -> None:
    proc = _run_quick_eval("hex8_2p", "--print-only")
    assert proc.returncode == 0, proc.stderr
    assert "--player1 policy_only" in proc.stdout
    assert "--player2 baseline_heuristic" in proc.stdout


def test_quick_eval_opt_in_player1_gumbel_mcts() -> None:
    proc = _run_quick_eval("hex8_2p", "--player1", "gumbel_mcts", "--games", "4", "--print-only")
    assert proc.returncode == 0, proc.stderr
    assert "--player1 gumbel_mcts" in proc.stdout
    assert "--player1 policy_only" not in proc.stdout
    assert "--games 4" in proc.stdout


def test_quick_eval_rejects_invalid_player1() -> None:
    proc = _run_quick_eval("hex8_2p", "--player1", "not_a_real_ai", "--print-only")
    assert proc.returncode != 0
    assert "Unsupported --player1 AI type: not_a_real_ai" in proc.stderr


def test_quick_eval_help_documents_player1() -> None:
    proc = _run_quick_eval("--help")
    assert proc.returncode == 0, proc.stderr
    assert "--player1" in proc.stdout
    assert "policy_only" in proc.stdout
