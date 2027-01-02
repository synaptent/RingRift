"""elo-gate lost the module that played its games. It says so, and still estimates."""

from __future__ import annotations

import sys

import pytest

from scripts import unified_promotion_daemon

OLD_GATE_CALL = [
    "--candidate", "new", "--baseline", "old", "--threshold", "0.55", "--confidence", "0.95",
    "--min-games", "30", "--max-games", "200", "--board", "hex8", "--players", "2", "--output", "result.json",
]


def elo_gate(monkeypatch: pytest.MonkeyPatch, *options: str) -> int:
    monkeypatch.setattr(sys, "argv", ["unified_promotion_daemon.py", "elo-gate", *options])
    return unified_promotion_daemon.main()


@pytest.mark.parametrize("options", [[], OLD_GATE_CALL], ids=["bare", "old-call"])
def test_elo_gate_does_not_look_like_a_rejection(monkeypatch, tmp_path, capsys, options) -> None:
    """1 meant that the candidate lost. Nothing was played, so the code must differ."""
    monkeypatch.chdir(tmp_path)

    assert elo_gate(monkeypatch, *options) == 2
    message = capsys.readouterr().err
    assert message.startswith("elo-gate can't play games") and "Nothing was decided" in message
    assert "scripts/compare_models_elo.py --model-a" in message
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize(
    ("target", "threshold", "confidence", "games"),
    [
        # z² · p · (1 - p) / (p - threshold)², rounded up, with the usual z values.
        (0.60, 0.55, 0.95, 369),  # 1.95996² · 0.24 / 0.0025 = 368.8
        (0.70, 0.55, 0.95, 36),  # 1.95996² · 0.21 / 0.0225 = 35.9
        (0.60, 0.55, 0.90, 260),  # 1.64485² · 0.24 / 0.0025 = 259.7
        (0.60, 0.55, 0.99, 637),  # 2.57583² · 0.24 / 0.0025 = 636.9
        (0.80, 0.50, 0.95, 7),  # 1.95996² · 0.16 / 0.09 = 6.8
        (0.55, 0.55, 0.95, 10000),  # never above the threshold
    ],
)
def test_elo_gate_still_estimates_games(monkeypatch, capsys, target, threshold, confidence, games) -> None:
    options = ["--target-rate", str(target), "--threshold", str(threshold), "--confidence", str(confidence)]

    assert elo_gate(monkeypatch, "--estimate-games", *options) == 0
    assert f"Games needed: ~{games}\n" in capsys.readouterr().out
