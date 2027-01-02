"""Regression tests for CLI board alias, --engine-mode forwarding, and heartbeat resilience in run_canonical_selfplay_parity_gate."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import run_canonical_selfplay_parity_gate as gate


def _load_soak_engine_modes() -> list[str]:
    """Read run_self_play_soak.py's own --engine-mode choices list directly from source."""
    soak_path = Path(gate.AI_SERVICE_ROOT) / "scripts" / "run_self_play_soak.py"
    tree = ast.parse(soak_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and any(isinstance(arg, ast.Constant) and arg.value == "--engine-mode" for arg in node.args)
        ):
            for kw in node.keywords:
                if kw.arg == "choices":
                    value = ast.literal_eval(kw.value)
                    assert isinstance(value, list) and all(isinstance(v, str) for v in value)
                    return value
    raise AssertionError("Could not locate --engine-mode choices in scripts/run_self_play_soak.py")


SOAK_MODES = _load_soak_engine_modes()


def test_soak_engine_modes_match_run_self_play_soak_choices() -> None:
    """Gate's supported engine-mode list must match run_self_play_soak.py's own --engine-mode choices."""
    assert list(gate.SOAK_ENGINE_MODES) == SOAK_MODES


@pytest.mark.parametrize("has_selfplay_config", [True, False])
def test_main_defaults_to_mixed_when_engine_mode_omitted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    has_selfplay_config: bool,
) -> None:
    """Omitting --engine-mode must default to 'mixed' in both SelfplayConfig and fallback modes."""
    db_path = tmp_path / "canonical_square8_2p.db"
    summary_path = tmp_path / "gate_summary.json"
    captured: dict[str, object] = {}

    def fake_soak(
        board_type: str,
        num_games: int,
        db: Path,
        seed: int | None,
        max_moves: int,
        num_players: int,
        difficulty_band: str,
        engine_mode: str = "mixed",
        **kwargs,
    ) -> dict[str, object]:
        captured["engine_mode"] = engine_mode
        return {
            "returncode": 0,
            "summary_path": str(tmp_path / "soak.json"),
            "summary": {"games_completed": num_games},
            "log_jsonl_path": str(tmp_path / "soak.jsonl"),
        }

    def fake_parity(db: Path, *, board_type: str | None = None, **kwargs) -> dict[str, object]:
        return {
            "returncode": 0,
            "passed_canonical_parity_gate": True,
            "total_games_checked": 1,
            "total_databases": 1,
            "games_with_structural_issues": 0,
            "games_with_semantic_divergence": 0,
            "games_with_non_canonical_history": 0,
            "games_with_end_of_game_only_divergence": 0,
            "games_with_anm_warning_only": 0,
        }

    monkeypatch.setattr(gate, "HAS_SELFPLAY_CONFIG", has_selfplay_config)
    monkeypatch.setattr(gate, "run_selfplay_soak", fake_soak)
    monkeypatch.setattr(gate, "run_parity_check", fake_parity)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_canonical_selfplay_parity_gate.py",
            "--board",
            "square8",
            "--num-games",
            "1",
            "--num-players",
            "2",
            "--db",
            str(db_path),
            "--summary",
            str(summary_path),
            "--heartbeat-seconds",
            "0",
        ],
    )

    gate.main()
    out = json.loads(capsys.readouterr().out)
    assert out["passed_canonical_parity_gate"] is True
    assert captured["engine_mode"] == "mixed"


@pytest.mark.parametrize("has_selfplay_config", [True, False])
@pytest.mark.parametrize("mode", SOAK_MODES)
def test_main_forwards_every_soak_engine_mode_verbatim_and_handles_hex_alias(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    has_selfplay_config: bool,
    mode: str,
) -> None:
    """main() must forward every run_self_play_soak.py --engine-mode verbatim without SelfplayConfig renaming."""
    db_path = tmp_path / "canonical_hex_2p.db"
    summary_path = tmp_path / "gate_summary.json"
    captured: dict[str, object] = {}

    def fake_soak(
        board_type: str,
        num_games: int,
        db: Path,
        seed: int | None,
        max_moves: int,
        num_players: int,
        difficulty_band: str,
        engine_mode: str = "mixed",
        **kwargs,
    ) -> dict[str, object]:
        captured["board_type"] = board_type
        captured["max_moves"] = max_moves
        captured["engine_mode"] = engine_mode
        return {
            "returncode": 0,
            "summary_path": str(tmp_path / "soak.json"),
            "summary": {"games_completed": num_games},
            "log_jsonl_path": str(tmp_path / "soak.jsonl"),
        }

    def fake_parity(db: Path, *, board_type: str | None = None, **kwargs) -> dict[str, object]:
        captured["parity_board_type"] = board_type
        return {
            "returncode": 0,
            "passed_canonical_parity_gate": True,
            "total_games_checked": 2,
            "total_databases": 1,
            "games_with_structural_issues": 0,
            "games_with_semantic_divergence": 0,
            "games_with_non_canonical_history": 0,
            "games_with_end_of_game_only_divergence": 0,
            "games_with_anm_warning_only": 0,
        }

    monkeypatch.setattr(gate, "HAS_SELFPLAY_CONFIG", has_selfplay_config)
    monkeypatch.setattr(gate, "run_selfplay_soak", fake_soak)
    monkeypatch.setattr(gate, "run_parity_check", fake_parity)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_canonical_selfplay_parity_gate.py",
            "--board",
            "hex",
            "--num-games",
            "2",
            "--num-players",
            "2",
            "--engine-mode",
            mode,
            "--db",
            str(db_path),
            "--summary",
            str(summary_path),
            "--heartbeat-seconds",
            "0",
        ],
    )

    gate.main()

    out = json.loads(capsys.readouterr().out)
    assert out["passed_canonical_parity_gate"] is True
    assert captured["board_type"] == "hexagonal"
    assert captured["parity_board_type"] == "hexagonal"
    assert captured["max_moves"] == 3600
    assert captured["engine_mode"] == mode


@pytest.mark.parametrize("has_selfplay_config", [True, False])
@pytest.mark.parametrize("bad_mode", ["mcts", "random", "nnue-guided", "not-a-mode"])
def test_main_refuses_unsupported_engine_mode_before_writing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    has_selfplay_config: bool,
    bad_mode: str,
) -> None:
    """Modes unknown to run_self_play_soak.py must be rejected upfront before touching DB or summary paths."""
    db_path = tmp_path / "never_created" / "out.db"
    summary_path = tmp_path / "never_created" / "summary.json"
    soak_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal soak_called
        soak_called = True
        raise AssertionError("run_selfplay_soak must not be called for an unsupported mode")

    monkeypatch.setattr(gate, "HAS_SELFPLAY_CONFIG", has_selfplay_config)
    monkeypatch.setattr(gate, "run_selfplay_soak", fail_if_called)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_canonical_selfplay_parity_gate.py",
            "--board",
            "square8",
            "--num-games",
            "1",
            "--num-players",
            "2",
            "--engine-mode",
            bad_mode,
            "--db",
            str(db_path),
            "--summary",
            str(summary_path),
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        gate.main()
    assert exc_info.value.code == 2
    assert not soak_called
    assert not db_path.parent.exists()
    assert not summary_path.exists()


def test_run_selfplay_soak_refuses_unsupported_engine_mode_before_creating_logs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Direct run_selfplay_soak() calls must also reject unsupported modes before creating logs_dir."""
    monkeypatch.setattr(gate, "AI_SERVICE_ROOT", tmp_path)
    with pytest.raises(ValueError, match="Unsupported engine_mode"):
        gate.run_selfplay_soak(
            board_type="square8",
            num_games=1,
            db_path=tmp_path / "out.db",
            seed=1,
            max_moves=50,
            num_players=2,
            difficulty_band="light",
            engine_mode="mcts",
        )
    assert not (tmp_path / "logs").exists()


def test_run_selfplay_soak_and_parity_normalize_hex_alias_for_large_board_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Direct calls with board_type='hex' must enable large-board streaming and territory env flags."""
    monkeypatch.setattr(gate, "AI_SERVICE_ROOT", tmp_path)
    monkeypatch.delenv("RINGRIFT_USE_FAST_TERRITORY", raising=False)
    monkeypatch.delenv("RINGRIFT_USE_MAKE_UNMAKE", raising=False)

    soak_calls: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_run(cmd: list[str], *, env_overrides=None, **kwargs) -> subprocess.CompletedProcess:
        soak_calls.append((cmd, env_overrides))
        if "--summary-json" in cmd:
            out_path = Path(cmd[cmd.index("--summary-json") + 1])
            out_path.write_text(
                json.dumps(
                    {
                        "passed_canonical_parity_gate": True,
                        "total_games_checked": 1,
                        "total_databases": 1,
                        "games_with_structural_issues": 0,
                        "games_with_semantic_divergence": 0,
                        "games_with_non_canonical_history": 0,
                        "games_with_end_of_game_only_divergence": 0,
                        "games_with_anm_warning_only": 0,
                    }
                ),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr(gate, "_run_cmd", fake_run)
    db_path = tmp_path / "data" / "hex_2p.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    gate.run_selfplay_soak(
        board_type="hex",
        num_games=1,
        db_path=db_path,
        seed=1,
        max_moves=100,
        num_players=2,
        difficulty_band="light",
        engine_mode="mcts-only",
    )
    gate.run_parity_check(db_path, board_type="hex")

    assert len(soak_calls) == 2
    soak_cmd, soak_env = soak_calls[0]
    assert "--streaming-record" in soak_cmd
    assert soak_cmd[soak_cmd.index("--board-type") + 1] == "hexagonal"
    assert soak_cmd[soak_cmd.index("--engine-mode") + 1] == "mcts-only"
    assert soak_env is not None
    assert soak_env["RINGRIFT_USE_FAST_TERRITORY"] == "false"
    assert soak_env["RINGRIFT_USE_MAKE_UNMAKE"] == "true"

    _, parity_env = soak_calls[1]
    assert parity_env is not None
    assert parity_env["RINGRIFT_USE_FAST_TERRITORY"] == "false"
    assert parity_env["RINGRIFT_USE_MAKE_UNMAKE"] == "true"


def test_start_heartbeat_rejects_non_positive_interval_and_survives_write_oserror(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """_start_heartbeat must reject <=0 interval and tolerate a transient _write_json OSError."""
    summary_path = tmp_path / "summary.json"
    with pytest.raises(ValueError, match="heartbeat_seconds"):
        gate._start_heartbeat(summary_path, {"stage": "x"}, heartbeat_seconds=0, stage_label="x")

    attempts = {"count": 0}
    real_write = gate._write_json

    def flaky_write(path: Path, payload: dict) -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise OSError("transient disk busy")
        real_write(path, payload)

    monkeypatch.setattr(gate, "_write_json", flaky_write)
    stop = gate._start_heartbeat(
        summary_path,
        {"stage": "parity_running"},
        heartbeat_seconds=0.01,
        stage_label="parity",
    )
    try:
        for _ in range(100):
            if summary_path.exists():
                break
            import time

            time.sleep(0.01)
    finally:
        stop.set()

    assert attempts["count"] >= 2
    assert summary_path.exists()
