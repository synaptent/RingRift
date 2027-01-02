"""Regression tests for --engine-mode forwarding, hex alias, unreadable openings, and nested DB dir in generate_canonical_selfplay."""

from __future__ import annotations

import ast
import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from app.db.game_replay import GameReplayDB
from app.db.replay_serialization import UnreadableInitialStateError
from scripts import generate_canonical_selfplay as gcs


def _load_soak_engine_modes() -> list[str]:
    """Read run_self_play_soak.py's own --engine-mode choices list directly from source."""
    soak_path = Path(gcs.AI_SERVICE_ROOT) / "scripts" / "run_self_play_soak.py"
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
    """Generator's supported engine-mode list must match run_self_play_soak.py's own --engine-mode choices."""
    assert list(gcs.SOAK_ENGINE_MODES) == SOAK_MODES


@pytest.mark.parametrize("skip_selfplay_config", ["0", "1"])
@pytest.mark.parametrize("mode", SOAK_MODES)
def test_main_forwards_every_soak_engine_mode_verbatim_and_normalizes_hex_alias(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    skip_selfplay_config: str,
    mode: str,
) -> None:
    """main() must forward every run_self_play_soak.py --engine-mode verbatim and normalize --board hex."""
    monkeypatch.setenv("RINGRIFT_SKIP_SELFPLAY_CONFIG", skip_selfplay_config)
    monkeypatch.setenv("RINGRIFT_SKIP_RESOURCE_GUARD", "1")
    db_path = tmp_path / "canonical_hexagonal_2p.db"
    summary_path = tmp_path / "summary.json"
    captured: dict[str, object] = {}

    def fake_run_selfplay_and_parity(
        board_type: str,
        num_games: int,
        db: Path,
        num_players: int,
        hosts: str | None = None,
        *,
        engine_mode: str | None = None,
        **kwargs,
    ) -> dict[str, object]:
        captured["board_type"] = board_type
        captured["engine_mode"] = engine_mode
        return {
            "returncode": 0,
            "soak_returncode": 0,
            "passed_canonical_parity_gate": False,
            "total_games_checked": 0,
        }

    monkeypatch.setattr(gcs, "run_selfplay_and_parity", fake_run_selfplay_and_parity)
    monkeypatch.setattr(gcs, "run_fe_territory_fixtures", lambda _b: True)
    monkeypatch.setattr(gcs, "run_anm_invariants", lambda _b: {"passed": True})

    rc = gcs.main(
        [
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
            "--skip-analyses",
        ]
    )
    assert rc == 1
    assert captured["board_type"] == "hexagonal"
    assert captured["engine_mode"] == mode


@pytest.mark.parametrize("skip_selfplay_config", ["0", "1"])
def test_main_preserves_none_engine_mode_when_omitted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    skip_selfplay_config: str,
) -> None:
    """Omitting --engine-mode must leave engine_mode=None so the parity gate keeps its default."""
    monkeypatch.setenv("RINGRIFT_SKIP_SELFPLAY_CONFIG", skip_selfplay_config)
    monkeypatch.setenv("RINGRIFT_SKIP_RESOURCE_GUARD", "1")
    db_path = tmp_path / "canonical_square8_2p.db"
    summary_path = tmp_path / "summary.json"
    captured: dict[str, object] = {}

    def fake_run_selfplay_and_parity(
        board_type: str,
        num_games: int,
        db: Path,
        num_players: int,
        hosts: str | None = None,
        *,
        engine_mode: str | None = None,
        **kwargs,
    ) -> dict[str, object]:
        captured["board_type"] = board_type
        captured["engine_mode"] = engine_mode
        return {
            "returncode": 0,
            "soak_returncode": 0,
            "passed_canonical_parity_gate": False,
            "total_games_checked": 0,
        }

    monkeypatch.setattr(gcs, "run_selfplay_and_parity", fake_run_selfplay_and_parity)
    monkeypatch.setattr(gcs, "run_fe_territory_fixtures", lambda _b: True)
    monkeypatch.setattr(gcs, "run_anm_invariants", lambda _b: {"passed": True})

    rc = gcs.main(
        [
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
            "--skip-analyses",
        ]
    )
    assert rc == 1
    assert captured["board_type"] == "square8"
    assert captured["engine_mode"] is None


@pytest.mark.parametrize("skip_selfplay_config", ["0", "1"])
@pytest.mark.parametrize("bad_mode", ["mcts", "random", "nnue-guided", "not-a-mode"])
def test_main_refuses_unsupported_engine_mode_before_writing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    skip_selfplay_config: str,
    bad_mode: str,
) -> None:
    """Modes unknown to run_self_play_soak.py must be rejected upfront before creating dirs or archiving."""
    monkeypatch.setenv("RINGRIFT_SKIP_SELFPLAY_CONFIG", skip_selfplay_config)
    monkeypatch.setenv("RINGRIFT_SKIP_RESOURCE_GUARD", "1")
    db_path = tmp_path / "never_created" / "canonical_square8_2p.db"
    summary_path = tmp_path / "never_created" / "summary.json"
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("run_selfplay_and_parity must not be called for an unsupported mode")

    monkeypatch.setattr(gcs, "run_selfplay_and_parity", fail_if_called)

    with pytest.raises(SystemExit) as exc_info:
        gcs.main(
            [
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
                "--reset-db",
                "--skip-analyses",
            ]
        )
    assert exc_info.value.code == 2
    assert not called
    assert not db_path.parent.exists()
    assert not summary_path.exists()


def test_run_selfplay_and_parity_refuses_unsupported_engine_mode_before_creating_dirs(
    tmp_path: Path,
) -> None:
    """Direct run_selfplay_and_parity() calls must reject unsupported modes before creating parent dirs."""
    db_path = tmp_path / "never_created" / "canonical_square8_2p.db"
    with pytest.raises(ValueError, match="Unsupported engine_mode"):
        gcs.run_selfplay_and_parity("square8", 1, db_path, 2, engine_mode="mcts")
    assert not db_path.parent.exists()


def test_canonical_history_and_config_checks_record_unreadable_initial_state(
    tmp_path: Path,
) -> None:
    """A corrupt game_initial_state row must be recorded as an issue rather than crashing the checks."""
    db_path = tmp_path / "corrupt_opening.db"
    with GameReplayDB(str(db_path)):
        pass

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            INSERT INTO games (
                game_id, board_type, num_players, created_at, game_status,
                total_moves, total_turns, schema_version
            ) VALUES ('bad-opening-1', 'square8', 2, '2026-01-01T00:00:00Z', 'in_progress', 0, 0, 18)
            """
        )
        conn.execute(
            """
            INSERT INTO game_initial_state (game_id, initial_state_json, compressed)
            VALUES ('bad-opening-1', '{corrupt-json', 0)
            """
        )
        conn.commit()

    with GameReplayDB(str(db_path)) as db, pytest.raises(UnreadableInitialStateError):
        db.get_initial_state("bad-opening-1")

    history_report = gcs.run_canonical_history_check(db_path)
    assert history_report["games_checked"] == 1
    assert history_report["non_canonical_games"] == 1
    assert "bad-opening-1" in history_report["sample_issues"]
    assert "unreadable_initial_state" in history_report["sample_issues"]["bad-opening-1"][0]["reason"]

    config_report = gcs.run_canonical_config_check(db_path)
    assert config_report["games_checked"] == 1
    assert config_report["non_canonical_games"] == 1
    assert "bad-opening-1" in config_report["sample_issues"]
    assert "unreadable_initial_state" in config_report["sample_issues"]["bad-opening-1"][0]["reason"]


def test_run_selfplay_and_parity_creates_missing_db_parent_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Direct run_selfplay_and_parity(num_games > 0) must create missing db_path.parent before staging summary."""
    db_path = tmp_path / "nested" / "sub" / "canonical_square8_2p.db"

    def fake_run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
        out = Path(cmd[cmd.index("--summary") + 1])
        out.write_text(
            json.dumps(
                {
                    "passed_canonical_parity_gate": True,
                    "soak_returncode": 0,
                    "total_games_checked": 1,
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr(gcs, "_run_cmd", fake_run)

    result = gcs.run_selfplay_and_parity("square8", 1, db_path, 2, engine_mode="random-only")
    assert result["returncode"] == 0
    assert result["passed_canonical_parity_gate"] is True
    assert db_path.with_suffix(db_path.suffix + ".parity_gate.json").exists()
