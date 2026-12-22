"""Smoke test for scripts/fuzz_parity_matrix.py: tiny square8 2p games, 0 divergences."""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import scripts.fuzz_parity_matrix as fz  # noqa: E402
from scripts.fuzz_parity_matrix import run_matrix  # noqa: E402

SWAP_SEED_BASE = 15003  # chosen so the soak's forced swap (probability 0.5) fires

needs_node = pytest.mark.skipif(
    shutil.which("npx") is None or shutil.which("node") is None,
    reason="node/npx not available for TS replay",
)


def test_missing_checker_summary_exits_1(tmp_path, monkeypatch):
    """A cell whose checker produced no summary must fail the run, not pass it."""
    info = {
        "board": "square8",
        "players": 2,
        "games_attempted": 1,
        "games_skipped": 0,
        "games": 1,
        "moves": 5,
        "divergent_games": 0,
        "seconds": 0.0,
        "slow_games": [],
        "errors": ["parity check produced no summary"],
    }
    monkeypatch.setattr(fz, "run_cell", lambda *a, **k: (dict(info), []))
    assert fz.main(["--boards", "square8", "--players", "2", "--games", "1", "--out-dir", str(tmp_path)]) == 1
    monkeypatch.setattr(fz, "run_cell", lambda *a, **k: (dict(info, errors=[], games_skipped=1), []))
    assert fz.main(["--boards", "square8", "--players", "2", "--games", "1", "--out-dir", str(tmp_path)]) == 1
    monkeypatch.setattr(fz, "run_cell", lambda *a, **k: (dict(info, errors=[]), []))
    assert fz.main(["--boards", "square8", "--players", "2", "--games", "1", "--out-dir", str(tmp_path)]) == 0


@needs_node
def test_fuzz_matrix_square8_2p_smoke(tmp_path):
    summary = run_matrix(["square8"], [2], games=2, seed_base=1222, max_moves=400, out_dir=tmp_path, timeout=300)
    on_disk = json.loads((tmp_path / "summary.json").read_text())
    assert on_disk == summary
    assert (tmp_path / "mismatches.jsonl").exists()
    assert len(summary["cells"]) == 1
    cell = summary["cells"][0]
    assert {"board", "players", "games", "moves", "divergent_games", "seconds"} <= set(cell)
    assert cell["errors"] == [], cell["errors"]
    assert cell["games_attempted"] == 2
    assert cell["games"] + cell["games_skipped"] == 2
    assert cell["games"] >= 1
    assert cell["moves"] > 0
    assert summary["total_divergent_games"] == 0
    assert (tmp_path / "mismatches.jsonl").read_text() == ""
    assert cell["engine_mode"] == "random-only"
    cov = cell["coverage"]
    assert cov["move_types"], cov
    assert sum(cov["move_types"].values()) == cell["moves"]
    assert summary["coverage"]["move_types"] == cov["move_types"]
    assert cov["territory"]["regions_available_gt1"] is None


@needs_node
def test_fuzz_matrix_square8_2p_heuristic_only(tmp_path):
    summary = run_matrix(
        ["square8"],
        [2],
        games=1,
        seed_base=1222,
        max_moves=400,
        out_dir=tmp_path,
        timeout=300,
        engine_mode="heuristic-only",
    )
    cell = summary["cells"][0]
    assert summary["engine_mode"] == cell["engine_mode"] == "heuristic-only"
    assert cell["errors"] == [], cell["errors"]
    assert summary["total_divergent_games"] == 0
    assert sum(cell["coverage"]["move_types"].values()) == cell["moves"]


@needs_node
def test_fuzz_matrix_square8_2p_swap_rule_on(tmp_path):
    """With the pie rule on, the soak's forced swap fires and TS replays swap_sides without divergence."""
    summary = run_matrix(
        ["square8"],
        [2],
        games=2,
        seed_base=SWAP_SEED_BASE,
        max_moves=400,
        out_dir=tmp_path,
        timeout=300,
        swap_rule="on",
    )
    cell = summary["cells"][0]
    assert summary["swap_rule"] == cell["swap_rule"] == "on"
    assert cell["errors"] == [], cell["errors"]
    assert cell["games"] >= 1
    assert cell["coverage"]["swap_sides_moves"] >= 1, cell["coverage"]["move_types"]
    assert summary["total_divergent_games"] == 0
    assert (tmp_path / "mismatches.jsonl").read_text() == ""


def test_swap_rule_flag_scoped_to_2p(tmp_path, monkeypatch):
    """--swap-rule on sets the soak env for 2p cells only; every cell sets both swap flags explicitly (off: DISABLE=1, no ENABLE)."""
    seen = []

    class _P:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **kw):
        seen.append((cmd[cmd.index("--num-players") + 1] if "--num-players" in cmd else None, kw.get("env")))
        return _P()

    monkeypatch.setattr(fz.subprocess, "run", fake_run)
    for players, swap in ((2, "on"), (3, "on"), (2, "off")):
        fz.run_cell("square8", players, 1, 1, 10, tmp_path / f"{players}{swap}", 5, swap_rule=swap)
    envs = {(p, i is not None and i.get("RINGRIFT_TRAINING_ENABLE_SWAP_RULE") == "1") for p, i in seen if p}
    assert envs == {("2", True), ("3", False), ("2", False)}


# --- Mocked controls: the wrapper must fail unless the checker really checked every generated game ---


def _fake_subprocess(monkeypatch, *, generated, rc=0, report=None):
    """Mock the soak (records `generated` rows into the DB) and the TS checker (rc + parity.json)."""

    class _P:
        stderr = ""
        stdout = ""

        def __init__(self, returncode=0):
            self.returncode = returncode

    def fake_run(cmd, **kw):
        if "--summary-json" in cmd:
            if report is not None:
                Path(cmd[cmd.index("--summary-json") + 1]).write_text(json.dumps(report))
            return _P(rc)
        db = Path(cmd[cmd.index("--record-db") + 1])
        con = sqlite3.connect(str(db))
        con.execute(
            "CREATE TABLE IF NOT EXISTS games (game_id TEXT, total_moves INT, game_status TEXT, termination_reason TEXT)"
        )
        con.execute(
            "CREATE TABLE IF NOT EXISTS game_moves "
            "(game_id TEXT, move_number INT, player INT, move_type TEXT, turn_number INT)"
        )
        have = con.execute("SELECT COUNT(*) FROM games").fetchone()[0]
        if have < generated:
            con.execute("INSERT INTO games VALUES (?, 3, 'completed', 'status:completed:x')", (f"g{have}",))
        con.commit()
        con.close()
        return _P(0)

    monkeypatch.setattr(fz.subprocess, "run", fake_run)


def _good_report(checked, **over):
    rep = {
        "total_games_checked": checked,
        "passed_canonical_parity_gate": True,
        "semantic_divergences": [],
        "structural_issues": [],
    }
    rep.update(over)
    return rep


def _run_main(tmp_path, games):
    code = fz.main(["--boards", "square8", "--players", "2", "--games", str(games), "--out-dir", str(tmp_path)])
    return code, json.loads((tmp_path / "summary.json").read_text())["cells"][0]


def test_mocked_positive_control_passes(tmp_path, monkeypatch):
    _fake_subprocess(monkeypatch, generated=2, rc=0, report=_good_report(2))
    code, cell = _run_main(tmp_path, 2)
    assert code == 0, cell
    assert cell["errors"] == []
    assert (cell["checker_rc"], cell["total_games_checked"], cell["gate"]) == (0, 2, True)


@pytest.mark.parametrize(
    "rc,report,reason",
    [
        (1, _good_report(1), "checker rc=1"),
        (0, _good_report(1, passed_canonical_parity_gate=False), "gate"),
        (1, _good_report(0, passed_canonical_parity_gate=False), "checked 0"),
        (0, _good_report(0), "checked 0"),
        (0, _good_report(1), "checked 1 of 2"),
        (0, _good_report(2, semantic_divergences=[{"game_id": "g0", "diverged_at": 1}]), "divergen"),
        (1, {}, "checker rc=1"),
        (0, {}, "gate"),
    ],
)
def test_mocked_negative_controls_fail_with_reason(tmp_path, monkeypatch, rc, report, reason):
    generated = 2 if "of 2" in reason else 1
    _fake_subprocess(monkeypatch, generated=generated, rc=rc, report=report)
    code, cell = _run_main(tmp_path, generated)
    assert code == 1, cell
    assert any(reason in e for e in cell["errors"]), cell["errors"]
    assert {"checker_rc", "total_games_checked", "gate"} <= set(cell)


def test_mocked_unparsable_summary_fails(tmp_path, monkeypatch):
    _fake_subprocess(monkeypatch, generated=1, rc=0, report=None)
    orig = fz.subprocess.run

    def run(cmd, **kw):
        if "--summary-json" in cmd:
            Path(cmd[cmd.index("--summary-json") + 1]).write_text("{not json")
            return orig(cmd, **kw)
        return orig(cmd, **kw)

    monkeypatch.setattr(fz.subprocess, "run", run)
    code, cell = _run_main(tmp_path, 1)
    assert code == 1
    assert any("unparsable" in e for e in cell["errors"]), cell["errors"]


def test_empty_matrix_fails(tmp_path):
    assert fz.main(["--boards", "", "--players", "2", "--out-dir", str(tmp_path)]) == 1
    assert fz.main(["--boards", "square8", "--players", "", "--out-dir", str(tmp_path)]) == 1


def test_mismatch_details_kept_when_checker_fails(tmp_path, monkeypatch):
    rep = _good_report(
        1, passed_canonical_parity_gate=False, semantic_divergences=[{"game_id": "g0", "diverged_at": 2}]
    )
    _fake_subprocess(monkeypatch, generated=1, rc=1, report=rep)
    code, _ = _run_main(tmp_path, 1)
    assert code == 1
    lines = (tmp_path / "mismatches.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["first_divergent_move"] == 2


# --- Operational fixes (brief 030): memory admission, explicit swap flags, absolute --out-dir ---

_ENABLE = "RINGRIFT_TRAINING_ENABLE_SWAP_RULE"
_DISABLE = "RINGRIFT_TRAINING_DISABLE_SWAP_RULE"


def test_launcher_does_not_override_memory_check():
    assert "check_memory" not in fz._SOAK_LAUNCHER
    assert "resource_guard" not in fz._SOAK_LAUNCHER


def test_memory_refusal_fails_cell_with_reason(tmp_path, monkeypatch):
    class _P:
        returncode = 1
        stdout = ""
        stderr = "ERROR: Insufficient memory (limit: 80%)"

    monkeypatch.setattr(fz.subprocess, "run", lambda cmd, **kw: _P())
    code, cell = _run_main(tmp_path, 1)
    assert code == 1
    assert any("memory admission refused" in e for e in cell["errors"]), cell["errors"]


@pytest.mark.parametrize(
    "players,swap,want_on", [(2, "off", False), (2, "on", True), (3, "on", False), (3, "off", False)]
)
@pytest.mark.parametrize(
    "parent",
    [{}, {_ENABLE: "1"}, {_DISABLE: "1"}, {_ENABLE: "1", _DISABLE: "1"}],
)
def test_child_swap_flags_explicit_despite_parent_env(tmp_path, monkeypatch, players, swap, want_on, parent):
    monkeypatch.delenv(_ENABLE, raising=False)
    monkeypatch.delenv(_DISABLE, raising=False)
    for k, v in parent.items():
        monkeypatch.setenv(k, v)
    envs = []

    class _P:
        returncode = 0
        stderr = ""

    monkeypatch.setattr(fz.subprocess, "run", lambda cmd, **kw: envs.append(kw.get("env")) or _P())
    info, _ = fz.run_cell("square8", players, 1, 1, 10, tmp_path, 5, swap_rule=swap)
    env = envs[0]
    assert env is not None
    if want_on:
        assert env.get(_ENABLE) == "1" and _DISABLE not in env
    else:
        assert env.get(_DISABLE) == "1" and _ENABLE not in env
    assert info["swap_rule"] == ("on" if want_on else "off")
    assert info["swap_env"] == {k: env.get(k) for k in (_ENABLE, _DISABLE)}


def test_relative_out_dir_resolved_against_caller_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _fake_subprocess(monkeypatch, generated=1, rc=0, report=_good_report(1))
    seen = []
    orig = fz.subprocess.run

    def spy(cmd, **kw):
        if "--record-db" in cmd:
            seen.append(Path(cmd[cmd.index("--record-db") + 1]))
        return orig(cmd, **kw)

    monkeypatch.setattr(fz.subprocess, "run", spy)
    code = fz.main(["--boards", "square8", "--players", "2", "--games", "1", "--out-dir", "rel_out"])
    assert code == 0
    assert seen and all(p.is_absolute() for p in seen), seen
    assert seen[0] == (tmp_path / "rel_out" / "square8_2p" / "games.db").resolve()
    assert (tmp_path / "rel_out" / "summary.json").exists()


def test_checker_runs_with_ai_service_on_pythonpath(tmp_path, monkeypatch):
    """Launched without PYTHONPATH=., the checker still gets ai-service on its path."""
    monkeypatch.delenv("PYTHONPATH", raising=False)
    _fake_subprocess(monkeypatch, generated=1, rc=0, report=_good_report(1))
    envs = {}
    orig = fz.subprocess.run

    def spy(cmd, **kw):
        envs["checker" if "--summary-json" in cmd else "soak"] = kw.get("env")
        return orig(cmd, **kw)

    monkeypatch.setattr(fz.subprocess, "run", spy)
    code, cell = _run_main(tmp_path, 1)
    assert code == 0, cell
    for name in ("soak", "checker"):
        env = envs[name]
        assert env is not None, name
        assert env["PYTHONPATH"].split(fz.os.pathsep)[0] == str(fz.AI_SERVICE_ROOT), (name, env["PYTHONPATH"])


def test_parent_pythonpath_kept_after_ai_service():
    env = fz._with_ai_service_path({"PYTHONPATH": fz.os.pathsep.join(["/x", str(fz.AI_SERVICE_ROOT), "/y"])})
    assert env["PYTHONPATH"].split(fz.os.pathsep) == [str(fz.AI_SERVICE_ROOT), "/x", "/y"]


def test_missing_summary_error_names_the_checker_failure(tmp_path, monkeypatch):
    _fake_subprocess(monkeypatch, generated=1, rc=1, report=None)
    orig = fz.subprocess.run

    def run(cmd, **kw):
        res = orig(cmd, **kw)
        if "--summary-json" in cmd:
            res.stderr = "Traceback (most recent call last):\nModuleNotFoundError: No module named 'scripts'\n"
        return res

    monkeypatch.setattr(fz.subprocess, "run", run)
    code, cell = _run_main(tmp_path, 1)
    assert code == 1
    assert any("no summary" in e and "No module named 'scripts'" in e for e in cell["errors"]), cell["errors"]
