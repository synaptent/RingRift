#!/usr/bin/env python3
"""Seeded TS-vs-Python parity fuzz matrix.

For every (board type x player count) cell, play fresh games (--engine-mode,
default random-only) in Python (scripts/run_self_play_soak.py, seed = seed_base + i), record them into a
fresh temp DB, then replay the DB strictly in TypeScript with
scripts/check_ts_python_replay_parity.py (canonical mode).

Outputs, in --out-dir:
  summary.json      per cell: games, moves, divergent games, seconds, and a
                    `coverage` block (move types, chain lengths, territory,
                    lines, recovery, forced elimination, endings) per cell and
                    in total
  mismatches.jsonl  one line per divergent game (board, players, seed, ...)

Exit code 1 if any divergence, if any cell's checker did not exit 0 with the gate true and exactly the
generated game count checked, or if the matrix is empty; 0 otherwise.

Usage (from ai-service/):
  PYTHONPATH=. python scripts/fuzz_parity_matrix.py --games 2 --seed-base 1222
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_ROOT))

from app.utils.file_utils import atomic_write
from app.utils.sqlite_utils import open_readonly_sqlite

SLOW_GAME_SECONDS = 120.0

# The recording quality gate drops games over 500 moves (most square19/hexagonal
# games). Bypass it in-process only; app/ code is untouched. The soak's own memory
# admission check is NOT bypassed: a refused game fails its cell (see _MEMORY_REFUSED).
_SOAK_LAUNCHER = (
    "import sys, runpy\n"
    "import app.db.unified_recording as ur\n"
    "_v = ur.RecordingQualityGate.validate\n"
    "def _validate(self, *a, **k):\n"
    "    self.max_moves = 10**9\n"
    "    return _v(self, *a, **k)\n"
    "ur.RecordingQualityGate.validate = _validate\n"
    "sys.argv = ['run_self_play_soak.py'] + sys.argv[1:]\n"
    "runpy.run_path('scripts/run_self_play_soak.py', run_name='__main__')\n"
)


_MEMORY_REFUSED = "Insufficient memory"
_SWAP_ENABLE = "RINGRIFT_TRAINING_ENABLE_SWAP_RULE"
_SWAP_DISABLE = "RINGRIFT_TRAINING_DISABLE_SWAP_RULE"


def _with_ai_service_path(env: dict) -> dict:
    """Put ai-service first on PYTHONPATH: the children import `scripts.*` and `app.*`.

    Without it, `check_ts_python_replay_parity.py` cannot import `scripts.lib.paths`
    when the matrix is launched without `PYTHONPATH=.` and every cell fails with no summary.
    """
    parts = [str(AI_SERVICE_ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(parts))
    return env


def _child_env(swap_on: bool) -> dict:
    """Soak child env with both swap flags set explicitly, whatever the parent exports."""
    env = _with_ai_service_path(dict(os.environ))
    if swap_on:
        env[_SWAP_ENABLE] = "1"
        env.pop(_SWAP_DISABLE, None)
    else:
        env[_SWAP_DISABLE] = "1"
        env.pop(_SWAP_ENABLE, None)
    return env


def _game_rows(db_path: Path) -> list[tuple[str, int]]:
    """Return (game_id, total_moves) for every game in the DB, oldest first."""
    with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as con:
        return [
            (str(r[0]), int(r[1] or 0)) for r in con.execute("SELECT game_id, total_moves FROM games ORDER BY rowid")
        ]


COVERAGE_ENGINE_MODES = ("random-only", "heuristic-only")

_TERRITORY_MOVES = {"choose_territory_option", "process_territory_region", "eliminate_rings_from_stack"}
_TERRITORY_REGION_MOVES = {"choose_territory_option", "process_territory_region"}
_CAPTURE_START = {"overtaking_capture"}


def _empty_coverage() -> dict:
    return {
        "move_types": {},
        "chain_capture": {"chains": 0, "chains_len_ge2": 0, "chains_len_ge3": 0, "max_chain_len": 0},
        "territory": {
            "region_moves": 0,
            "turns_with_region_move": 0,
            "turns_with_multiple_region_moves": 0,
            "regions_available_gt1": None,  # options offered are not recorded in the DB
        },
        "lines": {"process_line": 0, "choice_moves": 0},
        "recovery_moves": 0,
        "forced_elimination_moves": 0,
        "swap_sides_moves": 0,
        "endings_by_victory_type": {},
        "games_without_ending": 0,
    }


def _merge_coverage(total: dict, part: dict) -> None:
    """Add `part` into `total` in place (both from _empty_coverage)."""
    for k, v in part["move_types"].items():
        total["move_types"][k] = total["move_types"].get(k, 0) + v
    for k, v in part["endings_by_victory_type"].items():
        total["endings_by_victory_type"][k] = total["endings_by_victory_type"].get(k, 0) + v
    for sec in ("chain_capture", "territory", "lines"):
        for k, v in part[sec].items():
            if v is None or total[sec][k] is None:
                total[sec][k] = None
            elif k == "max_chain_len":
                total[sec][k] = max(total[sec][k], v)
            else:
                total[sec][k] += v
    for k in ("recovery_moves", "forced_elimination_moves", "swap_sides_moves", "games_without_ending"):
        total[k] += part[k]


def compute_coverage(db_path: Path) -> dict:
    """Count rules features in the games recorded in `db_path` (read-only).

    Chain length = 1 + the run of continue_capture_segment moves that follows
    an overtaking_capture by the same player. Territory "multiple regions" is
    the number of turns in which >1 region-processing move was made (the
    options offered are not recorded, so regions_available_gt1 stays null).
    Ending victory type comes from games.termination_reason.
    """
    cov = _empty_coverage()
    with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as con:
        games = [r[0] for r in con.execute("SELECT game_id FROM games ORDER BY rowid")]
        for gid in games:
            rows = con.execute(
                "SELECT player, move_type, turn_number FROM game_moves WHERE game_id=? ORDER BY move_number",
                (gid,),
            ).fetchall()
            chain_len = 0
            chain_player = None
            region_by_turn: dict[int, int] = {}

            def close_chain() -> None:
                nonlocal chain_len
                if chain_len:
                    c = cov["chain_capture"]
                    c["chains"] += 1
                    c["chains_len_ge2"] += chain_len >= 2
                    c["chains_len_ge3"] += chain_len >= 3
                    c["max_chain_len"] = max(c["max_chain_len"], chain_len)
                chain_len = 0

            for player, mtype, turn in rows:
                cov["move_types"][mtype] = cov["move_types"].get(mtype, 0) + 1
                if mtype in _CAPTURE_START:
                    close_chain()
                    chain_len, chain_player = 1, player
                elif mtype == "continue_capture_segment" and chain_len and player == chain_player:
                    chain_len += 1
                else:
                    close_chain()
                if mtype in _TERRITORY_REGION_MOVES:
                    cov["territory"]["region_moves"] += 1
                    region_by_turn[turn] = region_by_turn.get(turn, 0) + 1
                elif mtype == "process_line":
                    cov["lines"]["process_line"] += 1
                elif mtype in ("choose_line_option", "choose_line_reward"):
                    cov["lines"]["choice_moves"] += 1
                elif mtype in ("recovery_slide", "skip_recovery"):
                    cov["recovery_moves"] += 1
                elif mtype == "forced_elimination":
                    cov["forced_elimination_moves"] += 1
                elif mtype == "swap_sides":
                    cov["swap_sides_moves"] += 1
            close_chain()
            cov["territory"]["turns_with_region_move"] += len(region_by_turn)
            cov["territory"]["turns_with_multiple_region_moves"] += sum(1 for n in region_by_turn.values() if n > 1)
            r = con.execute("SELECT game_status, termination_reason FROM games WHERE game_id=?", (gid,)).fetchone()
            reason = (r[1] or "") if r else ""
            if reason.startswith("status:completed:"):
                key = reason[len("status:completed:") :]
                cov["endings_by_victory_type"][key] = cov["endings_by_victory_type"].get(key, 0) + 1
            else:
                cov["games_without_ending"] += 1
    return cov


def _dimension(entry: dict) -> str:
    if entry.get("structure") not in (None, "good", "mid_snapshot"):
        return "structure"
    kinds = entry.get("mismatch_kinds") or []
    for key, dim in (
        ("current_player", "player"),
        ("current_phase", "phase"),
        ("game_status", "status"),
        ("state_hash", "hash"),
    ):
        if key in kinds:
            return dim
    return kinds[0] if kinds else "unknown"


def _verify_checker(info: dict, rep: dict, generated: int) -> None:
    """Fail the cell (append to info["errors"]) unless the checker really checked every generated game."""
    rc = info["checker_rc"]
    checked = rep.get("total_games_checked")
    gate = rep.get("passed_canonical_parity_gate")
    info["total_games_checked"] = checked if isinstance(checked, int) else 0
    info["gate"] = gate if isinstance(gate, bool) else None
    if rc != 0:
        info["errors"].append(f"checker rc={rc}")
    if gate is not True:
        info["errors"].append(f"checker gate passed_canonical_parity_gate={gate!r} (need true)")
    if not isinstance(checked, int) or isinstance(checked, bool) or checked <= 0:
        info["errors"].append(f"checker checked 0 games (total_games_checked={checked!r})")
    elif checked != generated:
        info["errors"].append(f"checker checked {checked} of {generated} generated games")
    bad = len(rep.get("semantic_divergences") or []) + len(rep.get("structural_issues") or [])
    if bad:
        info["errors"].append(f"checker reported {bad} semantic/structural divergences")


def run_cell(
    board: str,
    players: int,
    games: int,
    seed_base: int,
    max_moves: int,
    out_dir: Path,
    timeout: int,
    engine_mode: str = "random-only",
    swap_rule: str = "off",
) -> tuple[dict, list[dict]]:
    cell = f"{board}_{players}p"
    cell_dir = out_dir / cell
    cell_dir.mkdir(parents=True, exist_ok=True)
    db = cell_dir / "games.db"
    if db.exists():  # never mix with games from an earlier run: move it aside
        db.rename(db.with_name(f"games.{int(time.time())}.db.old"))
    t0 = time.time()
    # The pie rule applies to 2-player games only (RULES_CANONICAL_SPEC.md, RR-CANON-R180); 3-4p cells
    # are left unchanged. The soak child reads the opt-in flag through app/training/initial_state.py.
    swap_on = swap_rule == "on" and players == 2
    child_env = _child_env(swap_on)
    info: dict = {
        "board": board,
        "players": players,
        "engine_mode": engine_mode,
        "swap_rule": "on" if swap_on else "off",
        "swap_env": {k: child_env.get(k) for k in (_SWAP_ENABLE, _SWAP_DISABLE)},
        "games_attempted": games,
        "games_skipped": 0,
        "games": 0,
        "moves": 0,
        "divergent_games": 0,
        "checker_rc": None,
        "total_games_checked": 0,
        "gate": None,
        "seconds": 0.0,
        "slow_games": [],
        "errors": [],
    }
    mismatches: list[dict] = []
    seeds_by_game: dict[str, int] = {}
    for i in range(games):
        seed = seed_base + i
        g0 = time.time()
        known = {g for g, _ in _game_rows(db)} if db.exists() else set()
        cmd = [
            sys.executable,
            "-c",
            _SOAK_LAUNCHER,
            "--num-games",
            "1",
            "--board-type",
            board,
            "--num-players",
            str(players),
            "--engine-mode",
            engine_mode,
            "--seed",
            str(seed),
            "--max-moves",
            str(max_moves),
            "--record-db",
            str(db),
            "--log-jsonl",
            str(cell_dir / "soak.jsonl"),
        ]
        try:
            proc = subprocess.run(
                cmd, cwd=AI_SERVICE_ROOT, capture_output=True, text=True, timeout=timeout, env=child_env
            )
            if proc.returncode != 0:
                refused = _MEMORY_REFUSED in (proc.stderr or "")
                info["errors"].append(
                    f"seed {seed}: soak rc={proc.returncode}"
                    + (" (memory admission refused: host too busy, cell not run)" if refused else "")
                    + f": {(proc.stderr or '')[-300:]}"
                )
        except subprocess.TimeoutExpired:
            info["errors"].append(f"seed {seed}: soak timeout {timeout}s")
        if time.time() - g0 > SLOW_GAME_SECONDS:
            info["slow_games"].append({"seed": seed, "seconds": round(time.time() - g0, 1)})
        if db.exists():
            for gid, _ in _game_rows(db):
                if gid not in known:
                    seeds_by_game[gid] = seed
    rows = _game_rows(db) if db.exists() else []
    info["games"] = len(rows)
    info["moves"] = sum(m for _, m in rows)
    # The soak does not record games cut off by --max-moves (env_done_flag).
    info["games_skipped"] = games - len(rows)
    info["coverage"] = compute_coverage(db) if rows else _empty_coverage()
    if rows:
        summary_json = cell_dir / "parity.json"
        if summary_json.exists():  # never read a stale report from an earlier run
            summary_json.rename(summary_json.with_name(f"parity.{int(time.time())}.json.old"))
        cmd = [
            sys.executable,
            "scripts/check_ts_python_replay_parity.py",
            "--db",
            str(db),
            "--mode",
            "canonical",
            "--compact",
            "--summary-json",
            str(summary_json),
        ]
        stderr_tail: list[str] = []
        try:
            chk = subprocess.run(
                cmd,
                cwd=AI_SERVICE_ROOT,
                capture_output=True,
                text=True,
                timeout=timeout * max(1, games),
                env=_with_ai_service_path(dict(os.environ)),
            )
            info["checker_rc"] = chk.returncode
            stderr_tail = [ln for ln in (chk.stderr or "").strip().splitlines() if ln.strip()][-1:]
        except subprocess.TimeoutExpired:
            info["errors"].append("parity check timeout")
        if summary_json.exists():
            try:
                rep = json.loads(summary_json.read_text())
                if not isinstance(rep, dict):
                    raise ValueError("not a JSON object")
            except ValueError as exc:
                rep = {}
                info["errors"].append(f"parity check summary unparsable: {exc}")
            entries = []
            for key in (
                "semantic_divergences",
                "end_of_game_only_divergences",
                "anm_warning_only_divergences",
                "structural_issues",
            ):
                entries += [dict(e, category=key) for e in rep.get(key, [])]
            for e in entries:
                gid = str(e.get("game_id"))
                mismatches.append(
                    {
                        "board": board,
                        "players": players,
                        "seed": seeds_by_game.get(gid),
                        "game_id": gid,
                        "first_divergent_move": e.get("diverged_at"),
                        "dimension": _dimension(e),
                        "category": e["category"],
                        "mismatch_kinds": e.get("mismatch_kinds"),
                        "structure_reason": e.get("structure_reason"),
                        "python_summary": e.get("python_summary"),
                        "ts_summary": e.get("ts_summary"),
                    }
                )
            info["divergent_games"] = len({m["game_id"] for m in mismatches})
            # Always verify, even for an empty or unparsable summary ({}), so a
            # failed checker can never pass by writing nothing useful.
            _verify_checker(info, rep, len(rows))
        else:
            why = f" (checker rc={info.get('checker_rc')}: {stderr_tail[0][:200]})" if stderr_tail else ""
            info["errors"].append(f"parity check produced no summary{why}")
    info["seconds"] = round(time.time() - t0, 1)
    return info, mismatches


def run_matrix(
    boards: list[str],
    players: list[int],
    games: int,
    seed_base: int,
    max_moves: int,
    out_dir: Path,
    timeout: int = 900,
    engine_mode: str = "random-only",
    swap_rule: str = "off",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cells, all_mm = [], []
    for board in boards:
        for p in players:
            info, mm = run_cell(board, p, games, seed_base, max_moves, out_dir, timeout, engine_mode, swap_rule)
            cells.append(info)
            all_mm += mm
            print(
                f"[fuzz] {board} {p}p: games={info['games']}/{info['games_attempted']} moves={info['moves']} "
                f"divergent={info['divergent_games']} errors={len(info['errors'])} {info['seconds']}s",
                flush=True,
            )
    total_cov = _empty_coverage()
    for c in cells:
        if c.get("coverage"):
            _merge_coverage(total_cov, c["coverage"])
    summary = {
        "engine_mode": engine_mode,
        "swap_rule": swap_rule,
        "coverage": total_cov,
        "seed_base": seed_base,
        "games_per_cell": games,
        "max_moves": max_moves,
        "total_games": sum(c["games"] for c in cells),
        "total_moves": sum(c["moves"] for c in cells),
        "total_divergent_games": sum(c["divergent_games"] for c in cells),
        "total_games_skipped": sum(c["games_skipped"] for c in cells),
        "total_errors": sum(len(c["errors"]) for c in cells),
        "cells": cells,
    }
    with atomic_write(out_dir / "summary.json", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    with atomic_write(out_dir / "mismatches.jsonl", encoding="utf-8") as f:
        for m in all_mm:
            f.write(json.dumps(m, sort_keys=True) + "\n")
    return summary


def exit_code(summary: dict) -> int:
    """1 on any divergence, harness error (e.g. missing checker summary), skipped game, or an empty matrix."""
    if not summary["cells"] or summary["total_games"] <= 0:
        return 1
    bad = summary["total_divergent_games"] or summary["total_errors"] or summary["total_games_skipped"]
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boards", default="square8,hex8,square19,hexagonal")
    ap.add_argument("--players", default="2,3,4")
    ap.add_argument("--games", type=int, default=2, help="games per cell")
    ap.add_argument("--seed-base", type=int, default=1222)
    ap.add_argument("--max-moves", type=int, default=5000)
    ap.add_argument("--out-dir", default=None, help="default: a fresh temp dir outside the repo")
    ap.add_argument(
        "--engine-mode",
        choices=COVERAGE_ENGINE_MODES,
        default="random-only",
        help="move choice for the Python games (default random-only keeps old results reproducible)",
    )
    ap.add_argument(
        "--swap-rule",
        choices=("off", "on"),
        default="off",
        help="on: enable the pie rule (swap_sides) for 2-player cells; 3-4p cells are unchanged (default off)",
    )
    ap.add_argument("--jobs", type=int, default=1, help="reserved; cells run sequentially")
    ap.add_argument("--timeout", type=int, default=900, help="per-subprocess timeout (s)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir).resolve() if a.out_dir else Path(tempfile.mkdtemp(prefix="fuzz_parity_"))
    s = run_matrix(
        [b for b in a.boards.split(",") if b],
        [int(p) for p in a.players.split(",") if p],
        a.games,
        a.seed_base,
        a.max_moves,
        out,
        a.timeout,
        a.engine_mode,
        a.swap_rule,
    )
    print(
        f"[fuzz] total games={s['total_games']} moves={s['total_moves']} "
        f"divergent={s['total_divergent_games']} errors={s['total_errors']} -> {out}"
    )
    return exit_code(s)


if __name__ == "__main__":
    sys.exit(main())
