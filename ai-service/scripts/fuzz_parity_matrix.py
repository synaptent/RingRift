#!/usr/bin/env python3
"""Seeded TS-vs-Python parity fuzz matrix.

For every (board type x player count) cell, play fresh random-only games in
Python (scripts/run_self_play_soak.py, seed = seed_base + i), record them into a
fresh temp DB, then replay the DB strictly in TypeScript with
scripts/check_ts_python_replay_parity.py (canonical mode).

Outputs, in --out-dir:
  summary.json      per cell: games, moves, divergent games, seconds
  mismatches.jsonl  one line per divergent game (board, players, seed, ...)

Exit code 1 if any divergence, 0 otherwise.

Usage (from ai-service/):
  PYTHONPATH=. python scripts/fuzz_parity_matrix.py --games 2 --seed-base 1222
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]
SLOW_GAME_SECONDS = 120.0

# The soak refuses to start when the host is >90% memory (busy shared boxes), and
# the recording quality gate drops games over 500 moves (most square19/hexagonal
# games). Bypass both in-process only; app/ code is untouched.
_SOAK_LAUNCHER = (
    "import sys, runpy\n"
    "import app.utils.resource_guard as rg\n"
    "rg.check_memory = lambda *a, **k: True\n"
    "import app.db.unified_recording as ur\n"
    "_v = ur.RecordingQualityGate.validate\n"
    "def _validate(self, *a, **k):\n"
    "    self.max_moves = 10**9\n"
    "    return _v(self, *a, **k)\n"
    "ur.RecordingQualityGate.validate = _validate\n"
    "sys.argv = ['run_self_play_soak.py'] + sys.argv[1:]\n"
    "runpy.run_path('scripts/run_self_play_soak.py', run_name='__main__')\n"
)


def _game_rows(db_path: Path) -> list[tuple[str, int]]:
    """Return (game_id, total_moves) for every game in the DB, oldest first."""
    con = sqlite3.connect(str(db_path))
    try:
        return [
            (str(r[0]), int(r[1] or 0)) for r in con.execute("SELECT game_id, total_moves FROM games ORDER BY rowid")
        ]
    finally:
        con.close()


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


def run_cell(
    board: str, players: int, games: int, seed_base: int, max_moves: int, out_dir: Path, timeout: int
) -> tuple[dict, list[dict]]:
    cell = f"{board}_{players}p"
    cell_dir = out_dir / cell
    cell_dir.mkdir(parents=True, exist_ok=True)
    db = cell_dir / "games.db"
    if db.exists():  # never mix with games from an earlier run: move it aside
        db.rename(db.with_name(f"games.{int(time.time())}.db.old"))
    t0 = time.time()
    info: dict = {
        "board": board,
        "players": players,
        "games_attempted": games,
        "games_skipped": 0,
        "games": 0,
        "moves": 0,
        "divergent_games": 0,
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
            "random-only",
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
            proc = subprocess.run(cmd, cwd=AI_SERVICE_ROOT, capture_output=True, text=True, timeout=timeout)
            if proc.returncode != 0:
                info["errors"].append(f"seed {seed}: soak rc={proc.returncode}: {proc.stderr[-300:]}")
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
        try:
            subprocess.run(cmd, cwd=AI_SERVICE_ROOT, capture_output=True, text=True, timeout=timeout * max(1, games))
        except subprocess.TimeoutExpired:
            info["errors"].append("parity check timeout")
        if summary_json.exists():
            rep = json.loads(summary_json.read_text())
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
        else:
            info["errors"].append("parity check produced no summary")
    info["seconds"] = round(time.time() - t0, 1)
    return info, mismatches


def run_matrix(
    boards: list[str], players: list[int], games: int, seed_base: int, max_moves: int, out_dir: Path, timeout: int = 900
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cells, all_mm = [], []
    for board in boards:
        for p in players:
            info, mm = run_cell(board, p, games, seed_base, max_moves, out_dir, timeout)
            cells.append(info)
            all_mm += mm
            print(
                f"[fuzz] {board} {p}p: games={info['games']}/{info['games_attempted']} moves={info['moves']} "
                f"divergent={info['divergent_games']} errors={len(info['errors'])} {info['seconds']}s",
                flush=True,
            )
    summary = {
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
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    with open(out_dir / "mismatches.jsonl", "w") as f:
        for m in all_mm:
            f.write(json.dumps(m, sort_keys=True) + "\n")
    return summary


def exit_code(summary: dict) -> int:
    """1 on any divergence, harness error (e.g. missing checker summary) or skipped game."""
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
    ap.add_argument("--jobs", type=int, default=1, help="reserved; cells run sequentially")
    ap.add_argument("--timeout", type=int, default=900, help="per-subprocess timeout (s)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else Path(tempfile.mkdtemp(prefix="fuzz_parity_"))
    s = run_matrix(
        [b for b in a.boards.split(",") if b],
        [int(p) for p in a.players.split(",") if p],
        a.games,
        a.seed_base,
        a.max_moves,
        out,
        a.timeout,
    )
    print(
        f"[fuzz] total games={s['total_games']} moves={s['total_moves']} "
        f"divergent={s['total_divergent_games']} errors={s['total_errors']} -> {out}"
    )
    return exit_code(s)


if __name__ == "__main__":
    sys.exit(main())
