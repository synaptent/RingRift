"""The small trial of three players, step by step as it would be entered on a computer, at the smallest size.

It shows that the programs take their options and read each other's files, that the limits stop them and
are recognised, that nothing is written outside the trial's folder, and that a player that is too slow ends
the trial early. The networks are tiny and untrained, so the games say nothing about strength.

It needs systemd and takes minutes, so it runs only where RINGRIFT_REHEARSE_TRIAL is set (python-core in ci.yml).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from app.ai import fast_turn_search as fts
from app.ai.native import build
from app.ai.neural_net.model_factory import create_model_for_board
from app.ai.turn_tactics import _moves_for
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.training.initial_state import create_initial_state
from app.training.model_versioning import save_model_checkpoint
from scripts import measure_game_quality as measuring

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(1200),
    pytest.mark.skipif(not os.environ.get("RINGRIFT_REHEARSE_TRIAL"), reason="RINGRIFT_REHEARSE_TRIAL is not set"),
]

REPOSITORY = Path(__file__).resolve().parents[3]
BOARDS = ["square8", "hex8"]
OF_EACH_KIND = 4  # Positions with a win, and with a danger, for each board

# Each step is entered as one line. <<name>> is filled in by the test.
STEPS = {
    2: r"""
T=<<folder>>; A=$T/RingRift/ai-service; PY=<<python>>; C=<<commit>>;
begin() { test -e "$T/ok$(($1-1))" && test ! -e "$T/start$1" && test ! -e "$T/STOPPED" && touch "$T/start$1"; };
finish() { touch "$T/ok$1" && echo "STEP $1 DONE"; };
run() { local cpu=$1 clock=$2; shift 2;
  systemd-run --user --wait --pipe --collect --slice=rrtrial.slice --nice=19 --working-directory="$A"
  --property=LimitCPU="$cpu" --property=RuntimeMaxSec="$clock"
  --property=BindsTo=rrtrial-watch.service --property=After=rrtrial-watch.service
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=PYTHONPATH="$A"
  --setenv=RINGRIFT_COORDINATION_DIR="$T/messages" --setenv=RINGRIFT_COORDINATOR_DIR="$T/tasks"
  "$@" </dev/null >>"$T/log.txt" 2>&1; };
if gpu=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader) &&
test -z "$(grep -vx ptyxis <<<"$gpu")" && test -z "$(pgrep -f ringrift)"; then begin 2 &&
echo "Trial of 25 December 2026. NOT FOR TRAINING." >"$T/README.txt" &&
mkdir "$T/networks" "$T/games" "$T/results" "$T/messages" "$T/tasks" "$T/export" &&
systemd-run --user --quiet --unit=rrtrial-hold --slice=rrtrial.slice sleep 7200 &&
systemd-run --user --quiet --unit=rrtrial-watch --expand-environment=no --setenv=T="$T" bash -c 'SECONDS=0;
while sleep 3; do cpu=$(systemctl --user show rrtrial.slice -p CPUUsageNSec --value);
disk=$(du -smc "$T" /tmp/ringrift* 2>/dev/null | tail -1 | cut -f1);
if ! [[ $cpu =~ ^[0-9]+$ && $disk =~ ^[0-9]+$ ]] || (( cpu / 1000000000 >= <<watch_cpu>> || disk >= 1600 || SECONDS >= 4500 ));
then echo "stopped: cpu $cpu ns, disk $disk MB, $SECONDS s" >"$T/STOPPED"; systemctl --user stop rrtrial.slice; exit; fi; done' &&
sleep 7 && systemctl --user --quiet is-active rrtrial-watch && finish 2 || echo "STOP at step 2";
else echo "NOT YET: the graphics card or a RingRift program is in use, or nvidia-smi doesn't answer"; fi
""",
    3: r"""
begin 3 && git init -q "$T/RingRift" && git -C "$T/RingRift" fetch -q --depth 1 <<repository>> "$C" &&
git -C "$T/RingRift" checkout -q FETCH_HEAD && test "$(git -C "$T/RingRift" rev-parse HEAD)" = "$C" &&
cp "<<models>>/canonical_square8_2p.pth" "<<models>>/canonical_hex8_2p.pth" "$T/networks/" &&
printf '%s  %s\n' <<sha_square8>> "$T/networks/canonical_square8_2p.pth"
<<sha_hex8>> "$T/networks/canonical_hex8_2p.pth"
<<sha_positions>> "$T/positions.jsonl" | sha256sum -c &&
{ run 2 30 "$PY" -c "while True: pass"; tail -20 "$T/log.txt" | grep -qE "status=((9/)?KILL|(24/)?XCPU)"; } &&
run 60 120 "$PY" app/ai/native/build.py && finish 3 || echo "STOP at step 3"
""",
    4: r"""
positions() { local B M;
M="scripts/measure_game_quality.py positions --file $T/positions.jsonl";
for B in square8 hex8; do echo "$B: Gumbel player";
{ run 240 300 "$PY" $M --board $B --player gumbel --cpu-seconds 220
--output "$T/results/positions-gumbel-$B.json" --network "$T/networks/canonical_${B}_2p.pth" --simulations 16
--most-cpu-per-decision <<most_cpu>> --most-clock-per-decision <<most_clock>>;
test -s "$T/results/positions-gumbel-$B.json"; } || return 1; done;
for B in square8 hex8; do echo "$B: other players";
run 40 120 "$PY" $M --board $B --player random --cpu-seconds 30 --output "$T/results/positions-random-$B.json" &&
run 80 180 "$PY" $M --board $B --player random-guarded --cpu-seconds 65 --output "$T/results/positions-guarded-$B.json" &&
run 110 240 "$PY" $M --board $B --player whole-turn --cpu-seconds 95 --output "$T/results/positions-whole-turn-$B.json" ||
return 1; done; };
begin 4 && positions &&
"$PY" -c 'import json, sys;
load = lambda p, b: json.load(open(f"{sys.argv[1]}/results/positions-{p}-{b}.json"));
count = lambda r, w: [r[k][w] for k in ("wins_taken", "dangers_avoided")];
assert all(count(load("guarded", b), "wrong") == [0, 0] and sum(count(load("guarded", b), "unknown")) <= 2
and max(count(load("random", b), "wrong")) >= 0 for b in ("square8", "hex8"))' "$T" &&
finish 4 || { grep "^Stopped:" "$T/log.txt" | tail -1; echo "STOP at step 4"; }
""",
    5: r"""
games() { local B; for B in square8 hex8; do echo "$B";
run 110 240 "$PY" scripts/run_whole_turn_selfplay.py --board $B --games 1 --cpu-seconds 95 --seed 122501
--output "$T/games/whole-turn-$B.db" &&
run 90 120 "$PY" scripts/run_gpu_selfplay.py --board $B --num-players 2 --num-games 1 --batch-size 1
--engine-mode heuristic-only --use-heuristic --random-opening-moves 8 --seed 122501 --output-dir "$T/games/simulator-$B" &&
run 30 120 "$PY" scripts/import_gpu_selfplay_to_db.py --input "$T"/games/simulator-$B/games_*.jsonl
--output "$T/games/simulator-$B.db" || return 1;
run $(test $B = square8 && echo 300 330 || echo 2 60) "$PY" scripts/generate_gumbel_selfplay.py --board $B --num-players 2 --num-games 1
--simulation-budget 16 --seed 122501 --model-id "$T/networks/canonical_${B}_2p.pth"
--output "$T/games/gumbel-$B.jsonl" --db "$T/games/gumbel-$B.db" ||
{ tail -20 "$T/log.txt" | grep -qE "status=((9/)?KILL|(24/)?XCPU)|result: timeout" && test ! -e "$T/STOPPED" &&
touch "$T/results/gumbel-$B-reached-its-limit" && echo "Gumbel reached its limit on $B"; } || return 1;
if test -e "$T/games/gumbel-$B.db"; then
"$PY" -c 'import sqlite3, sys; sqlite3.connect(sys.argv[1]).execute("PRAGMA wal_checkpoint(TRUNCATE)")' "$T/games/gumbel-$B.db" ||
return 1; fi; done; };
begin 5 && games && finish 5 || echo "STOP at step 5"
""",
    6: r"""
judge() { local B M N P; for B in square8 hex8; do echo "$B";
M="scripts/measure_game_quality.py games --board $B --check-seconds 5 --recheck 1";
run 120 240 "$PY" $M --db "$T/games/whole-turn-$B.db" --started 1 --cpu-seconds 100
--output "$T/results/games-whole-turn-$B.json"; test -s "$T/results/games-whole-turn-$B.json" || return 1;
run 150 300 "$PY" $M --db "$T/games/simulator-$B.db" --started 1 --cpu-seconds 130
--game-file "$T"/games/simulator-$B/games_*.jsonl --output "$T/results/games-simulator-$B.json";
test -s "$T/results/games-simulator-$B.json" || return 1;
N=1; if test -e "$T/results/gumbel-$B-reached-its-limit"; then
N=$(cat "$T/games/gumbel-$B.jsonl" 2>/dev/null | wc -l); fi;
if test "$N" -gt 0; then run 120 240 "$PY" $M --db "$T/games/gumbel-$B.db" --started "$N" --cpu-seconds 100
--game-file "$T/games/gumbel-$B.jsonl" --output "$T/results/games-gumbel-$B.json";
test -s "$T/results/games-gumbel-$B.json" || return 1; else echo "No finished Gumbel game on $B"; fi;
for P in whole-turn simulator gumbel; do if test "$P" != gumbel || test "$N" -gt 0; then
run 30 120 "$PY" scripts/export_replay_dataset.py --db "$T/games/$P-$B.db" --board-type $B --num-players 2
--output "$T/export/experimental_$P-$B.npz" --workers 1 --allow-noncanonical || return 1; fi; done; done; };
begin 6 && judge && finish 6 || echo "STOP at step 6"
""",
    7: r"""
T=<<folder>>; cat "$T/STOPPED" 2>/dev/null;
systemctl --user show rrtrial.slice -p CPUUsageNSec | tee -a "$T/log.txt"; du -sh "$T";
find /tmp -maxdepth 1 -name "ringrift*" -newer "$T/start2" 2>/dev/null;
systemctl --user stop rrtrial-watch.service rrtrial.slice; echo "STEP 7 DONE"
""",
}

LOOP = '"$PY" -c "while True: pass"'


def _network(board: str, path: Path) -> None:
    kind = BoardType(board)
    torch.manual_seed(1)
    model = create_model_for_board(
        board_type=kind, in_channels=14 if board == "square8" else 10, num_res_blocks=1, num_filters=16,
        memory_tier="high", num_players=2,
    )
    save_model_checkpoint(model, str(path), board_type=kind, num_players=2)


def _positions(board: str, judge: measuring.Judge) -> list[dict]:
    """Turns with a win or a danger, from very short games of random moves."""
    rows: dict[str, list[dict]] = {"win": [], "pre": []}
    for seed in range(100):
        rng = random.Random(seed)
        state = create_initial_state(BoardType(board), 2)
        for player in state.players:
            player.rings_in_hand = 5
        state.victory_threshold = 3
        before = None
        while state.game_status == GameStatus.ACTIVE:
            if state.current_player != before:
                before, kind = state.current_player, None
                if judge.can_win(state):
                    kind = "win"
                elif any({fts.SAFE, fts.LOSES} <= step.verdicts for step in judge.steps(measuring.Turn([state], 0))):
                    kind = "pre"
                if kind and len(rows[kind]) < OF_EACH_KIND:
                    content = json.loads(state.model_dump_json(by_alias=True))
                    rows[kind].append({"board": board, "kind": kind, "player": before, "state": content})
            state = GameEngine.apply_move(state, rng.choice(_moves_for(state)), trace_mode=True)
        if all(len(found) == OF_EACH_KIND for found in rows.values()):
            return rows["win"] + rows["pre"]
    raise AssertionError(f"not enough positions on {board}")


@pytest.fixture(scope="module")
def supplies(tmp_path_factory) -> dict[str, str]:
    """Networks and positions, as they lie on the computer before the trial."""
    folder = tmp_path_factory.mktemp("supplies")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fts, "_core", fts.Core(build.build(folder / "_turn_search.so")))
        patch.setattr(fts, "_tried", True)
        judge = measuring.Judge(600, 10)
        rows = [row for board in BOARDS for row in _positions(board, judge)]
    (folder / "positions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    found = {"models": str(folder)}
    for board in BOARDS:
        path = folder / f"canonical_{board}_2p.pth"
        _network(board, path)
        found[f"sha_{board}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    found["sha_positions"] = hashlib.sha256((folder / "positions.jsonl").read_bytes()).hexdigest()
    return found


class Trial:
    def __init__(self, folder: Path, supplies: dict[str, str]) -> None:
        self.folder, self.values = folder, {
            "folder": str(folder), "python": sys.executable, "repository": REPOSITORY.as_uri(),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY, text=True).strip(),
            "watch_cpu": "3900", "most_cpu": "1000", "most_clock": "1000", **supplies,
        }
        folder.mkdir()
        (folder / "ok1").touch()
        self.programs = folder.parent / "programs"
        self.programs.mkdir()
        self.graphics_card("echo ptyxis")  # The terminal window that is open on the laptop
        (folder / "positions.jsonl").write_bytes((Path(supplies["models"]) / "positions.jsonl").read_bytes())

    def graphics_card(self, answer: str) -> None:
        """Make an nvidia-smi that answers the question of step 2 with the output of a command."""
        question = "--query-compute-apps=process_name --format=csv,noheader"
        program = self.programs / "nvidia-smi"
        program.write_text(f'#!/bin/sh\ntest "$*" = "{question}" || exit 2\n{answer}\n')
        program.chmod(0o755)

    def step(self, number: int, **changes: str) -> str:
        line = " ".join(STEPS[number].split("\n")).strip()
        return re.sub(r"<<(\w+)>>", lambda name: (self.values | changes)[name[1]], line)

    def enter(self, *lines: str) -> list[str]:
        """Enter the lines in one window and return what they print."""
        done = subprocess.run(
            ["bash", "--norc", "-i"], input="\n".join([*lines, "exit", ""]), text=True, cwd=self.folder,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "HISTFILE": "", "PS1": "", "PS2": "", "PATH": f"{self.programs}:{os.environ['PATH']}"},
        )
        print(done.stdout)
        return done.stdout.splitlines()

    @property
    def log(self) -> str:
        return (self.folder / "log.txt").read_text()

    def result(self, name: str) -> dict:
        return json.loads((self.folder / "results" / f"{name}.json").read_text())


@pytest.fixture
def trial(tmp_path, supplies):
    trial = Trial(tmp_path / "trial", supplies)
    yield trial
    subprocess.run(["systemctl", "--user", "stop", "rrtrial-watch.service", "rrtrial.slice"], check=False)
    if (trial.folder / "log.txt").exists():
        print(trial.log[-30_000:])


def _written_outside(since: float, trial: Trial) -> list[str]:
    """New files in the places a program can write to, except those of this test and of GitHub's runner."""
    own = [str(trial.folder.parent), str(REPOSITORY)]
    found = []
    for top in (Path.home(), Path("/tmp"), Path("/var/tmp"), Path("/dev/shm")):
        for folder, folders, files in os.walk(top):
            folders[:] = [
                name for name in folders
                if name not in ("_diag", "_temp") and os.path.join(folder, name) not in own
            ]
            for name in files:
                path = os.path.join(folder, name)
                try:
                    if os.lstat(path).st_mtime >= since:
                        found.append(path)
                except FileNotFoundError:
                    continue
    return found


def test_the_whole_trial(trial):
    started = time.time()
    again = 'rm "$T"/start[45] "$T"/ok[45]; mkdir "$T/first"; mv "$T"/results/positions-* "$T/first/"'
    printed = trial.enter(
        *(trial.step(number) for number in range(2, 7)),
        trial.step(5),  # No step runs twice
        again, trial.step(4, most_clock="0.000001"), trial.step(5),  # And none after a player that is too slow
        trial.step(7),
    )
    wanted = ("STEP", "STOP", "Stopped", "Gumbel", "No finished", "stopped")
    seen = [re.sub(r"takes [\d.e-]+", "takes N", line) for line in printed if line.startswith(wanted)]
    assert seen == [
        "STEP 2 DONE", "STEP 3 DONE", "STEP 4 DONE",
        "Gumbel reached its limit on hex8", "STEP 5 DONE",
        "No finished Gumbel game on hex8", "STEP 6 DONE",  # 2 CPU-seconds only load the program
        "STOP at step 5",
        "Stopped: Too slow after 10 timed decisions: one takes N seconds by the clock, but only 1e-06 fit", "STOP at step 4",
        "STOP at step 5",
        "STEP 7 DONE",
    ]
    (used,) = [int(line.split("=")[1]) for line in printed if line.startswith("CPUUsageNSec=")]
    assert 60 < used / 1e9 < 3900
    assert _written_outside(started, trial) == []

    for player in ("gumbel", "random", "guarded", "whole-turn"):
        for board in BOARDS:
            report = json.loads((trial.folder / "first" / f"positions-{player}-{board}.json").read_text())
            assert (report["stopped"], report["faults"]) == (None, {}), player
            assert report["wins_taken"]["cases"] == report["dangers_avoided"]["cases"] == OF_EACH_KIND
            assert report["decisions_timed"] > 0
    for name in ["whole-turn-square8", "whole-turn-hex8", "simulator-square8", "simulator-hex8", "gumbel-square8"]:
        report = trial.result(f"games-{name}")
        assert (name, report["games_started"], report["games_usable"], report["problems"]) == (name, 1, 1, {})
        assert report["marks"]["judge agrees with the rules engine"] != "failed", name
        assert (trial.folder / "export" / f"experimental_{name}.npz").stat().st_size > 0
    assert trial.result("games-gumbel-square8")["search_size"] == {"simulation_budget 16": 1}
    assert trial.result("games-whole-turn-hex8")["search_size"] == {"think_time_ms 1000": 1}
    origins = trial.result("games-gumbel-square8")["move_origins"]
    assert origins["search"] > 0 and not origins.get("fallback")


def test_the_limits_stop_programs_and_the_trial(trial):
    printed = trial.enter(
        trial.step(2, watch_cpu="12"),
        'mkdir -p "$A"',  # The programs' folder, which step 3 makes
        "run 60 2 sleep 30",
        f"run 2 60 {LOOP}",
        'tail -20 "$T/log.txt" | grep -cE "status=((9/)?KILL|(24/)?XCPU)"',
        "SECONDS=0",
        f"run 60 60 {LOOP}",
        'echo "ended after $SECONDS"',
        trial.step(3),
        trial.step(7),
    )
    assert "result: timeout" in trial.log
    assert "1" in printed
    (seconds,) = [int(line.split()[-1]) for line in printed if line.startswith("ended after")]
    assert 5 < seconds < 40  # Not by its own limit, but by the watcher
    assert (trial.folder / "STOPPED").read_text().startswith("stopped: cpu 1")
    assert "STOP at step 3" in printed and not (trial.folder / "start3").exists()


def test_no_program_runs_without_the_watcher(trial):
    printed = trial.enter(
        trial.step(2),
        'mkdir -p "$A"',
        'run 60 60 touch "$T/before"',
        "(sleep 3; systemctl --user stop rrtrial-watch.service) &",
        "SECONDS=0",
        f"run 60 60 {LOOP}",
        'echo "ended after $SECONDS"',
        trial.step(7),
        'run 60 60 touch "$T/after"',
    )
    (seconds,) = [int(line.split()[-1]) for line in printed if line.startswith("ended after")]
    assert 1 < seconds < 30
    assert "STEP 7 DONE" in printed
    assert (trial.folder / "before").exists() and not (trial.folder / "after").exists()


def test_the_trial_waits_until_the_computer_is_free(trial):
    def begin(*before: str) -> list[str]:
        printed = trial.enter(*before, trial.step(2), 'kill $! 2>/dev/null')
        return [line.split(":")[0] for line in printed if line.startswith(("STEP", "STOP", "NOT YET"))]

    for answer in ("echo python3", "echo ptyxis; echo python3", "echo ptyxis-agent", "echo ptyxis; exit 9"):
        trial.graphics_card(answer)
        assert begin() == ["NOT YET"], answer
    trial.graphics_card("true")
    assert begin("(exec -a ringrift-made-up sleep 60) &", "sleep 1") == ["NOT YET"]
    assert not (trial.folder / "start2").exists()  # So step 2 can be entered again
    assert begin() == ["STEP 2 DONE"]
