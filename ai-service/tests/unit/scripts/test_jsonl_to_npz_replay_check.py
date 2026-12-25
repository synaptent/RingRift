"""jsonl_to_npz.py uses only games that pass the replay check, each once, and says so in the file."""

import json
import os
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.models import BoardType
from app.rules.serialization import serialize_game_state, serialize_move
from app.training.checked_games import file_problem
from app.training.data_quality import verify_npz_checksums
from app.training.replay_filter import REPLAY_FILTER_VERSION
from scripts import (
    jsonl_to_npz as converter,
    minimal_alphazero_loop as loop,
)
from tests.unit.coordination.test_canonical_replay_check import game  # noqa: F401

SCRIPTS = Path(converter.__file__).parent


@pytest.fixture
def record(game):  # noqa: F811
    start, moves, final = game
    return {
        "game_id": "good", "board_type": "hex8", "num_players": 2, "winner": final.winner,
        "num_moves": len(moves), "initial_state": serialize_game_state(start),
        "final_state": serialize_game_state(final), "moves": [serialize_move(move) for move in moves],
    }


def _convert(tmp_path, *records, name="out.npz", files=1, **options):
    paths = []
    for number in range(files):
        paths.append(tmp_path / f"games{number}.jsonl")
        paths[-1].write_text("".join(json.dumps(record) + "\n" for record in records[number::files]))
    converter.convert_jsonl_to_npz(paths, tmp_path / name, "hex8", 2, sample_every=10, **options)
    with np.load(tmp_path / name, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def _left_out(data):
    return json.loads(str(data["games_left_out"])), json.loads(str(data["copies_left_out"]))


def _other_position(record):
    final = json.loads(json.dumps(record["final_state"]))
    final["players"][0]["ringsInHand"] = 99
    return {"final_state": final}


BAD = {
    "other_winner": lambda r: {"winner": 3 - r["winner"]},
    "incomplete": lambda r: {"num_moves": r["num_moves"] + 1},
    "not_over": lambda r: {"moves": r["moves"][:-1], "num_moves": None, "final_state": None},
    "unreadable_position": lambda r: {"initial_state": {"board": "no such board"}},
    "unreadable_moves": lambda r: {"moves": [{**r["moves"][0], "type": "no such move"}, *r["moves"][1:]]},
    "other_position": _other_position,
}


@pytest.mark.parametrize("gpu", [False, True])
def test_failing_games_are_left_out_and_counted(tmp_path, record, gpu, caplog):
    bad = [{**record, "game_id": name, **change(record)} for name, change in BAD.items()]
    data = _convert(tmp_path, *bad, record, gpu_selfplay_mode=gpu)
    assert set(data["game_ids"].tolist()) == {"good"}
    # A record of the same moves that fails is a copy of the good one. The others are games of their own
    own = {"not_over": 1, "unreadable_position": 1, "unreadable_moves": 1}
    assert _left_out(data) == (own, {"other_id": len(BAD) - len(own)})
    assert int(data["replay_filter_version"]) == REPLAY_FILTER_VERSION
    assert file_problem(tmp_path / "out.npz") is None
    assert "left out 3 of 4 games" in caplog.text


@pytest.mark.parametrize("problem", BAD)
def test_nothing_is_written_if_no_game_passes(tmp_path, record, problem):
    with pytest.raises(converter.ConversionError, match=f"left out 1 of 1 games \\({problem} 1\\)"):
        _convert(tmp_path, record | BAD[problem](record))
    assert not (tmp_path / "out.npz").exists()


def test_a_game_without_a_start_position_has_the_standard_one(tmp_path, record):
    """As in the export of a database. The replay shows whether that is right."""
    data = _convert(tmp_path, record | {"initial_state": None})
    assert (set(data["game_ids"].tolist()), _left_out(data)) == ({"good"}, ({}, {}))
    record["initial_state"]["players"][0]["ringsInHand"] -= 1
    with pytest.raises(converter.ConversionError, match="left out 1 of 1 games"):
        _convert(tmp_path, record, name="other.npz")


def test_a_game_without_the_moves_that_have_no_choice_is_left_out(tmp_path, record):
    """The loop recorded its games like this until it got the check."""
    moves = [move for move in record["moves"] if not move["type"].startswith("no_")]
    assert len(moves) < len(record["moves"])
    with pytest.raises(converter.ConversionError, match="left out 1 of 1 games"):
        _convert(tmp_path, record | {"moves": moves, "num_moves": len(moves)}, gpu_selfplay_mode=True)


@pytest.mark.parametrize("files", [1, 2])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_each_game_is_used_once(tmp_path, record, files, checkpoint):
    options = {"checkpoint_dir": tmp_path / "parts", "checkpoint_interval": 1} if checkpoint else {}
    with_search = [{**move, "mcts_policy": {}} for move in record["moves"]]
    records = [record, record, record | {"game_id": "other"}, record | {"game_id": "z", "moves": with_search}]
    data = _convert(tmp_path, *records, files=files, **options)
    assert set(data["game_ids"].tolist()) == {"good"}
    assert _left_out(data) == ({}, {"same_id": 1, "other_id": 2})
    assert list(json.loads(str(data["game_keys"])).values()) == ["good"]
    assert len(data["features"]) == len(range(0, len(record["moves"]), 10))
    valid, computed, errors = verify_npz_checksums(tmp_path / "out.npz")
    assert valid, errors
    assert {"replay_filter_version", "game_keys", "features"} <= set(computed)


def test_the_same_game_as_an_evaluation_game_is_not_used(tmp_path, record, game):  # noqa: F811
    path = tmp_path / "games.jsonl"
    evaluation = record | {"game_id": "exam", "excluded_from_training": True}
    path.write_text(json.dumps(record) + "\n" + json.dumps(evaluation) + "\n")
    selection = converter.Selection([path], "hex8", 2)
    assert selection.left_out == {(path, 0): ("equals_evaluation", True), (path, 1): ("equals_evaluation", True)}


def test_a_failing_simulator_game_names_the_working_route(tmp_path, record):
    with pytest.raises(converter.ConversionError, match="import_gpu_selfplay_to_db"):
        _convert(tmp_path, record | {"source": "run_gpu_selfplay.py", "winner": 3 - record["winner"]})


@pytest.mark.parametrize("players", [2, 3])
def test_the_games_of_the_loop_pass(tmp_path, monkeypatch, players):
    monkeypatch.setattr(loop, "BOARD_TYPE", "hex8")
    monkeypatch.setattr(loop, "BOARD_ENUM", BoardType.HEX8)
    monkeypatch.setattr(loop, "NUM_PLAYERS", players)
    env, rng = loop._make_env(), random.Random(3)
    player = SimpleNamespace(select_move=lambda state: rng.choice(env.legal_moves()))
    record = loop._play_game(env, dict.fromkeys(range(1, players + 1), player), 0, 5)
    assert record["status"] == "completed"
    assert converter._game_problem(json.loads(json.dumps(record))) is None
    assert [move["moveNumber"] for move in record["moves"]] == list(range(1, record["num_moves"] + 1))
    assert not any(move["policy_target"] for move in record["moves"] if move["type"].startswith("no_"))


def _loop(monkeypatch, work, *options):
    model = work.parent / "start.pth"
    model.write_bytes(b"made up")
    monkeypatch.setattr("sys.argv", ["loop", "--model", str(model), "--work-dir", str(work), *options])
    loop.main()


def test_the_loop_stops_before_its_first_game_if_training_would_refuse(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(loop, "run_selfplay", lambda *_a, **_k: pytest.fail("plays"))
    extra = tmp_path / "extra"
    options = ("--supplemental-data-dir", str(extra), "--check-files")
    _loop(monkeypatch, tmp_path / "work", *options)
    # Isolate the missing replay mark from the loop's separate feature version check.
    np.savez(extra / "old.npz", features=np.zeros((1, 2)), feature_version=2)
    with pytest.raises(SystemExit) as stopped:
        _loop(monkeypatch, tmp_path / "work", *options[:2])
    assert stopped.value.code == loop.REFUSED_FILES
    assert "old.npz: it doesn't say that its games passed the replay check" in caplog.text
    _loop(monkeypatch, tmp_path / "work", *options, "--allow-unchecked-games")


def _supervise(tmp_path, code):
    count = tmp_path / "starts"
    return subprocess.run(
        ["bash", str(SCRIPTS / "minimal_loop_supervisor.sh"), "--config", f"pytest_{tmp_path.name}",
         "--restart-delay-seconds", "0", "--max-restarts", "2", "--",
         "bash", "-c", f"echo x >> '{count}'; exit {code}"],
        # The sleep of the heartbeat outlives the supervisor, and holds its output open
        env=os.environ | {"SUPERVISOR_HEARTBEAT_INTERVAL_SECONDS": "1"},
        capture_output=True, text=True, timeout=30, check=False,
    ).returncode, len(count.read_text().split())


def test_the_supervisor_does_not_restart_a_refused_loop(tmp_path):
    heartbeat = Path(f"/tmp/supervisor_pytest_{tmp_path.name}.heartbeat")
    try:
        assert _supervise(tmp_path, loop.REFUSED_FILES) == (loop.REFUSED_FILES, 1)
        assert json.loads(heartbeat.read_text())["state"] == "refused_files"
        (tmp_path / "starts").unlink()
        assert _supervise(tmp_path, 1) == (1, 2)  # Other failures are tried again
    finally:
        heartbeat.unlink(missing_ok=True)


@pytest.mark.parametrize("code", [0, loop.REFUSED_FILES])
def test_the_restart_script_asks_first(tmp_path, code):
    """With a made-up ssh that only writes down what it would do."""
    calls = tmp_path / "calls"
    ssh = tmp_path / "ssh"
    ssh.write_text(
        f"""#!/bin/bash
printf '%s\\n----\\n' "$*" >> '{calls}'
case "$*" in *--check-files*) exit {code};; *'echo alive'*) echo dead;; esac
"""
    )
    ssh.chmod(0o755)
    result = subprocess.run(
        ["bash", str(SCRIPTS / "restart_dead_loops.sh"), "--only", "hex8_2p", "--verify-delay-seconds", "0"],
        env=os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True, text=True, timeout=60, check=False,
    )
    started = [call for call in calls.read_text().split("----") if "nohup" in call]
    assert len(started) == (code == 0), result.stderr
    assert result.returncode == (code != 0)
    assert ("A person has to decide" in result.stderr) == (code != 0)
    assert "--allow-unchecked-games" not in calls.read_text()
