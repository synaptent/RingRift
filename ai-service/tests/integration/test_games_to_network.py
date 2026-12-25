"""A few games on their whole way: played, stored, checked, exported, learned from, and a move of the new network.

Each step has tests of its own. This one follows the same games through all of them, with the programs
as they are started by hand, and compares what one step wrote with what the next one made of it: the
number of games, the winners, who played, where each move came from and the version of the network's
inputs. One game is damaged on the way, and must not reach the network.

The networks are tiny and see one pass over some hundred positions, so nothing here says anything about
strength. It takes a minute, so it runs only where RINGRIFT_FOLLOW_GAMES is set (python-core in ci.yml).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from app.ai import fast_turn_search as fts
from app.ai.canonical_move_encoding import encode_move_for_board
from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.ai.inference_evidence import observe_search
from app.ai.native import build
from app.db.replay_serialization import _deserialize_move
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.training.canonical_sources import stable_database_digest
from app.training.initial_state import create_initial_state
from app.training.model_versioning import ModelVersionManager
from app.training.replay_filter import INCOMPLETE, REPLAY_FILTER_VERSION
from app.training.search_policy import search_key
from scripts import consolidate_selfplay, run_whole_turn_selfplay
from tests.integration.test_small_trial import _network

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(900),
    pytest.mark.skipif(not os.environ.get("RINGRIFT_FOLLOW_GAMES"), reason="RINGRIFT_FOLLOW_GAMES is not set"),
]

AI_SERVICE = Path(__file__).resolve().parents[2]
CHANNELS = {"square8": 56, "hex8": 40}  # What the v2 networks of these boards read: 4 positions of 14 or 10 layers
GUMBEL_GAMES = 3  # One of them is damaged
MOST_SECONDS = 100  # For one program
# The tables with the parts of a game, and what puts their rows in order
PARTS = {
    "game_moves": "move_number", "game_players": "player_number", "game_initial_state": "game_id",
    "game_state_snapshots": "move_number",
}


def _run(folder: Path, *command: str | Path) -> str:
    """Start a program as by hand, in a folder where it can leave what it likes. Return all it printed."""
    done = subprocess.run(
        [sys.executable, *map(str, command)], cwd=folder, text=True, timeout=MOST_SECONDS,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={
            **os.environ, "PYTHONPATH": str(AI_SERVICE), "PYTHONUNBUFFERED": "1",
            "RINGRIFT_COORDINATION_DIR": str(folder / "messages"), "RINGRIFT_COORDINATOR_DIR": str(folder / "tasks"),
        },
    )
    print(done.stdout[-15_000:])
    assert done.returncode == 0, command
    return done.stdout


def _games(path: Path) -> dict[str, dict]:
    """All that a database says about each game, except when and by which check it was let in."""
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        games = {row["game_id"]: dict(row) for row in db.execute("SELECT * FROM games")}
        for game_id, game in games.items():
            for name in ("consolidated_at", "replay_filter_version"):
                game.pop(name, None)
            game.setdefault("excluded_from_training", 0)  # What a missing column means
            game["metadata_json"] = json.loads(game["metadata_json"])
            for table, order in PARTS.items():
                rows = db.execute(f"SELECT * FROM {table} WHERE game_id = ? ORDER BY {order}", (game_id,))
                game[table] = [dict(row) for row in rows]
    return games


def _differences(expected: dict[str, dict], found: dict[str, dict]) -> set[str]:
    """The names of everything that isn't the same in the same games. The games themselves would fill the log."""
    assert found.keys() == expected.keys()

    def names(one: dict, other: dict) -> set[str]:
        return {name for name in one | other if name not in PARTS and one.get(name) != other.get(name)}

    different = set()
    for game_id, game in expected.items():
        different |= names(game, found[game_id])
        for table in PARTS:
            rows, found_rows = game[table], found[game_id][table]
            if len(rows) != len(found_rows):
                different.add(table)
            for row, found_row in zip(rows, found_rows, strict=False):
                different |= {f"{table}.{name}" for name in names(row, found_row)}
    return different


def _play(board: str, network: Path, folder: Path) -> tuple[Path, Path]:
    """Let two players store games, each in a database as the nodes have them. Return the databases."""
    gumbel = folder / "nodes" / f"{board}_2p" / "gumbel" / "games.db"
    whole_turn = gumbel.parents[1] / "whole-turn" / "games.db"
    for database in (gumbel, whole_turn):
        database.parent.mkdir(parents=True)

    _run(
        folder, AI_SERVICE / "scripts/generate_gumbel_selfplay.py", "--board", board, "--num-players", 2,
        "--num-games", GUMBEL_GAMES, "--simulation-budget", 16, "--seed", 122502, "--model-id", network,
        "--output", folder / "gumbel.jsonl", "--db", gumbel,
    )
    lines = [json.loads(line) for line in (folder / "gumbel.jsonl").read_text().splitlines()]
    stored = _games(gumbel)
    assert len(lines) == len(stored) == GUMBEL_GAMES
    network_sha = hashlib.sha256(network.read_bytes()).hexdigest()
    for line in lines:
        game, about = stored[line["game_id"]], line["provenance"]
        assert game["winner"] == line["winner"] in (1, 2)
        assert len(game["game_moves"]) == game["total_moves"] == line["num_moves"] == len(about["move_origins"])
        assert (about["source"], about["engine_mode"], about["model_sha"]) == ("gumbel_selfplay", "gumbel-mcts", network_sha)
        assert "search" in about["move_origins"] and "fallback" not in about["move_origins"]
        for name in ("source", "engine_mode", "model_sha", "simulation_budget", "seed", "move_origins"):
            assert game["metadata_json"][name] == about[name], name
        for row, origin in zip(game["game_moves"], about["move_origins"], strict=True):
            assert row["move_probs"] or origin != "search", "A search without its weights"

    counts = run_whole_turn_selfplay.run(BoardType(board), 1, 200, 122502, whole_turn, think_ms=50)
    assert (counts["started"], counts["saved"], counts["discarded"]) == (1, 1, {})
    (game,) = _games(whole_turn).values()
    about = game["metadata_json"]
    assert (about["source"], about["player_1_ai_type"], about["player_2_ai_type"]) == (
        "whole_turn_selfplay", "whole_turn", "whole_turn",
    )
    assert game["winner"] in (1, 2)
    assert {"random", "search"} <= set(about["move_origins"]) <= {"random", "search", "forced"}
    assert len(about["move_origins"]) == len(game["game_moves"]) == game["total_moves"]
    return gumbel, whole_turn


def _damage(database: Path) -> str:
    """Cut off the last move of a game. Return the id of the game.

    With a move missing in the middle, the merge leaves the game out too, but the export refuses the database.
    """
    with closing(sqlite3.connect(database)) as db:
        game_id, moves = db.execute("SELECT game_id, total_moves FROM games ORDER BY game_id").fetchone()
        gone = db.execute("DELETE FROM game_moves WHERE game_id = ? AND move_number = ?", (game_id, moves - 1))
        assert gone.rowcount == 1
        db.commit()
    return game_id


def _registry(canonical: Path, board: str, games: int) -> Path:
    """Write the evidence without which the export refuses a database for training.

    Its real source is the comparison with the TypeScript rules, which has tests of its own.
    """
    evidence = {
        "board_type": board, "num_players": 2, "canonical_ok": True, "db_sha256": stable_database_digest(canonical),
        "parity_gate": {"passed_canonical_parity_gate": True, "parity_summary": {"total_games_checked": games}},
        "canonical_config": {"games_checked": games, "non_canonical_games": 0},
        "canonical_history": {"games_checked": games, "non_canonical_games": 0},
    }
    canonical.with_suffix(".json").write_text(json.dumps(evidence))
    registry = canonical.with_name("TRAINING_DATA_REGISTRY.md")
    registry.write_text(
        "| Database | Board Type | Players | Status | Gate Summary | Notes |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        f"| `{canonical.name}` | {board} | 2 | **canonical** | {canonical.stem}.json | test |\n"
    )
    return registry


def _export(board: str, network: Path, folder: Path, output: Path, databases: list[Path], *more: str | Path) -> dict:
    _run(
        folder, AI_SERVICE / "scripts/export_replay_dataset.py", "--board-type", board, "--num-players", 2,
        *(part for database in databases for part in ("--db", database)),
        # Without it, hex8 is written for v3 networks, which read more layers than this one
        "--canonical-model", network, "--output", output, "--workers", 1, *more,
    )
    with np.load(output, allow_pickle=True) as data:  # Written by the line above
        return {name: data[name] for name in data.files}


def _lessons(game: dict, board: str) -> list[tuple[str, dict[int, float]]]:
    """Play a stored game again. Return the phase before each move, and what a network should learn there.

    That is the weight that the search gave to each place in the network's output, or else the move that was played.
    """
    lessons = []
    state = create_initial_state(BoardType(board), 2)
    for row in game["game_moves"]:
        played = _deserialize_move(row["move_json"])
        if row["move_probs"]:
            weights = json.loads(row["move_probs"])
            total, places = math.fsum(weights.values()), {}
            for move in GameEngine.get_valid_moves(state, state.current_player) or [played]:  # Or an automatic step
                if weight := weights.pop(search_key(move), 0):
                    place = encode_move_for_board(move, state.board)
                    places[place] = places.get(place, 0) + weight / total
            assert not weights, "The search gave weight to moves that aren't legal here"
        else:
            places = {encode_move_for_board(played, state.board): 1.0}
        lessons.append((state.current_phase.value, places))
        state = GameEngine.apply_move(state, played, trace_mode=True, recorded_replay=True)
    return lessons


def _compare_with_games(data: dict, games: dict[str, dict], lessons: dict[str, list], board: str) -> None:
    """Every game is there with its winner, its player and all moves of the search, and nothing else is."""
    assert set(data["game_ids"]) == set(games)
    for game_id, game in games.items():
        rows = np.flatnonzero(data["game_ids"] == game_id)
        numbers = data["move_numbers"][rows].tolist()
        assert len(set(numbers)) == len(numbers) and set(numbers) <= set(range(game["total_moves"]))
        origins = game["metadata_json"]["move_origins"]
        assert {number for number, origin in enumerate(origins) if origin == "search"} <= set(numbers)
        assert set(data["total_game_moves"][rows]) == {game["total_moves"]}

        won = [1.0 if game["game_moves"][number]["player"] == game["winner"] else -1.0 for number in numbers]
        assert data["values"][rows].tolist() == won
        assert (data["values_mp"][rows, game["winner"] - 1] == 1).all()
        assert (data["values_mp"][rows, 2 - game["winner"]] == -1).all()
        # The export has no name for the whole-turn player
        name = "gumbel_mcts" if game["metadata_json"]["source"] == "gumbel_selfplay" else "unknown"
        assert set(data["engine_modes"][rows]) == set(data["opponent_types"][rows]) == {name}
        for row, number in zip(rows, numbers, strict=True):
            phase, places = lessons[game_id][number]
            assert data["phases"][row] == phase
            taught = dict(zip(data["policy_indices"][row].tolist(), data["policy_values"][row].tolist(), strict=True))
            assert taught == pytest.approx(places, abs=1e-5), (game_id, number)

    assert int(data["in_channels"]) == data["features"].shape[1] == CHANNELS[board]
    assert (str(data["encoder_version"]), int(data["feature_version"])) == ("v2", 2)
    assert int(data["replay_filter_version"]) == REPLAY_FILTER_VERSION


@pytest.mark.parametrize("board", ["square8", "hex8"])
def test_games_reach_a_network_unchanged(board, tmp_path, monkeypatch):
    monkeypatch.setattr(fts, "_core", fts.Core(build.build(tmp_path / "_turn_search.so")))
    monkeypatch.setattr(fts, "_tried", True)
    network = tmp_path / "player.pth"
    _network(board, network)
    sources = _play(board, network, tmp_path)
    damaged = _damage(sources[0])
    before = {path: _games(path) for path in sources}
    good = {game_id: game for games in before.values() for game_id, game in games.items() if game_id != damaged}
    assert len(good) == GUMBEL_GAMES
    lessons = {game_id: _lessons(game, board) for game_id, game in good.items()}
    assert any(len(places) > 1 for game in lessons.values() for _, places in game)

    # The replay check: the damaged game stays where it is, and the program says so
    assert consolidate_selfplay.main(tmp_path / "nodes", tmp_path / "canonical") == 1
    canonical = tmp_path / "canonical" / f"canonical_{board}_2p.db"
    assert _differences(good, _games(canonical)) == set()
    for path in sources:
        assert _differences(before[path], _games(path)) == set()
    with closing(sqlite3.connect(canonical)) as db:
        assert db.execute("SELECT game_id, problem FROM replay_checks").fetchall() == [(damaged, INCOMPLETE)]
        assert db.execute("SELECT DISTINCT replay_filter_version FROM games").fetchall() == [(REPLAY_FILTER_VERSION,)]

    # The export, which has the same check for a database that didn't come this way
    direct = _export(
        board, network, tmp_path, tmp_path / "experimental_direct.npz", list(sources), "--allow-noncanonical",
    )
    _compare_with_games(direct, good, lessons, board)
    assert json.loads(str(direct["games_left_out"])) == {INCOMPLETE: 1}
    output = tmp_path / f"canonical_{board}_2p.npz"
    data = _export(
        board, network, tmp_path, output, [canonical], "--registry", _registry(canonical, board, len(good)),
    )
    _compare_with_games(data, good, lessons, board)
    assert json.loads(str(data["games_left_out"])) == {}
    assert "analysis_only" in direct and "analysis_only" not in data
    order, direct_order = (np.lexsort((made["move_numbers"], made["game_ids"])) for made in (data, direct))
    for name in ("game_ids", "move_numbers", "features", "globals"):
        assert np.array_equal(data[name][order], direct[name][direct_order]), name

    # One pass over the positions, into a new network of the same size
    learned = tmp_path / "learned.pth"
    printed = _run(
        tmp_path, "-m", "app.training.train", "--data-path", output, "--save-path", learned,
        "--checkpoint-dir", tmp_path / "checkpoints", "--board-type", board, "--num-players", 2,
        "--model-version", "v2", "--num-res-blocks", 1, "--num-filters", 16, "--epochs", 1, "--batch-size", 32,
        "--no-auto-tune-batch-size",
        "--skip-freshness-check",  # It looks for games of this computer, not for those of the file
    )
    summary = dict(part.split("=") for part in printed.split("TRAINING_SUMMARY:")[1].splitlines()[0].split())
    assert int(summary["samples"]) == len(data["values"])
    assert math.isfinite(float(summary["loss"]))
    about = ModelVersionManager().get_metadata(str(learned))
    assert about.config["feature_version"] == int(data["feature_version"])
    assert about.training_info["epoch"] == 1

    # The new network chooses a move
    position = create_initial_state(BoardType(board), 2)
    player = GumbelMCTSAI(
        1,
        AIConfig(
            difficulty=9, use_neural_net=True, nn_model_id=str(learned), nn_model_version="v2",
            allow_fresh_weights=False, gumbel_simulation_budget=16, use_gpu_tree=False, rng_seed=1,
        ),
        BoardType(board),
    )
    with observe_search() as evidence:
        move = player.select_move(position)
    assert (evidence.failure, evidence.no_search) == (None, None)  # Without the network it would still find a move
    used = player.neural_net
    assert used.loaded_checkpoint_sha256 == hashlib.sha256(learned.read_bytes()).hexdigest()
    assert used.model.conv1.weight.shape[1] == CHANNELS[board]
    assert used.feature_version == int(data["feature_version"])
    legal = GameEngine.get_valid_moves(position, 1)
    assert move is not None
    assert (move.type, move.from_pos, move.to, move.placement_count) in [
        (other.type, other.from_pos, other.to, other.placement_count) for other in legal
    ]
