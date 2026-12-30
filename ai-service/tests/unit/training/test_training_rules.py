"""Games with other rules than the networks are trained on stay out of training data."""

from __future__ import annotations

import gzip
import json
import random
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from app.ai.nnue_policy import NNUEPolicyDataset, NNUEPolicyDatasetConfig
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.rules.history_validation import noncanonical_rules_options, validate_canonical_config_for_game
from app.training.initial_state import create_initial_state
from app.training.nnue_dataset import (
    NNUEDatasetConfig,
    NNUESQLiteDataset,
    NNUEStreamingDataset,
    _ensure_training_columns,
    count_available_samples,
    list_training_games,
)
from app.training.search_policy import policy_moves
from app.training.training_rules import OTHER_RULES, other_rules_games

ROOT = Path(__file__).resolve().parents[3]
NEW_RULES = {"scoring": "multiplier", "pointsTarget": 56, "territoryClaim": "keep-a-stack", "ringsPerPlayer": 24}


def _play(seed: int, options: dict | None = None):
    rng = random.Random(seed)
    start = create_initial_state(BoardType.HEX8, num_players=2)
    if options:
        rings = options.get("ringsPerPlayer", start.players[0].rings_in_hand)
        start = start.model_copy(update={
            "rules_options": {**(start.rules_options or {}), **options},
            "players": [player.model_copy(update={"rings_in_hand": rings}) for player in start.players],
        })
    state, moves = start, []
    while state.game_status == GameStatus.ACTIVE:
        moves.append(rng.choice(policy_moves(state)))
        state = GameEngine.apply_move(state, moves[-1])
    return start, moves, state


@pytest.fixture(scope="module")
def games():
    return {"old": _play(1), "new": _play(3, NEW_RULES)}


@pytest.fixture
def database(tmp_path, games):
    path = tmp_path / "games.db"
    for game_id, (start, moves, final) in games.items():
        GameReplayDB(str(path)).store_game(
            game_id=game_id, initial_state=start, final_state=final, moves=moves,
            metadata={"source": "selfplay", "termination_reason": "territory"}, store_history_entries=False,
        )
    return str(path)


@pytest.mark.parametrize(("options", "names"), [
    (None, []),
    ({}, []),
    ({"swapRuleEnabled": True, "scoring": None, "ringsPerPlayer": 18, "lpsRoundsRequired": 3}, []),
    ({"scoring": "multiplier"}, ["scoring"]),
    ({"territoryClaim": "keep-a-stack"}, ["territoryClaim"]),
    ({"landTarget": "alone"}, ["landTarget"]),
    ({"landTarget": "alone", "landSpaces": 21}, ["landTarget", "landSpaces"]),
    ({"claimStacks": "one-player"}, ["claimStacks"]),
    ({"territoryRules": "land-target"}, ["territoryRules"]),
    ({"realMoves": "played"}, ["realMoves"]),
    ({"leaveRing": "either"}, ["leaveRing"]),
    ({"ringsPerPlayer": 24}, ["ringsPerPlayer"]),
    ({"lpsRoundsRequired": 2}, ["lpsRoundsRequired"]),
])
def test_which_options_are_other_rules(options, names) -> None:
    assert [name for name, _, _ in noncanonical_rules_options(options, BoardType.HEX8)] == names


def test_the_canonical_gate_uses_the_same_options(database) -> None:
    db = GameReplayDB(database)
    assert validate_canonical_config_for_game(db, "old").is_canonical
    reasons = {issue.reason for issue in validate_canonical_config_for_game(db, "new").issues}
    assert {f"noncanonical_rules_options.{name}" for name in ("scoring", "territoryClaim", "ringsPerPlayer")} <= reasons


@pytest.mark.parametrize("compress", [False, True])
def test_finds_the_games_in_a_database(database, compress) -> None:
    with closing(sqlite3.connect(database)) as conn:
        for game_id, raw, compressed in conn.execute("SELECT game_id, initial_state_json, compressed FROM game_initial_state").fetchall():
            text = gzip.decompress(raw).decode() if compressed and isinstance(raw, bytes) else raw
            stored = gzip.compress(text.encode()) if compress else text
            conn.execute("UPDATE game_initial_state SET initial_state_json = ?, compressed = ? WHERE game_id = ?", (stored, int(compress), game_id))
        assert other_rules_games(conn, ["old", "new", "missing"]) == {"new": OTHER_RULES}


@pytest.mark.parametrize("unchecked", [False, True])
def test_nnue_uses_only_the_games_with_the_trained_rules(database, unchecked) -> None:
    config = NNUEDatasetConfig(
        board_type=BoardType.HEX8, num_players=2, min_game_length=2, allow_unchecked_games=unchecked)
    assert list_training_games([database], config) == ["old"]
    samples = NNUESQLiteDataset([database], config=config).samples
    assert {sample.game_id for sample in samples} == {"old"}
    assert sum(1 for _ in NNUEStreamingDataset([database], config=config)) == len(samples)
    assert count_available_samples([database], config)["total"] * 2 == len(samples)


def test_nnue_leaves_out_stored_features_too(database) -> None:
    feature = gzip.compress(np.zeros(4, dtype=np.float32).tobytes())
    with closing(sqlite3.connect(database)) as conn:
        _ensure_training_columns(conn)
        for game_id in ("old", "new"):
            conn.execute(
                "INSERT INTO game_nnue_features (game_id, move_number, player_perspective, features, value, board_type, feature_dim) "
                "VALUES (?, 0, 1, ?, 1.0, 'hex8', 4)", (game_id, feature))
        conn.commit()
    config = NNUEDatasetConfig(board_type=BoardType.HEX8, num_players=2, min_game_length=2, allow_unchecked_games=True)
    assert [sample.game_id for sample in NNUESQLiteDataset([database], config=config).samples] == ["old"]


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("unchecked", [False, True])
def test_nnue_policy_leaves_them_out(database, workers, unchecked) -> None:
    config = NNUEPolicyDatasetConfig(
        board_type=BoardType.HEX8, num_players=2, min_game_length=2, allow_unchecked_games=unchecked)
    dataset = NNUEPolicyDataset([database], config=config, num_workers=workers)
    assert dataset.unreadable_games == {"new": OTHER_RULES}
    assert len(dataset) > 0


@pytest.mark.parametrize("mode", [(), ("--gpu-selfplay",)])
def test_the_converter_leaves_them_out_and_counts_them(tmp_path, games, mode) -> None:
    source, out = tmp_path / "games.jsonl", tmp_path / "iter_001.npz"
    source.write_text("".join(json.dumps({
        "game_id": game_id, "board_type": "hex8", "num_players": 2, "winner": final.winner, "source": "selfplay",
        "status": "completed", "victory_type": "territory", "total_moves": len(moves),
        "initial_state": start.model_dump(mode="json", by_alias=True),
        "moves": [move.model_dump(mode="json", by_alias=True) for move in moves],
    }) + "\n" for game_id, (start, moves, final) in games.items()))
    done = subprocess.run(
        [sys.executable, "scripts/jsonl_to_npz.py", "--input", str(source), "--output", str(out),
         "--board-type", "hex8", "--num-players", "2", *mode],
        cwd=ROOT, capture_output=True, text=True, check=False, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    with np.load(out, allow_pickle=True) as data:
        assert set(data["game_ids"].astype(str)) == {"old"}
        assert json.loads(data["games_left_out"].item()) == {OTHER_RULES: 1}
