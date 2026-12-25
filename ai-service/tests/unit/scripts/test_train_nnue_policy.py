"""Tests for scripts/train_nnue_policy.py."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest
import torch

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import train_nnue_policy


@pytest.mark.parametrize(
    ("games", "val_split", "validation_games"),
    [(2, 0.1, 1), (9, 0.1, 1), (10, 0.2, 2), (1, 0.1, 0), (5, 0.0, 0)],
)
def test_split_keeps_a_game_for_validation(games, val_split, validation_games):
    samples = [SimpleNamespace(game_id=f"g{i // 3}") for i in range(games * 3)]

    train, val = train_nnue_policy.split_by_game_id(SimpleNamespace(samples=samples), val_split, seed=1)

    assert len(val) == 3 * validation_games
    assert sorted(train + val) == list(range(games * 3))
    assert {samples[i].game_id for i in train}.isdisjoint(samples[i].game_id for i in val)


def _train(tmp_path, *args):
    return train_nnue_policy.main([
        "--board-type", "square8", "--num-players", "2", "--epochs", "1", "--device", "cpu",
        "--run-dir", str(tmp_path / "run"), "--save-path", str(tmp_path / "model.pt"),
        "--allow-unchecked-games", *args,  # The games here stop in the middle
    ])  # fmt: skip


def _report(tmp_path):
    return json.loads((tmp_path / "run" / "nnue_policy_training_report.json").read_text())


def test_training_without_samples_fails(tmp_path):
    (tmp_path / "empty.jsonl").write_text("")
    assert _train(tmp_path, "--jsonl", str(tmp_path / "empty.jsonl")) == 1
    assert "error" in _report(tmp_path)


@pytest.mark.parametrize("games", [1, 3])
def test_model_is_saved_from_a_few_games(tmp_path, games):
    db = GameReplayDB(str(tmp_path / "games.db"))
    for number in range(games):
        initial = state = create_initial_state(BoardType.SQUARE8, num_players=2)
        moves = []
        for _ in range(30):
            legal = GameEngine.get_valid_moves(state, state.current_player)
            if legal:
                move = legal[number % len(legal)]
            else:
                requirement = GameEngine.get_phase_requirement(state, state.current_player)
                move = GameEngine.synthesize_bookkeeping_move(requirement, state)
            moves.append(move)
            state = GameEngine.apply_move(state, move)
        db.store_game(
            game_id=f"g{number}",
            initial_state=initial,
            final_state=state,
            moves=moves,
            metadata={"source": "test"},
        )
    db.close()
    with closing(sqlite3.connect(tmp_path / "games.db")) as conn, conn:
        conn.execute("UPDATE games SET game_status = 'completed', winner = 1")

    assert _train(tmp_path, "--db", str(tmp_path / "games.db"), "--min-game-length", "1", "--allow-noncanonical") == 0

    assert "model_state_dict" in torch.load(tmp_path / "model.pt", weights_only=False)
    assert _report(tmp_path)["best_val_loss"] > 0
    assert sorted(p.name for p in tmp_path.glob("model*")) == ["model.pt"]
