"""The small network learns from every position of a game, and its check uses games of its own.

All games here are made up: a few legal moves from the start, with a made-up winner.
"""
import sqlite3
from contextlib import closing

import numpy as np
import pytest
import torch

from app.ai.nnue import extract_features_from_gamestate
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, MoveType, Position, RingStack
from app.training.initial_state import create_initial_state
from app.training.nnue_dataset import (
    NNUEDatasetConfig,
    NNUESQLiteDataset,
    NNUEStreamingDataset,
    choose_validation_games,
    count_available_samples,
    list_training_games,
)
from scripts import train_nnue as trainer_script

MOVES = 45  # The importer stores the positions after moves 19, 39 and 44


@pytest.fixture(scope="module")
def played():
    """The start, the moves, and the position before each move, with the last one added."""
    states = [create_initial_state(BoardType.SQUARE8, num_players=2)]
    moves = []
    for number in range(MOVES):
        state = states[-1]
        legal = GameEngine.get_valid_moves(state, state.current_player)
        requirement = GameEngine.get_phase_requirement(state, state.current_player)
        moves.append(
            legal[number * 7 % len(legal)] if legal else GameEngine.synthesize_bookkeeping_move(requirement, state)
        )
        states.append(GameEngine.apply_move(state, moves[-1], trace_mode=True, recorded_replay=True))
    return moves, states


def run_sql(path, *statements):
    with closing(sqlite3.connect(path)) as conn, conn:
        return [conn.execute(sql).fetchall() for sql in statements][-1]


@pytest.fixture
def make_db(tmp_path, played):
    """Store the game under several ids, the way the importer of simulator games does."""
    moves, states = played

    def make(game_ids, name="games.db"):
        path = str(tmp_path / name)
        db = GameReplayDB(path)
        for game_id in game_ids:
            db.store_game(game_id=game_id, initial_state=states[0], final_state=states[-1], moves=moves,
                          metadata={}, store_history_entries=False)
        db.close()
        run_sql(path, "UPDATE games SET game_status = 'completed', winner = 1, schema_version = 99")
        return path

    return make


def config(**options):
    # These games stop in the middle, so they don't pass the replay check
    return NNUEDatasetConfig(min_game_length=1, allow_unchecked_games=True, **options)


def numbers(dataset, game_id="a"):
    return sorted({sample.move_number for sample in dataset.samples if sample.game_id == game_id})


def test_every_position_is_used_although_only_three_are_stored(make_db, played):
    path = make_db(["a"])
    assert [n for (n,) in run_sql(path, "SELECT move_number FROM game_state_snapshots ORDER BY 1")] == [19, 39, 44]
    dataset = NNUESQLiteDataset([path], config())
    assert numbers(dataset) == list(range(MOVES))
    assert len(dataset) == 2 * MOVES  # Seen by both players
    assert {(s.player_number, s.value) for s in dataset.samples} == {(1, 1.0), (2, -1.0)}
    for sample in dataset.samples:
        expected = extract_features_from_gamestate(played[1][sample.move_number], sample.player_number)
        np.testing.assert_array_equal(sample.features, expected)
    assert dataset.stored_positions_only == dataset.unreadable_games == {}


def test_every_nth_position(make_db):
    path = make_db(["a"])
    every_4th = config(sample_every_n_moves=4)
    assert numbers(NNUESQLiteDataset([path], every_4th)) == list(range(0, MOVES, 4))
    assert count_available_samples([path], every_4th)["total"] == len(range(0, MOVES, 4))


def test_streaming_gives_the_same_positions(make_db):
    path = make_db(["a", "b"])
    streamed = list(NNUEStreamingDataset([path], config(), skip_games={"b"}))
    loaded = NNUESQLiteDataset([path], config(), only_games={"a"})
    assert len(streamed) == len(loaded) == 2 * MOVES
    as_rows = lambda pairs: sorted((float(value), features.numpy().tobytes()) for features, value in pairs)  # noqa: E731
    assert as_rows(streamed) == as_rows(loaded[i] for i in range(len(loaded)))


@pytest.mark.parametrize(("damage", "reason"), [
    ("DELETE FROM game_moves WHERE game_id = 'b'", "none are stored"),
    ("UPDATE game_moves SET move_json = '{' WHERE game_id = 'b' AND move_number = 3", ""),
    ("DELETE FROM game_moves WHERE game_id = 'b' AND move_number > 5", "moves 0 to 44, but has 6"),
    ("DELETE FROM game_moves WHERE game_id = 'b' AND move_number = 44", "but has 44"),
    ("DELETE FROM game_moves WHERE game_id = 'b' AND move_number = 20", "but has 44"),
    ("UPDATE game_moves SET move_number = 45 WHERE game_id = 'b' AND move_number = 0", "numbered from 1 to 45"),
    ("DELETE FROM game_initial_state WHERE game_id = 'b'", "start position"),
    # The stored position after move 19 is the one after move 39
    ("UPDATE game_state_snapshots SET state_json = (SELECT state_json FROM game_state_snapshots WHERE game_id = 'b' "
     "AND move_number = 39) WHERE game_id = 'b' AND move_number = 19", "move 19 leads to another board"),
])
def test_stored_positions_are_used_if_the_moves_cannot_be(make_db, caplog, damage, reason):
    path = make_db(["a", "b"])
    run_sql(path, damage)
    dataset = NNUESQLiteDataset([path], config())
    assert numbers(dataset) == list(range(MOVES))
    assert numbers(dataset, "b") == [19, 39, 44]
    assert dataset.stored_positions_only.keys() == {"b"}
    assert reason in dataset.stored_positions_only["b"]
    assert caplog.text.count("Used only the few stored positions of 1 games") == 1
    streaming = NNUEStreamingDataset([path], config())
    for epoch in range(2):  # Said once, not in every epoch
        streaming.set_epoch(epoch)
        assert len(list(streaming)) == 2 * (MOVES + 3)
    assert streaming.stored_positions_only == dataset.stored_positions_only
    assert caplog.text.count("Used only the few stored positions of 1 games") == 2


@pytest.mark.parametrize("blob", ["1f8b08", "1f8b080000000000000007"])
def test_damaged_compressed_snapshot_does_not_hide_good_positions(make_db, blob):
    path = make_db(["a", "b"])
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DELETE FROM game_moves WHERE game_id = 'b'")
        conn.execute(
            "UPDATE game_state_snapshots SET state_json = ?, compressed = 1 "
            "WHERE game_id = 'b' AND move_number = 39",
            (bytes.fromhex(blob),),
        )
    dataset = NNUESQLiteDataset([path], config())
    assert numbers(dataset) == list(range(MOVES))
    assert numbers(dataset, "b") == [19, 44]
    assert dataset.stored_positions_only.keys() == {"b"}
    streamed = NNUEStreamingDataset([path], config())
    assert len(list(streamed)) == len(dataset) == 2 * (MOVES + 2)
    assert streamed.stored_positions_only == dataset.stored_positions_only


def test_streaming_names_a_game_that_is_left_out(make_db, caplog):
    path = make_db(["a", "b"])
    run_sql(path, "DELETE FROM game_moves WHERE game_id = 'b'", "DELETE FROM game_state_snapshots")
    streaming = NNUEStreamingDataset([path], config())
    assert len(list(streaming)) == 2 * MOVES
    assert streaming.unreadable_games.keys() == {"b"}
    assert "Left out 1 games" in caplog.text


def test_forced_eliminations_are_played_as_recorded(tmp_path, monkeypatch):
    """Four stacks in a corner that can't move, with everything else collapsed."""
    state = create_initial_state(BoardType.SQUARE8, num_players=2)
    for (x, y), owner in {(0, 0): 1, (1, 0): 2, (0, 1): 2, (1, 1): 1}.items():
        position = Position(x=x, y=y)
        state.board.stacks[position.to_key()] = RingStack(
            position=position, rings=[owner] * 2, stackHeight=2, capHeight=2, controllingPlayer=owner)
    for number in range(64):
        x, y = divmod(number, 8)
        if max(x, y) > 1:
            state.board.collapsed_spaces[f"{x},{y}"] = 1 + number % 2
    for player in state.players:
        player.rings_in_hand = 0
    states, moves = [state], []
    while states[-1].game_status == GameStatus.ACTIVE and len(moves) < 40:
        state = states[-1]
        legal = GameEngine.get_valid_moves(state, state.current_player)
        requirement = GameEngine.get_phase_requirement(state, state.current_player)
        moves.append(legal[0] if legal else GameEngine.synthesize_bookkeeping_move(requirement, state))
        states.append(GameEngine.apply_move(state, moves[-1], trace_mode=True, recorded_replay=True))
    assert MoveType.FORCED_ELIMINATION in {move.type for move in moves}

    path = str(tmp_path / "forced.db")
    db = GameReplayDB(path)
    db.store_game(game_id="a", initial_state=states[0], final_state=states[-1], moves=moves, metadata={},
                  store_history_entries=False)
    db.close()
    run_sql(path, "UPDATE games SET game_status = 'completed', winner = 1, schema_version = 99")

    settings = []
    apply_move = GameEngine.apply_move

    def note_settings(*args, **options):
        settings.append(options)
        return apply_move(*args, **options)

    monkeypatch.setattr(GameEngine, "apply_move", note_settings)
    dataset = NNUESQLiteDataset([path], config())
    # Without these the engine may add eliminations of its own
    assert settings == [{"trace_mode": True, "recorded_replay": True}] * len(moves)
    assert numbers(dataset) == list(range(len(moves)))
    assert dataset.stored_positions_only == {}
    for sample in dataset.samples:
        expected = extract_features_from_gamestate(states[sample.move_number], sample.player_number)
        np.testing.assert_array_equal(sample.features, expected)


def test_a_game_with_all_positions_stored_is_not_played_again(make_db, played, monkeypatch):
    path = make_db(["a"])
    db = GameReplayDB(path)
    for number, state in enumerate(played[1][1:]):
        db._store_snapshot("a", number, state)
    db.close()
    monkeypatch.setattr(GameEngine, "apply_move", None)
    assert numbers(NNUESQLiteDataset([path], config())) == list(range(MOVES))


def test_a_cap_is_spread_over_the_games(make_db):
    path = make_db("abcd")
    dataset = NNUESQLiteDataset([path], config(), max_samples=64)
    assert len(dataset) == 64
    assert {game: len(numbers(dataset, game)) for game in "abcd"} == dict.fromkeys("abcd", 8)
    assert max(numbers(dataset)) > MOVES / 2


def test_a_cap_does_not_favour_the_first_ids(make_db):
    path = make_db([f"{source}{number}" for source in "ab" for number in range(8)])
    dataset = NNUESQLiteDataset([path], config(), max_samples=128)  # Room for 8 of the 16 games
    used = set(dataset.get_game_ids())
    assert len(used) == 8
    assert {game_id[0] for game_id in used} == {"a", "b"}
    assert dataset.get_game_ids() == NNUESQLiteDataset([path], config(), max_samples=128).get_game_ids()


def test_an_old_cache_is_named(make_db, tmp_path, caplog):
    path, cache = make_db(["a"]), str(tmp_path / "cache.npz")
    NNUESQLiteDataset([path], config(), cache_path=cache)
    assert len(NNUESQLiteDataset([], config(), cache_path=cache)) == 2 * MOVES
    assert "may hold only a few positions" not in caplog.text
    with np.load(cache, allow_pickle=True) as data:
        np.savez(tmp_path / "old.npz", **{key: data[key] for key in data.files if key != "moves_replayed"})
    NNUESQLiteDataset([], config(), cache_path=str(tmp_path / "old.npz"))
    assert "may hold only a few positions" in caplog.text


def test_validation_games_are_whole_games():
    game_ids = [f"g{game}" for game in range(50) for _ in range(20 + game)]
    chosen = choose_validation_games(game_ids, 0.1, seed=1)
    share = sum(game in chosen for game in game_ids) / len(game_ids)
    assert share == pytest.approx(0.1, abs=0.03)
    assert chosen == choose_validation_games(game_ids[::-1], 0.1, seed=1)
    assert chosen != choose_validation_games(game_ids, 0.1, seed=2)


@pytest.mark.parametrize("share", [0.01, 0.99])
def test_both_sides_get_a_game(share):
    assert len(choose_validation_games(["a"] * 5 + ["b"] * 5, share, seed=1)) == 1


def test_one_game_cannot_be_split():
    with pytest.raises(ValueError, match="at least 2 games"):
        choose_validation_games(["a"] * 100, 0.1, seed=1)
    assert choose_validation_games(["a"] * 100, 0, seed=1) == set()


@pytest.fixture
def train(tmp_path, monkeypatch):
    """Set up a training run without its steps, and return its report and the positions on both sides."""
    sides = {}

    def rows(loader):
        return {features.numpy().tobytes() for batch, _ in loader for features in batch}

    def train_epoch(_trainer, loader):
        sides["train"] = rows(loader)
        return 0.5

    def validate(_trainer, loader, **_):
        sides["check"] = rows(loader)
        return 0.5, 0.5

    monkeypatch.setattr(trainer_script, "report_training_metrics", lambda **_: None)
    monkeypatch.setattr(trainer_script.NNUETrainer, "train_epoch", train_epoch)
    monkeypatch.setattr(trainer_script.NNUETrainer, "validate", validate)

    def run(paths, **options):
        report = trainer_script.train_nnue(**{
            "db_paths": paths, "board_type": BoardType.SQUARE8, "num_players": 2, "epochs": 1, "batch_size": 64,
            "learning_rate": 1e-3, "weight_decay": 1e-5, "val_split": 0.25, "early_stopping_patience": 9,
            "hidden_dim": 8, "num_hidden_layers": 2, "sample_every_n": 1, "min_game_length": 1, "max_samples": None,
            "save_path": str(tmp_path / "net.pt"), "device": torch.device("cpu"), "seed": 1,
            "allow_unchecked_games": True, **options,
        })
        return report, sides

    return run


@pytest.fixture
def marked_features(monkeypatch):
    """Give each game its own mark, so that a position shows which game it is from."""
    original = NNUESQLiteDataset._make_samples

    def make_samples(self, batch):
        samples = original(self, batch)
        for sample in samples:
            sample.features[0] = 1000 + ord(sample.game_id)
        return samples

    monkeypatch.setattr(NNUESQLiteDataset, "_make_samples", make_samples)


def games_in(rows):
    return {chr(int(np.frombuffer(row, dtype=np.float32)[0]) - 1000) for row in rows}


def test_no_game_is_on_both_sides(make_db, train, tmp_path, marked_features):
    report, sides = train([make_db("abcdefgh")])
    assert games_in(sides["train"]) | games_in(sides["check"]) == set("abcdefgh")
    assert not games_in(sides["train"]) & games_in(sides["check"])
    assert (report["validation_split"], report["train_games"], report["val_games"]) == ("by_game", 6, 2)
    assert torch.load(tmp_path / "net.pt", weights_only=True)["validation_split"] == "by_game"


def test_streaming_holds_out_games_even_with_one_database(make_db, train, monkeypatch):
    path = make_db("abcdefgh")
    made = {}

    def keep(name, kind):
        def build(**options):
            made[name] = options
            return kind(**options)
        monkeypatch.setattr(trainer_script, name, build)

    keep("NNUESQLiteDataset", NNUESQLiteDataset)
    keep("NNUEStreamingDataset", NNUEStreamingDataset)
    report, _ = train([path], streaming=True)
    held_out = made["NNUEStreamingDataset"]["skip_games"]
    assert len(held_out) == 2
    assert made["NNUESQLiteDataset"]["only_games"] == held_out
    assert (report["validation_split"], report["train_games"], report["val_games"]) == ("by_game", 6, 2)
    assert list_training_games([path], config()) == list("abcdefgh")


def test_streaming_reports_the_validation_games_it_used(make_db, train):
    report, _ = train([make_db("abcdefgh")], streaming=True, val_split=0.5, max_samples=160)
    assert (report["train_games"], report["val_games"], report["val_size"]) == (4, 1, 16)


@pytest.mark.parametrize("streaming", [False, True])
def test_one_game_stops_with_a_message(make_db, train, streaming):
    report, sides = train([make_db("a")], streaming=streaming)
    assert "at least 2 games" in report["error"]
    assert not sides
