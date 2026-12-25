"""Training uses only games that passed the replay check, unless a person allows others. All games are made up."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.ai.nnue_policy import NNUEPolicyDataset, NNUEPolicyDatasetConfig
from app.db.game_replay import GameReplayDB
from app.models import BoardType
from app.training import checked_games, train_cli, train_loop
from app.training.checked_games import (
    OPTION,
    VERSION,
    JoinedGames,
    add_option,
    file_problem,
    refuse_unchecked_files,
)
from app.training.config import TrainConfig
from app.training.data_quality import embed_checksums_in_save_kwargs, verify_npz_checksums
from app.training.export_cache import merge_npz_files
from app.training.nnue_dataset import (
    NNUEDatasetConfig,
    NNUESQLiteDataset,
    NNUEStreamingDataset,
    count_available_samples,
    list_training_games,
)
from app.training.npz_combiner import NPZCombinerConfig, combine_npz_files, discover_and_combine_for_config
from app.training.replay_filter import REPLAY_FILTER_VERSION, filter_marks
from app.training.train import train_model
from app.training.train_validation import validate_data_checksums
from app.training.training_entrypoints import train_from_file
from app.training.training_exclusions import TrainingExclusion
from scripts import (
    distill_to_nnue,
    merge_balanced_values,
    merge_training_datasets,
    minimal_alphazero_loop,
    run_descent_vs_mcts_experiment,
    soft_target_transfer_pipeline,
    train_all_nnue_models,
)
from tests.unit.coordination.test_canonical_replay_check import (  # game is a fixture
    CANONICAL,
    DAMAGE,
    _make,
    _merge,
    _sql,
    game,
)

NOT_MARKED = "it doesn't say that its games passed the replay check"


def _file(path, marks=None, rows=4):
    """A training file with made-up numbers."""
    np.savez(
        path, features=np.zeros((rows, 2, 8, 8), dtype=np.float32), globals=np.zeros((rows, 3), dtype=np.float32),
        values=np.tile(np.array([1, -1], dtype=np.float32), rows // 2),
        policy_indices=np.zeros((rows, 1), dtype=np.int32),
        policy_values=np.ones((rows, 1), dtype=np.float32), **(marks or {}),
    )
    return path


CHECKED = filter_marks({"illegal_move": 2}, {"same_id": 1})
OLDER = {VERSION: np.asarray(REPLAY_FILTER_VERSION - 1)}


@pytest.mark.parametrize(("marks", "problem"), [
    (CHECKED, None),
    (None, NOT_MARKED),
    (OLDER, f"its games passed version {REPLAY_FILTER_VERSION - 1} of the replay check"),
])
def test_a_file_needs_the_mark_of_this_version(tmp_path, caplog, marks, problem):
    path = _file(tmp_path / "a.npz", marks)
    if problem is None:
        assert file_problem(path) is None
        refuse_unchecked_files([path])
        return
    assert problem in file_problem(path)
    with pytest.raises(TrainingExclusion, match=OPTION) as refusal:
        refuse_unchecked_files([_file(tmp_path / "good.npz", CHECKED), path])
    assert problem in str(refusal.value) and "good.npz" not in str(refusal.value)
    refuse_unchecked_files([path], allow=True)
    assert problem in caplog.text


def test_hdf5_files(tmp_path):
    h5py = pytest.importorskip("h5py")
    for name, marked in (("a.h5", True), ("b.h5", False)):
        with h5py.File(tmp_path / name, "w") as archive:
            archive["features"] = np.zeros(2)
            if marked:
                archive[VERSION] = REPLAY_FILTER_VERSION
    assert file_problem(tmp_path / "a.h5") is None
    assert file_problem(tmp_path / "b.h5") == NOT_MARKED


def test_missing_and_damaged_files(tmp_path):
    refuse_unchecked_files([tmp_path / "missing.npz"])  # Training tells about it itself
    (tmp_path / "damaged.npz").write_bytes(b"PK\x03\x04 cut off")
    with pytest.raises(TrainingExclusion, match="can't be read"):
        refuse_unchecked_files([tmp_path / "damaged.npz"])


@pytest.mark.parametrize("as_list", [False, True])
def test_train_model_refuses_before_anything_else(tmp_path, as_list):
    path = str(_file(tmp_path / "a.npz"))
    with pytest.raises(TrainingExclusion, match=NOT_MARKED):
        train_model(TrainConfig(), [path] if as_list else path, str(tmp_path / "model.pth"))
    assert not (tmp_path / "model.pth").exists()


def test_the_option_is_off_unless_given():
    parser = argparse.ArgumentParser()
    add_option(parser)
    assert parser.parse_args([]).allow_unchecked_games is False
    assert train_cli.parse_args([]).allow_unchecked_games is False
    assert train_cli.parse_args(["--autonomous"]).allow_unchecked_games is False
    assert train_cli.parse_args([OPTION]).allow_unchecked_games is True


def test_training_picks_the_newest_file_it_accepts(tmp_path, monkeypatch):
    files = [
        SimpleNamespace(path=_file(tmp_path / f"{name}.npz", marks), sample_count=4, age_hours=1.0)
        for name, marks in (("newest", None), ("second", CHECKED), ("third", CHECKED))
    ]
    catalog = SimpleNamespace(
        get_best_npz_for_training=lambda **_: files[0], discover_npz_files=lambda **_: files,
    )
    monkeypatch.setattr("app.distributed.data_catalog.get_data_catalog", lambda: catalog)
    pick = train_cli._discover_best_npz_for_config
    assert pick("square8", 2, "none.npz").endswith("second.npz")
    assert pick("square8", 2, "none.npz", allow_unchecked_games=True).endswith("newest.npz")
    del files[1:]  # Without a good one, training gets the other and says why it refuses it
    assert pick("square8", 2, "none.npz").endswith("newest.npz")


def _marked(ids, **more):
    """The marks of a file, with the key of each game and its id."""
    return {**CHECKED, "game_keys": np.asarray(json.dumps(ids)), **{key: np.asarray(text) for key, text in more.items()}}


def _join(*files):
    """Join files, each with its marks and the ids of its rows. Return the rows used and the marks."""
    joined = JoinedGames()
    rows = [
        joined.add(f"{i}.npz", {**marks, "game_ids": np.array(ids)}, len(ids)).tolist()
        for i, (marks, ids) in enumerate(files)
    ]
    return rows, {name: value.item() for name, value in joined.marks().items()}


@pytest.mark.parametrize("again", ["2", "9", "1"])
def test_a_joined_file_has_each_game_once(caplog, again):
    """Also if the game has another id, even that of another game."""
    caplog.set_level("INFO")
    first = _marked({"a": "1", "b": "2"}), ["1", "1", "2"]
    second = _marked({"b": again, "c": "3"}), ["3", again, again]
    rows, marks = _join(first, second)
    assert rows == [[True] * 3, [True, False, False]]
    assert json.loads(marks["game_keys"]) == {"a": "1", "b": "2", "c": "3"} and marks[VERSION] == REPLAY_FILTER_VERSION
    assert json.loads(marks["games_left_out"]) == {"illegal_move": 4}
    assert json.loads(marks["copies_left_out"]) == {"same_id": 2}
    assert "Left out 1 of 2 games of 1.npz" in caplog.text


@pytest.mark.parametrize(("second", "why"), [
    ((_marked({"b": "3", "c": "3"}), ["3", "3"]), "1.npz has a game that an earlier file has, and a new one with"),
    ((CHECKED, ["3", "3"]), "1.npz doesn't name its games"),
    ((_marked({"c": "3"}), ["3", "4"]), "1.npz doesn't name its games"),
    ((_marked(["c"]), ["3", "3"]), "1.npz doesn't name its games"),
])
def test_no_mark_if_nobody_can_tell(caplog, second, why):
    rows, marks = _join((_marked({"a": "1", "b": "2"}), ["1", "2"]), second)
    assert rows == [[True, True]] * 2 and marks == {}
    assert why in caplog.text


def test_different_games_with_the_same_id_are_both_used():
    """The second file has the first one's game again under another id, whose old id a new game has."""
    rows, marks = _join((_marked({"a": "1"}), ["1"]), (_marked({"a": "9", "b": "1"}), ["9", "1"]))
    assert rows == [[True], [False, True]] and json.loads(marks["game_keys"]) == {"a": "1", "b": "1"}


def test_a_file_that_does_not_name_its_games_does_not_do_so_after_a_copy():
    """Otherwise its games could be joined a second time."""
    rows, marks = _join((CHECKED, ["1", "2"]))
    assert rows == [[True, True]] and marks[VERSION] == REPLAY_FILTER_VERSION and "game_keys" not in marks


def test_joined_files_of_other_versions():
    checked = (_marked({"a": "1"}), ["1"])
    for other in ({}, OLDER):
        assert _join(checked, (other, ["2"]))[1] == _join((other, ["2"]), checked)[1] == {}


def test_joined_files_with_different_moves_say_so(caplog):
    measured = {"learn_from": "measured", "learn_from_left_out": '{"not_listed": 3}'}
    same = _join((_marked({"a": "1"}, **measured), ["1"]), (_marked({"b": "2"}, **measured), ["2"]))[1]
    assert same["learn_from"] == "measured" and json.loads(same["learn_from_left_out"]) == {"not_listed": 6}
    assert not caplog.records
    mixed = _join((_marked({"a": "1"}, **measured), ["1"]), (_marked({"b": "2"}), ["2"]))[1]
    assert mixed["learn_from"] == 'mixed: ["all", "measured"]'
    assert json.loads(mixed["learn_from_left_out"]) == {"not_listed": 3}
    assert "don't have the same moves of a game (learn_from)" in caplog.text


def test_a_refused_file_is_not_a_failed_training(tmp_path):
    """The callers of train_from_file go on after a failed training as if there were a model."""
    with pytest.raises(TrainingExclusion, match=NOT_MARKED):
        train_from_file(str(_file(tmp_path / "a.npz")), str(tmp_path / "model.pth"))


def test_programs_that_never_check_their_games_stop_before_the_first(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train_loop, "generate_dataset", lambda **_: pytest.fail("played"))
    monkeypatch.setattr(train_loop, "generate_dataset_gpu_parallel", lambda **_: pytest.fail("played"))
    for optimized in (False, True):
        with pytest.raises(TrainingExclusion, match=OPTION):
            train_loop.run_training_loop(TrainConfig(), use_optimized_pipeline=optimized)
    monkeypatch.setattr(soft_target_transfer_pipeline, "generate_soft_targets", lambda **_: pytest.fail("played"))
    arguments = ["--board-type", "hex8", "--num-players", "2", "--output", "model.pth"]
    monkeypatch.setattr("sys.argv", ["soft_target_transfer_pipeline.py", *arguments])
    with pytest.raises(TrainingExclusion, match=OPTION):
        soft_target_transfer_pipeline.main()
    monkeypatch.setattr(run_descent_vs_mcts_experiment, "generate_dataset", lambda **_: pytest.fail("played"))
    with pytest.raises(TrainingExclusion, match=OPTION):
        run_descent_vs_mcts_experiment.run_experiment()
    assert not list(tmp_path.iterdir())


def _combine(files, output):
    config = NPZCombinerConfig(require_matching_config=False)
    assert combine_npz_files(files, output, config).success


WAYS = {
    "npz_combiner": _combine,
    "export_cache": lambda files, output: merge_npz_files(*files, output),
    "merge_training_datasets": lambda files, output: merge_training_datasets.merge_datasets(files, output, False),
    "minimal_alphazero_loop": minimal_alphazero_loop._combine_npz_files,
}


def _named(path, *games, checked=True):
    """A file with two rows for each game."""
    marks = _marked({game: game for game in games}) if checked else {}
    return _file(path, {**marks, "game_ids": np.repeat(np.array(games), 2)}, 2 * len(games))


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("unchecked", [None, 0, 1])
def test_a_joined_file_is_only_marked_if_all_its_parts_are(tmp_path, way, unchecked):
    files = [_named(tmp_path / f"{i}.npz", f"a{i}", f"b{i}", checked=i != unchecked) for i in range(2)]
    output = tmp_path / "joined.npz"
    WAYS[way](files, output)
    with np.load(output, allow_pickle=True) as joined:
        assert len(joined["features"]) == 8
        assert ("games_left_out" in joined) == ("game_keys" in joined) == (unchecked is None)
    assert file_problem(output) == (None if unchecked is None else NOT_MARKED)


@pytest.mark.parametrize("way", WAYS)
def test_every_way_to_join_leaves_out_games_that_are_there(tmp_path, way):
    files = [_named(tmp_path / "0.npz", "a", "b"), _named(tmp_path / "1.npz", "b", "c")]
    output = tmp_path / "joined.npz"
    WAYS[way](files, output)
    with np.load(output, allow_pickle=True) as joined:
        assert joined["game_ids"].tolist() == ["a", "a", "b", "b", "c", "c"]
        assert len(joined["features"]) == len(joined["policy_values"]) == 6
        assert json.loads(joined["game_keys"].item()) == {"a": "a", "b": "b", "c": "c"}
    assert file_problem(output) is None


def _with_checksums(path):
    with np.load(path, allow_pickle=True) as data:
        np.savez(path, **embed_checksums_in_save_kwargs({name: data[name] for name in data.files}))
    return path


@pytest.mark.parametrize("way", [way for way in WAYS if way != "export_cache"])  # It refuses files with checksums
def test_the_checksums_of_a_joined_file_cover_its_marks(tmp_path, way):
    files = [_with_checksums(_named(tmp_path / f"{i}.npz", *games)) for i, games in enumerate(["ab", "bc"])]
    output = tmp_path / "joined.npz"
    WAYS[way](files, output)
    assert file_problem(output) is None
    validate_data_checksums([str(output)])  # As training does. It raises an error if they don't fit
    valid, computed, errors = verify_npz_checksums(output)
    assert valid, errors
    assert {VERSION, "game_keys", "features"} <= set(computed)


def test_the_loop_joins_no_damaged_file(tmp_path):
    files = [_with_checksums(_named(tmp_path / f"{i}.npz", f"a{i}")) for i in range(2)]
    with np.load(files[1], allow_pickle=True) as data:
        damaged = {name: data[name] for name in data.files}
    np.savez(files[1], **{**damaged, "values": -damaged["values"]})
    with pytest.raises(ValueError, match="Checksum mismatch for values"):
        minimal_alphazero_loop._combine_npz_files(files, tmp_path / "joined.npz")
    assert not (tmp_path / "joined.npz").exists()


@pytest.mark.parametrize("marks", [CHECKED, None])
def test_a_balanced_file_keeps_the_mark(tmp_path, monkeypatch, marks):
    path, output = _file(tmp_path / "a.npz", marks), tmp_path / "balanced.npz"
    monkeypatch.setattr("sys.argv", ["merge_balanced_values.py", "-i", str(path), "-o", str(output)])
    merge_balanced_values.main()
    assert file_problem(output) == file_problem(path)


def test_files_found_in_the_folders_are_joined_without_the_unchecked(tmp_path, caplog):
    good = [_named(tmp_path / f"square8_2p_{i}.npz", f"a{i}", "both") for i in range(2)]
    _file(tmp_path / "square8_2p_old.npz")
    result = discover_and_combine_for_config("square8_2p", tmp_path / "out" / "all.npz", [tmp_path])
    assert result.success and set(result.samples_by_source) == {path.name for path in good}
    assert file_problem(result.output_path) is None and result.total_samples == 6
    assert "Left out 1 of 3 files" in caplog.text
    for path in good:
        path.unlink()
    result = discover_and_combine_for_config("square8_2p", tmp_path / "out" / "all.npz", [tmp_path])
    assert not result.success and NOT_MARKED in result.error


@pytest.fixture
def replays(monkeypatch):
    """The games that are replayed, in this order."""
    from app.coordination import canonical_replay_check

    monkeypatch.setattr(checked_games, "_results", {})
    done, find = [], canonical_replay_check.find_problem
    monkeypatch.setattr(
        canonical_replay_check, "find_problem", lambda conn, game_id: done.append(game_id) or find(conn, game_id)
    )
    return done


def _ready(path):
    _sql(path, "UPDATE games SET game_status = 'completed', schema_version = 99")
    return str(path)


def _config(**options):
    return NNUEDatasetConfig(board_type=BoardType.HEX8, sample_every_n_moves=10, **options)


def test_nnue_training_leaves_out_failing_games(tmp_path, game, replays, caplog):
    path = _ready(_make(tmp_path / "games.db", game, "good", *DAMAGE))
    assert {sample.game_id for sample in NNUESQLiteDataset([path], _config()).samples} == {"good"}
    assert list_training_games([path], _config()) == ["good"]
    assert sorted(replays) == sorted(["good", *DAMAGE])  # Once each, although read twice
    assert f"Left out {len(DAMAGE)} of {len(DAMAGE) + 1} games that fail the replay check" in caplog.text
    assert count_available_samples([path], _config())["total"] == len(range(0, len(game[1]), 10))
    allowed = _config(allow_unchecked_games=True)
    assert set(list_training_games([path], allowed)) == {"good", *DAMAGE}


def test_streaming_reads_the_same_games_without_checking_again(tmp_path, game, replays, monkeypatch):
    path = _ready(_make(tmp_path / "games.db", game, "good", "other_winner"))
    streaming = NNUEStreamingDataset([path], _config())
    monkeypatch.setattr(checked_games, "_results", {})  # As in a worker of its own
    loaded = NNUESQLiteDataset([path], _config())
    assert len(list(streaming)) == len(list(streaming)) == len(loaded)
    assert replays.count("good") == 2  # By the streaming one when it was made, and by the other


@pytest.mark.parametrize("allow", [False, True])
def test_rating_games_are_left_out_whether_unchecked_games_are_allowed_or_not(tmp_path, game, replays, allow):
    """Their records are in order here, so only the source tells. Another database can name it too."""
    path = _ready(_make(tmp_path / "games.db", game, "good", "other_winner", "rating", "rated_elsewhere"))
    _sql(path, "UPDATE games SET source = 'gauntlet' WHERE game_id = 'rating'")
    other = _ready(_make(tmp_path / "other.db", game, "rated_elsewhere"))
    _sql(other, "UPDATE games SET source = 'baseline_calibration'")
    paths, config = [path, other], _config(allow_unchecked_games=allow)
    expected = ["good", "other_winner"] if allow else ["good"]

    assert list_training_games(paths, config) == expected
    loaded = NNUESQLiteDataset(paths, config)
    assert {sample.game_id for sample in loaded.samples} == set(expected)
    streaming = NNUEStreamingDataset(paths, config)
    assert [game_id for games in streaming._games.values() for game_id, *_ in games] == expected
    assert len(list(streaming)) == len(loaded)
    positions = len(range(0, len(game[1]), 10))
    assert count_available_samples(paths, config)["total"] == positions * len(expected)
    assert not {"rating", "rated_elsewhere"} & set(replays)  # No time is spent on replaying them


def test_distillation_leaves_out_failing_games(tmp_path, game, replays, monkeypatch):
    path = _ready(_make(tmp_path / "games.db", game, "good", "other_winner"))
    config = distill_to_nnue.DistillationConfig(board_type=BoardType.HEX8)
    used = []
    monkeypatch.setattr(
        distill_to_nnue.DistillationDataset, "_sample_from_game",
        lambda self, db, game_id, *_: used.append(game_id) or iter([(torch.zeros(1), torch.zeros(1))]),
    )
    for _ in range(2):
        assert len(list(distill_to_nnue.DistillationDataset([path], None, config))) == 1
    assert used == ["good", "good"] and sorted(replays) == ["good", "other_winner"]
    allowed = distill_to_nnue.DistillationDataset([path], None, config, allow_unchecked_games=True)
    assert len(list(allowed)) == 2


def test_only_canonical_can_say_that_a_game_is_checked(tmp_path, game, replays):
    canonical = tmp_path / CANONICAL
    _merge("pulled", canonical, _make(tmp_path / "new.db", game, "good"))
    del replays[:]
    assert list_training_games([_ready(canonical)], _config()) == ["good"]
    assert replays == []
    _sql(canonical, "UPDATE games SET replay_filter_version = replay_filter_version - 1")
    assert list_training_games([str(canonical)], _config()) == ["good"]
    assert replays == ["good"]

    other = _make(tmp_path / "other.db", game, "other_winner")
    _sql(other, "ALTER TABLE games ADD COLUMN replay_filter_version INTEGER",
         f"UPDATE games SET replay_filter_version = {REPLAY_FILTER_VERSION}")
    assert list_training_games([_ready(other)], _config()) == []


def test_a_changed_game_is_checked_again(tmp_path, game, replays):
    path = _ready(_make(tmp_path / "games.db", game, "good"))
    assert list_training_games([path], _config()) == ["good"]
    _sql(path, "UPDATE games SET winner = 3 - winner")
    assert list_training_games([path], _config()) == []


def test_nnue_cache(tmp_path, game, replays):
    path = _ready(_make(tmp_path / "games.db", game, "good"))
    checked, unchecked = str(tmp_path / "checked.npz"), str(tmp_path / "unchecked.npz")
    made = NNUESQLiteDataset([path], _config(), cache_path=checked)
    assert len(NNUESQLiteDataset([], _config(), cache_path=checked)) == len(made)
    allowed = _config(allow_unchecked_games=True)
    NNUESQLiteDataset([path], allowed, cache_path=unchecked)
    with pytest.raises(TrainingExclusion, match="Name a new cache file"):
        NNUESQLiteDataset([path], _config(), cache_path=unchecked)
    assert len(NNUESQLiteDataset([path], allowed, cache_path=unchecked)) == len(made)


def test_stored_features_do_not_get_past_the_check(tmp_path, game, replays):
    path = _ready(_make(tmp_path / "games.db", game, "good", "other_winner"))
    db = GameReplayDB(path)
    db.store_nnue_features("other_winner", 0, 1, np.ones(8, dtype=np.float32), 1.0, "hex8")
    db.close()
    assert {sample.game_id for sample in NNUESQLiteDataset([path], _config()).samples} == {"good"}
    allowed = NNUESQLiteDataset([path], _config(allow_unchecked_games=True))
    assert {sample.game_id for sample in allowed.samples} == {"other_winner"}


@pytest.mark.parametrize("num_workers", [1, 2])
def test_nnue_policy_training_leaves_out_failing_games(tmp_path, game, replays, caplog, num_workers):
    path = _ready(_make(tmp_path / "games.db", game, "good", "other_winner"))
    config = NNUEPolicyDatasetConfig(board_type=BoardType.HEX8, sample_every_n_moves=10)
    dataset = NNUEPolicyDataset([path], config, num_workers=num_workers)
    assert {sample.game_id for sample in dataset.samples} == {"good"}
    assert dataset.unreadable_games == {"other_winner": "other_winner"}
    config.allow_unchecked_games = True
    dataset = NNUEPolicyDataset([path], config, num_workers=num_workers)
    assert {sample.game_id for sample in dataset.samples} == {"good", "other_winner"}


def test_nnue_policy_training_refuses_jsonl(tmp_path):
    (tmp_path / "games.jsonl").write_text("")
    files = [str(tmp_path / "games.jsonl")]
    with pytest.raises(TrainingExclusion, match=OPTION):
        NNUEPolicyDataset([], jsonl_paths=files)
    assert len(NNUEPolicyDataset([], NNUEPolicyDatasetConfig(allow_unchecked_games=True), jsonl_paths=files)) == 0


@pytest.mark.parametrize("allow", [False, True])
def test_starter_of_all_nnue_trainings_passes_the_option_on(tmp_path, monkeypatch, allow):
    calls = []
    monkeypatch.setattr(train_all_nnue_models, "get_model_path", lambda *_: str(tmp_path / "none.pt"))
    monkeypatch.setattr(
        train_all_nnue_models.subprocess, "run",
        lambda cmd, **options: calls.append((cmd, options["timeout"])) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(train_all_nnue_models, "enforce_canonical_sources", lambda *_, **__: None)
    monkeypatch.setattr(train_all_nnue_models, "get_game_counts", lambda _: {("square8", 2): 1800})
    arguments = ["--db", "games.db", "--configs", "square8:2", "--run-dir-base", str(tmp_path / "runs")]
    assert train_all_nnue_models.main([*arguments, *([OPTION] if allow else [])]) == 0
    ((cmd, timeout),) = calls
    assert (OPTION in cmd) == allow
    assert timeout == 2 * 3600  # An hour as before, and one for the check


@pytest.mark.parametrize("allow", [False, True])
def test_the_loop_passes_the_option_on(tmp_path, monkeypatch, allow):
    commands = []
    monkeypatch.setattr(
        minimal_alphazero_loop.subprocess, "run",
        lambda cmd, **_: commands.append(cmd) or SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    files = [tmp_path / name for name in ("data.npz", "new.pth", "old.pth")]
    minimal_alphazero_loop.train_model(*files, 1, 8, 0.001, "none", allow_unchecked_games=allow)
    assert (OPTION in commands[0]) == allow
