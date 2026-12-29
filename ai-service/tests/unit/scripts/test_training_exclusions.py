"""Synthetic fixtures only. Never include held data or unredacted game IDs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from app.training import training_exclusions as exclusions
from app.training.training_exclusions import TrainingExclusion


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def blocked(monkeypatch):
    exclusions.is_reserved_id.cache_clear()
    monkeypatch.setattr(exclusions, "EVALUATION_IDS", {sha(b"reserved")})
    yield "reserved"
    exclusions.is_reserved_id.cache_clear()


def write(path, game_ids):
    rows = len(game_ids)
    np.savez_compressed(
        path,
        features=np.ones((rows, 2, 8, 8)),
        globals=np.ones((rows, 5)),
        values=np.ones(rows),
        game_ids=game_ids,
        policy_indices=np.zeros((rows, 1), dtype=np.int32),
        policy_values=np.ones((rows, 1), dtype=np.float32),
    )
    return path


def replay_db(path, rows):
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER, "
            "game_status TEXT, source TEXT, metadata_json TEXT, excluded_from_training INTEGER)"
        )
        db.executemany("INSERT INTO games VALUES (?, 'square8', 4, 'completed', ?, ?, ?)", rows)
    db.close()
    return path


def test_index_scope():
    assert len(exclusions.HELD_EXPORTS) == 4
    assert len(exclusions.EVALUATION_IDS) == 136
    assert len(exclusions.UNVERIFIED_IDS) == 382
    assert not exclusions.EVALUATION_IDS.intersection(exclusions.UNVERIFIED_IDS)
    assert len(set(exclusions.HELD_EXPORTS.values())) == 4
    assert all(len(bytes.fromhex(h)) == 32 for h in exclusions.EVALUATION_IDS)


def test_trainer_screens_single_and_later_inputs(tmp_path, blocked):
    clean = str(write(tmp_path / "clean.npz", ["fresh"]))
    held = str(write(tmp_path / "held.npz", [blocked]))
    exclusions.check_trainer_inputs(clean)
    exclusions.check_trainer_inputs([clean])
    for inputs in (held, [clean, held]):
        with pytest.raises(TrainingExclusion):
            exclusions.check_trainer_inputs(inputs)


def test_human_quarantine_keeps_label_but_cannot_be_selected():
    from app.training.export_source_policy import _categorize_game_source, source_is_eligible

    human = {"source": "human_vs_ai_quarantine", "parity_status": "passed"}
    assert _categorize_game_source(human["source"]) == "human"
    for outer, inner in ((human, {}), ({"source": "selfplay"}, human)):
        assert not source_is_eligible(outer, inner, {"all"}, None)


@pytest.mark.parametrize(
    "spelling",
    [
        "gauntlet",
        "gauntlet_gumbel",
        "gauntlet_heuristic",
        "gauntlet_eval",
        "baseline_calibration",
        "BASELINE_CALIBRATION",
    ],
)
def test_rating_game_sources_are_reserved_and_excluded_from_selfplay(tmp_path, spelling):
    from app.training.export_source_policy import _categorize_game_source, source_is_eligible

    assert exclusions.source_is_reserved(spelling)
    assert _categorize_game_source(spelling) in {"gauntlet", "evaluation"}
    for outer, inner in (({"source": spelling}, {}), ({"source": "selfplay"}, {"source": spelling})):
        assert not source_is_eligible(outer, inner, {"selfplay"}, None)

    db = replay_db(
        tmp_path / f"{spelling.lower()}.db",
        [
            ("rated_col", spelling, None, 0),
            ("rated_meta", "selfplay", json.dumps({"source": spelling}), 0),
            ("practice", "selfplay", None, 0),
        ],
    )
    assert exclusions.reserved_in_sources([db]) == {"rated_col", "rated_meta"}


@pytest.mark.parametrize("practice_source", ["selfplay", "whole_turn_selfplay", "gumbel_selfplay", "", None])
def test_practice_sources_are_not_reserved(practice_source):
    assert not exclusions.source_is_reserved(practice_source)


def test_renamed_and_aliased_original(tmp_path, monkeypatch):
    p = tmp_path / "relabelled.npz"
    p.write_bytes(b"held")
    monkeypatch.setattr(exclusions, "HELD_EXPORTS", {4: sha(b"held")})
    symlink = tmp_path / "archive.npz"
    symlink.symlink_to(p)
    hard = tmp_path / "hard.npz"
    hard.hardlink_to(p)
    for name in (p, hard, symlink):
        with pytest.raises(TrainingExclusion, match="March export"):
            exclusions.check_training_input(name)
        with pytest.raises(TrainingExclusion):
            exclusions.check_export_path(name.with_suffix(""), noncanonical=False)
    other = tmp_path / "same-length.npz"
    other.write_bytes(b"safe")
    exclusions.check_original(other)
    assert p.read_bytes() == b"held"


def test_unsafe_analysis_target(tmp_path):
    link = tmp_path / "experimental_ok.npz"
    link.symlink_to(tmp_path / "canonical.npz")
    with pytest.raises(SystemExit, match="experimental_"):
        exclusions.check_export_path(link.with_suffix(""), noncanonical=True)
    candidate = write(tmp_path / "experimental_new.npz", ["safe"])
    with pytest.raises(TrainingExclusion, match="Analysis-only"):
        exclusions.check_training_input(candidate)
    exclusions.check_training_input(candidate, analysis_read=True)


@pytest.mark.parametrize("dtype", [object, "U32", "S32"])
def test_renamed_split_member_blocked_by_both_readers(tmp_path, blocked, dtype):
    from app.training.data_loader import StreamingDataLoader
    from app.training.datasets import RingRiftDataset

    good = write(tmp_path / "a.npz", np.array(["safe", "safe"], dtype=dtype))
    bad = write(tmp_path / "b.npz", np.array([blocked, blocked], dtype=dtype))
    exclusions.check_training_input(good)
    with pytest.raises(TrainingExclusion, match="evaluation"):
        RingRiftDataset(str(bad))
    with pytest.raises(TrainingExclusion, match="evaluation"):
        StreamingDataLoader([str(good), str(bad)], batch_size=1)


@pytest.mark.parametrize("dtype", [object, "U32", "S32"])
def test_repacked_whole_id_set(tmp_path, monkeypatch, dtype):
    monkeypatch.setattr(exclusions, "UNVERIFIED_IDS", {sha(b"a")})
    exclusions.is_reserved_id.cache_clear()
    p = write(tmp_path / "republished.npz", np.array(["b", "a", "b"], dtype=dtype))
    with pytest.raises(TrainingExclusion, match="unverified"):
        exclusions.check_training_input(p)
    exclusions.is_reserved_id.cache_clear()


def test_ids_are_not_deserialized(tmp_path):
    target = tmp_path / "unwanted"

    class Trap:
        def __reduce__(self):
            return (Path.touch, (target,))

    bad = write(tmp_path / "repacked.npz", np.array([Trap()], dtype=object))
    with pytest.raises(TrainingExclusion):
        exclusions.check_training_input(bad)
    assert not target.exists()


@pytest.mark.parametrize("order", [False, True])
def test_multiple_databases_reserve_before_dedup(tmp_path, order, blocked):
    from scripts import build_canonical_training_pool_db as pool

    a = replay_db(
        tmp_path / "a.db",
        [
            ("x", "selfplay", None, 0),
            (blocked, "selfplay", None, 0),
            ("z", "selfplay", None, 0),
        ],
    )
    b = replay_db(
        tmp_path / "b.db",
        [
            ("x", "selfplay", '{"source":"Gauntlet"}', 1),
            ("y", "elo_tournament", None, 0),
            ("w", "soak_test", None, 0),
        ],
    )
    sources = [a, b] if order else [b, a]
    assert exclusions.reserved_in_sources(sources) == {"x", "y", "w", blocked}
    old = replay_db(tmp_path / "old.db", [("x", "selfplay", None, 0)])
    before = sha(old.read_bytes())
    with pytest.raises(ValueError, match="overlaps"):
        pool.build_pool(
            input_dbs=sources,
            output_db=old,
            holdout_db=None,
            quarantine_db=None,
            board_type="square8",
            num_players=4,
            require_completed=True,
            holdout_source_substrings=(),
            report_json=None,
            recheck_existing=False,
        )
    assert sha(old.read_bytes()) == before


@pytest.mark.parametrize(
    "metadata",
    [
        {"source": "GAUNTLET"},
        {"metadata_json": '{"source":"tournament"}'},
        {"metadata": {"source": "soak_test"}},
        {"metadata": {"gameId": "reserved"}},
        {"source": "selfplay", "id": "reserved"},
        {"db_game_id": "reserved"},
        {"dbGameId": "reserved"},
    ],
)
def test_jsonl_relabel_cannot_replace_output(tmp_path, metadata, blocked):
    from scripts import jsonl_to_npz

    record = {"board_type": "square8", "num_players": 4, "game_id": "renamed", **metadata}
    src = tmp_path / "relabelled.jsonl"
    src.write_text(json.dumps(record) + "\n")
    output = tmp_path / "verified.npz"
    output.write_bytes(b"prior")
    with pytest.raises(jsonl_to_npz.ConversionError, match="Reserved evaluation"):
        jsonl_to_npz.convert_jsonl_to_npz([src], output, "square8")
    assert output.read_bytes() == b"prior"


def test_resume_rejects_held_supplement_before_combination(tmp_path, blocked):
    from scripts import minimal_alphazero_loop as loop

    p = write(tmp_path / "iter_001.npz", ["fresh"])
    extra = tmp_path / "extras"
    extra.mkdir()
    supplement = write(extra / "old.npz", [blocked])
    output = tmp_path / "combined_001.npz"
    output.write_bytes(b"prior")
    with pytest.raises(TrainingExclusion):
        loop._prepare_training_data(p, 1, 1, set(), extra, {})
    write(supplement, ["different"])
    expected = {}
    receipt = {
        "iteration_sha256": sha(b"training"),
        "inputs": [
            {"path": str(supplement), "sha256": sha(b"original")},
        ],
    }
    loop._restore_input_receipts(receipt, p.name, expected, {1})
    with pytest.raises(ValueError, match="Supplemental input changed"):
        loop._prepare_training_data(p, 1, 1, set(), extra, expected)
    assert output.read_bytes() == b"prior"


def test_combination_requires_aligned_ids(tmp_path):
    from scripts import minimal_alphazero_loop as loop

    tagged = write(tmp_path / "first.npz", ["a"])
    unknown = tmp_path / "second.npz"
    np.savez(unknown, features=np.ones((1, 2, 8, 8)))
    output = tmp_path / "out.npz"
    with pytest.raises(ValueError, match="Incomplete game IDs"):
        loop._combine_npz_files([tagged, unknown], output)
    assert not output.exists()


@pytest.mark.parametrize("source", ["gauntlet", "tournament", "eval_game", "soak_test"])
def test_both_replay_readers_respect_both_source_labels(source, blocked):
    from app.training.export_source_policy import source_is_eligible

    for outer, inner in ((source, "selfplay"), ("selfplay", source)):
        assert not source_is_eligible({"source": outer}, {"source": inner}, {"selfplay"}, None)
    assert not source_is_eligible({"game_id": blocked.upper()}, {}, {"selfplay"}, None)
    assert source_is_eligible({"game_id": "fresh"}, {}, {"selfplay"}, None)


def test_direct_parallel_cli_requires_analysis_name(tmp_path, monkeypatch):
    import sys
    from scripts import export_replay_dataset_parallel as parallel

    target = tmp_path / "live.npz"
    target.write_bytes(b"unchanged")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export",
            "--db",
            "unused.db",
            "--board-type",
            "square8",
            "--num-players",
            "4",
            "--allow-noncanonical",
            "--output",
            str(target),
        ],
    )
    monkeypatch.setattr(parallel, "export_parallel", lambda **kw: pytest.fail("should not start"))
    with pytest.raises(SystemExit, match="experimental_"):
        parallel.main()
    assert target.read_bytes() == b"unchanged"


def test_stale_cache_entry_cannot_clear_reservation(tmp_path, monkeypatch, blocked):
    from unittest.mock import Mock
    from scripts import export_replay_dataset_parallel as parallel
    from app.models import BoardType

    target = write(tmp_path / "out.npz", [blocked])
    cache = Mock()
    cache.needs_export.return_value = False
    monkeypatch.setattr(parallel, "get_export_cache", lambda: cache)
    with pytest.raises(TrainingExclusion):
        parallel.export_parallel([], BoardType.SQUARE8, 4, str(target), use_cache=True)
    assert cache.needs_export.call_args.kwargs["export_context"]["evaluation_exclusions_version"] == 2
    cache.get_cache_info.assert_not_called()


@pytest.mark.parametrize("member", ["holdout", "quarantine", "alias", "soak"])
@pytest.mark.parametrize("recheck", [False, True])
def test_pool_never_readmits_reserved_id(tmp_path, monkeypatch, member, recheck, blocked):
    from scripts import build_canonical_training_pool_db as pool

    x = ("x", "selfplay", None, 0)
    holdout = replay_db(tmp_path / "held.db", [x] if member == "holdout" else [])
    quarantine = replay_db(tmp_path / "quar.db", [x] if member == "quarantine" else [])
    output = replay_db(tmp_path / "out.db", [])
    source = "run_self_play_soak.py" if member == "soak" else "selfplay"
    data = json.dumps({"db_game_id": blocked}) if member == "alias" else None
    inputs = replay_db(tmp_path / "in.db", [("x", source, data, 0), ("valid", "selfplay", None, 0)])
    copied = []
    monkeypatch.setattr(
        pool, "_attach_copy_detach", lambda **kw: copied.extend(kw["game_ids"]) if kw["dest_db"] == output else None
    )
    for name in (
        "_run_parity_summary",
        "_extract_gate_failures",
        "_extract_noncanonical_config_failures",
        "_extract_noncanonical_history_failures",
    ):
        monkeypatch.setattr(pool, name, lambda *args, **kw: {})
    params = dict(
        input_dbs=[inputs],
        output_db=output,
        holdout_db=holdout,
        quarantine_db=quarantine,
        board_type="square8",
        num_players=4,
        require_completed=True,
        holdout_source_substrings=(),
        report_json=None,
        recheck_existing=recheck,
    )
    pool.build_pool(**params)
    assert copied == ["valid"]
    params["output_db"] = replay_db(tmp_path / "overlap.db", [x])
    with pytest.raises(ValueError, match="overlaps"):
        pool.build_pool(**params)


def test_hdf5_paths_and_converters(tmp_path, blocked):
    h5py = pytest.importorskip("h5py")
    from app.training import datasets
    from app.training.data_loader import StreamingDataLoader
    from scripts import convert_npz_to_hdf5 as conversion

    source = write(tmp_path / "held.npz", [blocked])
    path = tmp_path / "dataset.h5"
    with h5py.File(path, "w") as out:
        out.create_dataset("features", data=np.zeros((1, 2, 8, 8)))
        out.create_dataset("game_ids", data=[blocked], dtype=h5py.string_dtype())
    digest = sha(path.read_bytes())
    for converter in (conversion.convert_npz_to_hdf5, datasets.convert_npz_to_hdf5):
        with pytest.raises(TrainingExclusion):
            converter(source, path)
        assert sha(path.read_bytes()) == digest
    with pytest.raises(TrainingExclusion):
        datasets.StreamingRingRiftDataset(str(path))
    with pytest.raises(TrainingExclusion):
        StreamingDataLoader([str(path)])
    good = write(tmp_path / "good.npz", ["a", "b"])
    verified = tmp_path / "clean.h5"
    assert datasets.convert_npz_to_hdf5(str(good), str(verified))
    exclusions.check_training_input(verified)
    with h5py.File(verified) as saved:
        assert list(saved["game_ids"].asstr()[:]) == ["a", "b"]


def test_cache_helper_preserves_ids_or_fails_closed(tmp_path, blocked):
    from app.training.export_cache import merge_npz_files

    first = write(tmp_path / "one.npz", ["a"])
    second = write(tmp_path / "two.npz", ["b", "c"])
    target = tmp_path / "merged.npz"
    assert merge_npz_files(first, second, target) == (3, 2)
    with np.load(target) as merged:
        assert list(merged["game_ids"]) == ["a", "b", "c"]
    before = target.read_bytes()
    write(second, [blocked])
    with pytest.raises(TrainingExclusion):
        merge_npz_files(first, second, target)
    np.savez(second, features=np.ones((1, 2, 8, 8)), values=np.ones(1))
    with pytest.raises(ValueError, match="Incomplete"):
        merge_npz_files(first, second, target)
    assert target.read_bytes() == before


@pytest.mark.parametrize("source", ["run_self_play_soak.py", "selfplay_soak"])
def test_soak_writer_aliases_are_excluded(source):
    from scripts import jsonl_to_npz

    assert jsonl_to_npz._game_id({"db_game_id": "real-id"}) == "real-id"
    with pytest.raises(jsonl_to_npz.ConversionError):
        jsonl_to_npz._check_split({"source": source})


def test_renamed_experimental_export_still_blocked(tmp_path):
    path = tmp_path / "renamed.npz"
    np.savez(path, game_ids=np.asarray(["clean"]), analysis_only=np.asarray(True))
    with pytest.raises(TrainingExclusion, match="Analysis-only"):
        exclusions.check_training_input(path)


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("already_in_pool", [True, False])
def test_late_quarantine_conflict_writes_neither_destination(tmp_path, monkeypatch, reverse, already_in_pool):
    from scripts import build_canonical_training_pool_db as pool

    x = ("x", "selfplay", None, 0)
    a = replay_db(tmp_path / "valid.db", [x])
    b = replay_db(tmp_path / "invalid.db", [x])
    out = replay_db(tmp_path / "out.db", [x] if already_in_pool else [])
    quarantine = replay_db(tmp_path / "quarantine.db", [])
    monkeypatch.setattr(pool, "_attach_copy_detach", lambda **kw: pytest.fail("premature copy"))
    monkeypatch.setattr(pool, "_run_parity_summary", lambda *args, **kw: {})
    monkeypatch.setattr(pool, "_extract_gate_failures", lambda *args, **kw: {})
    monkeypatch.setattr(pool, "_extract_noncanonical_config_failures", lambda *args, **kw: {})
    monkeypatch.setattr(
        pool, "_extract_noncanonical_history_failures", lambda db, ids, **kw: {"x": object()} if db == b else {}
    )
    sources = [b] if already_in_pool else [a, b]
    with pytest.raises(ValueError, match="Conflicting"):
        pool.build_pool(
            input_dbs=sources[::-1] if reverse else sources,
            output_db=out,
            holdout_db=None,
            quarantine_db=quarantine,
            board_type="square8",
            num_players=4,
            require_completed=True,
            holdout_source_substrings=(),
            report_json=None,
            recheck_existing=True,
        )


@pytest.mark.parametrize("source,flag", [("quarantine", 0), ("selfplay", 1)])
def test_excluded_copy_vetoes_training(tmp_path, source, flag):
    a = replay_db(tmp_path / "valid.db", [("x", "selfplay", None, 0)])
    b = replay_db(tmp_path / "other.db", [("x", source, None, flag)])
    for order in ([a, b], [b, a]):
        assert exclusions.reserved_in_sources(order) == {"x"}


def test_relative_supplement_survives_changed_working_directory(tmp_path, monkeypatch):
    from scripts import minimal_alphazero_loop as loop

    monkeypatch.chdir(tmp_path)
    Path("supp").mkdir()
    other = tmp_path / "other"
    other.mkdir()
    initial = write(tmp_path / "iter_001.npz", ["one"])
    extra = write(Path("supp/old.npz"), ["two"])
    _, receipt = loop._prepare_training_data(initial, 1, 1, set(), Path("supp"), {})
    assert receipt["inputs"][-1]["path"] == str(extra.resolve())
    write(extra, ["changed"])
    monkeypatch.chdir(other)
    expected = {}
    loop._restore_input_receipts(receipt, initial.name, expected, {1})
    with pytest.raises(ValueError, match="Supplemental input changed"):
        loop._prepare_training_data(initial, 1, 1, set(), tmp_path / "supp", expected)
    receipt["inputs"][-1]["path"] = str(extra)
    with pytest.raises(ValueError, match="Ambiguous supplemental"):
        loop._restore_input_receipts(receipt, initial.name, {}, {1})


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("same", [True, False])
def test_pool_does_not_splice_duplicate_games(tmp_path, monkeypatch, reverse, same):
    from scripts import build_canonical_training_pool_db as pool

    a, b = [replay_db(tmp_path / name, [("x", "selfplay", None, 0)]) for name in ("a.db", "b.db")]
    for path in [a, b]:
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER)")
            db.execute("INSERT INTO game_moves VALUES ('x',0)")
            if not same and path == b:
                db.execute("INSERT INTO game_moves VALUES ('x',1)")
        db.close()
    out = replay_db(tmp_path / "out.db", [])
    copied = []
    monkeypatch.setattr(pool, "_attach_copy_detach", lambda **kw: copied.extend(kw["game_ids"]))
    for name in (
        "_run_parity_summary",
        "_extract_gate_failures",
        "_extract_noncanonical_config_failures",
        "_extract_noncanonical_history_failures",
    ):
        monkeypatch.setattr(pool, name, lambda *args, **kw: {})
    params = dict(
        input_dbs=[b, a] if reverse else [a, b],
        output_db=out,
        holdout_db=None,
        quarantine_db=None,
        board_type="square8",
        num_players=4,
        require_completed=True,
        holdout_source_substrings=(),
        report_json=None,
        recheck_existing=False,
    )
    if same:
        pool.build_pool(**params)
        assert copied == ["x"]
    else:
        with pytest.raises(ValueError, match="Conflicting duplicate"):
            pool.build_pool(**params)
        assert copied == []


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_late_jsonl_reservation_precedes_filters(tmp_path, separate, reverse):
    from scripts import jsonl_to_npz as export

    lines = [
        json.dumps(dict(board_type=board, game_id="X", source=label)) + "\n"
        for board, label in (("square8", "selfplay"), ("hex8", "gauntlet"))
    ]
    if reverse:
        lines.reverse()
    files = [tmp_path / "one.jsonl"]
    if separate:
        files.append(tmp_path / "two.jsonl")
        files[0].write_text(lines[0])
        files[1].write_text(lines[1])
    else:
        files[0].write_text("".join(lines))
    with pytest.raises(export.ConversionError, match="Reserved"):
        export.convert_jsonl_to_npz(files, tmp_path / "out.npz", "square8", max_games=1)
    assert not (tmp_path / "out.npz").exists()


def test_hdf5_under_unknown_extension(tmp_path, blocked):
    h5py = pytest.importorskip("h5py")
    from app.training.datasets import StreamingRingRiftDataset

    file = tmp_path / "rows.data"
    with h5py.File(file, "w") as archive:
        archive.create_dataset("game_ids", data=[blocked], dtype=h5py.string_dtype())
        archive.create_dataset("features", data=np.zeros((1, 2, 8, 8)))
    with pytest.raises(TrainingExclusion):
        StreamingRingRiftDataset(str(file))


def test_data_merge_preserves_targets_and_identity(tmp_path):
    from app.training.data_loader import merge_data_files

    p = tmp_path / "input.npz"
    out = tmp_path / "out.npz"
    np.savez(
        p,
        game_ids=["a", "b"],
        values_mp=[[1, -1, 0, 0], [-1, 1, 0, 0]],
        num_players=[4, 4],
        features=np.ones((2, 2, 8, 8)),
        globals=np.ones((2, 5)),
        values=np.array([1, -1]),
        policy_indices=np.ones((2, 1), dtype=np.int32),
        policy_values=np.ones((2, 1)),
    )
    assert merge_data_files([str(p)], str(out)) == 2
    with np.load(out) as merged, np.load(p) as original:
        for key in ("values_mp", "num_players", "game_ids"):
            np.testing.assert_array_equal(merged[key], original[key])


@pytest.mark.parametrize("version", [4, 5, 6, 7])
def test_checkpoint_before_cross_input_checks_refused(tmp_path, version, monkeypatch):
    from scripts import jsonl_to_npz as export

    src = tmp_path / "source.jsonl"
    src.write_text("{}\n")
    prior = tmp_path / "prior.npz"
    prior.write_bytes(b"previous output")
    snapshot = tmp_path / "checkpoint"
    restore = export.CheckpointManager.restore

    def load_earlier(self, resume, job):
        assert job["version"] == 8
        self.progress_file.write_text(json.dumps({"job": dict(job, version=version)}))
        return restore(self, resume, job)

    monkeypatch.setattr(export.CheckpointManager, "restore", load_earlier)
    with pytest.raises(export.ConversionError, match="version"):
        export.convert_jsonl_to_npz([src], prior, "square8", checkpoint_dir=snapshot, resume=True)
    assert prior.read_bytes() == b"previous output"
