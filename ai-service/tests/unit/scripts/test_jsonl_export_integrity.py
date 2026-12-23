"""Reproduce a real line decision and drive the public conversion and batch boundaries."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.rules.factory import get_rules_engine
from app.rules.serialization import serialize_game_state, serialize_move
from app.training.initial_state import create_initial_state
from scripts import jsonl_to_npz as export


@pytest.fixture(scope="module")
def game():
    rng = random.Random(430)
    rules = get_rules_engine(force_new=True)
    state = create_initial_state(BoardType.SQUARE8, 3)
    start = serialize_game_state(state)
    moves = []
    while state.game_status == GameStatus.ACTIVE and len(moves) < 600:
        move = rng.choice(rules.get_valid_moves(state, state.current_player))
        moves.append(serialize_move(move))
        state = GameEngine.apply_move(state, move, trace_mode=True)
    assert state.game_status == GameStatus.COMPLETED
    assert any(m.get("eliminationContext") == "line" for m in moves)
    return dict(board_type="square8", num_players=3, winner=state.winner, initial_state=start, moves=moves)


def write(path, record):
    path.write_text(json.dumps(record) + "\n")
    return path


@pytest.mark.parametrize("gpu", [False, True])
def test_payment_replay_and_late_corruption(tmp_path, game, gpu):
    src = write(tmp_path / "valid.jsonl", game)
    dst = tmp_path / "current.npz"
    stats = export.convert_jsonl_to_npz([src], dst, "square8", gpu_selfplay_mode=gpu)
    assert stats.games_processed == 1 and stats.positions_extracted == len(game["moves"])
    old = dst.read_bytes()
    invalid = json.loads(src.read_text())
    payment = next(m for m in invalid["moves"] if m.get("eliminationContext") == "line")
    payment["eliminatedRings"][0]["count"] = 2
    bad = write(tmp_path / "bad.jsonl", invalid)
    with pytest.raises(export.ConversionError):
        export.convert_jsonl_to_npz([src, bad], dst, "square8", gpu_selfplay_mode=gpu)
    assert dst.read_bytes() == old


@pytest.mark.parametrize("count", [True, 1.0, "1", -1, 0])
def test_payment_cannot_be_coerced(count):
    with pytest.raises(ValueError):
        export.parse_move(
            dict(
                type="eliminate_rings_from_stack",
                player=1,
                eliminationContext="line",
                eliminatedRings=[dict(player=1, count=count)],
            )
        )


def test_recovery_choices_survive_wrappers_and_aliases():
    move = dict(
        move_type="RECOVERY_SLIDE",
        player=1,
        recoveryMode="fallback",
        extraction_stacks=["1,0"],
        from_pos=[3, 3],
        to_pos=[2, 3],
        option=1,
    )
    result = export.parse_move({"move": move})
    assert result.recovery_mode == "fallback" and result.extraction_stacks == ("1,0",)
    assert result.recovery_option == 1 and result.to.to_key() == "3,2"
    with pytest.raises(ValueError):
        export.parse_move(dict(move, extractionStacks=["0,0"]))
    with pytest.raises(ValueError):
        export.parse_move(dict(move, extraction_stacks=[]))
    free = export.parse_move(
        dict(move, recoveryMode="line", option=2, extraction_stacks=[], collapsePositions=[{"x": 3, "y": 2}])
    )
    assert free.extraction_stacks == () and free.collapse_positions[0].to_key() == "3,2"


def test_multi_input_caps_and_resume_at_file_boundary(tmp_path, monkeypatch, game):
    src = write(tmp_path / "one.jsonl", dict(game, game_id="one"))
    # Explicit filters skip an unselected board without trying to replay it.
    other = write(tmp_path / "two.jsonl", {"board_type": "hex8"})
    with other.open("a") as f:
        f.write(json.dumps(dict(game, game_id="two")) + "\n")
    output = tmp_path / "out.npz"
    args = [
        "jsonl_to_npz",
        "--input",
        str(other),
        "--input",
        str(src),
        "--input",
        str(other),
        "--output",
        str(output),
        "--board-type",
        "square8",
        "--num-players",
        "3",
    ]
    monkeypatch.setattr(sys, "argv", args)
    export.main()
    with np.load(output) as data:
        assert len(data["features"]) == 2 * len(game["moves"])
    capped = export.convert_jsonl_to_npz([other, src], output, "square8", max_games=1)
    assert (capped.games_processed, capped.files_processed, capped.games_skipped_filter) == (1, 1, 1)

    parts = tmp_path / "chunks"
    kwargs = dict(checkpoint_dir=parts, checkpoint_interval=1)
    previous = output.read_bytes()
    real = export.process_jsonl_file

    def interrupt(**kw):
        if kw["filepath"] == src.resolve():
            raise InterruptedError
        return real(**kw)

    with monkeypatch.context() as patch:
        patch.setattr(export, "process_jsonl_file", interrupt)
        with pytest.raises(InterruptedError):
            export.convert_jsonl_to_npz([other, src], output, "square8", **kwargs)
    assert output.read_bytes() == previous
    with pytest.raises(export.ConversionError):
        export.convert_jsonl_to_npz([src, other], output, "square8", resume=True, **kwargs)
    sentinel = parts / "keep"
    sentinel.touch()
    report = export.convert_jsonl_to_npz([other, src], output, "square8", resume=True, **kwargs)
    assert (report.games_processed, report.files_processed, report.games_skipped_filter) == (2, 2, 1)
    assert sentinel.exists()
    with np.load(output) as data:
        assert len(data["features"]) == 2 * len(game["moves"])


@pytest.mark.parametrize("record", ["{", "[]", "{}", "", '{"board_type":"hex8"}'])
def test_empty_or_malformed_inputs_never_publish(tmp_path, record):
    src = tmp_path / "in.jsonl"
    src.write_text(record)
    with pytest.raises(export.ConversionError):
        export.convert_jsonl_to_npz([src], tmp_path / "absent.npz", "square8")
    assert not (tmp_path / "absent.npz").exists()


def test_failed_write_preserves_current_artifact(tmp_path, monkeypatch):
    path = tmp_path / "live.npz"
    path.write_bytes(b"original")

    def fail(stream, **columns):
        stream.write(b"partial")
        raise OSError("write failure")

    monkeypatch.setattr(np, "savez_compressed", fail)
    with pytest.raises(OSError):
        export._publish(path, dict(features=np.zeros((1, 1, 8, 8)), spatial_size=8))
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_p2p_only_advances_published_prefix(tmp_path, monkeypatch):
    from scripts.p2p.managers import data_pipeline_manager as pipeline

    manager = pipeline.DataPipelineManager(pipeline.DataPipelineConfig(jsonl_threshold_games=1))
    src = tmp_path / "in.jsonl"
    records = [dict(board_type="square8", num_players=3, game_id=i, moves=[1]) for i in range(101)]
    src.write_text("".join(json.dumps(r) + "\n" for r in records))
    args = ([src], tmp_path, tmp_path, tmp_path / "scripts" / "converter.py", "square8", 3)
    marker = tmp_path / ".jsonl_to_npz_square8_3p.json"
    batches = []

    def convert(cmd, **kw):
        batch = Path(cmd[cmd.index("--input") + 1])
        batches.append([json.loads(line)["game_id"] for line in batch.read_text().splitlines()])
        if len(batches) == 1:
            return SimpleNamespace(returncode=1, stderr="bad input")
        Path(cmd[cmd.index("--output") + 1]).write_bytes(b"npz")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pipeline.subprocess, "run", convert)
    with pytest.raises(ValueError):
        manager._export_jsonl_batch(*args)
    assert not marker.exists()
    assert manager._export_jsonl_batch(*args)
    assert manager._export_jsonl_batch(*args)
    assert not manager._export_jsonl_batch(*args)
    assert batches == [list(range(100)), list(range(100)), [100]]
    assert json.loads(marker.read_bytes())[str(src)]["games"] == 101
    write(src, dict(records[0], game_id="changed"))
    with pytest.raises(ValueError):
        manager._export_jsonl_batch(*args)


def test_supplemental_loss_publishes_nothing_and_marks_nothing(tmp_path, monkeypatch):
    from scripts import ingest_policy_selfplay as ingest

    path = write(
        tmp_path / "games.jsonl",
        dict(
            game_id="new",
            board_type="square8",
            num_players=3,
            status="completed",
            moves=[dict(policy_target=True, mcts_policy={"1": 0.5, "2": 0.5})],
        ),
    )
    state = tmp_path / "state"
    state.mkdir()
    (state / "processed_sources.txt").write_text(str(path.resolve()) + "\n")

    def incomplete(files, output, *args, **kwargs):
        output.write_bytes(b"incomplete")
        return SimpleNamespace(games_skipped_error=1, games_processed=0)

    monkeypatch.setattr(ingest, "convert_jsonl_to_npz", incomplete)
    with pytest.raises(ValueError, match="account for every"):
        ingest.ingest_policy_selfplay_files(
            input_paths=[path],
            output_dir=tmp_path / "out",
            state_dir=state,
            board_type="square8",
            num_players=3,
            policy_entropy_threshold=0.0,
        )
    assert not list((tmp_path / "out").glob("*.npz"))
    assert not (state / "seen_game_ids.txt").exists()
    assert (state / "processed_sources.txt").read_text() == str(path.resolve()) + "\n"


@pytest.mark.parametrize("pos", [{}, {"x": 0}, {"y": 0}, {"x": True, "y": 0}, [], [0], [0, 0, 0, 0], [0.0, 0]])
def test_collapse_positions_cannot_default_to_origin(pos):
    move = dict(type="recovery_slide", player=1, recoveryMode="line", recoveryOption=2)
    for alias in ("collapsePositions", "collapse_positions"):
        with pytest.raises(ValueError):
            export.parse_move({**move, alias: [pos]})
    assert export.parse_move(dict(move, collapsePositions=[[0, 0]])).collapse_positions[0].to_key() == "0,0"


def test_alias_cannot_hide_boolean_payment():
    with pytest.raises(ValueError):
        export.parse_move(dict(
            type="eliminate_rings_from_stack", player=1, eliminationContext="line",
            eliminatedRings=[dict(player=1, count=1)], eliminated_rings=[dict(player=1, count=True)],
        ))


@pytest.mark.parametrize("failure", ["chunk", "cursor"])
def test_checkpoint_disk_error_preserves_last_boundary(tmp_path, game, monkeypatch, failure):
    files = [write(tmp_path / f"{i}.jsonl", dict(game, game_id=str(i))) for i in (1, 2)]
    output = tmp_path / "current.npz"
    output.write_bytes(b"previous")
    parts = tmp_path / "parts"
    opts = dict(checkpoint_dir=parts, checkpoint_interval=1)
    save, replace = np.savez_compressed, export.os.replace

    def fail_chunk(stream, **kwargs):
        if (parts / "progress.json").exists():
            stream.write(b"partial")
            raise OSError("disk full")
        return save(stream, **kwargs)

    def fail_cursor(source, target):
        if Path(target) == parts / "progress.json" and Path(target).exists():
            raise OSError("disk full")
        return replace(source, target)

    with monkeypatch.context() as patch:
        if failure == "chunk":
            patch.setattr(np, "savez_compressed", fail_chunk)
        else:
            patch.setattr(export.os, "replace", fail_cursor)
        with pytest.raises(export.ConversionError, match="Failed to save chunk"):
            export.convert_jsonl_to_npz(files, output, "square8", **opts)
    assert output.read_bytes() == b"previous"
    assert {p.name for p in parts.iterdir()} == {"progress.json", "chunk_0000.npz"}
    stats = export.convert_jsonl_to_npz(files, output, "square8", resume=True, **opts)
    assert stats.games_processed == 2
    with np.load(output) as data:
        assert len(data["values"]) == 2 * len(game["moves"])


@pytest.mark.parametrize("gpu", [False, True])
def test_one_valid_game_cannot_mask_a_game_with_no_samples(tmp_path, game, gpu):
    output = tmp_path / "current.npz"
    output.write_bytes(b"previous")
    no_targets = dict(game, moves=[dict(m, policy_target=False) for m in game["moves"]])
    files = [write(tmp_path / "game.jsonl", game), write(tmp_path / "no-labels.jsonl", no_targets)]
    with pytest.raises(export.ConversionError):
        export.convert_jsonl_to_npz(files, output, "square8", gpu_selfplay_mode=gpu)
    assert output.read_bytes() == b"previous"
