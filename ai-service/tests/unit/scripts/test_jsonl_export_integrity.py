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
from scripts.generate_final_ranking_cases import build_position


def play(seed):
    rng = random.Random(seed)
    rules = get_rules_engine(force_new=True)
    state = create_initial_state(BoardType.SQUARE8, 3)
    start = serialize_game_state(state)
    moves = []
    while state.game_status == GameStatus.ACTIVE and len(moves) < 600:
        move = rng.choice(rules.get_valid_moves(state, state.current_player))
        moves.append(serialize_move(move))
        state = GameEngine.apply_move(state, move, trace_mode=True)
    assert state.game_status == GameStatus.COMPLETED
    return dict(board_type="square8", num_players=3, winner=state.winner, initial_state=start, moves=moves)


@pytest.fixture(scope="module")
def game():
    record = play(430)
    assert any(m.get("eliminationContext") == "line" for m in record["moves"])
    return record


@pytest.fixture(scope="module")
def second_game():
    return play(431)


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
        export.convert_jsonl_to_npz([bad], dst, "square8", gpu_selfplay_mode=gpu)
    assert dst.read_bytes() == old
    stats = export.convert_jsonl_to_npz([src, bad], dst, "square8", gpu_selfplay_mode=gpu)
    assert (stats.games_processed, sum(stats.games_left_out.values())) == (1, 1)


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


def test_multi_input_caps_and_resume_at_file_boundary(tmp_path, monkeypatch, game, second_game):
    src = write(tmp_path / "one.jsonl", dict(game, game_id="one"))
    # Explicit filters skip an unselected board without trying to replay it.
    other = write(tmp_path / "two.jsonl", {"board_type": "hex8"})
    with other.open("a") as f:
        f.write(json.dumps(dict(second_game, game_id="two")) + "\n")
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
        assert len(data["features"]) == len(game["moves"]) + len(second_game["moves"])
        assert data["game_ids"].tolist() == ["two"] * len(second_game["moves"]) + ["one"] * len(game["moves"])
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
        assert len(data["features"]) == len(game["moves"]) + len(second_game["moves"])
        assert data["game_ids"].tolist() == ["two"] * len(second_game["moves"]) + ["one"] * len(game["moves"])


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
        return SimpleNamespace(games_skipped_error=1, games_processed=0, games_left_out={}, copies_left_out={})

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
def test_checkpoint_disk_error_preserves_last_boundary(tmp_path, game, second_game, monkeypatch, failure):
    files = [write(tmp_path / f"{i}.jsonl", dict(record, game_id=str(i))) for i, record in enumerate((game, second_game))]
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
        assert len(data["values"]) == len(game["moves"]) + len(second_game["moves"])


@pytest.mark.parametrize("gpu", [False, True])
def test_one_valid_game_cannot_mask_a_game_with_no_samples(tmp_path, game, second_game, gpu):
    output = tmp_path / "current.npz"
    output.write_bytes(b"previous")
    no_targets = dict(second_game, moves=[dict(m, policy_target=False) for m in second_game["moves"]])
    files = [write(tmp_path / "game.jsonl", game), write(tmp_path / "no-labels.jsonl", no_targets)]
    with pytest.raises(export.ConversionError):
        export.convert_jsonl_to_npz(files, output, "square8", gpu_selfplay_mode=gpu)
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("gpu", [False, True])
def test_policy_normalizes_before_narrowing_and_merges_aliases(tmp_path, game, gpu):
    moves = [dict(m) for m in game["moves"]]
    moves[0]["mcts_policy"] = {"0": 1e40, "1": 1.0}
    moves[1]["mctsPolicy"] = {"0": 1e-80, "1": 1e-80}
    moves[2]["mcts_policy"] = {"0": 2e38, "1": 1e38, "01": 1e38}
    src = write(tmp_path / "in.jsonl", dict(game, moves=moves))
    dst = tmp_path / "experimental_policy.npz"
    export.convert_jsonl_to_npz([src], dst, "square8", gpu_selfplay_mode=gpu)
    with np.load(dst, allow_pickle=True) as data:
        ids = data["game_ids"]
        assert ids.shape == (len(moves),) and len(set(ids)) == 1
        assert ids[0] == export._game_id(dict(game, moves=moves))
        indices, weights = data["policy_indices"], data["policy_values"]
        for i, expected in enumerate(([1, 1e-40], [0.5, 0.5], [0.5, 0.5])):
            assert list(indices[i]) == [0, 1]
            row = np.asarray(weights[i], dtype=np.float32)
            assert np.isfinite(row).all() and (row >= 0).all()
            assert row.sum() == pytest.approx(1)
            np.testing.assert_allclose(row, expected, rtol=1e-5)


@pytest.mark.parametrize("gpu", [False, True])
def test_invalid_soft_target_preserves_previous_publication(tmp_path, game, second_game, gpu):
    moves = [dict(m) for m in second_game["moves"]]
    moves[2]["mcts_policy"] = {"0": float("inf"), "1": 1.0}
    src = write(tmp_path / "good.jsonl", game)
    bad = write(tmp_path / "bad.jsonl", dict(second_game, moves=moves))
    dst = tmp_path / "prior.npz"
    dst.write_bytes(b"last good publication")
    with pytest.raises(export.ConversionError):
        export.convert_jsonl_to_npz([src, bad], dst, "square8", gpu_selfplay_mode=gpu)
    assert dst.read_bytes() == b"last good publication"


@pytest.mark.parametrize("policy", [
    {"0": float("nan"), "1": 1}, {"0": float("-inf")}, {"0": -0.2, "1": 1.2},
    {"1": 0}, {"0": 1e308, "1": 1e308}, {"unknown": float("inf"), "1": 1},
    {"1": True}, {"1": "2"}, {"1": None}, {"-1": 1}, {"99999999": 1},
    {"unmapped": 1}, {"unmapped": 0.5, "0": 0.5}, {}, [], None,
])
def test_invalid_policy_cannot_be_filtered_or_replaced_with_hard_target(policy):
    state = create_initial_state(BoardType.SQUARE8, 3)
    with pytest.raises(ValueError):
        export._policy_target({"move": {"mctsPolicy": policy}}, state)


def test_eliminated_players_share_last_place_in_all_exporters():
    state = build_position(2, [(0, 0), (0, 0)])
    expected = [1 / 3, 1, -1, -1]
    np.testing.assert_allclose(export.compute_multi_player_values(state, 4), expected)
    np.testing.assert_allclose(export._rank_aware_targets_from_final_state(state, 4).values_vec, expected)


@pytest.mark.parametrize("kind", ["overtaking_capture", "continue_capture_segment"])
def test_legacy_capture_uses_the_only_legal_target_and_rejects_an_empty_ray(kind):
    from app.models import Position, RingStack

    state = create_initial_state(BoardType.SQUARE8, 2)
    for x, player in ((0, 1), (1, 2)):
        pos = Position(x=x, y=0)
        state.board.stacks[pos.to_key()] = RingStack(
            position=pos, rings=[player], stack_height=1, cap_height=1, controlling_player=player,
        )
    move = export.parse_move(dict(type=kind, player=1, from_pos=[0, 0], to=[0, 4]))
    assert move.capture_target is None
    target = Position(x=1, y=0)
    assert export._resolve_capture(state, move).capture_target == target
    del state.board.stacks[target.to_key()]
    with pytest.raises(ValueError, match="unique legal target"):
        export._resolve_capture(state, move)


def test_game_grouping_does_not_depend_on_file_order_or_label():
    game = {"moves": [{"type": "place_ring", "player": 2}], "board_type": "square8"}
    assert export._game_id(game) == export._game_id(dict(board_type="square8", winner=1, moves=game["moves"]))
    assert export._game_id(game) != export._game_id(dict(game, moves=[]))
    assert export._game_id(dict(game, gameId="fixture")) == "fixture"
    assert export._game_id(dict(game, game_id=0)) == "0"


@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("skip", ["stride", "opponent", "unencodable"])
def test_even_skipped_move_corruption_blocks_publication(tmp_path, game, gpu, skip, monkeypatch):
    moves = [dict(m) for m in game["moves"]]
    moves[-2]["mcts_policy"] = {"0": float("nan"), "1": 1}
    stride = 1
    if skip == "stride":
        stride = len(moves)
    elif skip == "opponent":
        moves[-2]["policy_target"] = False
    else:
        original = export.encode_move_for_board
        ignored = export.parse_move(moves[-2])
        monkeypatch.setattr(
            export, "encode_move_for_board",
            lambda move, board: export.INVALID_MOVE_INDEX if move.id == ignored.id else original(move, board),
        )
    path = write(tmp_path / "late.jsonl", dict(game, moves=moves))
    dst = tmp_path / "live.npz"
    dst.write_bytes(b"keep")
    with pytest.raises(export.ConversionError):
        export.convert_jsonl_to_npz([path], dst, "square8", gpu_selfplay_mode=gpu, sample_every=stride)
    assert dst.read_bytes() == b"keep"


def test_policy_absence_and_named_moves():
    from app.training.mcts_labeling import build_move_key

    state = create_initial_state(BoardType.SQUARE8, 3)
    assert export._policy_target({}, state) is None
    assert export._policy_target({"mcts_policy": {}, "policy_target": False}, state) is None
    with pytest.raises(ValueError, match="Multiple"):
        export._policy_target({"mcts_policy": {"0": 1}, "move": {"mctsPolicy": {"0": 0}}}, state)
    # The legacy placement key omits ring count. One name can mean three slots.
    first = GameEngine.get_valid_moves(state, 1)[0]
    with pytest.raises(ValueError, match="Unmapped"):
        export._policy_target({"mcts_policy": {build_move_key(first): 1}}, state)
    state = GameEngine.apply_move(state, first, trace_mode=True)
    keys = list(dict.fromkeys(build_move_key(m) for m in GameEngine.get_valid_moves(state, 1)))[:2]
    policy = dict(zip(keys, [1e-80, 3e-80], strict=True))
    indices, weights = export._policy_target({"mcts_policy": policy}, state)
    assert len(set(indices)) == 2
    np.testing.assert_allclose(weights, [0.25, 0.75])
