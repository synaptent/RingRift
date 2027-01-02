"""Terminal JSONL inference must follow the entire recording, including R100."""

import json
from collections import Counter

import pytest

from app.models import BoardType, GamePhase, Position, RingStack
from app.rules.serialization import serialize_game_state
from app.training.initial_state import create_initial_state
from app.training.replay_filter import OTHER_WINNER, replay_problem
from app.training.search_policy import policy_moves
from scripts import replay_infer_termination as infer


def game(kind=BoardType.SQUARE8):
    # The only stack is trapped and the player has to pay ring 18.
    state = create_initial_state(board_type=kind, num_players=2)
    state.current_phase = GamePhase.FORCED_ELIMINATION
    state.players[0].rings_in_hand = 0
    state.players[0].eliminated_rings = state.total_rings_eliminated = 17
    state.board.eliminated_rings[1] = 17
    origin = Position(x=0, y=0, z=0 if kind == BoardType.HEX8 else None)
    state.board.stacks[origin.to_key()] = RingStack(
        position=origin, rings=[1], stack_height=1, cap_height=1, controlling_player=1
    )
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            if not (x or y):
                continue
            if kind == BoardType.HEX8 and abs(x + y) > 1:
                continue
            if kind == BoardType.SQUARE8 and min(x, y) < 0:
                continue
            pos = Position(x=x, y=y, z=-x - y if kind == BoardType.HEX8 else None)
            state.board.collapsed_spaces[pos.to_key()] = 2
    [last] = policy_moves(state)
    return {
        "board_type": kind.value,
        "num_players": 2,
        "initial_state": serialize_game_state(state),
        "moves": [last.model_dump(mode="json", by_alias=True)],
    }


@pytest.mark.parametrize("kind", [BoardType.SQUARE8, BoardType.HEX8])
def test_actual_engine_reaches_victory_by_explicit_forced_elimination(kind):
    result = infer.replay_game(game(kind))
    assert result.success, result.error
    assert (result.winner, result.termination_reason) == (1, "status:completed:elimination")
    assert (result.moves_replayed, result.final_phase) == (1, "game_over")


@pytest.mark.parametrize(
    "issue",
    ["bad_row", "wrong_player", "wrong_target", "extra_move", "count", "winner", "players", "board", "missing_opening"],
)
def test_never_label_a_broken_game(issue):
    record = game()
    [last] = record["moves"]
    if issue == "bad_row":
        record["moves"].insert(0, None)
    elif issue == "wrong_player":
        last["player"] = 2
    elif issue == "wrong_target":
        last["to"] = {"x": 1, "y": 1}
    elif issue == "extra_move":
        record["moves"].append(last)
    elif issue == "count":
        record["total_moves"] = 2
    elif issue == "winner":
        record["winner"] = 2
    elif issue == "players":
        record["num_players"] = 3
    elif issue == "board":
        record["board_type"] = "hex8"
    else:
        record["initial_state"] = {}
    result = infer.replay_game(record)
    assert not result.success
    assert result.error
    assert result.termination_reason is None


def test_legacy_opening_is_not_a_timeout_or_victory():
    record = {
        "board_size": 8,
        "num_players": 2,
        "moves": [{"type": "place_ring", "player": 1, "to": {"x": 0, "y": 0}, "placementCount": 1}],
    }
    result = infer.replay_game(record)
    assert not result.success
    assert result.error == "not_over"


def test_mixed_rows_preserve_failed_and_already_classified_records(tmp_path):
    path = tmp_path / "old.jsonl"
    dest = tmp_path / "new.jsonl"
    good = json.loads(json.dumps(game()))
    rows = [dict(good, winner=2), good, dict(good, victory_type="territory")]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stats = Counter()
    infer.process_file(path, dest, stats)
    failed, upgraded, unchanged = map(json.loads, dest.read_text().splitlines())
    assert failed == rows[0]
    assert unchanged == rows[2]
    assert upgraded == dict(
        good, winner=1, termination_reason="status:completed:elimination", _inferred_from_replay=True
    )
    assert stats["replayed_success"] == stats["already_has_termination"] == stats["replay_failed"] == 1


def test_malformed_rows_cannot_be_erased_in_place(tmp_path):
    path = tmp_path / "games.jsonl"
    data = json.dumps(game()) + "\n{\n"
    path.write_text(data)
    with pytest.raises(ValueError, match=r"games\.jsonl:2"):
        infer.process_file(path, path, Counter())
    assert path.read_text() == data


def test_replay_filter_still_checks_winner_and_refuses_a_disagreeing_snapshot():
    record = game()
    start = infer._opening(record)
    moves = [infer._recorded_move(record["moves"][0])]
    assert replay_problem(start, moves, 1) is None
    assert replay_problem(start, moves, 2) == OTHER_WINNER
    record["finalState"] = record["initial_state"]
    assert not infer.replay_game(record).success


def test_unsupported_joined_board_is_never_treated_as_planar():
    record = game()
    record["initial_state"]["board"]["edges"] = {"left": "right"}
    assert not infer.replay_game(record).success


def test_external_endings_must_not_be_replaced():
    assert not infer.needs_replay({"termination_reason": "timeout"})
    assert not infer.needs_replay({"config": {"termination_reason": "status:abandoned"}})
    assert infer.needs_replay({"config": "square8_2p", "termination_reason": "status:completed:unknown"})


def test_in_place_keeps_original_and_dry_run_writes_nothing(tmp_path):
    path = tmp_path / "games.jsonl"
    backup = tmp_path / "games.jsonl.bak"
    original = json.dumps(game()).encode()
    path.write_bytes(original)
    stats = Counter()
    infer.process_file(path, path, stats, dry_run=True)
    assert stats["needs_replay"] == 1 and not backup.exists()
    infer.process_file(path, path, stats)
    assert json.loads(path.read_bytes())["winner"] == 1
    assert backup.read_bytes() == original
    with pytest.raises(FileExistsError):
        infer.process_file(path, path, stats)
    assert backup.read_bytes() == original


def test_conflicting_winners_cannot_be_silently_rewritten(tmp_path):
    path = tmp_path / "games.jsonl"
    record = game()
    record["winner"] = 1
    original = '{"winner":2,' + json.dumps(record)[1:]
    path.write_text(original)
    with pytest.raises(ValueError, match="duplicate JSON field"):
        infer.process_file(path, path, Counter())
    assert path.read_text() == original
    assert not path.with_suffix(".jsonl.bak").exists()


def test_main_rejects_negative_limit_and_respects_limit_zero(tmp_path, monkeypatch, capsys):
    import sys

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    (in_dir / "a.jsonl").write_text(json.dumps(game()) + "\n")
    (in_dir / "b.jsonl").write_text(json.dumps(game()) + "\n")

    monkeypatch.setattr(sys, "argv", ["infer", "--input-dir", str(in_dir), "--dry-run", "--limit", "-1"])
    with pytest.raises(SystemExit) as exc:
        infer.main()
    assert exc.value.code == 2
    assert "--limit" in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", ["infer", "--input-dir", str(in_dir), "--dry-run", "--limit", "0"])
    infer.main()
    out = capsys.readouterr().out
    assert "Processing 0 file(s)..." in out
    assert "Total games: 0" in out


def test_main_rejects_missing_or_non_directory_input_dir(tmp_path, monkeypatch, capsys):
    import sys

    missing = tmp_path / "does_not_exist"
    monkeypatch.setattr(sys, "argv", ["infer", "--input-dir", str(missing), "--dry-run"])
    with pytest.raises(SystemExit) as exc:
        infer.main()
    assert exc.value.code == 2
    assert "input-dir" in capsys.readouterr().err.lower()

    not_dir = tmp_path / "file.jsonl"
    not_dir.write_text("{}\n")
    monkeypatch.setattr(sys, "argv", ["infer", "--input-dir", str(not_dir), "--dry-run"])
    with pytest.raises(SystemExit) as exc:
        infer.main()
    assert exc.value.code == 2


def test_main_skips_directories_named_dot_jsonl(tmp_path, monkeypatch, capsys):
    import sys

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    (in_dir / "subdir.jsonl").mkdir()
    (in_dir / "real.jsonl").write_text(json.dumps(game()) + "\n")

    monkeypatch.setattr(sys, "argv", ["infer", "--input-dir", str(in_dir), "--dry-run"])
    infer.main()
    out = capsys.readouterr().out
    assert "Processing 1 file(s)..." in out
    assert "Total games: 1" in out


@pytest.mark.parametrize(
    "record",
    [
        {"board_type": 123},
        {"board_size": [8]},
        {"board_size": True},
    ],
)
def test_get_board_type_rejects_non_string_and_invalid_size(record):
    with pytest.raises(ValueError):
        infer.get_board_type(record)
